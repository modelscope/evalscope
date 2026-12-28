import json
from pathlib import Path

import pytest

from evalscope import TaskConfig, run_task
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.evaluator.cache import ReviewResult
from evalscope.api.metric import MetricUnavailableError, SampleScore
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.constants import ScoreStatus
from evalscope.models.mockllm import MockLLM

VALID_REF = {'header': ['House', 'Name'], 'rows': [['1', 'Alice']]}
MALFORMED_REF = {'header': ['House', 'Name'], 'rows': []}
SOLVED_OUTPUT = json.dumps({'reasoning': 'ok', 'solution': {'House 1': {'Name': 'Alice'}}})


def _make_record(puzzle: str, solution: dict, created_at: str = '2024-01-01') -> dict:
    return {'puzzle': puzzle, 'solution': solution, 'created_at': created_at}


def _write_local_dataset(tmp_path: Path, records: list[dict]) -> Path:
    dataset_dir = tmp_path / 'data'
    dataset_dir.mkdir(exist_ok=True)
    jsonl_path = dataset_dir / 'test.jsonl'
    jsonl_path.write_text('\n'.join(json.dumps(r) for r in records), encoding='utf-8')
    return dataset_dir


def _run_mock(tmp_path: Path, records: list[dict], monkeypatch: pytest.MonkeyPatch, output: str):
    dataset_dir = _write_local_dataset(tmp_path, records)
    monkeypatch.setattr(MockLLM, 'default_output', output)
    config = TaskConfig(
        model='zebralogic-mock',
        eval_type='mock_llm',
        datasets=['zebralogicbench'],
        dataset_args={'zebralogicbench': {'local_path': str(dataset_dir), 'subset_list': ['default']}},
        work_dir=str(tmp_path / 'run'),
        no_timestamp=True,
    )
    return run_task(config)['zebralogicbench']


def _load_metrics(report) -> dict[str, tuple[float, int]]:
    return {
        metric.name.split(':', 1)[0]: (subset.score, subset.num)
        for metric in report.metrics
        for cat in metric.categories
        for subset in cat.subsets
    }


def _load_reviews(tmp_path: Path) -> list[ReviewResult]:
    reviews = (tmp_path / 'run/reviews/zebralogic-mock/zebralogicbench_default.jsonl').read_text(encoding='utf-8')
    return [ReviewResult.model_validate_json(line) for line in reviews.splitlines()]


def test_match_score_raises_metric_unavailable_with_cause() -> None:
    adapter = get_benchmark('zebralogicbench', TaskConfig(model='mock', datasets=['zebralogicbench']))
    bad_ref = json.dumps(MALFORMED_REF)
    state = TaskState(
        model='mock',
        sample=Sample(input='p', target=bad_ref),
        output=ModelOutput.from_content('mock', SOLVED_OUTPUT),
    )

    with pytest.raises(MetricUnavailableError, match='Error calculating zebralogicbench metrics:') as exc_info:
        adapter.match_score(SOLVED_OUTPUT, SOLVED_OUTPUT, bad_ref, state)

    assert isinstance(exc_info.value.__cause__, IndexError)


def test_scoring_failure_excludes_sample_from_aggregates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records = [
        _make_record('valid puzzle', VALID_REF),
        _make_record('malformed puzzle', MALFORMED_REF),
    ]
    report = _run_mock(tmp_path, records, monkeypatch, SOLVED_OUTPUT)

    summary = report.execution_summary
    assert (summary.requested, summary.succeeded, summary.errored) == (2, 1, 1)
    assert summary.incomplete

    metrics = _load_metrics(report)
    assert metrics['puzzle_acc'] == (1.0, 1)
    assert metrics['cell_acc'] == (1.0, 1)
    assert metrics['avg_reason_lens'] == (2.0, 1)

    items = [r.sample_score for r in _load_reviews(tmp_path)]
    statuses = [item.score.status for item in items]
    assert statuses.count(ScoreStatus.SUCCESS) == 1
    assert statuses.count(ScoreStatus.EXCLUDED) == 1
    failed = next(item.score for item in items if item.score.status is ScoreStatus.EXCLUDED)
    assert failed.value == {}
    assert failed.metadata.get('metric_unavailable') is True
    assert 'list index out of range' in failed.explanation


def test_all_failed_samples_and_empty_aggregate_do_not_divide_by_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = [_make_record('malformed puzzle', MALFORMED_REF)]
    report = _run_mock(tmp_path, records, monkeypatch, SOLVED_OUTPUT)

    summary = report.execution_summary
    assert (summary.requested, summary.succeeded, summary.errored) == (1, 0, 1)
    assert summary.incomplete

    metrics = _load_metrics(report)
    assert metrics['puzzle_acc'] == (0.0, 0)
    assert metrics['cell_acc'] == (0.0, 0)
    assert metrics['avg_reason_lens'] == (0.0, 0)

    items = [r.sample_score for r in _load_reviews(tmp_path)]
    assert len(items) == 1
    assert items[0].score.status is ScoreStatus.EXCLUDED
    assert items[0].score.value == {}

    adapter = get_benchmark('zebralogicbench', TaskConfig(model='mock', datasets=['zebralogicbench']))
    empty_aggs = {a.metric_name: (a.score, a.num) for a in adapter.aggregate_scores([])}
    assert empty_aggs['puzzle_acc'] == (0.0, 0)
    assert empty_aggs['cell_acc'] == (0.0, 0)
    assert empty_aggs['avg_reason_lens'] == (0.0, 0)


def test_unparsed_answer_still_counts_as_no_answer() -> None:
    adapter = get_benchmark('zebralogicbench', TaskConfig(model='mock', datasets=['zebralogicbench']))
    ref = json.dumps(VALID_REF)
    solved_state = TaskState(
        model='mock',
        sample=Sample(input='p1', target=ref),
        output=ModelOutput.from_content('mock', SOLVED_OUTPUT),
    )
    unparsed_text = '{"reasoning": "truncated'
    unparsed_state = TaskState(
        model='mock',
        sample=Sample(input='p2', target=ref),
        output=ModelOutput.from_content('mock', unparsed_text),
    )
    extracted_unparsed = adapter.extract_answer(unparsed_text, unparsed_state)
    assert extracted_unparsed == ''

    s1 = adapter.match_score(SOLVED_OUTPUT, SOLVED_OUTPUT, ref, solved_state)
    s2 = adapter.match_score(unparsed_text, extracted_unparsed, ref, unparsed_state)
    assert s1.status is ScoreStatus.SUCCESS
    assert s2.status is ScoreStatus.SUCCESS
    assert s2.value['No answer'] == 1

    aggs = {
        a.metric_name: (a.score, a.num)
        for a in adapter.aggregate_scores([SampleScore(score=s1, sample_id=0), SampleScore(score=s2, sample_id=1)])
    }
    assert aggs['puzzle_acc'] == (0.5, 2)
    assert aggs['cell_acc'] == (0.5, 2)
    assert aggs['no_answer_num'] == (1, 1)
