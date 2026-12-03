"""SimpleVQA corpus scoring follows the benchmark's three-way grading formula."""

import pytest

from evalscope.api.metric.scorer import SampleScore, Score
from evalscope.api.metric.semantics import MetricIdentity
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.simple_vqa.simple_vqa_adapter import SimpleVQAAdapter
from evalscope.config import TaskConfig
from tests.api.judge.helpers import ScriptedJudge, make_state


def _adapter() -> SimpleVQAAdapter:
    return get_benchmark('simple_vqa', TaskConfig(datasets=['simple_vqa'], judge={'models': [{'model_id': 'scripted'}]}))


def _score(sample_id: int, verdict: str) -> SampleScore:
    return SampleScore(
        sample_id=sample_id,
        score=Score(value={
            'is_correct': float(verdict == 'A'),
            'is_incorrect': float(verdict == 'B'),
            'is_not_attempted': float(verdict == 'C'),
        }),
    )


@pytest.mark.parametrize('verdict', ['A', 'B', 'C'])
def test_judge_verdict_emits_declared_grade_metrics(verdict: str) -> None:
    adapter = _adapter()
    adapter.llm_judge = ScriptedJudge([f'{{"verdict": "{verdict}"}}'])

    score = adapter.calculate_metrics(make_state('Shakespeare', 'Shakespeare')).score

    assert set(score.value) == {'is_correct', 'is_incorrect', 'is_not_attempted'}
    selected_metric = {'A': 'is_correct', 'B': 'is_incorrect', 'C': 'is_not_attempted'}[verdict]
    assert score.value[selected_metric] == 1.0


@pytest.mark.parametrize(
    ('verdicts', 'expected_f1'),
    [
        (['A', 'B', 'C', 'C'], 1 / 3),
        (['A', 'A'], 1.0),
        (['C', 'C'], 0.0),
        (['A', 'A', 'B'], 0.6667),
    ],
)
def test_official_corpus_f1(verdicts: list[str], expected_f1: float) -> None:
    adapter = _adapter()
    assert adapter.metric_list == ['is_correct', 'is_incorrect', 'is_not_attempted', 'accuracy_given_attempted', 'f1']
    assert adapter.primary_metric.name == 'is_correct'
    assert adapter._benchmark_meta.evaluation_version == 'v1.1'

    aggregates = adapter.aggregate_scores([_score(i, verdict) for i, verdict in enumerate(verdicts)])
    by_name = {aggregate.metric_name: aggregate for aggregate in aggregates}

    assert by_name['f1'].score == pytest.approx(expected_f1)
    assert by_name['f1'].aggregation == 'official'
    assert by_name['f1'].num == len(verdicts)
    assert by_name['is_correct'].score == pytest.approx(verdicts.count('A') / len(verdicts))
    attempted = verdicts.count('A') + verdicts.count('B')
    expected_attempted_accuracy = verdicts.count('A') / attempted if attempted else 0.0
    assert by_name['accuracy_given_attempted'].score == pytest.approx(expected_attempted_accuracy, abs=1e-4)


def test_excluded_judge_reply_does_not_lower_f1() -> None:
    adapter = _adapter()
    scores = [_score(0, 'A'), SampleScore(sample_id=1, score=Score(value={}))]

    aggregates = {aggregate.metric_name: aggregate for aggregate in adapter.aggregate_scores(scores)}

    assert aggregates['f1'].score == 1.0
    assert aggregates['f1'].num == 1
    assert adapter.aggregate_scores([scores[1]]) == []


def test_report_keeps_accuracy_primary_and_exposes_f1() -> None:
    adapter = _adapter()
    aggregates = adapter.aggregate_scores([_score(i, verdict) for i, verdict in enumerate('ABCC')])

    report = adapter._on_generate_report({'test': aggregates}, model_name='mock')

    assert report.primary_metric_identity.name == 'is_correct'
    metrics = {metric.identity.name: metric for metric in report.metrics}
    assert metrics['is_correct'].score == pytest.approx(0.25)
    assert metrics['accuracy_given_attempted'].score == pytest.approx(0.5)
    assert metrics['f1'].score == pytest.approx(0.3333)


def test_report_selects_mean_accuracy_with_multiple_aggregations() -> None:
    config = TaskConfig(
        datasets=['simple_vqa'],
        judge={'models': [{'model_id': 'scripted'}]},
        dataset_args={'simple_vqa': {'aggregation': 'mean_and_pass_at_k'}},
        repeats=2,
    )
    adapter = get_benchmark('simple_vqa', config)
    aggregates = adapter.aggregate_scores([_score(i // 2, verdict) for i, verdict in enumerate('AABB')])

    report = adapter._on_generate_report({'test': aggregates}, model_name='mock')

    assert report.primary_metric_identity == MetricIdentity(name='is_correct', aggregation='mean')
    assert report.score == 0.5


def test_report_selects_clipped_mean_accuracy_when_emitted() -> None:
    config = TaskConfig(
        datasets=['simple_vqa'],
        judge={'models': [{'model_id': 'scripted'}]},
        dataset_args={'simple_vqa': {'aggregation': 'clipped_mean'}},
    )
    adapter = get_benchmark('simple_vqa', config)
    aggregates = adapter.aggregate_scores([_score(i, verdict) for i, verdict in enumerate('AABC')])

    report = adapter._on_generate_report({'test': aggregates}, model_name='mock')

    assert report.primary_metric_identity == MetricIdentity(name='is_correct', aggregation='clipped_mean')
    assert report.score == 0.5


def test_report_respects_explicit_official_f1_with_clipped_mean() -> None:
    config = TaskConfig(
        datasets=['simple_vqa'],
        judge={'models': [{'model_id': 'scripted'}]},
        dataset_args={
            'simple_vqa': {
                'aggregation': 'clipped_mean',
                'primary_metric': {'name': 'f1', 'aggregation': 'official'},
            }
        },
    )
    adapter = get_benchmark('simple_vqa', config)
    aggregates = adapter.aggregate_scores([_score(i, verdict) for i, verdict in enumerate('AABC')])

    report = adapter._on_generate_report({'test': aggregates}, model_name='mock')

    assert report.primary_metric_identity == MetricIdentity(name='f1', aggregation='official')
    assert report.score == pytest.approx(0.5714)
