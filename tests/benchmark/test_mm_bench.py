# Copyright (c) Alibaba, Inc. and its affiliates.
"""Unit tests for MMBench prompts and CircularEval scoring."""

import io
from pathlib import Path

import pytest
from datasets import Dataset as HFDataset
from PIL import Image

from evalscope.api.benchmark import DataAdapter
from evalscope.api.dataset import Dataset, DatasetHub, Sample
from evalscope.api.dataset.loader import DictDataLoader
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import SampleScore
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.evaluator.evaluator import DefaultEvaluator
from evalscope.metrics.semantics.primary import read_meta_primary_selector
from evalscope.utils.io_utils import OutputsStructure


def _adapter(name: str = 'mm_bench', repeats: int = 1) -> DataAdapter:
    task_cfg = TaskConfig(model='mock', datasets=[name], repeats=repeats)
    return get_benchmark(name, task_cfg)


def _record(hint: str) -> dict:
    buffer = io.BytesIO()
    Image.new('RGB', (2, 2)).save(buffer, format='JPEG')
    return {
        'index': 293,
        'hint': hint,
        'question': 'Which material is this spatula made of?',
        'A': 'rubber',
        'B': 'cotton',
        'C': 'nan',
        'D': 'nan',
        'answer': 'A',
        'image': {'bytes': buffer.getvalue()},
    }


def _text(sample: Sample) -> str:
    return next(c for c in sample.input[0].content if hasattr(c, 'text')).text


def test_nan_hint_is_dropped() -> None:
    """lmms-lab/MMBench stores a missing hint as the string 'nan' (4,007 of 4,329 dev rows per subset)."""
    text = _text(_adapter().record_to_sample(_record('nan')))
    assert 'nan' not in text
    assert '\n\nWhich material is this spatula made of?\n\n' in text


def test_real_hint_is_separated_from_question() -> None:
    text = _text(_adapter().record_to_sample(_record('Figure: a spatula.')))
    assert 'Hint: Figure: a spatula.\nQuestion: Which material is this spatula made of?' in text


@pytest.mark.parametrize('name', ['mm_bench', 'cc_bench'])
@pytest.mark.parametrize('aggregation', ['mean', 'mean_and_pass_at_k'])
def test_circular_eval_rejects_choice_shuffle_before_evaluation(name: str, aggregation: str) -> None:
    config = TaskConfig(
        model='mock',
        datasets=[name],
        repeats=2,
        dataset_args={name: {'aggregation': aggregation, 'shuffle_choices': True}},
    )
    with pytest.raises(ValueError, match='CircularEval.*shuffle_choices=True'):
        get_benchmark(name, config)


def test_choice_shuffle_can_collapse_rotations() -> None:
    records = [
        {'index': 42, 'question': 'Which color?', 'A': 'red', 'B': 'blue', 'answer': 'A'},
        {'index': 1_000_042, 'question': 'Which color?', 'A': 'blue', 'B': 'red', 'answer': 'B'},
    ]
    seed = 4
    adapter = _adapter()

    # Reproduce the lost rotation with the raw loader, outside the benchmark's configuration check.
    shuffled = DictDataLoader(records, sample_fields=adapter.record_to_sample, shuffle_choices=True, seed=seed).load()
    assert [(sample.choices, sample.target) for sample in shuffled] == [(['red', 'blue'], 'A')] * 2

    # With the original rotation intact, always answering A gets only one row right.
    dataset = DictDataLoader(
        records, sample_fields=adapter.record_to_sample, shuffle_choices=adapter.shuffle_choices, seed=seed
    ).load()
    scores = [
        adapter.calculate_metrics(
            TaskState(model='mock', sample=sample, output=ModelOutput.from_content('mock', 'ANSWER: A'), completed=True)
        )
        for sample in dataset
    ]
    circular, row, coverage = adapter.aggregate_scores(scores)
    assert (circular.score, row.score, coverage.score) == (0.0, 0.5, 1.0)


def _records(questions: list[tuple[int, int]]) -> list[dict]:
    records = []
    for index, size in questions:
        choices = list('abcd'[:size])
        for rotation in range(size):
            options = choices[rotation:] + choices[:rotation]
            records.append(
                {
                    'index': str(index + rotation * 1_000_000),
                    'question': 'Which letter comes first?',
                    **dict(zip('ABCD', options + ['nan'] * (4 - size))),
                    'answer': 'ABCD'[options.index('a')],
                }
            )
    return records


def _scores(adapter: DataAdapter, questions: list[tuple[int, int]]) -> list[SampleScore]:
    records = _records(questions)
    dataset = DictDataLoader(records, sample_fields=adapter.record_to_sample, repeats=adapter.repeats).load()
    return _correct_scores(adapter, dataset)


def _correct_scores(adapter: DataAdapter, dataset: Dataset) -> list[SampleScore]:
    return [
        adapter.calculate_metrics(
            TaskState(
                model='mock',
                sample=sample,
                output=ModelOutput.from_content('mock', f'ANSWER: {sample.target}'),
                completed=True,
            )
        )
        for sample in dataset
    ]


@pytest.mark.parametrize(('name', 'version'), [('mm_bench', 'v1.4'), ('cc_bench', 'v1.3')])
def test_circular_eval(name: str, version: str) -> None:
    adapter = _adapter(name)
    assert adapter.benchmark_meta.evaluation_version == version
    assert read_meta_primary_selector(name) == adapter.primary_metric
    scores = _scores(adapter, [(42, 4), (73, 4)])
    scores[2].score.main_value = 0
    aggregates = adapter.aggregate_scores(scores[::-1])
    report = adapter.generate_report({adapter.subset_list[0]: aggregates}, 'mock', '')
    assert report.primary_metric_identity.dimensions == {'scope': 'circular_eval'}
    assert (report.score, report.num) == (0.5, 2)
    circular, row, coverage = aggregates
    assert circular.num_correct == 1
    assert (row.metric_name, row.score, row.num) == ('accuracy', 7 / 8, 8)
    assert (coverage.metric_name, coverage.score, coverage.num) == ('coverage_score', 1, 2)


@pytest.mark.parametrize(('name', 'subset'), [('cc_bench', 'cc'), ('mm_bench', 'en')])
@pytest.mark.parametrize('shuffle_choices', [False, True])
def test_bayes_at_n_reports_row_accuracy(
    name: str, subset: str, shuffle_choices: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    records = _records([(42, 4)])
    monkeypatch.setattr(DatasetHub, 'load', lambda *args, **kwargs: HFDataset.from_list(records))
    config = TaskConfig(
        model='mock',
        datasets=[name],
        repeats=2,
        dataset_args={
            name: {
                'aggregation': 'bayes_at_n',
                'shuffle_choices': shuffle_choices,
                'subset_list': [subset],
                'local_path': str(tmp_path),
            }
        },
    )
    adapter = get_benchmark(name, config)
    assert adapter.shuffle_choices is shuffle_choices
    scores = _correct_scores(adapter, adapter.load_dataset()[subset])
    with pytest.raises(ValueError, match='every planned sample ID'):
        adapter.aggregate_subset(subset, scores[:-1])
    scores[0].score.main_value = 0
    aggregates = adapter.aggregate_subset(subset, scores)
    assert [score.aggregation for score in aggregates] == ['bayes_at_n', 'bayes_at_n_sd']

    report = adapter.generate_report({subset: aggregates}, 'mock', '')
    assert report.primary_metric_identity.aggregation == 'bayes_at_n'
    assert report.primary_metric_identity.dimensions == {'n': 2}
    assert report.num == 4
    # One rotation has one correct attempt and the other three have two each.
    assert report.score == pytest.approx((0.5 + 3 * 0.75) / 4)


@pytest.mark.parametrize('name', ['mm_bench', 'cc_bench'])
def test_circular_eval_per_attempt(name: str) -> None:
    adapter = _adapter(name, repeats=2)
    scores = _scores(adapter, [(42, 2), (73, 3)])
    scores[1].score.main_value = 0
    circular, row, coverage = adapter.aggregate_scores(scores[::2] + scores[1::2][::-1])
    assert (circular.score, circular.num_correct, circular.num) == (3 / 4, 3, 4)
    assert (row.score, row.num) == (9 / 10, 10)
    assert coverage.score == 1


@pytest.mark.parametrize('name', ['mm_bench', 'cc_bench'])
def test_circular_eval_weights_attempts_equally(name: str) -> None:
    adapter = _adapter(name, repeats=2)
    scores = _scores(adapter, [(42, 2), (73, 2)])
    assert [score.generation_index for score in scores] == [0, 1] * 4
    # Attempt 0 gets both groups right. Attempt 1 gets one wrong and lacks the last rotation of the other.
    scores[1].score.main_value = 0
    aggregates = adapter.aggregate_scores(scores[:-1])
    circular, row, coverage = aggregates
    assert (circular.score, circular.num_correct, circular.num) == (0.5, None, 3)
    assert (row.score, row.num) == (6 / 7, 7)
    assert (coverage.score, coverage.num) == (3 / 4, 4)
    report = adapter.generate_report({adapter.subset_list[0]: aggregates}, 'mock', '')
    assert report.score == 0.5
    primary = next(metric for metric in report.metrics if metric.identity == report.primary_metric_identity)
    assert primary.num_correct is None
    assert row.num_correct == 6


def test_attempt_without_complete_groups_is_excluded_from_mean() -> None:
    adapter = _adapter(repeats=2)
    scores = _scores(adapter, [(42, 2)])
    circular, row, coverage = adapter.aggregate_scores(scores[:-1])
    assert (circular.score, circular.num) == (1, 1)
    assert (row.score, row.num) == (1, 3)
    assert (coverage.score, coverage.num) == (0.5, 2)


def test_incomplete_attempt_does_not_change_denominator() -> None:
    adapter = _adapter(repeats=2)
    scores = _scores(adapter, [(42, 2), (73, 3)])
    scores[0].score.main_value = 0
    # A missing first attempt and an unscored second attempt cannot complete each other.
    scores[7].score.value.clear()
    del scores[4]
    circular, row, coverage = adapter.aggregate_scores(scores)
    assert (circular.score, circular.num) == (0.5, 2)
    assert (row.score, row.num) == (7 / 8, 8)
    assert (coverage.score, coverage.num) == (0.5, 4)
    assert coverage.metadata == {'complete_groups': 2, 'incomplete_groups': 2}


def test_partial_group_cannot_inflate_a_zero_score() -> None:
    adapter = _adapter()
    scores = _scores(adapter, [(0, 2), (73, 4)])
    scores[0].sample_metadata['index'] = 0
    scores[0].score.main_value = 0
    circular, row, coverage = adapter.aggregate_scores(scores[:4])
    assert (circular.score, circular.num) == (0, 1)
    assert row.score == 3 / 4
    assert coverage.score == 0.5


@pytest.mark.parametrize('name', ['mm_bench', 'cc_bench'])
def test_no_complete_group_withholds_primary(name: str) -> None:
    adapter = _adapter(name)
    scores = _scores(adapter, [(42, 4), (73, 4)])
    # Even four correct rows cannot replace a missing rotation with a duplicate.
    aggregates = adapter.aggregate_scores([*scores[:3], scores[0], scores[4]])
    report = adapter.generate_report({adapter.subset_list[0]: aggregates}, 'mock', '')
    assert report.score is None
    assert report.primary_metric_unavailable_reason
    row, coverage = aggregates
    assert (row.score, row.num) == (1, 5)
    assert (coverage.score, coverage.num) == (0, 2)


@pytest.mark.parametrize(('name', 'subset'), [('mm_bench', 'en'), ('mm_bench', 'cn'), ('cc_bench', 'cc')])
@pytest.mark.parametrize('limit', [None, 6])
def test_source_rotations_before_limit(
    name: str, subset: str, limit: int | None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Question 34 has four options but only three published rotations. Question 73 has all four.
    records = _records([(34, 4)])[:3] + _records([(73, 4)])
    monkeypatch.setattr(DatasetHub, 'load', lambda *args, **kwargs: HFDataset.from_list(records))
    config = TaskConfig(
        model='mock',
        datasets=[name],
        limit=limit,
        dataset_args={name: {'local_path': str(tmp_path), 'subset_list': [subset]}},
    )
    adapter = get_benchmark(name, config)
    dataset = adapter.load_dataset()[subset]
    assert len(dataset) == (limit or 7)
    scores = _correct_scores(adapter, dataset)
    if limit is None:
        circular, _, coverage = adapter.aggregate_subset(subset, scores)
        assert (circular.score, circular.num, coverage.score) == (1, 2, 1)
        scores.pop()  # Simulate a failed review of the fourth rotation.
    scores[0].score.main_value = 0
    circular, row, coverage = adapter.aggregate_subset(subset, scores)
    assert (circular.score, circular.num) == (0, 1)
    assert (row.score, row.num) == (5 / 6, 6)
    assert (coverage.score, coverage.num) == (0.5, 2)


@pytest.mark.parametrize('surviving_rows', [0, 4])
def test_evaluator_counts_missing_questions_and_attempts(
    surviving_rows: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    records = _records([(42, 2), (73, 2), (88, 2)])
    monkeypatch.setattr(DatasetHub, 'load', lambda *args, **kwargs: HFDataset.from_list(records))
    config = TaskConfig(
        model='mock',
        datasets=['mm_bench'],
        repeats=2,
        limit=4,
        dataset_args={'mm_bench': {'local_path': str(tmp_path), 'subset_list': ['en']}},
    )
    adapter = get_benchmark('mm_bench', config)
    dataset = adapter.load_dataset()['en']
    scores = _correct_scores(adapter, dataset)
    # Only question 42 has surviving scores, and its second attempt has unreadable indices.
    scores[1].sample_metadata = {}
    scores[3].sample_metadata = {'index': 'invalid'}
    evaluator = DefaultEvaluator(adapter, None, OutputsStructure(str(tmp_path)), config)
    context = evaluator._collect_work_items({'en': dataset})
    results = [(None, score if i < surviving_rows else None) for i, score in enumerate(scores)]
    aggregates = evaluator._aggregate_scores({'en': dataset}, context, {'en': results})['en']
    coverage = aggregates[-1]
    assert (coverage.metric_name, coverage.num) == ('coverage_score', 4)
    assert coverage.score == (0.25 if surviving_rows else 0)
    report = adapter.generate_report({'en': aggregates}, 'mock', '')
    assert report.score == (1 if surviving_rows else None)


def test_rotation_sets_are_subset_specific(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    records = _records([(34, 4)])

    def load(hub: DatasetHub, split: str, subset: str, **kwargs: object) -> HFDataset:
        return HFDataset.from_list(records[:3] if subset == 'cn' else records)

    monkeypatch.setattr(DatasetHub, 'load', load)
    config = TaskConfig(
        model='mock', datasets=['mm_bench'], limit=3, dataset_args={'mm_bench': {'local_path': str(tmp_path)}}
    )
    adapter = get_benchmark('mm_bench', config)
    datasets = adapter.load_dataset()
    for subset, expected in [('cn', 1), ('en', 0)]:
        scores = _correct_scores(adapter, datasets[subset])
        assert adapter.aggregate_subset(subset, scores)[-1].score == expected
