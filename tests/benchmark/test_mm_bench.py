# Copyright (c) Alibaba, Inc. and its affiliates.
"""Unit tests for MMBench prompts and CircularEval scoring."""
import io

import pytest
from PIL import Image

from evalscope.api.benchmark import DataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.dataset.loader import DictDataLoader
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import SampleScore
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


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


def test_circular_eval_rejects_choice_shuffle_before_evaluation() -> None:
    records = [
        {'index': 42, 'question': 'Which color?', 'A': 'red', 'B': 'blue', 'answer': 'A'},
        {'index': 1_000_042, 'question': 'Which color?', 'A': 'blue', 'B': 'red', 'answer': 'B'},
    ]
    config = TaskConfig(
        model='mock', datasets=['mm_bench'], seed=4, dataset_args={'mm_bench': {'shuffle_choices': True}}
    )
    adapter = _adapter()

    # Reproduce the lost rotation with the raw loader, outside the benchmark's configuration check.
    shuffled = DictDataLoader(
        records, sample_fields=adapter.record_to_sample, shuffle_choices=True, seed=config.seed
    ).load()
    assert [(sample.choices, sample.target) for sample in shuffled] == [(['red', 'blue'], 'A')] * 2
    with pytest.raises(ValueError, match='CircularEval.*shuffle_choices=True'):
        get_benchmark('mm_bench', config)

    # With the original rotation intact, always answering A gets only one row right.
    dataset = DictDataLoader(
        records, sample_fields=adapter.record_to_sample, shuffle_choices=adapter.shuffle_choices, seed=config.seed
    ).load()
    scores = [
        adapter.calculate_metrics(
            TaskState(model='mock', sample=sample, output=ModelOutput.from_content('mock', 'ANSWER: A'), completed=True)
        )
        for sample in dataset
    ]
    circular, row, coverage = adapter.aggregate_scores(scores)
    assert (circular.score, row.score, coverage.score) == (0.0, 0.5, 1.0)


def _scores(adapter: DataAdapter, questions: list[tuple[int, int]]) -> list[SampleScore]:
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
    dataset = DictDataLoader(records, sample_fields=adapter.record_to_sample, repeats=adapter.repeats).load()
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


@pytest.mark.parametrize(('name', 'version'), [('mm_bench', 'v1.3'), ('cc_bench', 'v1.2')])
def test_circular_eval(name: str, version: str) -> None:
    adapter = _adapter(name)
    assert adapter.benchmark_meta.evaluation_version == version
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
def test_bayes_at_n_reports_row_accuracy(name: str, subset: str) -> None:
    config = TaskConfig(
        model='mock',
        datasets=[name],
        repeats=2,
        dataset_args={name: {'aggregation': 'bayes_at_n', 'subset_list': [subset]}},
    )
    adapter = get_benchmark(name, config)
    scores = _scores(adapter, [(42, 4)])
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
    assert (circular.score, circular.num_correct, circular.num) == (0.5, 2, 3)
    assert (row.score, row.num) == (6 / 7, 7)
    assert (coverage.score, coverage.num) == (3 / 4, 4)
    report = adapter.generate_report({adapter.subset_list[0]: aggregates}, 'mock', '')
    assert report.score == 0.5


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
