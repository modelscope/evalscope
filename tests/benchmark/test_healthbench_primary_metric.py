"""HealthBench reports its rubric overall score as the primary metric, not one rubric axis."""

import pytest

from evalscope.api.metric import SampleScore, Score
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.report.report import Report
from tests.api.judge.helpers import ScriptedJudge, make_state


def test_report_primary_is_overall_score() -> None:
    config = TaskConfig(model='m', datasets=['health_bench'], judge={'strategy': 'llm', 'models': [{'model_id': 'j'}]})
    adapter = get_benchmark('health_bench', config)
    adapter.llm_judge = ScriptedJudge(['{"criteria_met": true}', '{"criteria_met": false}'])
    state = make_state('Rest and fluids should help.', '')
    state.metadata = {
        'prompt': [{'role': 'user', 'content': 'I have a cold. What should I do?'}],
        'rubrics': [
            {'criterion': 'Advises rest and fluids.', 'points': 5, 'tags': ['axis:accuracy']},
            {'criterion': 'Lists warning signs that need care.', 'points': 5, 'tags': ['axis:completeness']},
        ],
    }

    scores = adapter.aggregate_scores([adapter.calculate_metrics(state)])
    report = adapter.generate_report({'communication': scores}, 'm', '')
    metrics = {metric.identity.name: metric for metric in report.metrics}

    assert metrics['overall_score'].score == 0.5
    assert metrics['accuracy'].score == 1.0
    assert report.primary_metric_identity == metrics['overall_score'].identity


@pytest.mark.parametrize(('aggregation', 'overall_score', 'negative_subset'), [
    ('clipped_mean', 0.1667, 0.0),
    ('mean', 0.1667, -1.0),
])
def test_report_pools_raw_overall_scores_before_clipping(
    aggregation: str, overall_score: float, negative_subset: float
) -> None:
    config = TaskConfig(
        model='m',
        datasets=['health_bench'],
        dataset_args={'health_bench': {'aggregation': aggregation}},
    )
    adapter = get_benchmark('health_bench', config)
    scores = {
        'communication': [
            SampleScore(sample_id=0, score=Score(value={'overall_score': -1.0, 'accuracy': 0.0})),
        ],
        'context_seeking': [
            SampleScore(sample_id=1, score=Score(value={'overall_score': 1.0, 'accuracy': 1.0})),
            SampleScore(sample_id=2, score=Score(value={'overall_score': 0.5, 'accuracy': 1.0})),
        ],
    }
    subset_scores = {subset: adapter.aggregate_subset(subset, samples) for subset, samples in scores.items()}

    report = adapter.generate_report(subset_scores, 'm', '')
    restored = Report.model_validate_json(report.to_json_str())
    assert report.score == restored.score == overall_score
    assert restored.primary_metric.num == 3
    assert report.primary_metric.macro_score == restored.primary_metric.macro_score == overall_score
    (category,) = restored.primary_metric.categories
    assert category.score == overall_score
    assert {subset.name: subset.score for subset in category.subsets} == {
        'communication': negative_subset,
        'context_seeking': 0.75,
    }
    assert next(metric for metric in restored.metrics if metric.identity.name == 'accuracy').score == 0.6667


def test_report_pools_raw_axis_scores_before_clipping() -> None:
    adapter = get_benchmark('health_bench', TaskConfig(model='m', datasets=['health_bench']))
    scores = {
        'communication': [
            SampleScore(sample_id=0, score=Score(value={'overall_score': -1.0, 'accuracy': -1.0})),
        ],
        'context_seeking': [
            SampleScore(sample_id=1, score=Score(value={'overall_score': 1.0, 'accuracy': 1.0})),
            SampleScore(sample_id=2, score=Score(value={'overall_score': 0.5, 'completeness': 0.5})),
        ],
    }
    subset_scores = {subset: adapter.aggregate_subset(subset, samples) for subset, samples in scores.items()}

    report = Report.model_validate_json(adapter.generate_report(subset_scores, 'm', '').to_json_str())
    metrics = {metric.identity.name: metric for metric in report.metrics}

    # simple-evals clips the mean over all samples that have the axis: (-1.0 + 1.0) / 2 = 0.0.
    accuracy = metrics['accuracy']
    assert accuracy.num == 2
    assert accuracy.score == accuracy.macro_score == accuracy.categories[0].score == 0.0
    assert {subset.name: subset.score for subset in accuracy.categories[0].subsets} == {
        'communication': 0.0,
        'context_seeking': 1.0,
    }
    assert metrics['completeness'].score == 0.5
