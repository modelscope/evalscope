import json
from pathlib import Path

import numpy as np
import pytest

from evalscope.api.metric import SampleScore, Score
from evalscope.api.metric.semantics import MetricDirection
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.constants import ScoreStatus
from evalscope.metrics.semantics.formatting import format_metric_value
from evalscope.report import Report


def _scores(size: int, confidence: int) -> list[SampleScore]:
    return [
        SampleScore(sample_id=i, score=Score(value={'acc': i % 2}, metadata={'confidence': confidence}))
        for i in range(size)
    ]


def _report(by_subject: dict[str, list[SampleScore]], **dataset_args) -> Report:
    adapter = get_benchmark('hle', TaskConfig(model='mock', datasets=['hle'], dataset_args={'hle': dataset_args}))
    scores = {subject: adapter.aggregate_subset(subject, reviews) for subject, reviews in by_subject.items()}
    return adapter.generate_report(scores, model_name='mock', output_dir='')


def test_calibration_pools_subjects_before_binning(tmp_path: Path) -> None:
    report = _report({'Physics': _scores(100, 100), 'Math': _scores(100, 90)})
    path = tmp_path / 'hle.json'
    report.to_json(str(path))
    assert 'hle_calibration_rows' not in path.read_text()
    report = Report.from_json(str(path))

    assert report.primary_metric.identity.name == 'accuracy'
    assert (report.score, report.num) == (0.5, 200)
    metrics = {metric.identity.name: metric for metric in report.metrics}
    assert 'rms_calibration_error' in metrics
    calibration = metrics['rms_calibration_error']
    assert calibration.score == 0.28
    assert calibration.num == 200
    assert calibration.semantics.direction is MetricDirection.LOWER_IS_BETTER
    assert float(format_metric_value(calibration.score, calibration.semantics).removesuffix('%')) == 28


@pytest.mark.parametrize(('size', 'expected'), [(1, None), (99, None), (100, 0.0), (199, 0.0)])
def test_calibration_at_first_bin_boundary(size: int, expected: float | None) -> None:
    report = _report({'Math': _scores(size, 90)})
    metrics = {metric.identity.name: metric.score for metric in report.metrics}
    assert report.num == size
    assert metrics.get('rms_calibration_error') == expected


def test_excluded_judgments_do_not_fill_a_bin() -> None:
    rows = _scores(99, 90) + [SampleScore(sample_id=99, score=Score(status=ScoreStatus.PARSE_ERROR))]
    report = _report({'Math': rows})
    assert report.num == 99
    assert {metric.identity.name for metric in report.metrics} == {'accuracy'}


def test_missing_confidence_defaults_to_100_and_invalid_confidence_only_affects_calibration() -> None:
    rows = [SampleScore(sample_id=i, score=Score(value={'acc': 0})) for i in range(200)]
    rows.append(SampleScore(sample_id=200, score=Score(value={'acc': 1}, metadata={'confidence': 101})))
    report = _report({'Math': rows})
    assert report.num == 201
    calibration = next(metric for metric in report.metrics if metric.identity.name == 'rms_calibration_error')
    assert (calibration.num, calibration.score) == (200, 0.71)


def test_remainder_counts_towards_weight_and_calibration_is_selectable() -> None:
    report = _report({'Math': _scores(100, 90), 'Physics': _scores(150, 100)}, primary_metric='rms_calibration_error')
    assert report.primary_metric.identity.name == 'rms_calibration_error'
    assert (report.score, report.num) == (0.25, 250)


@pytest.mark.parametrize(('aggregation', 'primary'), [('mean_and_pass_at_k', 'mean'), ('bayes_at_n', 'bayes_at_n')])
def test_accuracy_aggregations_count_each_judgment_once(aggregation: str, primary: str) -> None:
    rows = _scores(100, 90)
    for row in rows:
        row.group_id = row.sample_id
        row.generation_index = 0
    report = _report({'Math': rows}, aggregation=aggregation)
    assert report.primary_metric.identity.aggregation == primary
    calibration = next(metric for metric in report.metrics if metric.identity.name == 'rms_calibration_error')
    assert (calibration.num, calibration.score) == (100, 0.0)


def test_tied_confidences_follow_dataset_order_after_subject_grouping(tmp_path: Path) -> None:
    common = dict(answer='A', answer_type='exactMatch', image='', author_name='', rationale='', raw_subject='')
    records = [
        dict(common, id=str(i), question=str(i), category='Math' if i % 2 else 'Physics')
        for i in range(200)
    ]
    (tmp_path / 'test.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records))
    config = TaskConfig(model='mock', datasets=['hle'], dataset_args={'hle': {'local_path': str(tmp_path)}})
    adapter = get_benchmark('hle', config)
    groups = {}
    for subject, samples in adapter.load_dataset().items():
        # Simulate out-of-order reviews. Only Math responses are correct, all at the same confidence.
        reviews = [
            SampleScore(
                sample_id=sample.id,
                sample_metadata=sample.metadata,
                score=Score(value={'acc': int(subject == 'Math')}, prediction='Confidence: 80%'),
            )
            for sample in reversed(list(samples))
        ]
        groups[subject] = adapter.aggregate_subset(subject, reviews)
    report = adapter.generate_report(groups, model_name='mock', output_dir='')

    # NumPy's default tie ordering may vary by version. Apply it to the original dataset order as CAIS does.
    first_bin = np.argsort(np.full(200, 0.8))[:100]
    expected = round(abs(0.8 - (first_bin % 2).mean()) / np.sqrt(2), 2)
    assert next(metric.score for metric in report.metrics if metric.identity.name == 'rms_calibration_error') == expected
