from pathlib import Path

import pytest

pytest.importorskip('flask')

from evalscope.api.metric.semantics import MetricIdentity, MetricSemantics
from evalscope.report import ExecutionSummary, Report
from evalscope.report.report import Category, Metric, Subset
from evalscope.service.app import create_app


def test_listing_counts_requested_samples_with_legacy_fallback(tmp_path: Path) -> None:
    metric = Metric(
        identity=MetricIdentity(name='wer', aggregation='corpus'),
        semantics=MetricSemantics.diagnostic('wer'),
        categories=[Category(subsets=[Subset(name='test', num=20, score=0.05)])],
    )
    report = Report(name='weighted', dataset_name='weighted', model_name='mock', metrics=[metric])
    assert report.num == 20
    zero_score = Report(name='zero', dataset_name='zero', model_name='mock', metrics=[Metric(
        identity=metric.identity, semantics=metric.semantics,
        categories=[Category(subsets=[Subset(name='test', num=18, score=0)])],
    )])
    assert zero_score.metrics[0].score == 0

    # One run contains current, incomplete, zero-request and legacy datasets.
    model_dir = tmp_path / 'run-a' / 'reports' / 'mock'
    model_dir.mkdir(parents=True)
    for name, summary in (
        ('current', ExecutionSummary(requested=2, succeeded=2)),
        ('legacy', None),
    ):
        report.model_copy(update={'name': name, 'dataset_name': name, 'execution_summary': summary}).to_json(
            str(model_dir / f'{name}.json')
        )
    zero_score.model_copy(update={
        'name': 'zero', 'dataset_name': 'zero', 'execution_summary': ExecutionSummary(requested=0)
    }).to_json(str(model_dir / 'zero.json'))
    Report(
        name='incomplete', dataset_name='incomplete', model_name='mock',
        execution_summary=ExecutionSummary(requested=3, errored=3, incomplete=True),
    ).to_json(str(model_dir / 'incomplete.json'))

    other_dir = tmp_path / 'run-b' / 'reports' / 'mock'
    other_dir.mkdir(parents=True)
    report.model_copy(update={'execution_summary': ExecutionSummary(requested=2, succeeded=2)}).to_json(
        str(other_dir / 'librispeech.json')
    )
    client = create_app().test_client()
    flat = client.get('/api/v1/reports', query_string={'root_path': str(tmp_path)})
    grouped = client.get('/api/v1/reports', query_string={'root_path': str(tmp_path), 'group_by': 'model'})

    assert flat.status_code == grouped.status_code == 200
    flat_counts = {item['run_id']: item['num_samples'] for item in flat.json['reports']}
    assert flat_counts == {'run-a': 25, 'run-b': 2}
    group, = grouped.json['reports']
    assert group['num_samples'] == 27
    assert {child['run_id']: child['num_samples'] for child in group['children']} == flat_counts
