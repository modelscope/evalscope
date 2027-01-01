from pathlib import Path

import pytest

pytest.importorskip('flask')

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.report import ExecutionSummary, Report
from evalscope.service.app import create_app
from tests.benchmark.test_asr_corpus_wer import UTTERANCES


def test_listing_counts_requested_samples_with_legacy_fallback(tmp_path: Path) -> None:
    adapter = get_benchmark('librispeech', TaskConfig(datasets=['librispeech']))
    scores = []
    for index, (reference, hypothesis) in enumerate(UTTERANCES):
        state = TaskState(
            model='mock',
            sample=Sample(id=index, input='q', target=reference, metadata={}),
            output=ModelOutput.from_content('mock', hypothesis),
            completed=True,
        )
        scores.append(adapter.calculate_metrics(state))
    report = adapter.generate_report({'test': adapter.aggregate_scores(scores)}, 'mock', str(tmp_path))
    assert report.score == pytest.approx(0.05)
    assert report.num == 20
    zero_score = adapter.generate_report({'test': adapter.aggregate_scores(scores[1:])}, 'mock', str(tmp_path))
    assert zero_score.score == 0
    assert zero_score.num == 18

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
