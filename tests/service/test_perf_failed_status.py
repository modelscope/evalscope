from pathlib import Path
from unittest import mock

import pytest

pytest.importorskip('flask')

from evalscope.perf.arguments import Arguments as PerfArguments
from evalscope.perf.sla.sla_models import SLAProbe
from evalscope.perf.sla.sla_run import SLAResult
from evalscope.service.app import create_app


def _run(total: int, succeeded: int) -> dict:
    metrics = {'Total Requests': total, 'Success Requests': succeeded, 'Failed Requests': total - succeeded}
    return {'metrics': metrics, 'percentiles': {}}


@pytest.mark.parametrize(
    'result, status',
    [
        ({'parallel_1_number_4': _run(4, 0), 'parallel_2_number_4': _run(4, 0)}, 'error'),
        ({'parallel_1_number_4': _run(4, 0), 'parallel_2_number_4': _run(4, 1)}, 'completed'),
    ],
)
def test_invoke_status_reflects_request_outcomes(tmp_path, result, status) -> None:
    app = create_app(outputs=str(tmp_path))
    app.config['TESTING'] = True
    perf_args = PerfArguments(model='mock', url='http://example.test', api='openai')
    module = 'evalscope.service.blueprints.perf'
    with mock.patch(f'{module}.PerfArguments.from_dict', return_value=perf_args), \
            mock.patch(f'{module}.create_log_file'), \
            mock.patch(f'{module}.run_in_subprocess', return_value=result), \
            mock.patch(f'{module}._build_perf_table', return_value=''), \
            mock.patch(f'{module}.finish_task') as finish:
        response = app.test_client().post(
            '/api/v1/perf/invoke',
            headers={'EvalScope-Task-Id': 'task-1'},
            json={'model': 'mock', 'url': 'http://example.test'},
        )
    assert response.get_json()['status'] == status
    finish.assert_called_once_with('task-1', status)


def test_perf_log_keeps_worker_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('evalscope.service.blueprints.perf.OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr('evalscope.service.utils.log.OUTPUT_DIR', str(tmp_path))
    client = create_app(outputs=str(tmp_path)).test_client()
    # Embeddings have no TTFT. The tuner raises in the worker before any model request.
    response = client.post(
        '/api/v1/perf/invoke',
        headers={'EvalScope-Task-Id': 'failed-tune'},
        json={
            'model': 'mock', 'api': 'embedding', 'dataset': 'openqa', 'url': 'http://example.test/v1/embeddings',
            'sla_auto_tune': True, 'sla_params': [{'p99_ttft': '<=10ms'}],
        },
    )
    assert response.status_code == 500
    log = client.get('/api/v1/perf/log', query_string={'task_id': 'failed-tune'})
    assert log.status_code == 200
    text = log.get_json()['text']
    assert text.count('Task failed (ValueError)') == 1
    assert 'Metrics unavailable' not in text
    assert str(tmp_path) not in text


@pytest.mark.parametrize('sla', [False, True])
def test_failed_invoke_preserves_diagnostics(tmp_path: Path, sla: bool) -> None:
    client = create_app(outputs=str(tmp_path)).test_client()
    run = _run(2, 0)
    result = {'parallel_1': run}
    payload = {'model': 'mock', 'url': 'http://example.test/v1/chat/completions'}
    if sla:
        payload.update(sla_auto_tune=True, sla_params=[{'p99_latency': '<=1s'}])
        result = SLAResult(
            result,
            probes=[
                SLAProbe(
                    value=1,
                    averaged_result=run,
                    total_requests=2,
                    succeeded_requests=0,
                    success_rate=0,
                    request_gate_passed=False,
                    valid=False,
                )
            ],
            selections=[],
        )
    else:
        report = tmp_path / 'failed-task' / 'perf' / 'perf_report.html'
        report.parent.mkdir(parents=True)
        report.write_text('<html>Benchmark report</html>', encoding='utf-8')

    with (
        mock.patch('evalscope.service.blueprints.perf.OUTPUT_DIR', str(tmp_path)),
        mock.patch('evalscope.service.blueprints.tasks.OUTPUT_DIR', str(tmp_path)),
        mock.patch('evalscope.service.utils.log.OUTPUT_DIR', str(tmp_path)),
        mock.patch('evalscope.service.blueprints.perf.run_in_subprocess', return_value=result),
    ):
        response = client.post(
            '/api/v1/perf/invoke',
            headers={'EvalScope-Task-Id': 'failed-task'},
            json=payload,
        )
        task = client.get('/api/v1/tasks/failed-task')

    assert response.status_code == 500
    body = response.get_json()
    assert body['status'] == 'error'
    assert task.status_code == 200
    task_info = task.get_json()
    assert task_info['status'] == 'error'
    if sla:
        assert body['result'] == {'parallel_1': run}
        assert '0/2' in body['table']
        assert 'FAILED' in body['table']
    else:
        assert task_info['html_report_url'] == '/api/v1/perf/report?task_id=failed-task'
