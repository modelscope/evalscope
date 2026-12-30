# Copyright (c) Alibaba, Inc. and its affiliates.

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip('flask')

from evalscope.perf.arguments import Arguments
from evalscope.perf.utils.report.generate_report import gen_perf_html_report
from evalscope.service.app import create_app


def test_prompt_sweep_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers['Content-Length']))
            response = json.dumps({
                'choices': [{'message': {'role': 'assistant', 'content': 'ok'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 3, 'completion_tokens': 1},
            }).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, format: str, *args: object) -> None:
            pass

    monkeypatch.setattr('evalscope.service.blueprints.perf.OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr('evalscope.service.utils.log.OUTPUT_DIR', str(tmp_path))
    server = ThreadingHTTPServer(('127.0.0.1', 0), Endpoint)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        client = create_app(outputs=str(tmp_path)).test_client()
        response = client.post(
            '/api/v1/perf/invoke',
            headers={'EvalScope-Task-Id': 'sweep'},
            json={
                'model': 'stub', 'api': 'openai', 'dataset': 'openqa',
                'url': f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
                'number': 1, 'parallel': 1, 'stream': False, 'sleep_interval': 0,
                'min_prompt_length': [0, 32], 'max_prompt_length': [32, 32],
            },
        )
        assert response.status_code == 200
        result = response.get_json()
        assert result['status'] == 'completed'
        expected = {'parallel_1_number_1_prompt_0_32', 'parallel_1_number_1_prompt_32'}
        assert set(result['result']) == expected
        assert all(run['metrics']['Success Requests'] == 1 for run in result['result'].values())
        html = (tmp_path / 'sweep' / 'perf' / 'perf_report.html').read_text()
        assert 'Min Prompt Length' in html
        assert 'data-tabgroup="latency"' not in html
        assert 'data-tabgroup="throughput"' not in html
        archived = client.get('/api/v1/perf/runs', query_string={'path': 'sweep/perf'})
        assert archived.status_code == 200
        items = archived.get_json()['runs']
        detail = client.get('/api/v1/perf/detail', query_string={'path': 'sweep/perf'})
        assert detail.status_code == 200
        assert detail.get_json()['mixed_prompt_lengths']
        assert detail.get_json()['recommendations'] == []
        chart = client.get('/api/v1/perf/chart', query_string={'path': 'sweep/perf', 'chart_type': 'latency'})
        assert chart.status_code == 400
        assert {item['dir_name'] for item in items} == expected
        for name, low in [('0_32', 0), ('32', 32)]:
            path = tmp_path / 'sweep' / 'perf' / f'parallel_1_number_1_prompt_{name}' / 'benchmark_args.json'
            args = json.loads(path.read_text())
            assert (args['min_prompt_length'], args['max_prompt_length']) == (low, 32)
        # Older archives can lack the arguments for one of the runs.
        (tmp_path / 'sweep' / 'perf' / 'parallel_1_number_1_prompt_32' / 'benchmark_args.json').unlink()
        report = gen_perf_html_report(str(tmp_path / 'sweep' / 'perf'), {}, None, 'archived.html')
        assert 'Min Prompt Length' in Path(report).read_text()
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


def test_legacy_archive_mixed_prompt_bounds_via_service(tmp_path: Path) -> None:
    archive_dir = tmp_path / 'legacy' / 'perf'
    for dir_name, number, prompt_len, avg_lat, duration in [
        ('parallel_1_number_10', 10, 1024, 0.1, 12.5),
        ('parallel_1_number_11', 11, 4096, 0.5, 28.0),
    ]:
        run_dir = archive_dir / dir_name
        run_dir.mkdir(parents=True)
        (run_dir / 'benchmark_summary.json').write_text(
            json.dumps({
                'Time taken for tests (s)': duration,
                'Number of concurrency': 1,
                'Request rate': -1,
                'Total Requests': number,
                'Success Requests': number,
                'Request throughput (req/s)': 2.0,
                'Avg Latency (s)': avg_lat,
            }),
            encoding='utf-8',
        )
        (run_dir / 'benchmark_percentile.json').write_text('[]', encoding='utf-8')
        (run_dir / 'benchmark_args.json').write_text(
            json.dumps({
                'api': 'openai',
                'model': 'stub',
                'dataset': 'random',
                'min_prompt_length': prompt_len,
                'max_prompt_length': prompt_len,
            }),
            encoding='utf-8',
        )

    client = create_app(outputs=str(tmp_path)).test_client()
    detail = client.get('/api/v1/perf/detail', query_string={'path': 'legacy/perf'})
    assert detail.status_code == 200
    body = detail.get_json()
    assert body['mixed_prompt_lengths'] is True
    assert body['recommendations'] == []
    assert [row['values']['min_prompt_length'] for row in body['summary_rows']] == [1024, 4096]
    assert [row['values']['max_prompt_length'] for row in body['summary_rows']] == [1024, 4096]

    stale = archive_dir / 'perf_report.html'
    stale.write_text('<!DOCTYPE html>\n<!-- evalscope-perf-render:v6 -->\nold report', encoding='utf-8')
    report = client.get('/api/v1/perf/history/report', query_string={'path': 'legacy/perf'})
    assert report.status_code == 200
    html = report.get_data(as_text=True)
    assert 'Min Prompt Length' in html
    assert 'data-tabgroup="latency"' not in html
    assert 'data-tabgroup="throughput"' not in html
    assert stale.read_text(encoding='utf-8') == html

    chart = client.get('/api/v1/perf/chart', query_string={'path': 'legacy/perf', 'chart_type': 'latency'})
    assert chart.status_code == 400


@pytest.mark.parametrize('encoding', ['utf-8', 'utf-8-sig'])
def test_line_by_line_json_replay_rejects_multi_length_sweep_and_preserves_single_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encoding: str
) -> None:
    received_payloads: list[dict] = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers['Content-Length']))
            received_payloads.append(json.loads(raw.decode('utf-8')))
            response = json.dumps({
                'choices': [{'message': {'role': 'assistant', 'content': 'ok'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 3, 'completion_tokens': 1},
            }).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, format: str, *args: object) -> None:
            pass

    replay_file = tmp_path / 'replay.jsonl'
    replay_file.write_text('{"messages":[{"role":"user","content":"ok"}]}\n', encoding=encoding)

    monkeypatch.setattr('evalscope.service.blueprints.perf.OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr('evalscope.service.utils.log.OUTPUT_DIR', str(tmp_path))
    server = ThreadingHTTPServer(('127.0.0.1', 0), Endpoint)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        endpoint_url = f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
        client = create_app(outputs=str(tmp_path)).test_client()

        # Multi-length sweep on JSON replay must fail before sending any HTTP request.
        rejected = client.post(
            '/api/v1/perf/invoke',
            headers={'EvalScope-Task-Id': 'replay-sweep-rejected'},
            json={
                'model': 'stub',
                'api': 'openai',
                'dataset': 'line_by_line',
                'dataset_path': str(replay_file),
                'url': endpoint_url,
                'number': 1,
                'parallel': 1,
                'stream': False,
                'no_test_connection': True,
                'min_prompt_length': [64, 256],
                'max_prompt_length': [64, 256],
            },
        )
        assert rejected.status_code == 400
        assert received_payloads == []
        assert not (tmp_path / 'replay-sweep-rejected').exists()

        # Direct Arguments construction also fails before dispatching requests.
        with pytest.raises(ValueError, match='line_by_line'):
            Arguments(
                model='stub',
                api='openai',
                dataset='line_by_line',
                dataset_path=str(replay_file),
                url=endpoint_url,
                number=1,
                parallel=1,
                min_prompt_length=[64, 256],
                max_prompt_length=[64, 256],
            )
        assert received_payloads == []

        # Single-run JSON replay still succeeds and sends the original payload once.
        accepted = client.post(
            '/api/v1/perf/invoke',
            headers={'EvalScope-Task-Id': 'replay-single'},
            json={
                'model': 'stub',
                'api': 'openai',
                'dataset': 'line_by_line',
                'dataset_path': str(replay_file),
                'url': endpoint_url,
                'number': 1,
                'parallel': 1,
                'stream': False,
                'no_test_connection': True,
                'min_prompt_length': 64,
                'max_prompt_length': 64,
            },
        )
        assert accepted.status_code == 200
        body = accepted.get_json()
        assert body['status'] == 'completed'
        assert set(body['result']) == {'parallel_1_number_1'}
        assert len(received_payloads) == 1
        assert received_payloads[0]['messages'] == [{'role': 'user', 'content': 'ok'}]
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
