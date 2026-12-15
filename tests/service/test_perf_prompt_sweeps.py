# Copyright (c) Alibaba, Inc. and its affiliates.

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip('flask')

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
        assert (tmp_path / 'sweep' / 'perf' / 'perf_report.html').is_file()
        archived = client.get('/api/v1/perf/runs', query_string={'path': 'sweep/perf'})
        assert archived.status_code == 200
        items = archived.get_json()['runs']
        detail = client.get('/api/v1/perf/detail', query_string={'path': 'sweep/perf'})
        assert detail.status_code == 200
        assert {item['dir_name'] for item in items} == expected
        for name, low in [('0_32', 0), ('32', 32)]:
            path = tmp_path / 'sweep' / 'perf' / f'parallel_1_number_1_prompt_{name}' / 'benchmark_args.json'
            args = json.loads(path.read_text())
            assert (args['min_prompt_length'], args['max_prompt_length']) == (low, 32)
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
