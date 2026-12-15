# Copyright (c) Alibaba, Inc. and its affiliates.

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pytest

pytest.importorskip('flask')

from evalscope.service.app import create_app


@pytest.mark.parametrize('skip', [None, False, True])
@pytest.mark.parametrize('api', ['openai', 'local', 'local_vllm'])
def test_service_preserves_connection_test_setting(tmp_path, skip, api) -> None:
    app = create_app(outputs=str(tmp_path))
    payload = {'model': 'stub', 'api': api, 'dataset': 'openqa'}
    if api == 'openai':
        payload['url'] = 'http://example.test/v1/chat/completions'
    if skip is not None:
        payload['no_test_connection'] = skip
    module = 'evalscope.service.blueprints.perf'
    with mock.patch(f'{module}.create_log_file'), \
            mock.patch(f'{module}.finish_task'), \
            mock.patch(f'{module}.run_in_subprocess', return_value={}) as run:
        response = app.test_client().post(
            '/api/v1/perf/invoke', headers={'EvalScope-Task-Id': 'preflight-setting'}, json=payload,
        )
    assert response.status_code == 200
    assert run.call_args.args[1].no_test_connection is (api.startswith('local') or skip is True)


def test_service_rejects_failed_preflight_before_benchmark_requests(tmp_path) -> None:
    requests = []

    class RejectingEndpoint(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            requests.append(self.path)
            self.rfile.read(int(self.headers.get('Content-Length', 0)))
            body = b'{"error":{"message":"unauthorized"}}'
            self.send_response(401)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args) -> None:
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), RejectingEndpoint)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        app = create_app(outputs=str(tmp_path))
        module = 'evalscope.service.blueprints.perf'

        def run_in_process(func, args, **kwargs) -> object:
            return func(args)

        with mock.patch(f'{module}.create_log_file'), \
                mock.patch(f'{module}.finish_task') as finish, \
                mock.patch(f'{module}.run_in_subprocess', side_effect=run_in_process), \
                mock.patch('evalscope.perf.benchmark.get_requests') as generate:
            response = app.test_client().post(
                '/api/v1/perf/invoke',
                headers={'EvalScope-Task-Id': 'failed-preflight'},
                json={
                    'model': 'stub', 'api': 'openai', 'dataset': 'openqa',
                    'url': f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
                    'number': 2, 'parallel': 1, 'stream': False, 'max_tokens': 1,
                },
            )
        assert response.status_code == 500
        assert response.get_json()['status'] == 'error'
        finish.assert_called_once_with('failed-preflight', 'error')
        generate.assert_not_called()
        assert requests == ['/v1/chat/completions']
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


@pytest.mark.parametrize('model', [None, 'display-model'])
def test_service_replays_trace_without_a_synthetic_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str | None
) -> None:
    requests = []

    class TraceEndpoint(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            request = (body.get('model'), self.headers.get('X-Route'))
            requests.append(request)
            if request != ('trace-model', 'trace-route'):
                self.send_error(400, 'Missing the trace model or routing header')
                return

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

    trace_path = tmp_path / 'trace.jsonl'
    trace_path.write_text(json.dumps({
        'timestamp': 0,
        'body': {'model': 'trace-model', 'messages': [{'role': 'user', 'content': 'test'}], 'stream': False},
        'headers': {'X-Route': 'trace-route'},
    }) + '\n', encoding='utf-8')

    monkeypatch.setattr('evalscope.service.blueprints.perf.OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr('evalscope.service.utils.log.OUTPUT_DIR', str(tmp_path))
    server = ThreadingHTTPServer(('127.0.0.1', 0), TraceEndpoint)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        response = create_app(outputs=str(tmp_path)).test_client().post(
            '/api/v1/perf/invoke',
            headers={'EvalScope-Task-Id': 'trace-preflight'},
            json={
                'model': model, 'api': 'openai', 'dataset': 'workload_trace', 'dataset_path': str(trace_path),
                'url': f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
                'number': 1, 'parallel': 1, 'open_loop': True, 'stream': False,
            },
        )
        assert response.status_code == 200
        result = response.get_json()
        assert result['status'] == 'completed'
        (run,) = result['result'].values()
        assert run['metrics']['Success Requests'] == 1
        assert requests == [('trace-model', 'trace-route')]
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
