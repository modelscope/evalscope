# Copyright (c) Alibaba, Inc. and its affiliates.
"""Embedding/rerank in-band errors reported inside an HTTP 200 JSON body must
remain failures.

vLLM and SGLang can send `{"error": {...}}` (or the flat `{"object": "error", ...}`
shape) with HTTP status 200 after the headers are already sent. The chat plugin
guards this (#1906/#1918); the embedding and rerank plugins used to set
`output.success = True` unconditionally on a 200, inflating the success rate.
"""

import asyncio
import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import aiohttp
import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.openai_embedding_api import OpenaiEmbeddingPlugin
from evalscope.perf.plugin.api.openai_rerank_api import OpenaiRerankPlugin
from evalscope.perf.utils.benchmark_util import BenchmarkData, MetricsAccumulator
from evalscope.perf.utils.db_util import create_result_table, insert_benchmark_data

_ERROR = {'error': {'message': 'engine failed', 'type': 'InternalServerError', 'param': None, 'code': 500}}
_FLAT_ERROR = {'object': 'error', 'message': 'engine failed', 'type': 'InternalServerError', 'code': 500}

_EMBEDDING_BODIES = {
    'error_payload': _ERROR,
    'flat_error': _FLAT_ERROR,
    'ok': {
        'object': 'list',
        'data': [{'object': 'embedding', 'index': 0, 'embedding': [0.1, 0.2, 0.3]}],
        'usage': {'prompt_tokens': 4, 'total_tokens': 4},
    },
}

_RERANK_BODIES = {
    'error_payload': _ERROR,
    'flat_error': _FLAT_ERROR,
    'ok': {
        'object': 'rerank',
        'results': [{'index': 0, 'relevance_score': 0.9, 'document': {'text': 'a'}}],
        'usage': {'prompt_tokens': 6, 'total_tokens': 6},
    },
}


def _make_provider(bodies: dict) -> type[BaseHTTPRequestHandler]:
    class Provider(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            model = self.path.rsplit('/', 1)[-1]
            body = json.dumps(bodies[model]).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    return Provider


@pytest.fixture
def embedding_provider() -> Iterator[str]:
    server = ThreadingHTTPServer(('127.0.0.1', 0), _make_provider(_EMBEDDING_BODIES))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


@pytest.fixture
def rerank_provider() -> Iterator[str]:
    server = ThreadingHTTPServer(('127.0.0.1', 0), _make_provider(_RERANK_BODIES))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def _request(plugin, url: str, model: str, body: dict) -> BenchmarkData:
    async def send() -> BenchmarkData:
        async with aiohttp.ClientSession() as session:
            return await plugin.process_request(session, f'{url}/{model}', {}, body)

    return asyncio.run(send())


@pytest.mark.parametrize('api', ['openai_embedding', 'openai_rerank'])
def test_mixed_usage_reaches_metrics_and_sqlite(
    api: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if api == 'openai_embedding':
        plugin = OpenaiEmbeddingPlugin(Arguments(model='test', api=api))
        bodies, url = _EMBEDDING_BODIES, request.getfixturevalue('embedding_provider')
    else:
        plugin = OpenaiRerankPlugin(Arguments(model='test', api=api))
        bodies, url = _RERANK_BODIES, request.getfixturevalue('rerank_provider')

    cases = [
        ({'prompt_tokens': '6'}, None),
        ({'total_tokens': 2**63}, None),
        ({'prompt_tokens': -1}, None),
        ({'total_tokens': 1.5}, None),
        ({'prompt_tokens': False, 'total_tokens': 2}, None),
        ([], None),
        ({'prompt_tokens': 0, 'total_tokens': 9}, 0),
        ({'prompt_tokens': None, 'total_tokens': 7}, 7),
        ({'prompt_tokens': 3}, 3),
    ]
    with closing(sqlite3.connect(':memory:')) as db:
        cursor = db.cursor()
        create_result_table(cursor)
        accumulator = MetricsAccumulator()
        for usage, expected in cases:
            payload = {**bodies['ok'], 'usage': usage}
            monkeypatch.setitem(bodies, 'test', payload)
            output = _request(plugin, url, 'test', {})
            if expected is None:
                assert not output.success
                assert 'usage' in output.error
            accumulator.update(output, plugin)
            insert_benchmark_data(cursor, output)
            assert output.success == (expected is not None)
            assert output.response_messages == [payload]

            replay = BenchmarkData(success=True, response_messages=[payload])
            replay.finalize(plugin)
            assert (replay.success, replay.prompt_tokens) == (output.success, expected)

        assert (accumulator.n_success, accumulator.n_failed) == (3, 6)
        assert accumulator.total_prompt_tokens == 10
        rows = cursor.execute('SELECT success, prompt_tokens FROM result ORDER BY rowid').fetchall()
        assert rows == [(int(value is not None), value) for _, value in cases]


@pytest.mark.parametrize('model', ['error_payload', 'flat_error'])
def test_embedding_in_band_error_is_failure(embedding_provider: str, model: str) -> None:
    plugin = OpenaiEmbeddingPlugin(Arguments(model=model, api='openai_embedding'))

    output = _request(plugin, embedding_provider, model, {'model': model, 'input': 'hello'})

    assert output.success is False
    assert 'engine failed' in output.error
    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (0, 1)


def test_embedding_ok_remains_success(embedding_provider: str) -> None:
    plugin = OpenaiEmbeddingPlugin(Arguments(model='ok', api='openai_embedding'))

    output = _request(plugin, embedding_provider, 'ok', {'model': 'ok', 'input': 'hello'})

    assert output.success is True
    assert output.error is None
    assert output.prompt_tokens == 4
    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (1, 0)


@pytest.mark.parametrize('model', ['error_payload', 'flat_error'])
def test_rerank_in_band_error_is_failure(rerank_provider: str, model: str) -> None:
    plugin = OpenaiRerankPlugin(Arguments(model=model, api='openai_rerank'))

    output = _request(plugin, rerank_provider, model, {'model': model, 'query': 'q', 'documents': ['a', 'b']})

    assert output.success is False
    assert 'engine failed' in output.error
    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (0, 1)


def test_rerank_ok_remains_success(rerank_provider: str) -> None:
    plugin = OpenaiRerankPlugin(Arguments(model='ok', api='openai_rerank'))

    output = _request(plugin, rerank_provider, 'ok', {'model': 'ok', 'query': 'q', 'documents': ['a', 'b']})

    assert output.success is True
    assert output.error is None
    assert output.prompt_tokens == 6
    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (1, 0)
