"""Prompt-cache tokens are part of the prompt in the per-sample performance metrics."""

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip('anthropic')

from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import GenerateConfig
from evalscope.models.anthropic_compatible import AnthropicCompatibleAPI

CACHED_REPLY = {
    'id': 'message-id',
    'type': 'message',
    'role': 'assistant',
    'model': 'test-model',
    'content': [{'type': 'text', 'text': 'ok'}],
    'stop_reason': 'end_turn',
    'stop_sequence': None,
    'usage': {
        'input_tokens': 3,
        'output_tokens': 5,
        'cache_read_input_tokens': 100,
        'cache_creation_input_tokens': 20,
    },
}
UNCACHED_REPLY = {**CACHED_REPLY, 'usage': {'input_tokens': 3, 'output_tokens': 5}}
CONFIG = GenerateConfig(retries=0, retry_interval=0, max_tokens=5)


@pytest.fixture
def reply() -> dict:
    return CACHED_REPLY


@pytest.fixture
def api(reply: dict) -> Iterator[AnthropicCompatibleAPI]:
    """A real Anthropic SDK client talking to a local server that answers with ``reply``."""

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers['Content-Length']))
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Provider)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield AnthropicCompatibleAPI(
            model_name='test-model',
            base_url=f'http://127.0.0.1:{server.server_port}',
            api_key='test-key',
        )
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_generate_counts_cached_prompt_tokens(api: AnthropicCompatibleAPI) -> None:
    output = api.generate([ChatMessageUser(content='q')], [], 'none', CONFIG)

    assert output.message.perf_metrics.input_tokens == 3 + 100 + 20
    assert output.message.perf_metrics.output_tokens == 5
    assert output.usage.input_tokens == 3


def test_generate_async_counts_cached_prompt_tokens(api: AnthropicCompatibleAPI) -> None:

    async def run():
        try:
            return await api.generate_async([ChatMessageUser(content='q')], [], 'none', CONFIG)
        finally:
            await api.aclose()

    output = asyncio.run(run())

    assert output.message.perf_metrics.input_tokens == 3 + 100 + 20
    assert output.message.perf_metrics.output_tokens == 5
    assert output.usage.input_tokens == 3


@pytest.mark.parametrize('reply', [UNCACHED_REPLY])
def test_generate_without_cache_keeps_input_tokens(api: AnthropicCompatibleAPI) -> None:
    output = api.generate([ChatMessageUser(content='q')], [], 'none', CONFIG)

    assert output.message.perf_metrics.input_tokens == 3
    assert output.usage.input_tokens == 3
