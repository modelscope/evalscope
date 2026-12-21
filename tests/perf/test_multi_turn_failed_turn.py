"""A failed turn must abandon its conversation; the next turn is never sent."""

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.core.http_client import AioHttpClient
from evalscope.perf.core.strategies.multi_turn import MultiTurnStrategy
from evalscope.perf.plugin.api.openai_api import OpenaiPlugin
from evalscope.perf.plugin.datasets.base import Turn

# HTTP 200 with a malformed `choices` entry: the request must fail, so the
# strategy stops the conversation instead of sending the next turn with an
# empty assistant message in its history.
_MALFORMED_STREAM = (
    b'data: {"choices": [null], "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}}\n\n'
    b'data: [DONE]\n\n'
)


@pytest.fixture
def provider() -> Iterator[tuple[str, list[dict]]]:
    received: list[dict] = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            received.append(request)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(_MALFORMED_STREAM)))
            self.end_headers()
            self.wfile.write(_MALFORMED_STREAM)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Provider)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/v1/chat/completions', received
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_malformed_turn_stops_conversation(provider: tuple[str, list[dict]]) -> None:
    url, received = provider
    args = Arguments(
        model='test-model',
        api='openai',
        url=url,
        stream=True,
        number=1,
        parallel=1,
        rate=-1,
        warmup_num=0,
        multi_turn=True,
    )
    args.number, args.parallel, args.rate = 1, 1, -1
    conversations = [
        [
            Turn(messages=[{'role': 'user', 'content': 'first turn'}]),
            Turn(messages=[{'role': 'user', 'content': 'second turn'}]),
        ]
        for _ in range(args.total_count)
    ]
    plugin = OpenaiPlugin(args)
    queue: asyncio.Queue = asyncio.Queue()

    async def run() -> None:
        async with AioHttpClient(args.model_copy(update={'parallel': 1}), plugin) as client:
            await MultiTurnStrategy(args, plugin, client, queue, conversations).run()

    asyncio.run(run())

    assert len(received) == 1, 'the failed turn must not be followed by another request'
    assert received[0]['messages'][0]['content'] == 'first turn'

    results = []
    while not queue.empty():
        results.append(queue.get_nowait())
    assert len(results) == 1
    assert results[0].success is False
    assert 'Malformed choices' in (results[0].error or '')
