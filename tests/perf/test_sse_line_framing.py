# Copyright (c) Alibaba, Inc. and its affiliates.

import asyncio
import json
import sqlite3
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import aiohttp
import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.main import run_perf_benchmark
from evalscope.perf.plugin.api.anthropic_api import AnthropicMessagesPlugin
from evalscope.perf.plugin.api.default_api import StreamedResponseHandler
from evalscope.perf.plugin.api.openai_api import OpenaiPlugin
from evalscope.perf.plugin.api.openai_responses_api import OpenAIResponsesPlugin
from evalscope.perf.utils.benchmark_util import BenchmarkData


@pytest.mark.parametrize('newline', ['\n', '\r\n', '\r'])
@pytest.mark.parametrize('bom', [False, True])
def test_sse_framing_is_independent_of_byte_boundaries(newline: str, bom: bool) -> None:
    payloads = [json.dumps({'text': text}, ensure_ascii=False) for text in ('中文\u2028🙂', 'second')]
    wire = ('\ufeff' if bom else '') + ''.join(
        f'data: {payload}{newline}{newline}: heartbeat{newline}{newline}' for payload in payloads
    ) + f'data: [DONE]{newline}{newline}'
    encoded = wire.encode()
    expected = [f'data: {payload}' for payload in payloads] + ['data: [DONE]']
    partitions = [[encoded[:index], b'', encoded[index:]] for index in range(len(encoded) + 1)]
    partitions.append([encoded[index:index + 1] for index in range(len(encoded))])
    for chunks in partitions:
        handler = StreamedResponseHandler()
        actual = [event for chunk in chunks for event in handler.add_chunk(chunk)]
        assert actual == expected, chunks


def test_split_crlf_does_not_dispatch_a_partial_multiline_event() -> None:
    handler = StreamedResponseHandler()
    assert handler.add_chunk(b'event: token\r\ndata: {"text":\r') == []
    assert handler.add_chunk(b'') == []
    assert handler.add_chunk(b'\ndata: "ok"}\r\n\r\n') == ['data: {"text":"ok"}']


def test_invalid_utf8_does_not_strip_a_bom_inside_the_payload() -> None:
    handler = StreamedResponseHandler()
    assert handler.add_chunk(b'data: {"text":"first\xff') == []
    assert handler.add_chunk('\ufeffsecond"}\n\n'.encode()) == ['data: {"text":"first\ufeffsecond"}']


def _events(api: str) -> list[dict]:
    text = '中文\ufeff🙂'
    if api == 'openai':
        return [
            {'choices': [{'delta': {'content': text}}]},
            {
                'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 7, 'completion_tokens': 2},
            },
        ]
    if api == 'openai_responses':
        return [
            {'type': 'response.output_text.delta', 'delta': text},
            {'type': 'response.completed', 'response': {'usage': {'input_tokens': 7, 'output_tokens': 2}}},
        ]
    return [
        {'type': 'message_start', 'message': {'usage': {'input_tokens': 7, 'output_tokens': 0}}},
        {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': text}},
        {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 2}},
        {'type': 'message_stop'},
    ]


@pytest.fixture(scope='module')
def sse_server() -> Iterator[str]:
    class Provider(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            api, style = request['model'].split(':')
            newline = {'lf': '\n', 'crlf': '\r\n', 'cr': '\r'}[style]
            payload = ('\ufeff' + ''.join(
                f'data: {json.dumps(event, ensure_ascii=False)}{newline}{newline}' for event in _events(api)
            )).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Provider)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


@pytest.mark.parametrize('api', ['openai', 'openai_responses', 'anthropic'])
@pytest.mark.parametrize('style', ['lf', 'crlf', 'cr'])
def test_protocols_collect_text_and_usage_from_sse(sse_server: str, api: str, style: str) -> None:
    args = Arguments(model=f'{api}:{style}', api=api, url=sse_server, stream=True)
    cls = {'openai': OpenaiPlugin, 'openai_responses': OpenAIResponsesPlugin, 'anthropic': AnthropicMessagesPlugin}[api]
    plugin = cls(args)

    async def send() -> BenchmarkData:
        async with aiohttp.ClientSession() as session:
            return await plugin.process_request(session, args.url, {}, {'model': args.model, 'stream': True})

    output = asyncio.run(send())
    assert output.success, output.error
    output.finalize(plugin)
    assert output.generated_text == '中文\ufeff🙂'
    assert (output.prompt_tokens, output.completion_tokens) == (7, 2)
    assert len(output.response_messages) == len(_events(api))
    assert output.is_stream
    assert output.first_chunk_latency > 0
    assert output.query_latency >= output.first_chunk_latency


@pytest.mark.parametrize('api', ['openai', 'openai_responses', 'anthropic'])
def test_framed_streams_reach_benchmark_metrics_and_storage(sse_server: str, tmp_path: Path, api: str) -> None:
    dataset = tmp_path / 'requests.jsonl'
    dataset.write_text(json.dumps({'model': f'{api}:cr', 'messages': []}) + '\n', encoding='utf-8')
    args = Arguments(
        model=f'{api}:cr', api=api, url=sse_server, stream=True,
        dataset='line_by_line', dataset_path=str(dataset), number=4, parallel=2,
        outputs_dir=str(tmp_path / 'outputs'), no_test_connection=True,
    )
    result = run_perf_benchmark(args)['parallel_2_number_4']['metrics']
    assert (result.succeed_requests, result.failed_requests) == (4, 0)
    assert (result.avg_input_tokens, result.avg_output_tokens) == (7, 2)
    (database,) = tmp_path.rglob('*.db')
    with sqlite3.connect(database) as connection:
        rows = connection.execute('SELECT success, prompt_tokens, completion_tokens FROM result').fetchall()
    assert rows == [(1, 7, 2)] * 4
