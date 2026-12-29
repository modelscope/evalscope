"""Responses API application errors must remain failures after HTTP 200."""

import asyncio
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import aiohttp
import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.openai_responses_api import OpenAIResponsesPlugin
from evalscope.perf.utils.benchmark_util import BenchmarkData, MetricsAccumulator


def _response(status: str) -> dict:
    return {
        'id': 'resp_fixture',
        'object': 'response',
        'status': status,
        'error': {'code': 'server_error', 'message': 'upstream failed'} if status == 'failed' else None,
        'incomplete_details': {'reason': 'max_output_tokens'} if status == 'incomplete' else None,
        'output': [{
            'type': 'message',
            'content': [{'type': 'output_text', 'text': 'partial answer'}],
        }],
        'usage': {
            'input_tokens': 7,
            'output_tokens': 3,
            'input_tokens_details': {'cached_tokens': 2},
        },
    }


@pytest.fixture
def provider(request: pytest.FixtureRequest) -> Iterator[str]:
    overrides = getattr(request, 'param', {})

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            mode, status = request['model'].split(':')
            response = {**_response(status), **overrides}
            if mode == 'raw':
                response = {} if status == 'empty' else {**response, 'status': status}
                if status == 'emptyoutput':
                    response = {**_response('completed'), 'output': []}
                elif status == 'nousage':
                    response = {'output': []}
                elif status == 'nulltokens':
                    response = {**_response('completed'), 'usage': {'input_tokens': 4, 'output_tokens': None}}
                elif status == 'partialusage':
                    response = {'status': 'completed', 'output_text': 'answer', 'usage': {'input_tokens': 4}}
                elif status == 'zerooutput':
                    response = {**_response('completed'), 'output': [], 'usage': {'input_tokens': 4, 'output_tokens': 0}}
                mode = 'json'
            if mode == 'html':
                body = b'<html>Upstream unavailable</html>'
                content_type = 'text/html'
            elif mode == 'json':
                if status == 'error_field':
                    payload = {'error': {'code': 'server_error', 'message': 'upstream failed'}}
                elif status == 'error_object':
                    payload = {'object': 'error', 'message': 'upstream failed', 'code': 500}
                else:
                    payload = response
                body = json.dumps(payload).encode()
                content_type = 'application/json'
            else:
                terminal = (
                    {'type': 'error', 'code': 'server_error', 'message': 'upstream failed',
                     'param': None, 'sequence_number': 1}
                    if status == 'error'
                    else {'type': f'response.{status}', 'response': response, 'sequence_number': 1}
                )
                events = [
                    {'type': 'response.output_text.delta', 'delta': 'partial answer', 'sequence_number': 0},
                    terminal,
                ]
                if status in ('empty', 'done', 'heartbeat'):
                    events = []
                elif status == 'created':
                    events = [{'type': 'response.created', 'response': response, 'sequence_number': 0}]
                elif status == 'truncated':
                    events = events[:1]
                elif mode == 'snapshot':
                    events.insert(0, {
                        'type': 'response.created',
                        'response': {'usage': {'input_tokens': 0, 'output_tokens': 0}},
                    })
                elif mode == 'terminal':
                    events = events[1:]
                body = ''.join(f'event: {e["type"]}\ndata: {json.dumps(e)}\n\n' for e in events).encode()
                if status == 'done':
                    body = b'data: [DONE]\n\n'
                elif status == 'heartbeat':
                    body = b': ping\n\n'
                content_type = 'text/event-stream'
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Provider)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/v1/responses'
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def _request(plugin: OpenAIResponsesPlugin, url: str, model: str) -> BenchmarkData:
    async def send() -> BenchmarkData:
        async with aiohttp.ClientSession() as session:
            return await plugin.process_request(session, url, {}, {'model': model, 'input': 'answer'})

    return asyncio.run(send())


def test_html_response_is_counted_as_failure(provider: str) -> None:
    model = 'html:error'
    plugin = OpenAIResponsesPlugin(Arguments(model=model, api='openai_responses'))

    output = _request(plugin, provider, model)

    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (0, 1)
    assert '<html>Upstream unavailable</html>' in output.error


@pytest.mark.parametrize('model', ['json:error_field', 'json:error_object'])
def test_json_error_envelope_is_counted_as_failure(provider: str, model: str) -> None:
    plugin = OpenAIResponsesPlugin(Arguments(model=model, api='openai_responses'))

    output = _request(plugin, provider, model)

    assert output.success is False
    assert output.is_stream is False
    assert 'upstream failed' in output.error
    assert output.response_messages

    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (0, 1)
    assert accumulator.total_completion_tokens == 0


@pytest.mark.parametrize('model', ['raw:empty', 'raw:cancelled'])
def test_unusable_response_body_is_counted_as_failure(provider: str, model: str) -> None:
    plugin = OpenAIResponsesPlugin(Arguments(model=model, api='openai_responses'))

    output = _request(plugin, provider, model)

    assert output.success is False
    assert output.error
    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (0, 1)


def test_completed_response_with_empty_output_and_usage_is_success(provider: str) -> None:
    model = 'raw:emptyoutput'
    plugin = OpenAIResponsesPlugin(Arguments(model=model, api='openai_responses'))

    output = _request(plugin, provider, model)
    assert output.success is True
    assert output.generated_text == ''

    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (1, 0)


class _WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list:
        return text.split()


@pytest.mark.parametrize('model', ['raw:nousage', 'raw:nulltokens', 'raw:partialusage'])
def test_response_without_usable_token_counts_is_counted_as_failure(provider: str, model: str) -> None:
    plugin = OpenAIResponsesPlugin(Arguments(model=model, api='openai_responses'))

    output = _request(plugin, provider, model)

    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (0, 1)
    assert '--tokenizer-path' in output.error


@pytest.mark.parametrize(
    ('model', 'expected_tokens'), [('raw:nousage', 0), ('raw:nulltokens', 2), ('raw:partialusage', 1)]
)
def test_response_without_usable_token_counts_uses_tokenizer(provider: str, model: str, expected_tokens: int) -> None:
    plugin = OpenAIResponsesPlugin(Arguments(model=model, api='openai_responses'))
    plugin.tokenizer = _WordTokenizer()

    output = _request(plugin, provider, model)

    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (1, 0)
    assert accumulator.total_prompt_tokens == 1
    assert accumulator.total_completion_tokens == expected_tokens


@pytest.mark.parametrize('model', ['json:completed', 'sse:completed', 'sse:incomplete'])
@pytest.mark.parametrize(
    'provider', [{'usage': None}, {'usage': {'input_tokens': 4, 'output_tokens': 2**63}}], indirect=True
)
def test_unusable_final_usage_fails_without_tokenizer(provider: str, model: str) -> None:
    plugin = OpenAIResponsesPlugin(Arguments(model=model, api='openai_responses'))
    output = _request(plugin, provider, model)
    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)

    assert (accumulator.n_success, accumulator.n_failed) == (0, 1)
    assert '--tokenizer-path' in output.error


@pytest.mark.parametrize(
    ('provider', 'expected'),
    [({'usage': {'input_tokens': 4}}, (1, 2)), ({'usage': {'input_tokens': 0, 'output_tokens': 0}}, (0, 0))],
    indirect=['provider'],
)
def test_only_terminal_usage_can_override_tokenization(provider: str, expected: tuple[int, int]) -> None:
    model = 'snapshot:completed'
    plugin = OpenAIResponsesPlugin(Arguments(model=model, api='openai_responses'), tokenizer=_WordTokenizer())
    output = _request(plugin, provider, model)
    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)

    assert output.success
    assert (accumulator.total_prompt_tokens, accumulator.total_completion_tokens) == expected


@pytest.mark.parametrize('model', ['json:completed', 'sse:incomplete'])
@pytest.mark.parametrize(
    'provider',
    [{'usage': {'input_tokens': 7, 'output_tokens': 3, 'input_tokens_details': {'cached_tokens': '2'}}}],
    indirect=True,
)
def test_invalid_cache_count_keeps_valid_token_counts(provider: str, model: str) -> None:
    plugin = OpenAIResponsesPlugin(Arguments(model=model, api='openai_responses'))
    output = _request(plugin, provider, model)
    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)

    assert output.success
    assert (accumulator.total_prompt_tokens, accumulator.total_completion_tokens) == (7, 3)
    assert output.cached_tokens is None


def test_response_with_zero_output_tokens_is_success(provider: str) -> None:
    model = 'raw:zerooutput'
    plugin = OpenAIResponsesPlugin(Arguments(model=model, api='openai_responses'))

    output = _request(plugin, provider, model)

    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (1, 0)
    assert (accumulator.total_prompt_tokens, accumulator.total_completion_tokens) == (4, 0)


@pytest.mark.parametrize('model', ['json:failed', 'sse:error', 'sse:failed'])
def test_application_error_is_counted_as_failure(provider: str, model: str) -> None:
    plugin = OpenAIResponsesPlugin(Arguments(model=model, api='openai_responses'))

    output = _request(plugin, provider, model)

    assert output.success is False
    assert output.is_stream == model.startswith('sse:')
    assert output.generated_text == 'partial answer'
    assert 'upstream failed' in output.error
    assert output.response_messages
    assert output.completed_time >= output.start_time > 0

    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (0, 1)
    assert accumulator.total_completion_tokens == 0


@pytest.mark.parametrize(
    'model',
    ['json:completed', 'sse:completed', 'json:incomplete', 'sse:incomplete', 'terminal:completed', 'terminal:incomplete'],
)
def test_completed_and_token_limited_responses_remain_successes(provider: str, model: str) -> None:
    plugin = OpenAIResponsesPlugin(Arguments(model=model, api='openai_responses'))

    output = _request(plugin, provider, model)

    assert output.success is True
    assert output.is_stream == (not model.startswith('json:'))
    assert output.error is None
    assert output.generated_text == 'partial answer'
    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (1, 0)
    assert (accumulator.total_prompt_tokens, accumulator.total_completion_tokens) == (7, 3)
    assert output.real_cached_tokens == 2
    assert output.cached_tokens == 2
    assert accumulator.total_cached_tokens == 2
    assert result.avg_cached_percent == pytest.approx(2 / 7 * 100)


@pytest.mark.parametrize('model', ['sse:empty', 'sse:done', 'sse:heartbeat', 'sse:created', 'sse:truncated'])
def test_stream_without_terminal_response_is_failure(provider: str, model: str) -> None:
    plugin = OpenAIResponsesPlugin(Arguments(model=model, api='openai_responses'))

    output = _request(plugin, provider, model)

    assert output.success is False
    assert output.is_stream is True
    assert 'terminal' in output.error
    assert output.generated_text == ('partial answer' if model == 'sse:truncated' else '')
    assert output.completed_time > output.start_time > 0
    assert output.query_latency == pytest.approx(output.completed_time - output.start_time)

    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (0, 1)
    assert accumulator.total_latency == 0
    assert accumulator.total_completion_tokens == 0


@pytest.fixture
def tool_call_provider() -> Iterator[str]:
    """Stream a reply made only of a function call, as the Responses API sends it."""
    events = [
        {'type': 'response.function_call_arguments.delta', 'delta': '{"city":', 'sequence_number': 0},
        {'type': 'response.function_call_arguments.delta', 'delta': '"Paris"}', 'sequence_number': 1},
        {
            'type': 'response.completed',
            'sequence_number': 2,
            'response': {
                'id': 'resp_fixture',
                'object': 'response',
                'status': 'completed',
                'output': [{'type': 'function_call', 'name': 'weather', 'call_id': 'c', 'arguments': '{}'}],
                'usage': {'input_tokens': 7, 'output_tokens': 3},
            },
        },
    ]

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            for event in events:
                self.wfile.write(f'event: {event["type"]}\ndata: {json.dumps(event)}\n\n'.encode())
                self.wfile.flush()
                time.sleep(0.01)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Provider)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/v1/responses'
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_streamed_tool_call_counts_as_output_for_timing(tool_call_provider: str) -> None:
    plugin = OpenAIResponsesPlugin(Arguments(model='test-model', api='openai_responses'))

    output = _request(plugin, tool_call_provider, 'test-model')

    assert output.success is True
    assert 0 < output.first_chunk_latency < output.query_latency
    assert len(output.inter_chunk_latency) == 1
    # Argument fragments time the reply; they are not text the model returned.
    assert output.generated_text == ''
