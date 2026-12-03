import asyncio
import json
import threading
from base64 import b64decode
from collections.abc import Iterator
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from evalscope.perf.arguments import Arguments, parse_args
from evalscope.perf.core.http_client import AioHttpClient
from evalscope.perf.plugin.api.anthropic_api import AnthropicMessagesPlugin
from evalscope.perf.plugin.datasets.random_dataset import RandomDatasetPlugin
from evalscope.perf.plugin.registry import ApiRegistry, DatasetRegistry
from evalscope.perf.utils.benchmark_util import BenchmarkData, MetricsAccumulator
from evalscope.utils import get_secret_value


def test_request_conversion_url_and_authentication() -> None:
    args = Arguments(
        model='qwen3.8-flash',
        api='anthropic',
        url='https://dashscope.aliyuncs.com/apps/anthropic',
        api_key='fake-key',
        max_tokens=32,
        stop=['DONE'],
        stream=True,
    )
    plugin = ApiRegistry.get_class('anthropic')(args)

    body = plugin.build_request([
        {'role': 'system', 'content': 'Be concise'},
        {'role': 'user', 'content': 'Hello'},
        {'role': 'user', 'content': 'world'},
    ])

    assert args.url == 'https://dashscope.aliyuncs.com/apps/anthropic/v1/messages'
    assert get_secret_value(args.headers['x-api-key']) == 'fake-key'
    assert args.headers['anthropic-version'] == '2023-06-01'
    assert 'Authorization' not in args.headers
    assert body == {
        'model': 'qwen3.8-flash',
        'messages': [{'role': 'user', 'content': 'Hello\nworld'}],
        'system': 'Be concise',
        'max_tokens': 32,
        'stream': True,
        'stop_sequences': ['DONE'],
    }


def test_random_vl_images_build_anthropic_and_openai_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RandomDatasetPlugin, '__init__', lambda self, args: None)
    monkeypatch.setattr(RandomDatasetPlugin, 'build_messages', lambda self: iter([
        [{'role': 'user', 'content': 'Describe the images.'}],
    ]))
    args = Arguments(
        model='stub', api='anthropic', dataset='random_vl', image_num=2, image_width=8, image_height=6
    )
    messages = next(DatasetRegistry.get_class('random_vl')(args).build_messages())
    original = deepcopy(messages)

    body = ApiRegistry.get_class('anthropic')(args).build_request(messages)

    (message,) = body['messages']
    assert message['role'] == 'user'
    text, *images = message['content']
    assert text == {'type': 'text', 'text': 'Describe the images.'}
    assert len(images) == 2
    for image, original_part in zip(images, original[0]['content'][1:], strict=True):
        prefix, data = original_part['image_url']['url'].split(',', 1)
        assert prefix == 'data:image/png;base64'
        assert image == {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': data}}
        with Image.open(BytesIO(b64decode(data, validate=True))) as png:
            assert png.format == 'PNG'
            assert png.size == (8, 6)
            png.verify()

    assert messages == original
    openai_args = Arguments(model='stub', api='openai')
    assert ApiRegistry.get_class('openai')(openai_args).build_request(messages)['messages'] == original


def test_image_url_preserves_existing_image_blocks_and_order() -> None:
    url = 'https://example.com/image.png'
    plugin = AnthropicMessagesPlugin(Arguments(model='stub', api='anthropic'))
    body = plugin.build_request([{'role': 'user', 'content': [
        {'type': 'image', 'image': url, 'internal': {'anthropic': {'cache_control': {'type': 'ephemeral'}}}},
        {'type': 'text', 'text': 'Compare the images.'},
        {'type': 'image_url', 'image_url': {'url': url, 'detail': 'low'}},
    ]}])

    assert body['messages'][0]['content'] == [
        {'type': 'image', 'source': {'type': 'url', 'url': url}, 'cache_control': {'type': 'ephemeral'}},
        {'type': 'text', 'text': 'Compare the images.'},
        {'type': 'image', 'source': {'type': 'url', 'url': url}},
    ]


@pytest.mark.parametrize('image_url', [{}, {'url': 'not-a-url'}, {'url': 'data:image/png,invalid'}])
def test_invalid_image_url_is_rejected(image_url: dict) -> None:
    plugin = AnthropicMessagesPlugin(Arguments(model='stub', api='anthropic'))
    with pytest.raises(ValueError, match='HTTP\\(S\\) URL or a base64 image data URI'):
        plugin.build_request([{'role': 'user', 'content': [{'type': 'image_url', 'image_url': image_url}]}])


@pytest.mark.parametrize(
    ('api', 'options', 'expected'),
    [
        ('anthropic', [], None),
        ('anthropic', ['--temperature', '0'], 0.0),
        ('openai', [], 0.0),
    ],
)
def test_cli_temperature_default_depends_on_protocol(
    monkeypatch: pytest.MonkeyPatch, api: str, options: list[str], expected: float | None
) -> None:
    monkeypatch.setattr('sys.argv', ['evalscope perf', '--api', api, '--model', 'test-model', *options])
    args = Arguments.from_args(parse_args())
    body = ApiRegistry.get_class(api)(args).build_request([{'role': 'user', 'content': 'hello'}])
    if expected is None:
        assert 'temperature' not in body
    else:
        assert body['temperature'] == expected


def test_min_tokens_is_only_forwarded_for_openai() -> None:
    anthropic_args = Arguments(model='stub', api='anthropic', min_tokens=512)
    body = AnthropicMessagesPlugin(anthropic_args).build_request([{'role': 'user', 'content': 'hi'}])
    assert 'min_tokens' not in body
    # max_tokens keeps its default (2048); it is not inflated to fake a floor.
    assert body['max_tokens'] == 2048

    openai_args = Arguments(model='stub', api='openai', min_tokens=512)
    body = ApiRegistry.get_class('openai')(openai_args).build_request([{'role': 'user', 'content': 'hi'}])
    assert body['min_tokens'] == 512


def test_ignored_min_tokens_warns_once_in_the_subprocess_log(provider: tuple[str, dict], tmp_path: Path) -> None:
    from evalscope.perf.main import run_perf_benchmark
    from evalscope.service.utils.process import run_in_subprocess

    url, captured = provider
    args = Arguments(
        model='json',
        api='anthropic',
        url=url,
        dataset='openqa',
        prompt='hello',
        stream=False,
        number=3,
        parallel=1,
        min_tokens=512,
        outputs_dir=str(tmp_path),
        no_timestamp=True,
        no_test_connection=True,
    )
    result = run_in_subprocess(run_perf_benchmark, args)

    (run,) = result.values()
    assert run['metrics'].succeed_requests == 3
    assert 'min_tokens' not in captured['body']
    log = (tmp_path / 'json' / 'benchmark.log').read_text(encoding='utf-8')
    assert log.count('Anthropic Messages API does not support min_tokens') == 1


def test_complete_body_fields_take_precedence() -> None:
    args = Arguments(model='cli-model', api='anthropic', stream=True, extra_args={'thinking': {'type': 'enabled'}})
    plugin = AnthropicMessagesPlugin(args)
    original = {
        'model': 'body-model',
        'messages': [{'role': 'user', 'content': 'hello'}],
        'max_tokens': 17,
        'stream': False,
        'temperature': 0.7,
        'thinking': {'type': 'disabled'},
    }
    body = plugin.build_request(original)

    assert body['model'] == 'body-model'
    assert body['max_tokens'] == 17
    assert body['stream'] is False
    assert body['temperature'] == 0.7
    assert body['thinking'] == {'type': 'disabled'}
    assert original == {
        'model': 'body-model',
        'messages': [{'role': 'user', 'content': 'hello'}],
        'max_tokens': 17,
        'stream': False,
        'temperature': 0.7,
        'thinking': {'type': 'disabled'},
    }


def test_custom_anthropic_version_header_is_case_insensitive() -> None:
    args = Arguments(model='test-model', api='anthropic', headers={'Anthropic-Version': 'custom-version'})
    assert args.headers['Anthropic-Version'] == 'custom-version'
    assert 'anthropic-version' not in args.headers


def test_template_and_dataset_system_messages_are_combined(tmp_path: Path) -> None:
    template = tmp_path / 'messages.json'
    cached_block = {'type': 'text', 'text': 'Be concise.', 'cache_control': {'type': 'ephemeral'}}
    template.write_text(json.dumps({'system': [cached_block]}), encoding='utf-8')
    args = Arguments(api='anthropic', model='stub', query_template=f'@{template}')

    body = AnthropicMessagesPlugin(args).build_request([
        {'role': 'system', 'content': 'Reply in JSON.'},
        {'role': 'user', 'content': 'Hello'},
    ])

    assert body['system'] == [
        cached_block,
        {'type': 'text', 'text': '\n\n'},
        {'type': 'text', 'text': 'Reply in JSON.'},
    ]
    assert body['messages'] == [{'role': 'user', 'content': 'Hello'}]


def test_stream_usage_is_combined_across_events() -> None:
    plugin = AnthropicMessagesPlugin(Arguments(model='test-model', api='anthropic'))
    responses = [
        {
            'type': 'message_start',
            'message': {
                'usage': {
                    'input_tokens': 7,
                    'output_tokens': 0,
                    'cache_read_input_tokens': 2,
                    'cache_creation_input_tokens': 3,
                }
            },
        },
        {'type': 'message_delta', 'usage': {'output_tokens': 3, 'cache_read_input_tokens': 2}},
    ]
    # prompt_tokens = input + cache_read = 7 + 2 = 9 (cache_creation excluded)
    assert plugin.parse_responses(responses) == (9, 3)


def test_fully_cached_prompt_still_counts_input_tokens() -> None:
    plugin = AnthropicMessagesPlugin(Arguments(model='test-model', api='anthropic'))
    responses = [{
        'type': 'message',
        'usage': {'input_tokens': 0, 'output_tokens': 3, 'cache_read_input_tokens': 100},
    }]
    assert plugin.parse_responses(responses) == (100, 3)


@pytest.fixture
def provider() -> Iterator[tuple[str, dict]]:
    captured = {}

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            captured['headers'] = self.headers
            captured['body'] = request
            mode = request['model']
            if mode == 'html':
                body = b'<html>Gateway page</html>'
                content_type = 'text/html'
            elif mode in ('json', 'missing_usage', 'invalid_usage'):
                payload = {
                    'type': 'message',
                    'content': [{'type': 'text', 'text': 'hello world'}],
                    'stop_reason': 'end_turn',
                    'usage': {'input_tokens': 7, 'output_tokens': 3, 'cache_read_input_tokens': 2},
                }
                if mode == 'missing_usage':
                    del payload['usage']
                elif mode == 'invalid_usage':
                    payload['usage']['output_tokens'] = '3'
                body = json.dumps(payload).encode()
                content_type = 'application/json'
            else:
                events = []
                if mode != 'missing_start':
                    events = [
                        {
                            'type': 'message_start',
                            'message': {
                                'type': 'message',
                                'content': [],
                                'usage': {'input_tokens': 7, 'output_tokens': 0, 'cache_read_input_tokens': 2},
                            },
                        },
                        {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
                    ]
                    if mode == 'missing_stream_usage':
                        del events[0]['message']['usage']
                    if mode == 'empty_tool':
                        events[1] = {
                            'type': 'content_block_start',
                            'index': 0,
                            'content_block': {'type': 'tool_use', 'name': 'get_current_time', 'input': {}},
                        }
                    elif mode == 'tool':
                        events.extend([
                            {
                                'type': 'content_block_delta',
                                'index': 0,
                                'delta': {'type': 'input_json_delta', 'partial_json': '{"city":'},
                            },
                            {
                                'type': 'content_block_delta',
                                'index': 0,
                                'delta': {'type': 'input_json_delta', 'partial_json': '"Paris"}'},
                            },
                        ])
                    else:
                        events.extend([
                            {
                                'type': 'content_block_delta',
                                'index': 0,
                                'delta': {'type': 'text_delta', 'text': 'hello'},
                            },
                            {
                                'type': 'content_block_delta',
                                'index': 0,
                                'delta': {'type': 'text_delta', 'text': ' world'},
                            },
                        ])
                if mode == 'malformed':
                    events.append('{not-json')
                if mode == 'error':
                    events.append({'type': 'error', 'error': {'type': 'server_error', 'message': 'upstream failed'}})
                elif mode != 'incomplete':
                    events.append({
                        'type': 'message_delta',
                        'delta': {'stop_reason': 'end_turn'},
                        'usage': {'output_tokens': 3},
                    })
                    if mode != 'missing_stop':
                        events.append({'type': 'message_stop'})
                body = ''.join(
                    f'data: {event}\n\n'
                    if isinstance(event, str) else f'event: {event["type"]}\ndata: {json.dumps(event)}\n\n'
                    for event in events
                ).encode()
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
        yield f'http://127.0.0.1:{server.server_port}/v1/messages', captured
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def _request(args: Arguments, plugin: AnthropicMessagesPlugin) -> BenchmarkData:
    async def send() -> BenchmarkData:
        body = plugin.build_request([{'role': 'user', 'content': 'hello'}])
        async with AioHttpClient(args.model_copy(update={'parallel': 1}), plugin) as client:
            return await client.post(body)

    return asyncio.run(send())


@pytest.mark.parametrize('mode', ['json', 'sse'])
def test_successful_responses_feed_standard_metrics(provider: tuple[str, dict], mode: str) -> None:
    url, captured = provider
    args = Arguments(model=mode, api='anthropic', url=url, api_key='fake-key', stream=mode == 'sse')
    plugin = AnthropicMessagesPlugin(args)

    output = _request(args, plugin)

    assert output.success is True
    assert output.generated_text == 'hello world'
    assert (output.prompt_tokens, output.completion_tokens) == (9, 3)
    assert output.real_cached_tokens == 2
    assert captured['headers']['x-api-key'] == 'fake-key'
    assert captured['headers']['anthropic-version'] == '2023-06-01'
    assert captured['headers'].get('Authorization') is None
    assert captured['body']['stream'] is (mode == 'sse')
    if mode == 'sse':
        assert len(output.inter_chunk_latency) == 1
    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (1, 0)
    assert (accumulator.total_prompt_tokens, accumulator.total_completion_tokens) == (9, 3)
    assert result.avg_cached_percent == pytest.approx(2 / 9 * 100)


def test_non_stream_latency_includes_the_response_body(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Mock(return_value=100.0)
    monkeypatch.setattr('evalscope.perf.plugin.api.anthropic_api.time', SimpleNamespace(perf_counter=clock))

    async def read_body() -> dict:
        clock.return_value = 100.25
        return {'type': 'message', 'content': [], 'usage': {'input_tokens': 7, 'output_tokens': 0}}

    response = AsyncMock(status=200, headers={'Content-Type': 'application/json'})
    response.json.side_effect = read_body
    response.__aenter__.return_value = response
    client = Mock()
    client.post.return_value = response
    plugin = AnthropicMessagesPlugin(Arguments(model='stub', api='anthropic', stream=False))

    output = asyncio.run(plugin.process_request(client, plugin.param.url, {}, plugin.build_request('hello')))

    assert output.success
    assert output.first_chunk_latency == output.query_latency == pytest.approx(0.25)


@pytest.mark.parametrize(
    ('mode', 'stream', 'error'),
    [
        ('html', False, 'Invalid Anthropic Messages response'),
        ('missing_usage', False, 'Missing or invalid Anthropic token usage'),
        ('invalid_usage', False, 'Missing or invalid Anthropic token usage'),
        ('missing_stream_usage', True, 'Missing or invalid Anthropic token usage'),
    ],
)
def test_invalid_responses_count_as_request_failures(
    provider: tuple[str, dict], mode: str, stream: bool, error: str
) -> None:
    url, _ = provider
    args = Arguments(model=mode, api='anthropic', url=url, stream=stream)
    plugin = AnthropicMessagesPlugin(args)
    output = _request(args, plugin)

    assert not output.success
    assert output.is_stream is stream
    assert error in output.error
    accumulator = MetricsAccumulator()
    accumulator.update(output, plugin)
    result = accumulator.to_result()
    assert (result.succeed_requests, result.failed_requests) == (0, 1)


def test_tool_argument_deltas_drive_timing(provider: tuple[str, dict]) -> None:
    url, _ = provider
    args = Arguments(model='tool', api='anthropic', url=url, stream=True)
    output = _request(args, AnthropicMessagesPlugin(args))

    assert output.success is True
    assert output.generated_text == ''
    assert output.first_chunk_latency > 0
    assert len(output.inter_chunk_latency) == 1


def test_empty_tool_call_start_drives_timing(provider: tuple[str, dict]) -> None:
    url, _ = provider
    args = Arguments(model='empty_tool', api='anthropic', url=url, stream=True)
    output = _request(args, AnthropicMessagesPlugin(args))

    assert output.success is True
    assert output.generated_text == ''
    assert output.first_chunk_latency > 0
    assert output.inter_chunk_latency == []


@pytest.mark.parametrize('mode', ['incomplete', 'error', 'malformed', 'missing_start', 'missing_stop'])
def test_incomplete_and_error_streams_fail(provider: tuple[str, dict], mode: str) -> None:
    url, _ = provider
    args = Arguments(model=mode, api='anthropic', url=url, stream=True)
    plugin = AnthropicMessagesPlugin(args)
    output = _request(args, plugin)

    assert output.success is False
    assert output.error
    if mode == 'error':
        assert 'upstream failed' in output.error
    if mode == 'missing_stop':
        assert 'message_stop' in output.error
        accumulator = MetricsAccumulator()
        accumulator.update(output, plugin)
        result = accumulator.to_result()
        assert (result.succeed_requests, result.failed_requests) == (0, 1)


@pytest.mark.parametrize(('api', 'expected'), [('anthropic', None), ('openai', 512)])
def test_task_info_and_report_record_effective_min_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api: str, expected: int | None
) -> None:
    from evalscope.perf.utils.report.summary import build_run_config
    from evalscope.service.utils.log import build_task_info

    monkeypatch.setattr('evalscope.service.utils.log.OUTPUT_DIR', str(tmp_path))
    args = Arguments(model='stub', api=api, min_tokens=512)
    info = build_task_info('task', 'perf', args, None)

    assert info.config.min_tokens == expected
    assert build_run_config(args.to_dict()).get('min_tokens') == (None if expected is None else str(expected))


class TestAnthropicParseUsage:
    """Anthropic _parse_usage must not fold cache_creation into prompt_tokens."""

    @staticmethod
    def _responses(input_tokens=200, output_tokens=50, cache_read=None, cache_creation=None):
        usage = {'input_tokens': input_tokens, 'output_tokens': output_tokens}
        if cache_read is not None:
            usage['cache_read_input_tokens'] = cache_read
        if cache_creation is not None:
            usage['cache_creation_input_tokens'] = cache_creation
        return [{'type': 'message_start', 'message': {'usage': usage}}]

    def test_cache_creation_excluded_from_prompt_tokens(self):
        """cache_creation should not inflate prompt_tokens."""
        responses = self._responses(input_tokens=200, cache_read=800, cache_creation=100)
        prompt, completion, cache_read = AnthropicMessagesPlugin._parse_usage(responses)
        assert prompt == 1000  # 200 + 800, not 1100
        assert completion == 50
        assert cache_read == 800

    def test_no_cache_creation(self):
        """Without cache_creation, prompt_tokens = input + cache_read."""
        responses = self._responses(input_tokens=200, cache_read=800)
        prompt, completion, cache_read = AnthropicMessagesPlugin._parse_usage(responses)
        assert prompt == 1000
        assert cache_read == 800

    def test_no_cache_at_all(self):
        """Plain request with no cache fields."""
        responses = self._responses(input_tokens=500, output_tokens=100)
        prompt, completion, cache_read = AnthropicMessagesPlugin._parse_usage(responses)
        assert prompt == 500
        assert cache_read is None

    def test_only_cache_creation_no_read(self):
        """cache_creation without cache_read should not add to prompt_tokens."""
        responses = self._responses(input_tokens=200, cache_creation=100)
        prompt, completion, cache_read = AnthropicMessagesPlugin._parse_usage(responses)
        assert prompt == 200  # just input, no cache_creation
        assert cache_read is None

    def test_cache_hit_rate_not_inflated(self):
        """The cache hit rate should use input + cache_read as denominator, not including cache_creation."""
        responses = self._responses(input_tokens=200, cache_read=800, cache_creation=100)
        prompt, _, cache_read = AnthropicMessagesPlugin._parse_usage(responses)
        hit_rate = cache_read / prompt * 100
        assert hit_rate == 80.0  # 800/1000, not 800/1100
