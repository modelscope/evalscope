"""Per-record routing through the real open-loop pipeline and a loopback server."""

import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from aiohttp import web

from evalscope.perf.arguments import Arguments
from evalscope.perf.benchmark import get_requests, run_benchmark
from evalscope.perf.core.http_client import AioHttpClient
from evalscope.perf.core.trace_router import TraceRouter
from evalscope.perf.plugin.api.openai_api import OpenaiPlugin
from evalscope.perf.plugin.api.openai_responses_api import OpenAIResponsesPlugin
from evalscope.perf.plugin.datasets.workload_trace import TraceRecord, WorkloadTraceDatasetPlugin
from evalscope.perf.utils.benchmark_util import BenchmarkData
from evalscope.perf.utils.body_meta import BODY_META_API, BODY_META_ARRIVAL_OFFSET

CHAT = {'model': 'original', 'messages': [{'role': 'user', 'content': 'hi'}]}
RESPONSES = {'model': 'original', 'input': 'hi'}


def _args(tmp_path: Path, records: list, **options) -> Arguments:
    source = tmp_path / 'trace.jsonl'
    source.write_text(''.join(json.dumps(r) + '\n' for r in records))
    args = Arguments(
        url=options.pop('url', 'http://127.0.0.1:1/gateway/v1'),
        dataset='workload_trace', dataset_path=str(source), open_loop=True,
        outputs_dir=str(tmp_path), **options,
    )
    args.parallel = -1
    args.rate = -1
    return args


@pytest.mark.parametrize('api', [None, '', 1, [], 'http://elsewhere', 'anthropic', 'openai_embedding'])
def test_invalid_api(api) -> None:
    with pytest.raises(ValueError, match='api'):
        TraceRecord(timestamp=0, api=api, body=CHAT)


@pytest.mark.parametrize('record', [
    {'api': 'openai', 'body': RESPONSES},
    {'api': 'responses', 'body': CHAT},
    {'body': RESPONSES},
    {'api': 'openai', 'body': dict(CHAT, input='hi')},
    {'api': 'openai', 'body': dict(CHAT, messages=[])},
    {'api': 'openai', 'body': dict(CHAT, messages=['wrong'])},
    {'api': 'responses', 'body': dict(RESPONSES, input=42)},
    {'api': 'openai', 'body': dict(CHAT, **{BODY_META_API: 'responses'})},
])
def test_invalid_line_before_network(tmp_path, record) -> None:
    args = _args(tmp_path, [{'timestamp': 0, 'api': 'responses', 'body': RESPONSES}, dict(record, timestamp=1)])
    with patch('evalscope.perf.benchmark.connect_test', new_callable=AsyncMock) as probe:
        with pytest.raises(ValueError, match='line 2'):
            asyncio.run(run_benchmark(args))
        probe.assert_not_awaited()


@pytest.mark.parametrize('opts, error', [
    ({'dataset_args': {'match_output_length': True}}, 'match_output_length'),
    ({'query_template': '{}'}, 'query-template'),
    ({'api': 'anthropic'}, 'trace api'),
    ({'url': 'http://localhost/v1/embeddings'}, 'base URL'),
])
def test_incompatible_options(tmp_path, opts, error) -> None:
    args = _args(tmp_path, [{'timestamp': 0, 'api': 'responses', 'body': RESPONSES}], **opts)
    with pytest.raises(ValueError, match=error):
        asyncio.run(run_benchmark(args))


def test_schedule_cap_aliases_and_shared_tokenizer(tmp_path) -> None:
    rows = [
        {'timestamp': 4, 'body': CHAT},
        {'timestamp': 2, 'api': 'openai_response', 'body': json.dumps(RESPONSES)},
        {'timestamp': 2, 'api': 'responses', 'body': RESPONSES},
        {'timestamp': 8, 'body': CHAT},
    ]
    args = _args(tmp_path, rows, tokenizer_path='fixture', number=3, dataset_args={'speed': 2.0})
    with patch('evalscope.perf.plugin.datasets.base.load_tokenizer') as load, \
            patch('evalscope.perf.plugin.api.openai_api.load_tokenizer') as chat, \
            patch('evalscope.perf.plugin.api.openai_responses_api.load_tokenizer') as responses:
        dataset = WorkloadTraceDatasetPlugin(args)
        router = TraceRouter(args, dataset)
        load.assert_called_once_with('fixture')
        chat.assert_not_called()
        responses.assert_not_called()
    assert len(router.plugins) == 2
    assert all(plugin.tokenizer is load.return_value for plugin in router.plugins.values())
    requests = [router.build_request(row) for row in dataset.build_messages()]
    assert [r[BODY_META_API] for r in requests] == ['openai_responses', 'openai_responses', 'openai']
    assert [r[BODY_META_ARRIVAL_OFFSET] for r in requests] == [0, 0, 1]
    assert args.api == 'openai'
    assert args.url.endswith('/chat/completions')
    with patch.object(router.plugins['openai'], 'build_request', return_value=None):
        with pytest.raises(ValueError, match='Could not build'):
            router.build_request(requests[-1])


def test_timeout_keeps_identity(tmp_path) -> None:
    args = _args(tmp_path, [{'timestamp': 0, 'api': 'responses', 'body': RESPONSES, 'request_id': 'x'}])
    dataset = WorkloadTraceDatasetPlugin(args)
    router = TraceRouter(args, dataset)

    async def run():
        async with AioHttpClient(args, router) as client:
            with patch.object(router.plugins['openai_responses'], 'process_request', side_effect=asyncio.TimeoutError):
                return await client.post(router.build_request(next(dataset.build_messages())))

    result = asyncio.run(run())
    assert not result.success
    assert result.request_id == 'x'
    assert result.api == 'openai_responses'


@pytest.mark.parametrize('default', ['openai', 'responses'])
def test_mixed_pipeline(tmp_path, default) -> None:
    received = []
    finished = []

    async def handle(request):
        body = await request.json()
        key = request.headers.get('Session-Id')
        received.append((key, request.path, request.query_string, request.headers['Authorization'], body))
        if key == 'fail':
            return web.json_response({'error': 'test'}, status=400)
        if key == 'truncated':
            return web.Response(text='data: {"type":"response.output_text.delta","delta":"x"}\n\n',
                                content_type='text/event-stream')
        if key == 'slow':
            await asyncio.sleep(0.1)
        finished.append(key)
        is_chat = request.path.endswith('/chat/completions')
        if is_chat:
            payload = {'choices': [{'message': {'content': 'a'}}],
                       'usage': {'prompt_tokens': 11, 'completion_tokens': 1}}
            events = [{'choices': [{'delta': {'content': 'a'}}]}, dict(payload, choices=[])]
        else:
            payload = {'object': 'response', 'status': 'completed',
                       'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'ok'}]}],
                       'usage': {'input_tokens': 22, 'output_tokens': 2, 'input_tokens_details': {'cached_tokens': 9}}}
            events = [{'type': 'response.output_text.delta', 'delta': 'ok'},
                      {'type': 'response.completed', 'response': payload}]
        if not body['stream']:
            return web.json_response(payload)
        text = ''.join(f'data: {json.dumps(event)}\n\n' for event in events)
        return web.Response(text=text, content_type='text/event-stream')

    async def run():
        app = web.Application()
        app.router.add_post('/proxy/v1/chat/completions', handle)
        app.router.add_post('/proxy/v1/responses', handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = runner.addresses[0][1]
        rows = []
        for key, chat, stream in [('warm', True, False), ('slow', True, True), ('fast', False, True),
                                  ('chat', True, False), ('resp', False, False), ('fail', False, True),
                                  ('truncated', False, True)]:
            record = dict(timestamp=1, request_id=key, body=dict(CHAT if chat else RESPONSES, stream=stream),
                          headers={'Session-Id': key, 'authorization': 'ignored'})
            if chat != (default == 'openai'):
                record['api'] = 'openai' if chat else 'openai_responses'
            rows.append(record)
        args = _args(tmp_path, rows, api=default, url=f'http://127.0.0.1:{port}/proxy/v1?key=responses',
                     no_test_connection=True, warmup_num=1, api_key='cli', dataset_args={'model_override': 'test'})
        try:
            await run_benchmark(args)
        finally:
            await runner.cleanup()

    asyncio.run(run())
    assert len(received) == 7
    assert finished.index('fast') < finished.index('slow')
    for key, path, query, auth, body in received:
        assert query == 'key=responses'
        assert auth == 'Bearer cli'
        assert body['model'] == 'test'
        assert 'api' not in body and not any(k.startswith('__evalscope_') for k in body)
        if key in ('warm', 'slow', 'chat'):
            assert path == '/proxy/v1/chat/completions'
            assert 'messages' in body and 'input' not in body
            assert 'max_tokens' in body and 'max_output_tokens' not in body
        else:
            assert path == '/proxy/v1/responses'
            assert 'input' in body and 'messages' not in body
            assert 'max_output_tokens' in body and 'max_tokens' not in body
    with closing(sqlite3.connect(tmp_path / 'benchmark_data.db')) as con:
        assert con.execute("SELECT cached_tokens FROM result WHERE request_id='fast'").fetchone() == (9,)
        results = con.execute('SELECT request_id,api,is_stream,success,prompt_tokens,completion_tokens FROM result')
        assert sorted(results.fetchall()) == sorted([
            ('slow', 'openai', 1, 1, 11, 1),
            ('fast', 'openai_responses', 1, 1, 22, 2),
            ('chat', 'openai', 0, 1, 11, 1),
            ('resp', 'openai_responses', 0, 1, 22, 2),
            ('fail', 'openai_responses', 1, 0, None, None),
            ('truncated', 'openai_responses', 1, 0, None, None),
        ])


def test_usage_fallback_and_probes_follow_the_selected_route(tmp_path) -> None:
    rows = [{'timestamp': 0, 'body': CHAT, 'request_id': 'chat'},
            {'timestamp': 0, 'api': 'responses', 'body': RESPONSES, 'request_id': 'resp'}]
    args = _args(tmp_path, rows, model='probe')

    async def no_usage(self, session, url, headers, body):
        if 'messages' in body:
            await asyncio.sleep(0.03)
        return BenchmarkData(success=True, start_time=1.0, completed_time=1.1, query_latency=0.1,
                             request=json.dumps(body), response_messages=[{'mock': True}])

    with patch('evalscope.perf.benchmark.connect_test', new_callable=AsyncMock) as probe, \
            patch.object(OpenaiPlugin, 'process_request', no_usage), \
            patch.object(OpenAIResponsesPlugin, 'process_request', no_usage), \
            patch.object(OpenaiPlugin, 'parse_responses', return_value=(3, 4)) as chat, \
            patch.object(OpenAIResponsesPlugin, 'parse_responses', return_value=(8, 9)) as responses:
        asyncio.run(run_benchmark(args))
        chat.assert_called_once()
        responses.assert_called_once()
        assert [call.args[0].url for call in probe.await_args_list] == [
            'http://127.0.0.1:1/gateway/v1/chat/completions',
            'http://127.0.0.1:1/gateway/v1/responses',
        ]
    with closing(sqlite3.connect(tmp_path / 'benchmark_data.db')) as con:
        assert con.execute('SELECT request_id,prompt_tokens,completion_tokens FROM result ORDER BY request_id').fetchall() == [
            ('chat', 3, 4), ('resp', 8, 9)]


def test_direct_generator_cannot_silently_send_mixed_rows_to_one_endpoint(tmp_path) -> None:
    args = _args(tmp_path, [{'timestamp': 0, 'api': 'responses', 'body': RESPONSES}])

    async def run():
        return [r async for r in get_requests(args, OpenaiPlugin(args))]

    with pytest.raises(ValueError, match='TraceRouter'):
        asyncio.run(run())


def test_probe_only_retained_protocol(tmp_path) -> None:
    rows = [{'timestamp': 3, 'body': CHAT}, {'timestamp': 0, 'api': 'responses', 'body': RESPONSES}]
    args = _args(tmp_path, rows, number=1)
    router = TraceRouter(args, WorkloadTraceDatasetPlugin(args))
    assert list(router.plugins) == ['openai_responses']
    assert router.plugins['openai_responses'].tokenizer is None
