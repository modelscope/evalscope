import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import TraceRequestChunkSentParams, TraceRequestStartParams, TraceResponseChunkReceivedParams
from multidict import CIMultiDict
from yarl import URL

from evalscope.perf.core import http_client
from evalscope.perf.core.http_client import AioHttpClient


def test_debug_trace_handles_split_utf8_and_times_only_first_chunk():
    async def run():
        url = URL('http://localhost/test')
        context = SimpleNamespace()
        start = TraceRequestStartParams('POST', url, CIMultiDict())
        await AioHttpClient.on_request_start(None, context, start)
        payload = '你'.encode()
        for chunk in (payload[:1], payload[1:]):
            await AioHttpClient.on_request_chunk_sent(None, context, TraceRequestChunkSentParams('POST', url, chunk))

    with patch.object(http_client, 'logger') as logger, patch.object(http_client, 'time') as clock:
        clock.perf_counter.side_effect = [1.0, 1.125]
        asyncio.run(run())

    messages = [call.args[0] for call in logger.debug.call_args_list]
    assert 'first_chunk_delay_ms=125.000' in messages[1]
    assert 'first_chunk_delay_ms' not in messages[2]


def test_debug_trace_escapes_binary_response_bytes():
    params = TraceResponseChunkReceivedParams('GET', URL('http://localhost/test'), b'body:\xff')
    with patch.object(http_client, 'logger') as logger:
        asyncio.run(AioHttpClient.on_response_chunk_received(None, SimpleNamespace(), params))

    assert r'\xff' in logger.debug.call_args.args[0]
