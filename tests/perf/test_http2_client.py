"""Tests for the httpx-based HTTP/2 benchmark client.

Covers:
1. Factory routing (``create_http_client``).
2. The aiohttp-compatible shim contract used by API plugins:
   ``async with session.post(url=…, data=…, headers=…)`` yielding a response
   with ``status`` / ``headers.get`` / ``json()`` / ``content.iter_any()``.
3. Exception translation: httpx transport errors surface as
   ``aiohttp.ClientConnectionError``.
4. Parity: the default OpenAI plugin produces the same BenchmarkData
   fields (success, is_stream, choices, usage) through the aiohttp client
   and the httpx shim against the same local HTTP/1.1 server, so metrics
   (computed plugin-side from chunk arrivals) are transport-independent.
"""

import asyncio
import json
import threading

import aiohttp
import httpx
import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.core.http2_client import (
    HttpxHttpClient,
    HttpxSessionShim,
    _HttpxResponseShim,
    require_httpx,
)
from evalscope.perf.core.http_client import AioHttpClient, create_http_client
from evalscope.perf.core.trace_router import TraceRouter
from evalscope.perf.plugin.api.openai_api import OpenaiPlugin


def _make_args(**kwargs) -> Arguments:
    base = dict(
        model='test-model',
        url='http://127.0.0.1:1/v1/chat/completions',
        api='openai',
        parallel=2,
    )
    base.update(kwargs)
    args = Arguments(**base)
    # pydantic coerces scalar parallel to a list; the runner assigns the
    # concrete per-run int after parsing (mirrored by existing perf tests).
    args.parallel = 2
    return args


def _make_plugin() -> OpenaiPlugin:
    return OpenaiPlugin(Arguments(model='test-model', api='openai'))


# ---------------------------------------------------------------------------
# 1. Factory routing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_factory_defaults_to_aiohttp():
    client = create_http_client(_make_args(), _make_plugin())
    assert isinstance(client, AioHttpClient)
    await client.client.close()


@pytest.mark.asyncio
async def test_factory_routes_http2_to_httpx():
    client = create_http_client(_make_args(http_version='2.0'), _make_plugin())
    assert isinstance(client, HttpxHttpClient)
    await client.client.close()


def test_arguments_default_and_cli_flag():
    args = _make_args()
    assert args.http_version == '1.1'
    parsed = _build_perf_parser().parse_args(['--http-version', '2.0'])
    assert parsed.http_version == '2.0'
    default = _build_perf_parser().parse_args([])
    assert default.http_version == '1.1'


def _build_perf_parser():
    import argparse

    from evalscope.perf.arguments import add_argument

    parser = argparse.ArgumentParser()
    add_argument(parser)
    return parser


# ---------------------------------------------------------------------------
# 2. Shim contract (mocked transport)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shim_contract_with_mock_transport():
    body = {'choices': [{'message': {'content': 'hi'}, 'finish_reason': 'stop'}], 'usage': {}}
    streamed = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal streamed
        if streamed:
            return httpx.Response(200, json=body)
        streamed = True
        return httpx.Response(
            200,
            headers={'content-type': 'text/event-stream'},
            content=b'data: {"choices":[{"delta":{"content":"he"}}]}\n\ndata: [DONE]\n\n',
        )

    shim = HttpxSessionShim(
        url='http://test/v1/chat/completions',
        headers={'user-agent': 't'},
        parallel=1,
        connect_timeout=2,
        read_timeout=2,
        total_timeout=5,
    )
    shim._client._transport = httpx.MockTransport(handler)
    shim._client._mounts = {}

    # streaming branch: aiohttp-style iteration
    async with shim.post(url='http://test/v1/chat/completions', data=b'', headers={'x-a': '1'}) as resp:
        assert resp.status == 200
        assert 'text/event-stream' in resp.headers.get('Content-Type', '')
        assert 'Content-Type' in resp.headers  # case-insensitive contains
        chunks = [c async for c in resp.content.iter_any()]
    assert any(b'data:' in c for c in chunks)
    assert shim.negotiated_version is not None

    # json branch: aiohttp-style json()
    async with shim.post(url='http://test/v1/chat/completions', data=b'{}', headers={}) as resp:
        assert await resp.json() == body
    await shim.close()
    assert shim.closed


@pytest.mark.asyncio
async def test_shim_translates_transport_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError('boom', request=request)

    shim = HttpxSessionShim('http://test/', {}, 1, 2, 2, 5)
    shim._client._transport = httpx.MockTransport(handler)
    shim._client._mounts = {}

    with pytest.raises(aiohttp.ClientConnectionError):
        async with shim.post(url='http://test/x', data=b'{}', headers={}):
            pass
    await shim.close()


# ---------------------------------------------------------------------------
# 3. require_httpx fail-fast
# ---------------------------------------------------------------------------


def test_require_httpx_raises_when_missing(monkeypatch):
    import evalscope.perf.core.http2_client as mod

    monkeypatch.setattr(mod, '_HTTPX_AVAILABLE', False)
    with pytest.raises(RuntimeError, match='httpx'):
        require_httpx()


# ---------------------------------------------------------------------------
# 4. Transport parity on real local server (HTTP/1.1)
# ---------------------------------------------------------------------------


def _start_local_server():
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.dumps({
                'object': 'chat.completion',
                'choices': [{'message': {'role': 'assistant', 'content': 'hello world'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 2, 'total_tokens': 3},
            }).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


@pytest.mark.asyncio
async def test_parity_aiohttp_vs_httpx_plugin_output():
    server = _start_local_server()
    try:
        url = f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
        request_body = {'messages': [{'role': 'user', 'content': 'hi'}], 'model': 'test-model'}

        results = {}
        for version in ('1.1', '2.0'):
            args = _make_args(url=url, http_version=version, no_test_connection=True)
            client = create_http_client(args, _make_plugin())
            async with client:
                output = await client.post(request_body)
            results[version] = output

        a, b = results['1.1'], results['2.0']
        assert a.success and b.success
        assert a.is_stream == b.is_stream is False
        # status_code is not populated by the plugin on success (both transports)
        assert b.completion_tokens == a.completion_tokens
        assert b.prompt_tokens == a.prompt_tokens
        assert b.generated_text == a.generated_text
        assert b.response_messages == a.response_messages
        # latency fields populated by the same plugin-side code path
        assert b.first_chunk_latency > 0 and a.first_chunk_latency > 0
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_http2_client_connection_test_path():
    """test_connection() must work through the httpx branch too (preflight)."""
    from evalscope.perf.core.http_client import test_connection

    server = _start_local_server()
    try:
        url = f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
        args = _make_args(url=url, http_version='2.0')
        assert await test_connection(args, _make_plugin()) is True
    finally:
        server.shutdown()


# ---------------------------------------------------------------------------
# 5. Review fixes: TraceRouter dispatch, total timeout, ContentTypeError
#    construction, response.reason, redirect following
# ---------------------------------------------------------------------------


class _StubTraceRouter(TraceRouter):
    """TraceRouter with a hand-built plugins dict (no dataset needed)."""

    def __init__(self, plugins):  # noqa: D107 - intentionally skips super().__init__
        self.plugins = plugins


@pytest.mark.asyncio
async def test_trace_router_dispatch_sets_api_and_uses_plugin_url():
    from evalscope.perf.utils.body_meta import BODY_META_API

    url = 'http://127.0.0.1:1/v1/chat/completions'
    plugin = OpenaiPlugin(Arguments(model='test-model', api='openai', url=url))
    router = _StubTraceRouter({'openai': plugin})
    args = _make_args(url=url, http_version='2.0', no_test_connection=True)

    client = create_http_client(args, router)
    async with client:
        body = {'messages': [{'role': 'user', 'content': 'hi'}], 'model': 'test-model'}
        body[BODY_META_API] = 'openai'
        output = await client.post(body)
    assert output.api == 'openai'
    # request went to plugin.param.url, not args.url (both point at an
    # unroutable port, so the run must degrade to a connection failure record
    # rather than a success or an AttributeError)
    assert output.success is False
    assert output.error  # connection error surfaced via the translated exception


@pytest.mark.asyncio
async def test_total_timeout_aborts_stalled_request():
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(10)
        return httpx.Response(200, json={})

    shim = HttpxSessionShim('http://test/', {}, 1, 2, 2, 1)
    shim._client._transport = httpx.MockTransport(handler)
    shim._client._mounts = {}

    plugin = _make_plugin()
    args = _make_args(url='http://test/v1/chat/completions', http_version='2.0', no_test_connection=True, total_timeout=1)
    client = create_http_client(args, plugin)
    client.client = shim  # swap in the stalled transport

    body = {'messages': [{'role': 'user', 'content': 'hi'}], 'model': 'test-model'}
    async with client:
        output = await client.post(body)
    assert output.success is False
    assert 'Timeout' in output.error or 'timeout' in output.error
    await shim.close()


@pytest.mark.asyncio
async def test_json_raises_constructible_content_type_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={'content-type': 'application/vnd.custom'}, content=b'not-json')

    shim = HttpxSessionShim('http://test/', {}, 1, 2, 2, 5)
    shim._client._transport = httpx.MockTransport(handler)
    shim._client._mounts = {}

    async with shim.post(url='http://test/x', data=b'', headers={}) as resp:
        assert resp.reason == '' or isinstance(resp.reason, str)
        with pytest.raises(aiohttp.ContentTypeError):
            await resp.json()
    await shim.close()


def _start_text_server():
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = b'plain text payload'
            self.send_response(200)
            self.send_header('Content-Type', 'application/custom-format')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


@pytest.mark.asyncio
async def test_non_json_200_falls_back_to_text():
    """A 200 with a non-JSON application/* body must succeed via the text fallback."""
    server = _start_text_server()
    try:
        url = f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
        args = _make_args(url=url, http_version='2.0', no_test_connection=True)
        client = create_http_client(args, _make_plugin())
        async with client:
            output = await client.post({'messages': [{'role': 'user', 'content': 'hi'}], 'model': 'test-model'})
        assert output.success is True
        assert 'plain text payload' in (output.generated_text or '')
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_redirects_are_followed():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == '/redirect':
            return httpx.Response(302, headers={'location': 'http://test/v1/chat/completions'})
        return httpx.Response(200, json={'ok': True})

    shim = HttpxSessionShim('http://test/', {}, 1, 2, 2, 5)
    shim._client._transport = httpx.MockTransport(handler)
    shim._client._mounts = {}

    async with shim.post(url='http://test/redirect', data=b'{}', headers={}) as resp:
        assert resp.status == 200
        assert await resp.json() == {'ok': True}
    await shim.close()


# ---------------------------------------------------------------------------
# 6. Review round 3: aiohttp-parity json() semantics, mid-stream translation,
#    content_type parameter stripping
# ---------------------------------------------------------------------------

def _shim_with_handler(handler):
    shim = HttpxSessionShim('http://test/', {}, 1, 2, 2, 5)
    shim._client._transport = httpx.MockTransport(handler)
    shim._client._mounts = {}
    return shim


@pytest.mark.asyncio
async def test_json_empty_body_returns_none():
    """application/json + empty body -> None (aiohttp parity), not ContentTypeError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={'content-type': 'application/json'}, content=b'   ')

    shim = _shim_with_handler(handler)
    async with shim.post(url='http://test/x', data=b'{}', headers={}) as resp:
        assert await resp.json() is None
    await shim.close()


@pytest.mark.asyncio
async def test_json_malformed_body_raises_decode_error():
    """application/json + bad payload -> JSONDecodeError (aiohttp parity), not ContentTypeError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={'content-type': 'application/json'}, content=b'{"broken"')

    shim = _shim_with_handler(handler)
    async with shim.post(url='http://test/x', data=b'{}', headers={}) as resp:
        with pytest.raises(json.JSONDecodeError):
            await resp.json()
    await shim.close()


@pytest.mark.asyncio
async def test_json_structured_suffix_content_type_parses():
    """application/xxx+json matches aiohttp's json_re and must parse normally."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={'content-type': 'application/vnd.custom+json; charset=utf-8'}, content=b'{"ok": 1}'
        )

    shim = _shim_with_handler(handler)
    async with shim.post(url='http://test/x', data=b'{}', headers={}) as resp:
        assert await resp.json() == {'ok': 1}
        assert resp.content_type == 'application/vnd.custom+json'
    await shim.close()


@pytest.mark.asyncio
async def test_empty_json_200_is_recorded_as_failed_request():
    """End-to-end: an empty application/json 200 must NOT count as success (review finding)."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={'content-type': 'application/json'}, content=b'')

    args = _make_args(url='http://test/v1/chat/completions', http_version='2.0', no_test_connection=True)
    client = create_http_client(args, _make_plugin())
    client.client._client._transport = httpx.MockTransport(handler)
    client.client._client._mounts = {}
    async with client:
        output = await client.post({'messages': [{'role': 'user', 'content': 'hi'}], 'model': 'test-model'})
    assert output.success is False
    assert 'Empty or null JSON response' in (output.error or '')


@pytest.mark.asyncio
async def test_malformed_json_200_is_recorded_as_failed_request():
    """End-to-end: a malformed application/json 200 must NOT fall into the text fallback."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={'content-type': 'application/json'}, content=b'{"broken"')

    args = _make_args(url='http://test/v1/chat/completions', http_version='2.0', no_test_connection=True)
    client = create_http_client(args, _make_plugin())
    client.client._client._transport = httpx.MockTransport(handler)
    client.client._client._mounts = {}
    async with client:
        output = await client.post({'messages': [{'role': 'user', 'content': 'hi'}], 'model': 'test-model'})
    assert output.success is False
    assert 'Invalid JSON response' in (output.error or '')


@pytest.mark.asyncio
async def test_mid_stream_error_is_translated():
    """A transport error raised mid-stream must surface as an aiohttp-compatible type."""

    async def handler(request: httpx.Request) -> httpx.Response:
        async def gen():
            yield b'data: partial'
            raise httpx.RemoteProtocolError('peer closed mid-body')

        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=gen())

    shim = _shim_with_handler(handler)
    async with shim.post(url='http://test/v1/chat/completions', data=b'{}', headers={}) as resp:
        with pytest.raises(aiohttp.ClientConnectionError):
            async for _ in resp.content.iter_any():
                pass
    await shim.close()


@pytest.mark.asyncio
async def test_content_type_strips_parameters():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={'content-type': 'text/event-stream; charset=utf-8'}, content=b'x')

    shim = _shim_with_handler(handler)
    async with shim.post(url='http://test/x', data=b'', headers={}) as resp:
        assert resp.content_type == 'text/event-stream'
    await shim.close()
