"""HTTP/2-capable benchmark client built on httpx.

This module provides an ``aiohttp``-compatible shim so that every existing
API plugin (which talks to ``aiohttp.ClientSession`` directly) can run
unchanged over httpx with HTTP/2 enabled.

Design constraints (see tests/perf/test_http2_client.py for the contract):

- Plugins only rely on a very narrow surface: ``session.post(url=…, data=…,
  headers=…)`` used as an async context manager, plus ``response.status``,
  ``response.headers.get()``, ``await response.json()`` and
  ``async for chunk in response.content.iter_any()``.
- All latency metrics (TTFT, inter-chunk, total) are computed inside the
  plugins with ``time.perf_counter()`` when a chunk *arrives*, so the
  transport below does not participate in metric timing at all.
- httpx exceptions are translated to their aiohttp counterparts so the
  existing ``except aiohttp.ClientConnectionError`` / ``ContentTypeError``
  branches keep working.
"""

import asyncio
import json
import re
from typing import TYPE_CHECKING, Any, Dict

import aiohttp

try:
    import httpx

    _HTTPX_AVAILABLE = True
    _HTTP2_IMPORT_ERROR = None
except ImportError as _exc:  # pragma: no cover - exercised via unit test mock
    httpx = None
    _HTTPX_AVAILABLE = False
    _HTTP2_IMPORT_ERROR = _exc

from evalscope.perf.arguments import Arguments
from evalscope.perf.core.trace_router import TraceRouter
from evalscope.perf.utils.body_meta import BODY_META_API
from evalscope.utils.logger import get_logger

if TYPE_CHECKING:
    from evalscope.perf.plugin.api.base import ApiPluginBase

# Same rule aiohttp uses to decide whether a response body is JSON before
# parsing it (aiohttp.client_reqrep.json_re): "application/json" and
# structured +json suffixes match; text/* never does.
_AIOHTTP_JSON_CONTENT_TYPE_RE = re.compile(r'^application/(?:[\w.+-]+?\+)?json')

logger = get_logger()


def require_httpx() -> None:
    """Fail fast (no silent fallback) when --http-version 2.0 is requested."""
    if not _HTTPX_AVAILABLE:
        raise RuntimeError(
            f'--http-version 2.0 requires httpx with the h2 extra '
            f'(pip install "httpx[http2]"), but import failed: {_HTTP2_IMPORT_ERROR}'
        )


class _TranslatedConnectionError(aiohttp.ClientConnectionError):
    """httpx transport error surfaced under an aiohttp-compatible type."""


class _HeadersView:
    """Case-insensitive read-only header view over httpx headers."""

    def __init__(self, headers: 'httpx.Headers'):
        self._headers = headers

    def get(self, key: str, default: str = '') -> str:
        return self._headers.get(key, default)

    def __contains__(self, key: str) -> bool:
        return key.lower() in {k.lower() for k in self._headers.keys()}

    def __iter__(self):
        return iter(self._headers.items())


class _ContentStream:
    """``response.content.iter_any()`` equivalent backed by ``aiter_bytes``."""

    def __init__(self, response: 'httpx.Response'):
        self._response = response

    async def iter_any(self):
        try:
            async for chunk in self._response.aiter_bytes():
                if chunk:
                    yield chunk
        except httpx.TimeoutException as exc:  # noqa: G010 (aiohttp asyncio.TimeoutError parity)
            # Mid-body timeouts arrive here, after the __aenter__ translation
            # has already run; keep the exception contract consistent.
            raise asyncio.TimeoutError(str(exc) or 'Read timeout') from exc
        except httpx.TransportError as exc:
            raise _TranslatedConnectionError(str(exc) or 'Connection reset mid-body') from exc


class _HttpxResponseShim:
    """Duck-typed ``aiohttp.ClientResponse`` over an httpx streaming response."""

    def __init__(self, response: 'httpx.Response'):
        self._response = response
        self.status = response.status_code
        self.headers = _HeadersView(response.headers)
        # aiohttp's content_type property strips parameters ("; charset=…").
        self.content_type = response.headers.get('content-type', '').split(';', 1)[0].strip()
        self.content = _ContentStream(response)

    @property
    def http_version(self) -> str:
        """Actual negotiated protocol, e.g. 'HTTP/2' or 'HTTP/1.1'."""
        return self._response.http_version

    @property
    def reason(self) -> str:
        """HTTP reason phrase (aiohttp-compatible attribute)."""
        return self._response.reason_phrase or ''

    async def json(self) -> Any:
        # Mirror aiohttp.ClientResponse.json() exactly (three branches):
        # 1. a content-type mismatch raises ContentTypeError *before* any
        #    parsing, so the plugins' application/* text fallbacks work;
        # 2. an empty/whitespace-only body returns None;
        # 3. a malformed payload propagates JSONDecodeError/UnicodeDecodeError
        #    so DefaultApiPlugin records it as a failed request.
        await self._ensure_read()
        ctype = self._response.headers.get('content-type', '').lower()
        if _AIOHTTP_JSON_CONTENT_TYPE_RE.match(ctype) is None:
            raise aiohttp.ContentTypeError(
                self._response.request,
                (),
                status=self._response.status_code,
                message='Attempt to decode JSON with unexpected mimetype: %s' % ctype,
                headers=self._response.headers,
            )
        body = self._response.content
        if not body.strip():
            return None
        return json.loads(body)

    async def _ensure_read(self) -> None:
        if not self._response.is_stream_consumed and not self._response.is_closed:
            await self._response.aread()

    async def text(self) -> str:
        await self._ensure_read()
        return self._response.text

    async def read(self) -> bytes:
        return await self._response.aread()

    async def release(self) -> None:
        await self._response.aclose()


class _PostContext:
    """``async with session.post(...)`` context manager."""

    def __init__(self, session: 'HttpxSessionShim', url: str, data, headers: Dict):
        self._session = session
        self._request = session._client.build_request('POST', url, data=data, headers=headers)
        self._response: Any = None
        self._session = session

    async def __aenter__(self) -> _HttpxResponseShim:
        try:
            response = await self._session._client.send(self._request, stream=True)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise _TranslatedConnectionError(str(exc)) from exc
        self._response = response
        self._session.negotiated_version = response.http_version
        return _HttpxResponseShim(response)

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._response is not None:
            try:
                await self._response.aclose()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
        return None


class HttpxSessionShim:
    """Duck-typed ``aiohttp.ClientSession`` backed by ``httpx.AsyncClient``."""

    def __init__(self, url: str, headers: Dict[str, str], parallel, connect_timeout, read_timeout, total_timeout):
        require_httpx()
        conn_limit = 0 if (parallel is None or parallel <= 0) else parallel
        limits = httpx.Limits(
            max_connections=conn_limit or None,
            max_keepalive_connections=conn_limit or None,
            keepalive_expiry=60.0,
        )
        timeout = httpx.Timeout(
            total_timeout,
            connect=connect_timeout,
            read=read_timeout,
        )
        self._client = httpx.AsyncClient(
            http2=True,
            limits=limits,
            timeout=timeout,
            trust_env=True,
            # Parity with aiohttp: ClientSession follows redirects by default.
            follow_redirects=True,
        )
        self.headers = dict(headers)
        self.negotiated_version: str | None = None

    def post(self, *, url: str, data=None, headers: Dict = None) -> _PostContext:
        merged = {**self.headers, **(headers or {})}
        return _PostContext(self, url, data, merged)

    def get(self, *, url: str, headers: Dict = None) -> _PostContext:  # pragma: no cover - not used by plugins
        merged = {**self.headers, **(headers or {})}
        return _PostContext(self, url, None, merged)

    @property
    def closed(self) -> bool:
        return self._client.is_closed

    async def close(self) -> None:
        if not self._client.is_closed:
            await self._client.aclose()


class HttpxHttpClient:
    """Drop-in replacement for ``AioHttpClient`` that speaks HTTP/2.

    Only the transport differs; request building, failure bookkeeping and
    the plugin delegation mirror ``AioHttpClient`` so metric semantics are
    unchanged (all timestamps come from the plugin side).
    """

    def __init__(self, args: Arguments, api_plugin: 'ApiPluginBase'):
        from evalscope.perf.core.http_client import AioHttpClient  # reuse header/timeout logic

        require_httpx()
        self.url = args.url
        self.total_timeout = args.total_timeout
        self.read_timeout = args.read_timeout
        self.connect_timeout = args.connect_timeout
        self.api_plugin = api_plugin
        self.headers = {'user-agent': 'modelscope_bench', **AioHttpClient._get_runtime_headers(args.headers or {})}
        self.client = HttpxSessionShim(
            url=args.url,
            headers=self.headers,
            parallel=args.parallel,
            connect_timeout=args.connect_timeout,
            read_timeout=args.read_timeout,
            total_timeout=args.total_timeout,
        )

    async def __aenter__(self) -> 'HttpxHttpClient':
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.client.close()

    async def post(self, body, *, propagate_unexpected_errors: bool = False):
        """Send POST request and delegate response handling to the API plugin.

        Mirrors ``AioHttpClient.post`` (same BenchmarkData contract, same
        failure-record semantics, same TraceRouter dispatch) so strategies
        and metrics code is shared.
        """
        import time

        start_time = time.perf_counter()
        request_id = None
        api = None
        try:
            plugin, url = self.api_plugin, self.url
            if isinstance(plugin, TraceRouter):
                api = body[BODY_META_API]
                plugin = plugin.plugins[api]
                url = plugin.param.url
            headers, request_id = plugin.extract_body_meta(body, self.headers)
            if self.total_timeout is not None:
                # httpx.Timeout's first positional argument is only a default
                # for the individual phases; enforce a request-wide deadline
                # here so a stalled server/stream cannot hang the benchmark.
                async with asyncio.timeout(self.total_timeout):
                    output = await plugin.process_request(self.client, url, headers, body)
            else:
                output = await plugin.process_request(self.client, url, headers, body)
            if not output.success:
                if output.start_time <= 0:
                    output.start_time = start_time
                if output.completed_time < output.start_time:
                    output.completed_time = time.perf_counter()
        except asyncio.TimeoutError as e:
            logger.error(
                f'TimeoutError: total_timeout: {self.total_timeout}, connect_timeout: {self.connect_timeout}, read_timeout: {self.read_timeout}. Please set longer timeout.'  # noqa: E501
            )
            reason = str(e) or f'Request exceeded total_timeout ({self.total_timeout}s)'
            output = self._failure_record(body, reason, start_time)
        except aiohttp.ClientConnectionError as e:
            logger.error(e)
            return self._failure_record(body, str(e), start_time)
        except Exception as e:
            if propagate_unexpected_errors:
                raise
            logger.error(e)
            output = self._failure_record(body, str(e), start_time)

        if request_id:
            output.request_id = request_id
        if api is not None:
            output.api = api
        return output

    @staticmethod
    def _failure_record(body, error: str, start_time: float):
        import time

        from evalscope.perf.utils.benchmark_util import BenchmarkData, is_stream_body

        return BenchmarkData(
            success=False,
            error=error,
            is_stream=is_stream_body(body),
            start_time=start_time,
            completed_time=time.perf_counter(),
        )
