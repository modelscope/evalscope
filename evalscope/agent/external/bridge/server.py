"""In-process aiohttp server that proxies LLM traffic from external
agents to EvalScope's model layer.

The server is started lazily (first ``trial_session()``) and reused
across samples / runs in the same Python process.  Each concurrent run
gets its own :class:`TrialSession` keyed by a bearer token that the
runner injects into the agent's environment.
"""

import asyncio
import json
import threading
import time
import uuid
from contextlib import asynccontextmanager
from enum import Enum
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, Optional
from urllib.parse import urlsplit, urlunsplit

from aiohttp import web
from pydantic import FiniteFloat, TypeAdapter, ValidationError

from evalscope.api.model import GenerateConfig, Model, ResponseSchema
from evalscope.api.model.generate_config import RawResponseSchema
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner, cancel_and_wait
from evalscope.utils.logger import get_logger

from ..runners.base import BridgeEndpoint
from .sse_anthropic import stream_anthropic_response
from .sse_gemini import stream_gemini_response
from .sse_openai import stream_openai_response
from .sse_responses import stream_responses_payload
from .trace_recorder import BridgeTraceRecorder
from .translate_anthropic import (
    anthropic_request_to_messages,
    anthropic_tools_to_tool_infos,
    model_output_to_anthropic_response,
)
from .translate_gemini import (
    build_gemini_generate_config,
    extract_model_from_path,
    gemini_request_to_messages,
    gemini_tool_choice,
    gemini_tools_to_tool_infos,
    is_streaming_path,
    model_output_to_gemini_response,
)
from .translate_openai import (
    model_output_to_openai_response,
    openai_request_to_messages,
    openai_tool_choice,
    openai_tools_to_tool_infos,
)
from .translate_responses import (
    model_output_to_responses_payload,
    responses_request_to_messages,
    responses_tool_choice,
    responses_tools_to_tool_infos,
    warn_unsupported_previous_response_id,
)

if TYPE_CHECKING:
    from evalscope.api.agent import AgentEnvironment

logger = get_logger()

_TRIAL_TOKEN_PREFIX = 'trial-'
_OPENAI_PENALTY_TYPE = TypeAdapter(FiniteFloat)
_OPENAI_LOGIT_BIAS_TYPE = TypeAdapter(Dict[int, FiniteFloat])

#: Safe upper bound for ``max_tokens`` forwarded to upstream APIs.
#: Some backends (e.g. DashScope) reject values above their own limit; agent
#: CLIs like Hermes may request very large values derived from context_length.
_MAX_OPENAI_MAX_TOKENS_CAP = 16384

#: Request body limit of the bridge. Agent requests carry the whole history, tool
#: output and base64 images, which easily exceeds aiohttp's 1 MiB default.
_MAX_REQUEST_BODY_BYTES = 64 * 1024 * 1024

#: Env names whose runtime is a Docker container — for these we rewrite
#: the bridge's loopback host to ``host.docker.internal`` so the agent
#: inside the container can reach the bridge on the host. Shared with
#: :mod:`evalscope.agent.external.adapter`.
DOCKER_ENV_NAMES = frozenset({'enclave', 'docker', 'volcengine'})

#: Loopback hosts the bridge may bind to — these are the strings that
#: have no meaning inside a container and must be translated.
_LOOPBACK_HOSTS = frozenset({'127.0.0.1', '0.0.0.0', 'localhost', '::1'})


def _rewrite_for_env(base_url: str, env: 'Optional[AgentEnvironment]') -> str:
    """Return ``base_url`` with the host swapped for a value the agent
    can dial from inside ``env``.

    No-op when ``env`` is ``None`` (caller did not opt in), when the env
    is not a Docker variant, or when the bound host is already routable
    from the container (anything outside the loopback set). Otherwise
    swap to ``host.docker.internal`` — Docker Desktop provides it natively
    on macOS / Windows; on Linux the adapter must inject an
    ``extra_hosts: host.docker.internal:host-gateway`` mapping into the
    sandbox config (see :mod:`evalscope.agent.external.adapter`).
    """
    if env is None:
        return base_url
    env_name = getattr(env, 'name', '') or ''
    if env_name not in DOCKER_ENV_NAMES:
        return base_url
    parts = urlsplit(base_url)
    if parts.hostname not in _LOOPBACK_HOSTS:
        return base_url
    new_netloc = f'host.docker.internal:{parts.port}' if parts.port else 'host.docker.internal'
    return urlunsplit((parts.scheme, new_netloc, parts.path, parts.query, parts.fragment))


class TrialSession:
    """Per-run handle returned by :meth:`ModelProxyServer.trial_session`."""

    def __init__(
        self,
        trial_id: str,
        token: str,
        base_url: str,
        model: Model,
        recorder: BridgeTraceRecorder,
        framework: str,
    ) -> None:
        self.trial_id = trial_id
        self.token = token
        self.base_url = base_url
        self.model = model
        self.recorder = recorder
        self.framework = framework

    def endpoint_view(self, for_env: 'Optional[AgentEnvironment]' = None) -> BridgeEndpoint:
        """Return the runner-facing view (base_url + trial_token).

        When ``for_env`` is supplied and resolves to a Docker-backed
        environment, the loopback host in ``base_url`` is swapped for
        ``host.docker.internal`` so the agent inside the container can
        reach the bridge running on the host. Pass ``None`` (the default)
        to inherit the host the bridge actually bound to — used by the
        Local environment, where the runner shares the host network.
        """
        base_url = _rewrite_for_env(self.base_url, for_env)
        return BridgeEndpoint(base_url=base_url, trial_token=self.token)


class _ProxyPhase(Enum):
    NEW = 'new'
    STARTING = 'starting'
    RUNNING = 'running'
    CLOSING = 'closing'
    CLOSED = 'closed'


class _ProxyClosingError(RuntimeError):
    pass


async def _finish_generation_task(task: 'asyncio.Task[Any]', *, failure_handled: bool) -> None:
    """Observe generation cleanup without rethrowing an error already sent as SSE."""
    try:
        await cancel_and_wait(task)
    except Exception:
        if not failure_handled:
            raise


class ModelProxyServer:
    """Per-loop aiohttp server that routes ``trial_id`` → :class:`Model`.

    Keyed on the owning loop rather than process-global so each
    :class:`AsyncioLoopRunner`-owned worker thread gets its own bridge
    (and its own port) — the alternative would be cross-loop calls into
    aiohttp internals, which silently break the moment a second worker
    thread tries to use the bridge.

    The instance auto-shuts down when its loop closes via
    :meth:`AsyncioLoopRunner.register_close_callback`.
    """

    _instances: Dict[asyncio.AbstractEventLoop, 'ModelProxyServer'] = {}
    # Plain ``threading.Lock`` rather than ``asyncio.Lock``: the registry is
    # shared across event loops (one per AsyncioLoopRunner worker) and an
    # asyncio.Lock binds to the loop of its first ``await acquire()``, making
    # subsequent acquisitions from a different loop raise ``RuntimeError``.
    _instances_lock = threading.Lock()

    def __init__(self, host: str, port: Optional[int], owner_loop: asyncio.AbstractEventLoop) -> None:
        self._host = host
        self._configured_port = port
        self._owner_loop = owner_loop
        self._actual_port: Optional[int] = None
        self._app: Optional[web.Application] = None
        self._runner: Optional[web.AppRunner] = None
        self._site: Optional[web.TCPSite] = None
        self._sessions: Dict[str, TrialSession] = {}
        self._sessions_lock = asyncio.Lock()
        self._phase = _ProxyPhase.NEW
        self._start_task: Optional[asyncio.Task[None]] = None
        self._shutdown_task: Optional[asyncio.Task[None]] = None
        self._closed_event = asyncio.Event()

    @classmethod
    async def get_or_start(
        cls,
        host: str = '127.0.0.1',
        port: Optional[int] = None,
    ) -> 'ModelProxyServer':
        """Return the per-loop singleton, starting it on first call.

        Each event loop (typically one per worker thread via
        :class:`AsyncioLoopRunner`) gets its own instance — bridges bound
        to a different loop are unreachable from here anyway.
        """
        owner_loop = asyncio.get_running_loop()
        while True:
            with cls._instances_lock:
                inst = cls._instances.get(owner_loop)
                if inst is None:
                    inst = cls(host=host, port=port, owner_loop=owner_loop)
                    cls._instances[owner_loop] = inst

            if inst._phase in (_ProxyPhase.CLOSING, _ProxyPhase.CLOSED):
                await inst._closed_event.wait()
                continue

            try:
                await inst._ensure_started()
            except _ProxyClosingError:
                await inst._closed_event.wait()
                continue

            if inst._phase is _ProxyPhase.RUNNING:
                return inst

    async def _ensure_started(self) -> None:
        if self._phase in (_ProxyPhase.CLOSING, _ProxyPhase.CLOSED):
            raise _ProxyClosingError('ModelProxyServer is shutting down.')
        if self._phase is _ProxyPhase.RUNNING:
            return

        start_task = self._start_task
        if start_task is None:
            self._phase = _ProxyPhase.STARTING
            start_task = asyncio.create_task(self._start_server())
            self._start_task = start_task
            start_task.add_done_callback(self._finish_start_task)
        await asyncio.shield(start_task)
        if self._phase is not _ProxyPhase.RUNNING:
            raise _ProxyClosingError('ModelProxyServer shut down while it was starting.')

    def _finish_start_task(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            task.exception()
        if self._start_task is task:
            self._start_task = None

    async def _start_server(self) -> None:
        if self._phase is not _ProxyPhase.STARTING:
            raise _ProxyClosingError('ModelProxyServer is shutting down.')

        app = web.Application(client_max_size=_MAX_REQUEST_BODY_BYTES)
        app.router.add_post('/anthropic/v1/messages', self._handle_anthropic_messages)
        app.router.add_post('/openai/v1/chat/completions', self._handle_openai_chat_completions)
        app.router.add_post('/openai/v1/responses', self._handle_openai_responses)
        # Gemini API routes — wildcard paths for /gemini/v1beta/models/{model}:generateContent
        app.router.add_post('/gemini/v1beta/models/{model_action:.*}', self._handle_gemini_generate)
        app.router.add_post('/gemini/models/{model_action:.*}', self._handle_gemini_generate)

        async def _healthz(_request: web.Request) -> web.Response:
            return web.json_response({'ok': True})

        app.router.add_get('/healthz', _healthz)

        async def _head_probe(_request: web.Request) -> web.Response:
            # Anthropic SDKs (claude-code among them) issue an endpoint
            # reachability HEAD before the first POST.
            return web.Response(status=200)

        app.router.add_route('HEAD', '/{tail:.*}', _head_probe)

        async def _catchall(request: web.Request) -> web.Response:
            logger.warning(f'bridge: unhandled {request.method} {request.path} (query={dict(request.query)})')
            return web.json_response(
                {
                    'type': 'error',
                    'error': {
                        'type': 'not_found',
                        'message': f'no handler for {request.path}',
                    },
                },
                status=404,
            )

        app.router.add_route('*', '/{tail:.*}', _catchall)
        runner = web.AppRunner(app, access_log=None)
        try:
            await runner.setup()
            site = web.TCPSite(runner, host=self._host, port=self._configured_port or 0)
            await site.start()
            if self._phase is not _ProxyPhase.STARTING:
                raise _ProxyClosingError('ModelProxyServer shut down while it was starting.')

            self._actual_port = self._resolve_actual_port(site)
            self._app = app
            self._runner = runner
            self._site = site
            self._phase = _ProxyPhase.RUNNING
            AsyncioLoopRunner.register_close_callback(self.shutdown)
            logger.info(
                f'ModelProxyServer started on http://{self._host}:{self._actual_port} '
                f'(routes: /anthropic/v1/messages, /openai/v1/chat/completions, '
                f'/openai/v1/responses, /gemini/v1beta/models/*)'
            )
        except BaseException:
            try:
                await runner.cleanup()
            except Exception as cleanup_exc:
                logger.warning(f'ModelProxyServer startup cleanup failed: {cleanup_exc}')
            if self._phase is not _ProxyPhase.CLOSING:
                self._mark_closed()
            raise

    @staticmethod
    def _resolve_actual_port(site: web.TCPSite) -> int:
        # aiohttp TCPSite exposes the underlying server's sockets via _server.
        server = site._server  # type: ignore[attr-defined]
        if server is not None and server.sockets:
            return server.sockets[0].getsockname()[1]
        return 0

    @property
    def base_url(self) -> str:
        if self._phase is not _ProxyPhase.RUNNING or self._actual_port is None:
            raise RuntimeError('ModelProxyServer has not been started yet.')
        return f'http://{self._host}:{self._actual_port}'

    async def shutdown(self) -> None:
        """Stop the server and release the port.  Safe to call multiple times.

        Invoked automatically by :class:`AsyncioLoopRunner`'s close-callback
        machinery when the owning loop shuts down, but also exposed for
        explicit teardown in tests.
        """
        if asyncio.get_running_loop() is not self._owner_loop:
            raise RuntimeError('ModelProxyServer must be shut down on its owning event loop.')

        shutdown_task = self._shutdown_task
        if shutdown_task is None:
            if self._phase is _ProxyPhase.CLOSED:
                return
            self._phase = _ProxyPhase.CLOSING
            shutdown_task = asyncio.create_task(self._shutdown_server())
            self._shutdown_task = shutdown_task
            shutdown_task.add_done_callback(self._finish_shutdown_task)
        await asyncio.shield(shutdown_task)

    def _finish_shutdown_task(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            task.exception()

    async def _shutdown_server(self) -> None:
        start_task = self._start_task
        if start_task is not None and not start_task.done():
            try:
                await asyncio.shield(start_task)
            except BaseException:
                pass

        try:
            if self._site is not None:
                await self._site.stop()
            if self._runner is not None:
                await self._runner.cleanup()
        finally:
            self._actual_port = None
            self._site = None
            self._runner = None
            self._app = None
            self._mark_closed()

    def _mark_closed(self) -> None:
        self._phase = _ProxyPhase.CLOSED
        with self._instances_lock:
            if ModelProxyServer._instances.get(self._owner_loop) is self:
                ModelProxyServer._instances.pop(self._owner_loop, None)
        self._closed_event.set()

    @asynccontextmanager
    async def trial_session(
        self,
        model: Model,
        framework: str,
    ) -> AsyncIterator[TrialSession]:
        """Register a trial → model mapping for the duration of the run.

        Yields a :class:`TrialSession` whose ``base_url`` / ``token`` should
        be injected into the agent's environment variables.
        """
        trial_id = uuid.uuid4().hex
        token = f'{_TRIAL_TOKEN_PREFIX}{trial_id}'
        recorder = BridgeTraceRecorder(
            trial_id=trial_id,
            framework=framework,
            model_name=getattr(model, 'name', None),
        )
        session = TrialSession(
            trial_id=trial_id,
            token=token,
            base_url=self.base_url,
            model=model,
            recorder=recorder,
            framework=framework,
        )
        async with self._sessions_lock:
            self._sessions[trial_id] = session
        try:
            yield session
        finally:
            async with self._sessions_lock:
                self._sessions.pop(trial_id, None)

    # ---- routes -------------------------------------------------------

    async def _handle_anthropic_messages(self, request: web.Request) -> web.StreamResponse:
        logger.debug(
            f'bridge: POST /anthropic/v1/messages from {request.remote} '
            f'auth={request.headers.get("Authorization") or request.headers.get("x-api-key")!r}'
        )
        try:
            session = await self._lookup_session(request)
        except _BridgeAuthError as exc:
            logger.debug(f'bridge: auth failed — {exc}')
            return web.json_response(
                {
                    'type': 'error',
                    'error': {
                        'type': 'authentication_error',
                        'message': str(exc),
                    },
                },
                status=401,
            )

        body = await request.json()
        chat_messages = anthropic_request_to_messages(body)
        tool_infos = anthropic_tools_to_tool_infos(body.get('tools') or [])
        gen_config = _build_generate_config(body)

        if body.get('stream'):
            return await self._respond_streaming(request, session, body, chat_messages, tool_infos, gen_config)
        return await self._respond_json(session, body, chat_messages, tool_infos, gen_config)

    async def _handle_openai_chat_completions(self, request: web.Request) -> web.StreamResponse:
        logger.debug(
            f'bridge: POST /openai/v1/chat/completions from {request.remote} '
            f'auth={request.headers.get("Authorization") or request.headers.get("x-api-key")!r}'
        )
        session = await self._auth_check_openai(request)
        if isinstance(session, web.Response):
            return session

        body = await request.json()
        chat_messages = openai_request_to_messages(body)
        tool_infos = openai_tools_to_tool_infos(body.get('tools') or [])
        tool_choice = openai_tool_choice(body.get('tool_choice'))
        gen_config = _build_openai_generate_config(body)

        stream_opts = body.get('stream_options') or {}
        include_usage = bool(stream_opts.get('include_usage')) if isinstance(stream_opts, dict) else False

        if body.get('stream'):
            return await self._respond_streaming_openai(
                request, session, body, chat_messages, tool_infos, tool_choice, gen_config, include_usage
            )
        return await self._respond_json_openai(session, body, chat_messages, tool_infos, tool_choice, gen_config)

    async def _respond_json_openai(
        self,
        session: TrialSession,
        body: Dict[str, Any],
        chat_messages: list,
        tool_infos: list,
        tool_choice,
        gen_config: 'GenerateConfig',
    ) -> web.StreamResponse:
        started = time.monotonic()
        try:
            output = await session.model.generate_async(
                input=chat_messages,
                tools=tool_infos or None,
                tool_choice=tool_choice,
                config=gen_config,
            )
        except Exception as exc:  # pragma: no cover - upstream-dependent
            _handle_upstream_failure(session, exc, mode='json', latency_ms=(time.monotonic() - started) * 1000)
            return web.json_response(
                {
                    'error': {
                        'type': 'api_error',
                        'message': repr(exc),
                    },
                },
                status=502,
            )

        latency_ms = (time.monotonic() - started) * 1000
        if output.error:
            session.recorder.record_model_output_failure(mode='json', message=output.error, latency_ms=latency_ms)
            return web.json_response(
                {
                    'error': {
                        'type': 'api_error',
                        'message': output.error,
                    },
                },
                status=502,
            )
        session.recorder.record_openai_turn(body, output, latency_ms=latency_ms)
        _log_turn(session, output, latency_ms, mode='json')
        return web.json_response(model_output_to_openai_response(output, request_model=body.get('model')))

    async def _respond_streaming_openai(
        self,
        request: web.Request,
        session: TrialSession,
        body: Dict[str, Any],
        chat_messages: list,
        tool_infos: list,
        tool_choice,
        gen_config: 'GenerateConfig',
        include_usage: bool,
    ) -> web.StreamResponse:
        response = await self._prepare_sse_response(request)

        started = time.monotonic()
        generate_task = asyncio.create_task(
            session.model.generate_async(
                input=chat_messages,
                tools=tool_infos or None,
                tool_choice=tool_choice,
                config=gen_config,
            )
        )
        failure_handled = False
        client_disconnected = False
        try:
            async for chunk in stream_openai_response(
                generate_task,
                request_model=body.get('model'),
                include_usage=include_usage,
            ):
                try:
                    await response.write(chunk)
                except ConnectionResetError:
                    client_disconnected = True
                    break
            if not client_disconnected:
                output = await generate_task
                latency_ms = (time.monotonic() - started) * 1000
                session.recorder.record_openai_turn(body, output, latency_ms=latency_ms)
                _log_turn(session, output, latency_ms, mode='stream')
        except Exception as exc:  # pragma: no cover - upstream-dependent
            failure_handled = True
            _handle_upstream_failure(session, exc, mode='stream', latency_ms=(time.monotonic() - started) * 1000)
            error_payload = {
                'error': {
                    'type': 'api_error',
                    'message': repr(exc),
                },
            }
            error_event = f'data: {json.dumps(error_payload)}\n\ndata: [DONE]\n\n'.encode('utf-8')
            try:
                await response.write(error_event)
            except ConnectionResetError:
                pass
        finally:
            await _finish_generation_task(generate_task, failure_handled=failure_handled or client_disconnected)
        if not client_disconnected:
            await response.write_eof()
        return response

    async def _handle_openai_responses(self, request: web.Request) -> web.StreamResponse:
        logger.debug(
            f'bridge: POST /openai/v1/responses from {request.remote} '
            f'auth={request.headers.get("Authorization") or request.headers.get("x-api-key")!r}'
        )
        session = await self._auth_check_openai(request)
        if isinstance(session, web.Response):
            return session

        body = await request.json()
        warn_unsupported_previous_response_id(body)
        chat_messages = responses_request_to_messages(body)
        tool_infos = responses_tools_to_tool_infos(body.get('tools') or [])
        tool_choice = responses_tool_choice(body.get('tool_choice'))
        gen_config = _build_responses_generate_config(body)

        if body.get('stream'):
            return await self._respond_streaming_responses(
                request, session, body, chat_messages, tool_infos, tool_choice, gen_config
            )
        return await self._respond_json_responses(session, body, chat_messages, tool_infos, tool_choice, gen_config)

    async def _respond_json_responses(
        self,
        session: TrialSession,
        body: Dict[str, Any],
        chat_messages: list,
        tool_infos: list,
        tool_choice,
        gen_config: 'GenerateConfig',
    ) -> web.StreamResponse:
        started = time.monotonic()
        try:
            output = await session.model.generate_async(
                input=chat_messages,
                tools=tool_infos or None,
                tool_choice=tool_choice,
                config=gen_config,
            )
        except Exception as exc:  # pragma: no cover - upstream-dependent
            _handle_upstream_failure(session, exc, mode='json', latency_ms=(time.monotonic() - started) * 1000)
            return web.json_response(
                {
                    'error': {
                        'type': 'api_error',
                        'message': repr(exc),
                    },
                },
                status=502,
            )

        latency_ms = (time.monotonic() - started) * 1000
        if output.error:
            session.recorder.record_model_output_failure(mode='json', message=output.error, latency_ms=latency_ms)
            return web.json_response(
                {
                    'error': {
                        'type': 'api_error',
                        'message': output.error,
                    },
                },
                status=502,
            )
        session.recorder.record_responses_turn(body, output, latency_ms=latency_ms)
        _log_turn(session, output, latency_ms, mode='json')
        return web.json_response(model_output_to_responses_payload(output, request_model=body.get('model')))

    async def _respond_streaming_responses(
        self,
        request: web.Request,
        session: TrialSession,
        body: Dict[str, Any],
        chat_messages: list,
        tool_infos: list,
        tool_choice,
        gen_config: 'GenerateConfig',
    ) -> web.StreamResponse:
        """Pre-resolve the model output, then slice into Responses SSE frames.

        Unlike the anthropic / openai chat paths we do not interleave
        keep-alive pings — the synthesizer emits the full event sequence
        once the generation resolves. If DashScope first-byte latency
        ever exceeds codex's tolerance in practice, revisit with a keep
        alive in_progress frame loop (see PR2 plan).
        """
        response = await self._prepare_sse_response(request)

        started = time.monotonic()
        client_disconnected = False
        try:
            output = await session.model.generate_async(
                input=chat_messages,
                tools=tool_infos or None,
                tool_choice=tool_choice,
                config=gen_config,
            )
            latency_ms = (time.monotonic() - started) * 1000
            session.recorder.record_responses_turn(body, output, latency_ms=latency_ms)
            _log_turn(session, output, latency_ms, mode='stream')
            payload = model_output_to_responses_payload(output, request_model=body.get('model'))
            async for chunk in stream_responses_payload(payload):
                try:
                    await response.write(chunk)
                except ConnectionResetError:
                    client_disconnected = True
                    break
        except Exception as exc:  # pragma: no cover - upstream-dependent
            _handle_upstream_failure(session, exc, mode='stream', latency_ms=(time.monotonic() - started) * 1000)
            # Responses error frame shape per OpenAI SDK ``ResponseErrorEvent``:
            # event name ``error`` (NOT ``response.failed`` — that one requires
            # a fully-constructed ``Response`` object with id/created_at/output/usage,
            # which is overkill for an upstream failure where we have nothing to emit).
            # Fields: type='error', code, message, param, sequence_number (flat shape).
            err_payload = {
                'type': 'error',
                'code': 'api_error',
                'message': repr(exc),
                'param': None,
                # No frames have gone out (we failed before stream_responses_payload
                # ran), so this is the first and only event — sequence_number=1.
                'sequence_number': 1,
            }
            error_event = f'event: error\ndata: {json.dumps(err_payload)}\n\n'.encode('utf-8')
            try:
                await response.write(error_event)
            except ConnectionResetError:
                pass
        if not client_disconnected:
            await response.write_eof()
        return response

    # ---- Gemini routes ----------------------------------------------------

    async def _handle_gemini_generate(self, request: web.Request) -> web.StreamResponse:
        """Handle Gemini generateContent / streamGenerateContent requests.

        Routes:
            POST /gemini/v1beta/models/{model}:generateContent
            POST /gemini/v1beta/models/{model}:streamGenerateContent
            POST /gemini/models/{model}:generateContent
            POST /gemini/models/{model}:streamGenerateContent
        """
        logger.debug(
            f'bridge: POST {request.path} from {request.remote} '
            f'auth={request.headers.get("Authorization") or request.headers.get("x-api-key") or request.headers.get("x-goog-api-key")!r}'
        )
        session = await self._auth_check_openai(request)
        if isinstance(session, web.Response):
            return session

        body = await request.json()
        path = request.path
        model_name = extract_model_from_path(path)
        # Inject model name into body for downstream use
        body['model'] = model_name

        chat_messages = gemini_request_to_messages(body)
        tool_infos = gemini_tools_to_tool_infos(body.get('tools') or [])
        tool_choice = gemini_tool_choice(body.get('toolConfig') or body.get('tool_config'))
        gen_config = build_gemini_generate_config(body)

        streaming = is_streaming_path(path)
        if streaming:
            return await self._respond_streaming_gemini(
                request, session, body, chat_messages, tool_infos, tool_choice, gen_config
            )
        return await self._respond_json_gemini(session, body, chat_messages, tool_infos, tool_choice, gen_config)

    async def _respond_json_gemini(
        self,
        session: TrialSession,
        body: Dict[str, Any],
        chat_messages: list,
        tool_infos: list,
        tool_choice,
        gen_config: 'GenerateConfig',
    ) -> web.StreamResponse:
        started = time.monotonic()
        try:
            output = await session.model.generate_async(
                input=chat_messages,
                tools=tool_infos or None,
                tool_choice=tool_choice,
                config=gen_config,
            )
        except Exception as exc:
            _handle_upstream_failure(session, exc, mode='json', latency_ms=(time.monotonic() - started) * 1000)
            return web.json_response(
                {
                    'error': {
                        'code': 502,
                        'message': repr(exc),
                        'status': 'UNAVAILABLE',
                    },
                },
                status=502,
            )

        latency_ms = (time.monotonic() - started) * 1000
        if output.error:
            session.recorder.record_model_output_failure(mode='json', message=output.error, latency_ms=latency_ms)
            return web.json_response(
                {
                    'error': {
                        'code': 502,
                        'message': output.error,
                        'status': 'UNAVAILABLE',
                    },
                },
                status=502,
            )
        session.recorder.record_gemini_turn(body, output, latency_ms=latency_ms)
        _log_turn(session, output, latency_ms, mode='json')
        return web.json_response(model_output_to_gemini_response(output, request_model=body.get('model')))

    async def _respond_streaming_gemini(
        self,
        request: web.Request,
        session: TrialSession,
        body: Dict[str, Any],
        chat_messages: list,
        tool_infos: list,
        tool_choice,
        gen_config: 'GenerateConfig',
    ) -> web.StreamResponse:
        """Emit Gemini SSE stream from a non-streaming model completion."""
        response = await self._prepare_sse_response(request)

        started = time.monotonic()
        generate_task = asyncio.create_task(
            session.model.generate_async(
                input=chat_messages,
                tools=tool_infos or None,
                tool_choice=tool_choice,
                config=gen_config,
            )
        )
        failure_handled = False
        client_disconnected = False
        try:
            async for chunk in stream_gemini_response(generate_task, request_model=body.get('model')):
                try:
                    await response.write(chunk)
                except ConnectionResetError:
                    client_disconnected = True
                    break
            if not client_disconnected:
                output = await generate_task
                latency_ms = (time.monotonic() - started) * 1000
                session.recorder.record_gemini_turn(body, output, latency_ms=latency_ms)
                _log_turn(session, output, latency_ms, mode='stream')
        except Exception as exc:
            failure_handled = True
            _handle_upstream_failure(session, exc, mode='stream', latency_ms=(time.monotonic() - started) * 1000)
            error_data = json.dumps({'error': {'code': 502, 'message': repr(exc), 'status': 'UNAVAILABLE'}})
            try:
                await response.write(f'data: {error_data}\n\n'.encode('utf-8'))
            except ConnectionResetError:
                pass
        finally:
            await _finish_generation_task(generate_task, failure_handled=failure_handled or client_disconnected)
        if not client_disconnected:
            await response.write_eof()
        return response

    async def _respond_json(
        self,
        session: TrialSession,
        body: Dict[str, Any],
        chat_messages: list,
        tool_infos: list,
        gen_config: 'GenerateConfig',
    ) -> web.StreamResponse:
        started = time.monotonic()
        try:
            output = await session.model.generate_async(
                input=chat_messages,
                tools=tool_infos or None,
                config=gen_config,
            )
        except Exception as exc:  # pragma: no cover - upstream-dependent
            _handle_upstream_failure(session, exc, mode='json', latency_ms=(time.monotonic() - started) * 1000)
            return web.json_response(
                {
                    'type': 'error',
                    'error': {
                        'type': 'api_error',
                        'message': repr(exc),
                    },
                },
                status=502,
            )

        latency_ms = (time.monotonic() - started) * 1000
        if output.error:
            session.recorder.record_model_output_failure(mode='json', message=output.error, latency_ms=latency_ms)
            return web.json_response(
                {
                    'type': 'error',
                    'error': {
                        'type': 'api_error',
                        'message': output.error,
                    },
                },
                status=502,
            )
        session.recorder.record_anthropic_turn(body, output, latency_ms=latency_ms)
        _log_turn(session, output, latency_ms, mode='json')
        return web.json_response(model_output_to_anthropic_response(output, request_model=body.get('model')))

    async def _respond_streaming(
        self,
        request: web.Request,
        session: TrialSession,
        body: Dict[str, Any],
        chat_messages: list,
        tool_infos: list,
        gen_config: 'GenerateConfig',
    ) -> web.StreamResponse:
        """Synthesize Anthropic SSE events from a non-streaming completion.

        The underlying ``Model.generate_async`` call is started as a task so
        the synthesizer can emit ``ping`` events while it runs, then slice
        the final ``ModelOutput`` into ``content_block_*`` events.
        """
        response = await self._prepare_sse_response(request)

        started = time.monotonic()
        generate_task = asyncio.create_task(
            session.model.generate_async(
                input=chat_messages,
                tools=tool_infos or None,
                config=gen_config,
            )
        )
        failure_handled = False
        client_disconnected = False
        try:
            async for chunk in stream_anthropic_response(generate_task, request_model=body.get('model')):
                try:
                    await response.write(chunk)
                except ConnectionResetError:
                    client_disconnected = True
                    break
            if not client_disconnected:
                # Recorder needs the resolved output; awaiting the task is a no-op
                # because the streamer already drained it.
                output = await generate_task
                latency_ms = (time.monotonic() - started) * 1000
                session.recorder.record_anthropic_turn(body, output, latency_ms=latency_ms)
                _log_turn(session, output, latency_ms, mode='stream')
        except Exception as exc:  # pragma: no cover - upstream-dependent
            failure_handled = True
            _handle_upstream_failure(session, exc, mode='stream', latency_ms=(time.monotonic() - started) * 1000)
            error_payload = {
                'type': 'error',
                'error': {
                    'type': 'api_error',
                    'message': repr(exc),
                },
            }
            error_event = f'event: error\ndata: {json.dumps(error_payload)}\n\n'.encode('utf-8')
            try:
                await response.write(error_event)
            except ConnectionResetError:
                pass
        finally:
            await _finish_generation_task(generate_task, failure_handled=failure_handled or client_disconnected)
        if not client_disconnected:
            await response.write_eof()
        return response

    async def _auth_check_openai(self, request: web.Request) -> 'TrialSession | web.Response':
        """Look up the trial session; return a 401 :class:`web.Response` with
        the **OpenAI-shape error body** if auth fails. Caller short-circuits
        on the response variant.

        Used by both ``/openai/v1/chat/completions`` and ``/openai/v1/responses``
        — they share the same 401 shape. The anthropic route has its own
        401 shape (``{type:'error', error:{type:'authentication_error', ...}}``)
        and does not use this helper.
        """
        try:
            return await self._lookup_session(request)
        except _BridgeAuthError as exc:
            logger.debug(f'bridge: auth failed — {exc}')
            return web.json_response(
                {
                    'error': {
                        'type': 'invalid_request_error',
                        'code': 'invalid_api_key',
                        'message': str(exc),
                    },
                },
                status=401,
            )

    @staticmethod
    async def _prepare_sse_response(request: web.Request) -> web.StreamResponse:
        """Allocate and ``prepare()`` an SSE :class:`web.StreamResponse` with the
        standard text/event-stream headers. Shared by all three streaming paths."""
        response = web.StreamResponse(
            status=200,
            headers={
                'Content-Type': 'text/event-stream; charset=utf-8',
                'Cache-Control': 'no-cache',
                'Connection': 'keep-alive',
            },
        )
        await response.prepare(request)
        return response

    async def _lookup_session(self, request: web.Request) -> TrialSession:
        token = _extract_bearer_token(request)
        if not token or not token.startswith(_TRIAL_TOKEN_PREFIX):
            raise _BridgeAuthError(f'missing or malformed bridge token (expected {_TRIAL_TOKEN_PREFIX}<id>)')
        trial_id = token[len(_TRIAL_TOKEN_PREFIX) :]
        async with self._sessions_lock:
            session = self._sessions.get(trial_id)
        if session is None:
            raise _BridgeAuthError(f'unknown trial_id {trial_id!r}')
        return session


class _BridgeAuthError(Exception):
    pass


#: Exception class names treated as "upstream business error" (rate
#: limit, auth, model-side failure). Matched by class name so we don't
#: take a hard dependency on the ``anthropic`` package at import time.
_UPSTREAM_BUSINESS_ERRORS = frozenset(
    {
        'APIError',
        'APIStatusError',
        'APIConnectionError',
        'APITimeoutError',
        'RateLimitError',
        'AuthenticationError',
        'PermissionDeniedError',
        'NotFoundError',
        'BadRequestError',
        'UnprocessableEntityError',
        'InternalServerError',
    }
)


def _log_upstream_failure(session: 'TrialSession', exc: BaseException, *, mode: str) -> None:
    """Log an upstream LLM call failure at the right severity.

    Anthropic / OpenAI ``APIError`` subclasses raised by the model layer
    are "business as usual" — the agent client (claude-code, codex, ...)
    receives the error event and retries on its own. Bridge is just a
    faithful conduit; tracebacks of these errors are noise that hides
    real bridge bugs. We surface them as ``WARNING`` with a one-line
    message instead.

    Anything else (TypeError, attribute errors, unexpected internals)
    keeps the full ``logger.exception`` traceback because it likely
    points at a real bridge-side bug.
    """
    cls_name = type(exc).__name__
    tag = f'bridge[{session.framework}/{session.trial_id[:8]}]'
    if cls_name in _UPSTREAM_BUSINESS_ERRORS:
        # Compact one-liner: class + first 200 chars of the message.
        logger.warning(f'{tag} upstream {mode} {cls_name}: {str(exc)[:200]}')
        return
    logger.exception(f'{tag} {mode} generate failed')


def _handle_upstream_failure(
    session: 'TrialSession',
    exc: BaseException,
    *,
    mode: str,
    latency_ms: float,
) -> None:
    """Log an upstream failure *and* record it on the trace.

    Downgrading routine upstream errors to a one-line WARNING (see
    :func:`_log_upstream_failure`) keeps the eval log readable, but the log is
    not the artifact anyone analyses afterwards: ``AgentTrace`` is. Recording
    only the turns that succeeded leaves every retried attempt invisible, which
    is what the native :class:`AgentLoop` already avoids by emitting
    ``EventType.ERROR`` for its own failure modes.
    """
    _log_upstream_failure(session, exc, mode=mode)
    session.recorder.record_turn_failure(mode=mode, exc=exc, latency_ms=latency_ms)


def _log_turn(session: 'TrialSession', output, latency_ms: float, *, mode: str) -> None:
    """Emit a one-line INFO heartbeat per upstream LLM turn.

    Without this, a 5–10 min agent run looks indistinguishable from a
    hang in the main eval log. One line per ``model_generate`` round
    trip gives operators ``step / latency / tokens / stop_reason`` at a
    glance and lets them tell ``stuck on network`` from ``running fine``.
    """
    usage = getattr(output, 'usage', None)
    in_tok = getattr(usage, 'input_tokens', 0) if usage else 0
    out_tok = getattr(usage, 'output_tokens', 0) if usage else 0
    logger.info(
        f'bridge[{session.framework}/{session.trial_id[:8]}] '
        f'step={session.recorder.current_step} {mode} '
        f'latency={latency_ms / 1000:.2f}s '
        f'tokens={in_tok}+{out_tok} '
        f'stop={getattr(output, "stop_reason", None)!r}'
    )


def _extract_bearer_token(request: web.Request) -> Optional[str]:
    # claude-code sends ANTHROPIC_AUTH_TOKEN as ``Authorization: Bearer <token>``
    # plus an ``x-api-key`` mirror for compatibility.  Accept either.
    # Gemini SDK sends the API key via ``x-goog-api-key`` header.
    auth = request.headers.get('Authorization') or request.headers.get('authorization')
    if auth and auth.lower().startswith('bearer '):
        return auth.split(None, 1)[1].strip()
    xkey = request.headers.get('x-api-key') or request.headers.get('X-Api-Key')
    if xkey:
        return xkey.strip()
    # Gemini JS SDK uses x-goog-api-key for API-key auth.
    goog_key = request.headers.get('x-goog-api-key')
    if goog_key:
        return goog_key.strip()
    return None


def _build_generate_config(body: Dict[str, Any]) -> GenerateConfig:
    """Translate Anthropic generation params into ``GenerateConfig``.

    Forces ``stream=True`` upstream regardless of the client's choice:
    claude-code sends ``max_tokens=32000`` which trips the SDK's
    ``Streaming is required ...`` guard otherwise. The client-facing
    response shape is decided independently from ``body.get('stream')``.
    """
    kwargs: Dict[str, Any] = {'stream': True}
    if 'max_tokens' in body:
        kwargs['max_tokens'] = body['max_tokens']
    if 'temperature' in body:
        kwargs['temperature'] = body['temperature']
    if 'top_p' in body:
        kwargs['top_p'] = body['top_p']
    if 'stop_sequences' in body and body['stop_sequences']:
        kwargs['stop_seqs'] = list(body['stop_sequences'])
    cache_control = body.get('cache_control')
    if isinstance(cache_control, dict):
        kwargs['anthropic_cache_control'] = cache_control
        kwargs['anthropic_cache_strategy'] = 'recent_messages'
    return GenerateConfig(**kwargs)


def _build_openai_generate_config(body: Dict[str, Any]) -> GenerateConfig:
    """Translate OpenAI chat-completion generation params into ``GenerateConfig``.

    Forces ``stream=True`` upstream (same as the anthropic path) so the
    synthesizer drives a uniform pipeline; the client-facing response shape
    is decided independently from ``body.get('stream')``.
    """
    kwargs: Dict[str, Any] = {'stream': True}
    if 'max_tokens' in body:
        kwargs['max_tokens'] = body['max_tokens']
    if 'max_completion_tokens' in body and 'max_tokens' not in body:
        kwargs['max_tokens'] = body['max_completion_tokens']
    # Cap max_tokens to prevent upstream rejection (e.g. DashScope caps at 32768).
    # Agent CLIs like Hermes may request large values derived from context_length.
    if 'max_tokens' in kwargs and kwargs['max_tokens'] is not None:
        kwargs['max_tokens'] = min(kwargs['max_tokens'], _MAX_OPENAI_MAX_TOKENS_CAP)
    if 'temperature' in body:
        kwargs['temperature'] = body['temperature']
    if 'top_p' in body:
        kwargs['top_p'] = body['top_p']
    if 'seed' in body:
        kwargs['seed'] = body['seed']
    if 'parallel_tool_calls' in body:
        kwargs['parallel_tool_calls'] = bool(body['parallel_tool_calls'])
    for key, parser in (
        ('frequency_penalty', _OPENAI_PENALTY_TYPE),
        ('presence_penalty', _OPENAI_PENALTY_TYPE),
        ('logit_bias', _OPENAI_LOGIT_BIAS_TYPE),
    ):
        value = body.get(key)
        if value is None:
            continue
        try:
            kwargs[key] = parser.validate_python(value)
        except ValidationError:
            logger.warning(f'bridge: ignoring malformed {key}')
    response_format = body.get('response_format')
    if isinstance(response_format, dict) and response_format.get('type') == 'json_schema':
        schema_format = response_format.get('json_schema')
        if not isinstance(schema_format, dict):
            schema_format = {}
        try:
            kwargs['response_schema'] = ResponseSchema(
                name=schema_format.get('name') or None,
                json_schema=RawResponseSchema.model_validate(schema_format.get('schema')),
                description=schema_format.get('description'),
                strict=schema_format.get('strict'),
            )
        except ValidationError:
            logger.warning('bridge: ignoring malformed response_format')
    elif isinstance(response_format, dict) and response_format.get('type') not in (None, 'text', 'json_object'):
        logger.warning(f'bridge: unsupported response_format type {response_format.get("type")!r} - dropping')
    stop = body.get('stop')
    if stop:
        kwargs['stop_seqs'] = [stop] if isinstance(stop, str) else list(stop)
    return GenerateConfig(**kwargs)


def _build_responses_generate_config(body: Dict[str, Any]) -> GenerateConfig:
    """Translate OpenAI Responses generation params into ``GenerateConfig``.

    Field name differences vs chat completions:
    * ``max_output_tokens`` (Responses) ↔ ``max_tokens`` (chat)
    * ``text.format`` (Responses, flat) ↔ ``response_format.json_schema`` (chat)
    * ``reasoning`` (e.g. ``{effort: 'high'}``) — Responses-only, currently
      log-warned and dropped (no downstream backend wired up).

    Forces ``stream=True`` upstream so the pre-resolve synthesizer drives
    a uniform pipeline regardless of ``body.get('stream')``.
    """
    kwargs: Dict[str, Any] = {'stream': True}
    if 'max_output_tokens' in body:
        kwargs['max_tokens'] = body['max_output_tokens']
    elif 'max_tokens' in body:
        kwargs['max_tokens'] = body['max_tokens']
    if 'temperature' in body:
        kwargs['temperature'] = body['temperature']
    if 'top_p' in body:
        kwargs['top_p'] = body['top_p']
    if 'parallel_tool_calls' in body:
        kwargs['parallel_tool_calls'] = bool(body['parallel_tool_calls'])
    text = body.get('text')
    text_format = text.get('format') if isinstance(text, dict) else None
    if isinstance(text_format, dict) and text_format.get('type') == 'json_schema':
        try:
            kwargs['response_schema'] = ResponseSchema(
                name=text_format.get('name') or None,
                json_schema=RawResponseSchema.model_validate(text_format.get('schema')),
                description=text_format.get('description'),
                strict=text_format.get('strict'),
            )
        except ValidationError:
            logger.warning('bridge: ignoring malformed text.format')
    elif isinstance(text_format, dict) and text_format.get('type') not in (None, 'text', 'json_object'):
        logger.warning(f'bridge: unsupported text.format type {text_format.get("type")!r} - dropping')
    if body.get('reasoning') is not None:
        logger.warning(
            f'bridge: /openai/v1/responses received reasoning={body["reasoning"]!r}; '
            f'PR2 does not forward Responses reasoning controls yet — dropping'
        )
    return GenerateConfig(**kwargs)


__all__ = ['ModelProxyServer', 'TrialSession']
