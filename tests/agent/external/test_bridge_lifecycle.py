import asyncio
import gc
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import AsyncMock

import aiohttp
import pytest

from evalscope.agent.external.bridge import ModelProxyServer, sse_anthropic, sse_openai
from evalscope.agent.external.bridge.trace_recorder import BridgeTraceRecorder
from evalscope.api.agent.trace import EventType
from evalscope.api.model import GenerateConfig, ModelOutput
from evalscope.api.tool import parse_tool_call
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner


def _fake_session(model: Any) -> SimpleNamespace:
    """A stand-in for :class:`TrialSession` with a real recorder.

    ``TrialSession`` types ``recorder`` as a ``BridgeTraceRecorder``, so the
    handlers are entitled to use it on every path -- including the failure
    paths these tests drive.
    """
    return SimpleNamespace(
        model=model,
        framework='test',
        trial_id='test-trial',
        recorder=BridgeTraceRecorder(trial_id='test-trial', framework='test'),
    )


@pytest.fixture(autouse=True)
def _clear_bridge_runner() -> Iterator[None]:
    yield
    AsyncioLoopRunner.shutdown_for_thread()


def test_registry_uses_owner_loop_and_explicit_shutdown_clears_instance() -> None:
    async def run() -> None:
        owner_loop = asyncio.get_running_loop()
        proxy = await ModelProxyServer.get_or_start()

        assert ModelProxyServer._instances == {owner_loop: proxy}
        assert proxy._owner_loop is owner_loop

        await proxy.shutdown()
        assert ModelProxyServer._instances == {}

    asyncio.run(run())


def test_runner_shutdown_clears_bridge_instance() -> None:
    async def start() -> asyncio.AbstractEventLoop:
        owner_loop = asyncio.get_running_loop()
        proxy = await ModelProxyServer.get_or_start()
        assert ModelProxyServer._instances == {owner_loop: proxy}
        return owner_loop

    owner_loop = AsyncioLoopRunner.run(start())
    AsyncioLoopRunner.shutdown_for_thread()

    assert owner_loop.is_closed()
    assert ModelProxyServer._instances == {}


def test_shutdown_rejects_non_owner_loop() -> None:
    async def start() -> ModelProxyServer:
        return await ModelProxyServer.get_or_start()

    proxy = AsyncioLoopRunner.run(start())
    with pytest.raises(RuntimeError, match='owning event loop'):
        asyncio.run(proxy.shutdown())

    AsyncioLoopRunner.shutdown_for_thread()
    assert ModelProxyServer._instances == {}


def test_cancelled_start_waiter_does_not_orphan_shared_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    start_entered = asyncio.Event()
    release_start = asyncio.Event()

    async def slow_start(self: ModelProxyServer) -> None:
        start_entered.set()
        await release_start.wait()
        self._phase = type(self._phase).RUNNING

    async def run() -> None:
        owner_loop = asyncio.get_running_loop()
        first = asyncio.create_task(ModelProxyServer.get_or_start())
        second = asyncio.create_task(ModelProxyServer.get_or_start())
        await start_entered.wait()

        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        release_start.set()
        proxy = await second
        assert ModelProxyServer._instances == {owner_loop: proxy}
        assert await ModelProxyServer.get_or_start() is proxy

        await proxy.shutdown()

    monkeypatch.setattr(ModelProxyServer, '_start_server', slow_start)
    asyncio.run(run())


def test_start_failure_cleans_runner_and_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = SimpleNamespace(setup=AsyncMock(), cleanup=AsyncMock())

    class FailingSite:

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def start(self) -> None:
            raise OSError('bind failed')

    async def run() -> None:
        with pytest.raises(OSError, match='bind failed'):
            await ModelProxyServer.get_or_start()
        assert ModelProxyServer._instances == {}

    monkeypatch.setattr('evalscope.agent.external.bridge.server.web.AppRunner', lambda *args, **kwargs: runner)
    monkeypatch.setattr('evalscope.agent.external.bridge.server.web.TCPSite', FailingSite)
    asyncio.run(run())

    runner.cleanup.assert_awaited_once()


def test_get_or_start_waits_for_closing_instance_before_replacing_it() -> None:

    async def run() -> None:
        owner_loop = asyncio.get_running_loop()
        first = await ModelProxyServer.get_or_start()
        assert first._runner is not None

        cleanup_entered = asyncio.Event()
        release_cleanup = asyncio.Event()
        original_cleanup = first._runner.cleanup
        cleanup_calls = 0

        async def blocking_cleanup() -> None:
            nonlocal cleanup_calls
            cleanup_calls += 1
            cleanup_entered.set()
            await release_cleanup.wait()
            await original_cleanup()

        first._runner = SimpleNamespace(cleanup=blocking_cleanup)
        shutdown_task = asyncio.create_task(first.shutdown())
        await cleanup_entered.wait()
        second_shutdown_task = asyncio.create_task(first.shutdown())

        replacement_task = asyncio.create_task(ModelProxyServer.get_or_start())
        await asyncio.sleep(0)
        assert not replacement_task.done()
        assert not second_shutdown_task.done()
        assert ModelProxyServer._instances == {owner_loop: first}

        release_cleanup.set()
        await asyncio.gather(shutdown_task, second_shutdown_task)
        assert cleanup_calls == 1
        replacement = await replacement_task

        assert replacement is not first
        assert ModelProxyServer._instances == {owner_loop: replacement}
        await replacement.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize('protocol', ['openai', 'anthropic', 'gemini'])
def test_stream_disconnect_waits_for_generation_task(
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
) -> None:
    generation_started = asyncio.Event()
    generation_finished = asyncio.Event()

    class BlockingModel:

        async def generate_async(self, **kwargs: Any) -> None:
            generation_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                generation_finished.set()

    class FakeResponse:

        async def write(self, chunk: bytes) -> None:
            await asyncio.sleep(0)

        async def write_eof(self) -> None:
            return None

    async def prepare_response(request: Any) -> FakeResponse:
        return FakeResponse()

    async def run() -> None:
        owner_loop = asyncio.get_running_loop()
        proxy = ModelProxyServer('127.0.0.1', None, owner_loop)
        session = _fake_session(BlockingModel())
        body = {'model': 'test-model'}
        config = GenerateConfig()

        if protocol == 'openai':
            response_coro = proxy._respond_streaming_openai(
                None, session, body, [], [], None, config, include_usage=False
            )
        elif protocol == 'gemini':
            response_coro = proxy._respond_streaming_gemini(None, session, body, [], [], None, config)
        else:
            response_coro = proxy._respond_streaming(None, session, body, [], [], config)

        handler_task = asyncio.create_task(response_coro)
        await generation_started.wait()
        handler_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await handler_task

        assert handler_task.done()
        assert generation_finished.is_set()
        current_task = asyncio.current_task()
        assert all(task is current_task or task.done() for task in asyncio.all_tasks())

    monkeypatch.setattr(ModelProxyServer, '_prepare_sse_response', staticmethod(prepare_response))
    asyncio.run(run())


@pytest.mark.parametrize('protocol', ['openai', 'anthropic', 'gemini'])
def test_stream_disconnect_observes_already_failed_generation_task(
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
) -> None:
    unhandled_contexts: list[dict[str, Any]] = []

    class FailingModel:

        async def generate_async(self, **kwargs: Any) -> None:
            raise RuntimeError('generation failed')

    class DisconnectedResponse:

        async def write(self, chunk: bytes) -> None:
            await asyncio.sleep(0)
            raise ConnectionResetError

        async def write_eof(self) -> None:
            return None

    async def prepare_response(request: Any) -> DisconnectedResponse:
        return DisconnectedResponse()

    async def run() -> None:
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _loop, context: unhandled_contexts.append(context))
        proxy = ModelProxyServer('127.0.0.1', None, loop)
        session = _fake_session(FailingModel())

        body = {'model': 'test-model'}
        config = GenerateConfig()
        if protocol == 'openai':
            await proxy._respond_streaming_openai(
                None,
                session,
                body,
                [],
                [],
                None,
                config,
                include_usage=False,
            )
        elif protocol == 'gemini':
            await proxy._respond_streaming_gemini(None, session, body, [], [], None, config)
        else:
            await proxy._respond_streaming(None, session, body, [], [], config)
        gc.collect()
        await asyncio.sleep(0)

    monkeypatch.setattr(ModelProxyServer, '_prepare_sse_response', staticmethod(prepare_response))
    asyncio.run(run())

    assert unhandled_contexts == []


@pytest.mark.parametrize('stream', [False, True], ids=['json', 'sse'])
@pytest.mark.parametrize('protocol', ['openai', 'responses', 'anthropic', 'gemini'])
@pytest.mark.parametrize('upstream_error', [None, 'private details'])
def test_malformed_tool_arguments_fail_the_turn_before_any_call_is_sent(
    protocol: str, stream: bool, upstream_error: str | None
) -> None:
    valid = ModelOutput.for_tool_call('test-model', 'get_time', {}, content='')
    malformed = valid.model_copy(deep=True, update={'error': upstream_error})
    malformed.message.tool_calls.append(parse_tool_call('bad', 'get_weather', '{"city":"private'))
    model = SimpleNamespace(name='test-model', generate_async=AsyncMock(side_effect=[malformed, valid]))

    async def run() -> None:
        proxy = await ModelProxyServer.get_or_start()
        try:
            async with proxy.trial_session(model=model, framework='test') as session, aiohttp.ClientSession() as client:
                body: dict[str, Any] = {'model': model.name, 'stream': stream}
                if protocol == 'gemini':
                    method = 'streamGenerateContent' if stream else 'generateContent'
                    path = f'/gemini/v1beta/models/{model.name}:{method}'
                    body = {'contents': [{'role': 'user', 'parts': [{'text': 'test'}]}]}
                elif protocol == 'responses':
                    path = '/openai/v1/responses'
                    body['input'] = 'test'
                else:
                    path = '/anthropic/v1/messages' if protocol == 'anthropic' else '/openai/v1/chat/completions'
                    body['messages'] = [{'role': 'user', 'content': 'test'}]
                headers = {'Authorization': f'Bearer {session.token}'}
                async with client.post(proxy.base_url + path, headers=headers, json=body) as response:
                    text = await response.text()
                    assert response.status == (200 if stream else 502)
                    assert '"error"' in text
                    assert 'tool call arguments' in text
                    assert 'private' not in text
                    assert 'get_time' not in text and 'get_weather' not in text

                recorder = session.recorder
                (failure,) = recorder.snapshot().events
                assert failure.type == EventType.ERROR
                assert failure.step == 0 and recorder.current_step == -1
                assert failure.payload['mode'] == ('stream' if stream else 'json')
                assert 'private' not in failure.payload['message']
                assert not recorder.messages()

                # A retry with a genuine empty argument object must succeed on the same step.
                async with client.post(proxy.base_url + path, headers=headers, json=body) as response:
                    assert response.status == 200
                    assert 'get_time' in await response.text()
                assert recorder.current_step == 0
                assert [event.type for event in recorder.snapshot().events] == [
                    EventType.ERROR, EventType.MODEL_GENERATE, EventType.TOOL_CALL
                ]
        finally:
            await proxy.shutdown()

    asyncio.run(run())


def test_streaming_upstream_failure_returns_complete_error_response() -> None:

    class FailingModel:
        name = 'failing-model'

        async def generate_async(self, **kwargs: Any) -> None:
            raise RuntimeError('generation failed')

    async def run() -> None:
        proxy = await ModelProxyServer.get_or_start()
        try:
            async with proxy.trial_session(model=FailingModel(), framework='test') as session:
                async with aiohttp.ClientSession() as client:
                    async with client.post(
                        f'{proxy.base_url}/openai/v1/chat/completions',
                        headers={'Authorization': f'Bearer {session.token}'},
                        json={
                            'model': 'test-model',
                            'messages': [{
                                'role': 'user',
                                'content': 'test'
                            }],
                            'stream': True,
                        },
                    ) as response:
                        body = await response.text()

            assert response.status == 200
            assert 'generation failed' in body
            assert 'data: [DONE]' in body
        finally:
            await proxy.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize('protocol', ['openai', 'anthropic'])
@pytest.mark.parametrize('disconnect', [False, True], ids=['connected', 'disconnected'])
@pytest.mark.parametrize('after_heartbeat', [False, True], ids=['already-failed', 'while-waiting'])
def test_streaming_upstream_timeout_records_error(
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
    disconnect: bool,
    after_heartbeat: bool,
) -> None:
    sse_module = sse_openai if protocol == 'openai' else sse_anthropic
    ping_interval = sse_module.PING_INTERVAL_S
    release_generation = asyncio.Event()
    expected_frames = 3 if after_heartbeat else 2
    if after_heartbeat:
        monkeypatch.setattr(sse_module, 'PING_INTERVAL_S', 0)

    class TimingOutModel:

        async def generate_async(self, **kwargs: Any) -> None:
            if after_heartbeat:
                await release_generation.wait()
            raise TimeoutError('upstream timed out')

    class FakeResponse:

        def __init__(self) -> None:
            self.chunks: list[bytes] = []
            self.eof = False

        async def write(self, chunk: bytes) -> None:
            self.chunks.append(chunk)
            frame_number = len(self.chunks)
            if frame_number == 1:
                # Let the model start before the streamer waits on it.
                await asyncio.sleep(0)
            elif after_heartbeat and frame_number == 2:
                # Fail the model during the next wait, after one keep-alive was written.
                monkeypatch.setattr(sse_module, 'PING_INTERVAL_S', ping_interval)
                asyncio.get_running_loop().call_soon(release_generation.set)
            elif disconnect or frame_number == expected_frames + 2:
                # Disconnect on the error frame with the fix. The frame cap bounds repeated
                # heartbeats on main when testing a connected client.
                raise ConnectionResetError

        async def write_eof(self) -> None:
            self.eof = True

    response = FakeResponse()

    async def prepare_response(request: Any) -> FakeResponse:
        return response

    async def run() -> None:
        proxy = ModelProxyServer('127.0.0.1', None, asyncio.get_running_loop())
        session = _fake_session(TimingOutModel())
        body = {'model': 'test-model'}
        config = GenerateConfig()
        if protocol == 'openai':
            await proxy._respond_streaming_openai(
                None, session, body, [], [], None, config, include_usage=False
            )
        else:
            await proxy._respond_streaming(None, session, body, [], [], config)

        errors = [event for event in session.recorder.snapshot().events if event.type == EventType.ERROR]
        assert len(errors) == 1, f'Expected a trace error; SSE writes after the initial frame: {response.chunks[1:]!r}'
        assert errors[0].payload['source'] == 'upstream'
        assert errors[0].payload['error'] == 'TimeoutError'
        assert errors[0].payload['message'] == 'TimeoutError: upstream timed out'
        assert len(response.chunks) == expected_frames
        if after_heartbeat:
            heartbeat_marker = b'"delta": {}, "finish_reason": null' if protocol == 'openai' else b'event: ping'
            assert heartbeat_marker in response.chunks[1]
        error_chunk = response.chunks[-1]
        assert b'api_error' in error_chunk
        assert b'upstream timed out' in error_chunk
        if protocol == 'openai':
            assert error_chunk.endswith(b'data: [DONE]\n\n')
        else:
            assert error_chunk.startswith(b'event: error\n')
        if not disconnect:
            assert response.eof
        current_task = asyncio.current_task()
        assert all(task is current_task or task.done() for task in asyncio.all_tasks())

    monkeypatch.setattr(ModelProxyServer, '_prepare_sse_response', staticmethod(prepare_response))
    asyncio.run(run())


@pytest.mark.parametrize('protocol', ['openai', 'anthropic'])
def test_streaming_waits_for_slow_generation_with_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
) -> None:
    async def run() -> None:
        release_generation = asyncio.Event()

        async def generate() -> ModelOutput:
            await release_generation.wait()
            return ModelOutput.from_content(model='test-model', content='finished')

        task = asyncio.create_task(generate())
        if protocol == 'openai':
            monkeypatch.setattr(sse_openai, 'PING_INTERVAL_S', 0)
            stream = sse_openai.stream_openai_response(task)
            heartbeat_marker = b'"delta": {}, "finish_reason": null'
            end_marker = b'data: [DONE]'
        else:
            monkeypatch.setattr(sse_anthropic, 'PING_INTERVAL_S', 0)
            stream = sse_anthropic.stream_anthropic_response(task)
            heartbeat_marker = b'event: ping'
            end_marker = b'event: message_stop'

        await anext(stream)  # Initial role or message_start frame.
        assert heartbeat_marker in await asyncio.wait_for(anext(stream), timeout=1)
        assert not task.done()

        release_generation.set()
        await task
        remaining_frames = [chunk async for chunk in stream]
        assert all(heartbeat_marker not in chunk for chunk in remaining_frames)
        assert b'finished' in b''.join(remaining_frames)
        assert end_marker in remaining_frames[-1]

    asyncio.run(run())


def test_stream_write_disconnect_waits_for_generation_task(monkeypatch: pytest.MonkeyPatch) -> None:
    generation_finished = asyncio.Event()

    class BlockingModel:

        async def generate_async(self, **kwargs: Any) -> None:
            try:
                await asyncio.Event().wait()
            finally:
                generation_finished.set()

    class DisconnectedResponse:

        async def write(self, chunk: bytes) -> None:
            await asyncio.sleep(0)
            raise ConnectionResetError

        async def write_eof(self) -> None:
            return None

    async def prepare_response(request: Any) -> DisconnectedResponse:
        return DisconnectedResponse()

    async def run() -> None:
        proxy = ModelProxyServer('127.0.0.1', None, asyncio.get_running_loop())
        session = _fake_session(BlockingModel())
        await proxy._respond_streaming_openai(
            None,
            session,
            {'model': 'test-model'},
            [],
            [],
            None,
            GenerateConfig(),
            include_usage=False,
        )
        assert generation_finished.is_set()
        assert not [event for event in session.recorder.snapshot().events if event.type == EventType.ERROR]
        current_task = asyncio.current_task()
        assert all(task is current_task or task.done() for task in asyncio.all_tasks())

    monkeypatch.setattr(ModelProxyServer, '_prepare_sse_response', staticmethod(prepare_response))
    asyncio.run(run())


@pytest.mark.parametrize('protocol', ['openai', 'anthropic', 'gemini'])
def test_completed_stream_disconnect_does_not_record_upstream_failure(
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
) -> None:
    class SuccessfulModel:

        async def generate_async(self, **kwargs: Any) -> ModelOutput:
            return ModelOutput.from_content(model='test-model', content='done')

    class DisconnectedResponse:

        async def write(self, chunk: bytes) -> None:
            raise ConnectionResetError

        async def write_eof(self) -> None:
            return None

    async def prepare_response(request: Any) -> DisconnectedResponse:
        return DisconnectedResponse()

    async def run() -> None:
        proxy = ModelProxyServer('127.0.0.1', None, asyncio.get_running_loop())
        session = _fake_session(SuccessfulModel())
        if protocol == 'openai':
            await proxy._respond_streaming_openai(
                None, session, {'model': 'test-model'}, [], [], None, GenerateConfig(), include_usage=False
            )
        elif protocol == 'gemini':
            await proxy._respond_streaming_gemini(None, session, {'model': 'test-model'}, [], [], None, GenerateConfig())
        else:
            await proxy._respond_streaming(None, session, {'model': 'test-model'}, [], [], GenerateConfig())
        events = session.recorder.snapshot().events
        assert not [event for event in events if event.type == EventType.ERROR]

    monkeypatch.setattr(ModelProxyServer, '_prepare_sse_response', staticmethod(prepare_response))
    asyncio.run(run())


def test_responses_stream_disconnect_does_not_record_upstream_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class SuccessfulModel:

        async def generate_async(self, **kwargs: Any) -> ModelOutput:
            return ModelOutput.from_content(model='test-model', content='done')

    class DisconnectedResponse:

        async def write(self, chunk: bytes) -> None:
            raise ConnectionResetError

        async def write_eof(self) -> None:
            return None

    async def prepare_response(request: Any) -> DisconnectedResponse:
        return DisconnectedResponse()

    async def run() -> None:
        proxy = ModelProxyServer('127.0.0.1', None, asyncio.get_running_loop())
        session = _fake_session(SuccessfulModel())
        await proxy._respond_streaming_responses(
            None, session, {'model': 'test-model'}, [], [], None, GenerateConfig()
        )
        events = session.recorder.snapshot().events
        assert any(event.type == EventType.MODEL_GENERATE for event in events)
        assert not [event for event in events if event.type == EventType.ERROR]

    monkeypatch.setattr(ModelProxyServer, '_prepare_sse_response', staticmethod(prepare_response))
    asyncio.run(run())
