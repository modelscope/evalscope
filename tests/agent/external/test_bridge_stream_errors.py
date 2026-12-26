"""Streaming ``ModelOutput.error`` handling across all four bridge protocols."""

import asyncio
import json
from typing import Any, List
from unittest.mock import AsyncMock

import pytest

from evalscope.agent.external.bridge import ModelProxyServer, sse_anthropic, sse_gemini, sse_openai
from evalscope.api.agent.trace import EventType
from evalscope.api.model import GenerateConfig, ModelOutput
from evalscope.api.tool import ToolCall, ToolFunction

from .test_bridge_lifecycle import _fake_session


class _FakeSSEResponse:
    """In-memory stand-in for ``aiohttp.web.StreamResponse``."""

    def __init__(self, *, disconnect_on_write_index: int | None = None) -> None:
        self.chunks: List[bytes] = []
        self.eof: bool = False
        self._disconnect_on_write_index = disconnect_on_write_index
        self._write_calls = 0
        self._disconnected = False

    async def write(self, chunk: bytes) -> None:
        call_index = self._write_calls
        self._write_calls += 1
        if self._disconnect_on_write_index is not None and call_index >= self._disconnect_on_write_index:
            self._disconnected = True
            raise ConnectionResetError
        self.chunks.append(chunk)

    async def write_eof(self) -> None:
        if self._disconnected:
            raise AssertionError('write_eof() must not be called after a write disconnect')
        self.eof = True


def _parse_sse_data_payloads(raw: str) -> List[Any]:
    payloads: List[Any] = []
    for line in raw.splitlines():
        if not line.startswith('data: '):
            continue
        data = line[len('data: ') :]
        if data == '[DONE]':
            continue
        payloads.append(json.loads(data))
    return payloads


@pytest.mark.parametrize(
    'handler_name,protocol',
    [
        ('_respond_streaming', 'anthropic'),
        ('_respond_streaming_openai', 'openai'),
        ('_respond_streaming_responses', 'responses'),
        ('_respond_streaming_gemini', 'gemini'),
    ],
)
@pytest.mark.parametrize('with_choices', [False, True])
@pytest.mark.parametrize('error_text', ['upstream rejected the response', ''])
def test_stream_output_error_keeps_failed_turn_out_of_trace(
    monkeypatch: pytest.MonkeyPatch,
    handler_name: str,
    protocol: str,
    with_choices: bool,
    error_text: str,
) -> None:
    """A streaming ``ModelOutput`` with ``error`` must emit a protocol error frame and record ERROR."""

    async def run() -> None:
        failed = (
            ModelOutput.from_content('test-model', 'discard this answer', error=error_text)
            if with_choices
            else ModelOutput(model='test-model', error=error_text)
        )
        succeeded = ModelOutput.from_content('test-model', 'retry')
        model = AsyncMock()
        model.generate_async.side_effect = [failed, succeeded]
        proxy = ModelProxyServer('127.0.0.1', None, asyncio.get_running_loop())
        session = _fake_session(model)
        handler = getattr(proxy, handler_name)

        responses: List[_FakeSSEResponse] = []

        async def prepare_response(request: Any) -> _FakeSSEResponse:
            del request
            resp = _FakeSSEResponse()
            responses.append(resp)
            return resp

        monkeypatch.setattr(ModelProxyServer, '_prepare_sse_response', staticmethod(prepare_response))

        async def invoke() -> None:
            body = {'model': 'test-model', 'stream': True}
            config = GenerateConfig()
            if protocol == 'anthropic':
                await handler(None, session, body, [], [], config)
            elif protocol == 'openai':
                await handler(None, session, body, [], [], None, config, include_usage=False)
            else:
                await handler(None, session, body, [], [], None, config)

        # 1. Failed streaming attempt.
        await invoke()
        first_raw = b''.join(responses[0].chunks).decode('utf-8')
        assert responses[0].eof is True
        assert 'discard this answer' not in first_raw
        if error_text:
            assert error_text in first_raw

        payloads = _parse_sse_data_payloads(first_raw)
        assert payloads
        last_payload = payloads[-1]

        if protocol == 'anthropic':
            assert 'event: error\n' in first_raw
            assert 'event: message_stop' not in first_raw
            assert last_payload['type'] == 'error'
            assert last_payload['error']['type'] == 'api_error'
        elif protocol == 'openai':
            assert first_raw.endswith('data: [DONE]\n\n')
            assert last_payload['error']['type'] == 'api_error'
        elif protocol == 'responses':
            assert 'event: error\n' in first_raw
            assert 'response.completed' not in first_raw
            assert last_payload['type'] == 'error'
            assert last_payload['code'] == 'api_error'
            assert last_payload['sequence_number'] == 1
        elif protocol == 'gemini':
            assert last_payload['error']['code'] == 502
            assert last_payload['error']['status'] == 'UNAVAILABLE'
            assert 'candidates' not in last_payload

        trace = session.recorder.snapshot()
        assert session.recorder.current_step == -1
        assert session.recorder.messages() == []
        assert [(event.type, event.step) for event in trace.events] == [(EventType.ERROR, 0)]
        assert trace.events[0].payload['source'] == 'upstream'
        assert trace.events[0].payload['mode'] == 'stream'
        assert trace.events[0].payload['error'] == 'RuntimeError'

        # 2. Client retries and succeeds on the same step.
        await invoke()
        second_raw = b''.join(responses[1].chunks).decode('utf-8')
        assert responses[1].eof is True
        assert 'retry' in second_raw

        trace = session.recorder.snapshot()
        assert session.recorder.current_step == 0
        assert len(session.recorder.messages()) == 1
        assert [(event.type, event.step) for event in trace.events] == [
            (EventType.ERROR, 0),
            (EventType.MODEL_GENERATE, 0),
        ]

        current_task = asyncio.current_task()
        assert all(task is current_task or task.done() for task in asyncio.all_tasks())

    asyncio.run(run())


def test_stream_parse_error_takes_precedence_over_output_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Malformed tool arguments must still raise ``_ToolCallParseError`` even when ``output.error`` is set."""

    async def run() -> None:
        bad_call = ToolCall(
            id='call-1',
            function=ToolFunction(name='bash', arguments={}),
            parse_error='raw secret arguments leaked',
        )
        failed = ModelOutput.from_content('test-model', 'discard')
        failed.choices[0].message.tool_calls = [bad_call]
        failed.error = 'provider error'

        model = AsyncMock()
        model.generate_async.return_value = failed
        proxy = ModelProxyServer('127.0.0.1', None, asyncio.get_running_loop())
        session = _fake_session(model)
        resp = _FakeSSEResponse()

        async def prepare_response(request: Any) -> _FakeSSEResponse:
            del request
            return resp

        monkeypatch.setattr(ModelProxyServer, '_prepare_sse_response', staticmethod(prepare_response))

        await proxy._respond_streaming_responses(
            None, session, {'model': 'test-model', 'stream': True}, [], [], None, GenerateConfig()
        )
        raw = b''.join(resp.chunks).decode('utf-8')
        assert 'raw secret arguments leaked' not in raw
        assert 'Failed to parse model tool call arguments' in raw
        trace = session.recorder.snapshot()
        assert [(event.type, event.step) for event in trace.events] == [(EventType.ERROR, 0)]
        assert trace.events[0].payload['error'] == '_ToolCallParseError'

    asyncio.run(run())


@pytest.mark.parametrize('protocol', ['openai', 'anthropic', 'gemini'])
def test_direct_stream_synthesizers_treat_empty_string_error_as_error(protocol: str) -> None:
    """Direct synthesizer callers must reject ``ModelOutput(error='')`` instead of emitting choices."""

    async def run() -> bytes:
        failed = ModelOutput.from_content('test-model', 'discard this answer', error='')
        task = asyncio.create_task(asyncio.sleep(0, result=failed))
        if protocol == 'openai':
            stream = sse_openai.stream_openai_response(task, request_model='test-model')
        elif protocol == 'anthropic':
            stream = sse_anthropic.stream_anthropic_response(task, request_model='test-model')
        else:
            stream = sse_gemini.stream_gemini_response(task, request_model='test-model')
        return b''.join([chunk async for chunk in stream])

    raw = asyncio.run(run()).decode('utf-8')
    assert 'discard this answer' not in raw
    assert '"error"' in raw


@pytest.mark.parametrize(
    'handler_name,protocol,disconnect_index',
    [
        ('_respond_streaming', 'anthropic', 1),
        ('_respond_streaming_openai', 'openai', 1),
        ('_respond_streaming_responses', 'responses', 0),
        ('_respond_streaming_gemini', 'gemini', 0),
    ],
)
def test_stream_disconnect_on_error_frame_skips_eof_and_keeps_trace_error(
    monkeypatch: pytest.MonkeyPatch,
    handler_name: str,
    protocol: str,
    disconnect_index: int,
) -> None:
    """Disconnecting while writing the SSE error frame must skip ``write_eof()`` and keep the ERROR event."""

    async def run() -> None:
        failed = ModelOutput(model='test-model', error='upstream error')
        model = AsyncMock()
        model.generate_async.return_value = failed
        proxy = ModelProxyServer('127.0.0.1', None, asyncio.get_running_loop())
        session = _fake_session(model)
        resp = _FakeSSEResponse(disconnect_on_write_index=disconnect_index)

        async def prepare_response(request: Any) -> _FakeSSEResponse:
            del request
            return resp

        monkeypatch.setattr(ModelProxyServer, '_prepare_sse_response', staticmethod(prepare_response))

        handler = getattr(proxy, handler_name)
        body = {'model': 'test-model', 'stream': True}
        config = GenerateConfig()
        if protocol == 'anthropic':
            await handler(None, session, body, [], [], config)
        elif protocol == 'openai':
            await handler(None, session, body, [], [], None, config, include_usage=False)
        else:
            await handler(None, session, body, [], [], None, config)

        assert model.generate_async.await_count == 1
        assert resp.eof is False
        trace = session.recorder.snapshot()
        assert [(event.type, event.step) for event in trace.events] == [(EventType.ERROR, 0)]
        current_task = asyncio.current_task()
        assert all(task is current_task or task.done() for task in asyncio.all_tasks())

    asyncio.run(run())


@pytest.mark.parametrize(
    'handler_name,protocol',
    [
        ('_respond_streaming', 'anthropic'),
        ('_respond_streaming_openai', 'openai'),
        ('_respond_streaming_gemini', 'gemini'),
    ],
)
def test_stream_cancellation_racing_with_output_error_preserves_cancelled_error(
    monkeypatch: pytest.MonkeyPatch,
    handler_name: str,
    protocol: str,
) -> None:
    """Handler cancellation racing with an errored ``generate_task`` must not replace ``CancelledError``."""

    async def run() -> None:
        release_generation = asyncio.Event()
        handler_task_holder: List[asyncio.Task[Any]] = []

        class RacingErrorModel:

            async def generate_async(self, **kwargs: Any) -> ModelOutput:
                del kwargs
                await release_generation.wait()
                asyncio.get_running_loop().call_soon(handler_task_holder[0].cancel)
                return ModelOutput(model='test-model', error='upstream error')

        proxy = ModelProxyServer('127.0.0.1', None, asyncio.get_running_loop())
        session = _fake_session(RacingErrorModel())
        resp = _FakeSSEResponse()

        async def prepare_response(request: Any) -> _FakeSSEResponse:
            del request
            return resp

        monkeypatch.setattr(ModelProxyServer, '_prepare_sse_response', staticmethod(prepare_response))

        handler = getattr(proxy, handler_name)
        body = {'model': 'test-model', 'stream': True}
        config = GenerateConfig()

        async def call_handler() -> None:
            if protocol == 'anthropic':
                await handler(None, session, body, [], [], config)
            elif protocol == 'openai':
                await handler(None, session, body, [], [], None, config, include_usage=False)
            else:
                await handler(None, session, body, [], [], None, config)

        task = asyncio.create_task(call_handler())
        handler_task_holder.append(task)
        await asyncio.sleep(0)
        release_generation.set()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert task.cancelled() is True
        current_task = asyncio.current_task()
        assert all(t is current_task or t.done() for t in asyncio.all_tasks())

    asyncio.run(run())
