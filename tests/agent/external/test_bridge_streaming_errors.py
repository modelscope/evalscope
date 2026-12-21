import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from evalscope.agent.external.bridge import ModelProxyServer
from evalscope.agent.external.bridge.trace_recorder import BridgeTraceRecorder
from evalscope.api.agent.trace import EventType
from evalscope.api.model import GenerateConfig, ModelOutput


def _fake_session(model: Any) -> SimpleNamespace:
    return SimpleNamespace(
        model=model,
        framework='test',
        trial_id='test-trial',
        recorder=BridgeTraceRecorder(trial_id='test-trial', framework='test'),
    )


async def _invoke_streaming_handler(
    proxy: ModelProxyServer,
    session: Any,
    protocol: str,
) -> Any:
    body = {'model': 'test-model'}
    config = GenerateConfig()
    if protocol == 'openai':
        return await proxy._respond_streaming_openai(
            None, session, body, [], [], None, config, include_usage=False
        )
    if protocol == 'anthropic':
        return await proxy._respond_streaming(None, session, body, [], [], config)
    if protocol == 'gemini':
        return await proxy._respond_streaming_gemini(None, session, body, [], [], None, config)
    if protocol == 'responses':
        return await proxy._respond_streaming_responses(None, session, body, [], [], None, config)
    raise AssertionError(f'Unknown protocol: {protocol}')


def _parse_responses_events(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.split('\n\n'):
        lines = [line for line in block.strip().splitlines() if line]
        if len(lines) < 2 or not lines[0].startswith('event: '):
            continue
        event_name = lines[0][len('event: ') :]
        data_line = next((line for line in lines if line.startswith('data: ')), None)
        if data_line is not None:
            events.append((event_name, json.loads(data_line[len('data: ') :])))
    return events


@pytest.mark.parametrize('protocol', ['openai', 'anthropic', 'gemini', 'responses'])
@pytest.mark.parametrize('with_choices', [False, True], ids=['no-choices', 'with-choices'])
@pytest.mark.parametrize('retry_stop_reason', ['stop', 'model_length', 'content_filter'])
def test_streaming_output_error_records_single_error_and_allows_retry(
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
    with_choices: bool,
    retry_stop_reason: str,
) -> None:
    class FakeResponse:

        def __init__(self) -> None:
            self.chunks: list[bytes] = []
            self.eof = False

        async def write(self, chunk: bytes) -> None:
            self.chunks.append(chunk)

        async def write_eof(self) -> None:
            self.eof = True

    responses: list[FakeResponse] = []

    async def prepare_response(request: Any) -> FakeResponse:
        resp = FakeResponse()
        responses.append(resp)
        return resp

    async def run() -> None:
        failed = (
            ModelOutput.from_content(model='test-model', content='discard this answer', error='upstream rejected')
            if with_choices
            else ModelOutput(model='test-model', error='upstream rejected')
        )
        succeeded = ModelOutput.from_content(model='test-model', content='recovered', stop_reason=retry_stop_reason)
        model = AsyncMock()
        model.generate_async.side_effect = [failed, succeeded]

        proxy = ModelProxyServer('127.0.0.1', None, asyncio.get_running_loop())
        session = _fake_session(model)

        # 1. Failed turn returning ModelOutput(error=...).
        await _invoke_streaming_handler(proxy, session, protocol)
        fail_resp = responses[0]
        fail_raw = b''.join(fail_resp.chunks).decode('utf-8')
        assert fail_resp.eof
        assert 'upstream rejected' in fail_raw
        assert 'IndexError' not in fail_raw
        assert 'discard this answer' not in fail_raw
        assert fail_raw.count('upstream rejected') == 1

        if protocol == 'openai':
            assert len(fail_resp.chunks) == 3
            assert fail_raw.count('data: [DONE]') == 1
            assert fail_raw.endswith('data: [DONE]\n\n')
            err_frame = json.loads(fail_resp.chunks[1].decode('utf-8')[len('data: ') :])
            assert err_frame['error'] == {'type': 'api_error', 'message': 'upstream rejected'}
        elif protocol == 'anthropic':
            assert len(fail_resp.chunks) == 2
            assert fail_raw.count('event: error\n') == 1
            assert fail_resp.chunks[1].startswith(b'event: error\n')
        elif protocol == 'gemini':
            assert len(fail_resp.chunks) == 1
            err_frame = json.loads(fail_resp.chunks[0].decode('utf-8')[len('data: ') :])
            assert err_frame['error']['message'] == 'upstream rejected'
        else:
            events = _parse_responses_events(fail_raw)
            assert len(events) == 1
            event_name, payload = events[0]
            assert event_name == 'error'
            assert payload['type'] == 'error'
            assert payload['code'] == 'api_error'
            assert 'upstream rejected' in payload['message']
            assert payload['sequence_number'] == 1
            assert 'response.completed' not in fail_raw
            assert '[DONE]' not in fail_raw

        trace = session.recorder.snapshot()
        assert session.recorder.current_step == -1
        assert session.recorder.messages() == []
        assert [(event.type, event.step) for event in trace.events] == [(EventType.ERROR, 0)]
        assert trace.events[0].payload['source'] == 'upstream'
        assert 'upstream rejected' in trace.events[0].payload['message']

        # 2. Immediate retry succeeding with error=None.
        await _invoke_streaming_handler(proxy, session, protocol)
        ok_resp = responses[1]
        ok_raw = b''.join(ok_resp.chunks).decode('utf-8')
        assert ok_resp.eof
        assert 'recovered' in ok_raw

        if protocol == 'openai':
            expected_finish = {'stop': 'stop', 'model_length': 'length', 'content_filter': 'content_filter'}[
                retry_stop_reason
            ]
            assert f'"finish_reason": "{expected_finish}"' in ok_raw
            assert ok_raw.endswith('data: [DONE]\n\n')
        elif protocol == 'anthropic':
            expected_stop = {'stop': 'end_turn', 'model_length': 'max_tokens', 'content_filter': 'end_turn'}[
                retry_stop_reason
            ]
            assert f'"stop_reason": "{expected_stop}"' in ok_raw
            assert 'event: message_stop\n' in ok_raw
        elif protocol == 'gemini':
            expected_reason = {'stop': 'STOP', 'model_length': 'MAX_TOKENS', 'content_filter': 'SAFETY'}[
                retry_stop_reason
            ]
            assert f'"finishReason": "{expected_reason}"' in ok_raw
        else:
            assert 'event: response.completed\n' in ok_raw

        trace = session.recorder.snapshot()
        assert session.recorder.current_step == 0
        assert len(session.recorder.messages()) == 1
        assert [(event.type, event.step) for event in trace.events] == [
            (EventType.ERROR, 0),
            (EventType.MODEL_GENERATE, 0),
        ]
        assert trace.events[1].payload['stop_reason'] == retry_stop_reason

        current_task = asyncio.current_task()
        assert all(task is current_task or task.done() for task in asyncio.all_tasks())

    monkeypatch.setattr(ModelProxyServer, '_prepare_sse_response', staticmethod(prepare_response))
    asyncio.run(run())


@pytest.mark.parametrize('protocol', ['openai', 'anthropic', 'gemini', 'responses'])
@pytest.mark.parametrize('with_choices', [False, True], ids=['no-choices', 'with-choices'])
def test_streaming_output_error_disconnect_still_records_error(
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
    with_choices: bool,
) -> None:
    disconnect_frame = 2 if protocol in ('openai', 'anthropic') else 1

    class DisconnectingResponse:

        def __init__(self) -> None:
            self.chunks: list[bytes] = []

        async def write(self, chunk: bytes) -> None:
            self.chunks.append(chunk)
            if len(self.chunks) == disconnect_frame:
                raise ConnectionResetError

        async def write_eof(self) -> None:
            return None

    async def prepare_response(request: Any) -> DisconnectingResponse:
        return DisconnectingResponse()

    async def run() -> None:
        failed = (
            ModelOutput.from_content(model='test-model', content='discard this answer', error='upstream rejected')
            if with_choices
            else ModelOutput(model='test-model', error='upstream rejected')
        )
        model = AsyncMock()
        model.generate_async.return_value = failed

        proxy = ModelProxyServer('127.0.0.1', None, asyncio.get_running_loop())
        session = _fake_session(model)

        await _invoke_streaming_handler(proxy, session, protocol)

        trace = session.recorder.snapshot()
        assert session.recorder.current_step == -1
        assert session.recorder.messages() == []
        assert [(event.type, event.step) for event in trace.events] == [(EventType.ERROR, 0)]
        assert trace.events[0].payload['source'] == 'upstream'
        assert 'upstream rejected' in trace.events[0].payload['message']

        current_task = asyncio.current_task()
        assert all(task is current_task or task.done() for task in asyncio.all_tasks())

    monkeypatch.setattr(ModelProxyServer, '_prepare_sse_response', staticmethod(prepare_response))
    asyncio.run(run())


@pytest.mark.parametrize('protocol', ['openai', 'anthropic', 'gemini', 'responses'])
def test_streaming_empty_string_error_is_treated_as_success(
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
) -> None:
    class FakeResponse:

        def __init__(self) -> None:
            self.chunks: list[bytes] = []
            self.eof = False

        async def write(self, chunk: bytes) -> None:
            self.chunks.append(chunk)

        async def write_eof(self) -> None:
            self.eof = True

    response = FakeResponse()

    async def prepare_response(request: Any) -> FakeResponse:
        return response

    async def run() -> None:
        output = ModelOutput.from_content(model='test-model', content='still ok', error='')
        model = AsyncMock()
        model.generate_async.return_value = output

        proxy = ModelProxyServer('127.0.0.1', None, asyncio.get_running_loop())
        session = _fake_session(model)

        await _invoke_streaming_handler(proxy, session, protocol)

        raw = b''.join(response.chunks).decode('utf-8')
        assert response.eof
        assert 'still ok' in raw
        trace = session.recorder.snapshot()
        assert session.recorder.current_step == 0
        assert [(event.type, event.step) for event in trace.events] == [(EventType.MODEL_GENERATE, 0)]

    monkeypatch.setattr(ModelProxyServer, '_prepare_sse_response', staticmethod(prepare_response))
    asyncio.run(run())
