import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import aiohttp
import pytest

from evalscope.agent.external.bridge import ModelProxyServer
from evalscope.api.agent.trace import EventType
from evalscope.api.model import ModelOutput


def _stream_request(protocol: str, model_name: str) -> tuple[str, dict[str, Any]]:
    if protocol == 'gemini':
        return (
            f'/gemini/v1beta/models/{model_name}:streamGenerateContent',
            {'contents': [{'role': 'user', 'parts': [{'text': 'hello'}]}]},
        )
    if protocol == 'responses':
        return (
            '/openai/v1/responses',
            {'model': model_name, 'input': 'hello', 'stream': True},
        )
    if protocol == 'anthropic':
        return (
            '/anthropic/v1/messages',
            {'model': model_name, 'messages': [{'role': 'user', 'content': 'hello'}], 'stream': True},
        )
    return (
        '/openai/v1/chat/completions',
        {'model': model_name, 'messages': [{'role': 'user', 'content': 'hello'}], 'stream': True},
    )


def _parse_sse_frames(raw: str) -> list[tuple[str | None, str]]:
    frames: list[tuple[str | None, str]] = []
    for block in raw.split('\n\n'):
        lines = [line for line in block.strip().splitlines() if line]
        if not lines:
            continue
        event_name: str | None = None
        data_lines: list[str] = []
        for line in lines:
            if line.startswith('event:'):
                event_name = line[len('event:') :].strip()
            elif line.startswith('data:'):
                data_lines.append(line[len('data:') :].strip())
        if data_lines:
            frames.append((event_name, '\n'.join(data_lines)))
    return frames


def _assert_error_stream(protocol: str, raw: str, expected_message: str) -> None:
    assert 'discard this answer' not in raw
    assert 'IndexError' not in raw
    frames = _parse_sse_frames(raw)

    if protocol == 'openai':
        done_frames = [data for _, data in frames if data == '[DONE]']
        assert len(done_frames) == 1
        payloads = [json.loads(data) for _, data in frames if data != '[DONE]']
        error_payloads = [payload for payload in payloads if 'error' in payload]
        assert len(error_payloads) == 1
        assert error_payloads[0]['error']['type'] == 'api_error'
        assert expected_message in error_payloads[0]['error']['message']
    elif protocol == 'responses':
        assert '[DONE]' not in raw
        assert 'response.completed' not in raw
        assert len(frames) == 1
        event_name, data = frames[0]
        payload = json.loads(data)
        assert event_name == 'error'
        assert payload['type'] == 'error'
        assert payload['code'] == 'api_error'
        assert expected_message in payload['message']
        assert payload['param'] is None
        assert payload['sequence_number'] == 1
    elif protocol == 'anthropic':
        error_frames = [(event_name, json.loads(data)) for event_name, data in frames if event_name == 'error']
        assert len(error_frames) == 1
        _, payload = error_frames[0]
        assert payload['type'] == 'error'
        assert payload['error']['type'] == 'api_error'
        assert expected_message in payload['error']['message']
        assert not any(event_name in ('content_block_delta', 'message_delta') for event_name, _ in frames)
    else:
        assert len(frames) == 1
        _, data = frames[0]
        payload = json.loads(data)
        assert payload['error']['code'] == 502
        assert payload['error']['status'] == 'UNAVAILABLE'
        assert expected_message in payload['error']['message']


@pytest.mark.parametrize('protocol', ['openai', 'responses', 'anthropic', 'gemini'])
@pytest.mark.parametrize('with_choices', [False, True], ids=['empty-choices', 'with-choices'])
def test_streaming_output_error_keeps_failed_turn_out_of_trace(protocol: str, with_choices: bool) -> None:
    error_text = 'upstream rejected the response'
    failed = (
        ModelOutput.from_content('test-model', 'discard this answer', error=error_text)
        if with_choices
        else ModelOutput(model='test-model', error=error_text)
    )
    succeeded = ModelOutput.from_content('test-model', 'retry answer')
    model = SimpleNamespace(name='test-model', generate_async=AsyncMock(side_effect=[failed, succeeded]))

    async def run() -> None:
        proxy = await ModelProxyServer.get_or_start()
        try:
            async with proxy.trial_session(model=model, framework='test') as session, aiohttp.ClientSession() as client:
                path, body = _stream_request(protocol, model.name)
                headers = {'Authorization': f'Bearer {session.token}'}

                async with client.post(proxy.base_url + path, headers=headers, json=body) as response:
                    assert response.status == 200
                    raw = await response.text()

                _assert_error_stream(protocol, raw, error_text)

                trace = session.recorder.snapshot()
                assert session.recorder.current_step == -1
                assert session.recorder.messages() == []
                assert [(event.type, event.step) for event in trace.events] == [(EventType.ERROR, 0)]
                assert trace.events[0].payload['mode'] == 'stream'
                assert trace.events[0].payload['error'] == 'RuntimeError'
                assert error_text in trace.events[0].payload['message']

                async with client.post(proxy.base_url + path, headers=headers, json=body) as response:
                    assert response.status == 200
                    retry_raw = await response.text()

                assert 'retry answer' in retry_raw
                trace = session.recorder.snapshot()
                assert session.recorder.current_step == 0
                assert [(event.type, event.step) for event in trace.events] == [
                    (EventType.ERROR, 0),
                    (EventType.MODEL_GENERATE, 0),
                ]
                messages = session.recorder.messages()
                assert [msg.role for msg in messages] == ['user', 'assistant']
                assert messages[-1].text == 'retry answer'
        finally:
            await proxy.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize('protocol', ['openai', 'responses', 'anthropic', 'gemini'])
def test_streaming_empty_string_output_error_is_rejected(protocol: str) -> None:
    failed = ModelOutput.from_content('test-model', 'discard this answer', error='')
    model = SimpleNamespace(name='test-model', generate_async=AsyncMock(return_value=failed))

    async def run() -> None:
        proxy = await ModelProxyServer.get_or_start()
        try:
            async with proxy.trial_session(model=model, framework='test') as session, aiohttp.ClientSession() as client:
                path, body = _stream_request(protocol, model.name)
                headers = {'Authorization': f'Bearer {session.token}'}

                async with client.post(proxy.base_url + path, headers=headers, json=body) as response:
                    assert response.status == 200
                    raw = await response.text()

                _assert_error_stream(protocol, raw, 'RuntimeError')

                trace = session.recorder.snapshot()
                assert session.recorder.current_step == -1
                assert session.recorder.messages() == []
                assert [(event.type, event.step) for event in trace.events] == [(EventType.ERROR, 0)]
                assert trace.events[0].payload['mode'] == 'stream'
                assert trace.events[0].payload['error'] == 'RuntimeError'
        finally:
            await proxy.shutdown()

    asyncio.run(run())
