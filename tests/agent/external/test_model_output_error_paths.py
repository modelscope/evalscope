"""Non-streaming ``ModelOutput.error`` handling across all four bridge routes.

A returned error must take precedence over any choices: the JSON bridge
returns the protocol-specific 502 body, records exactly one ``ERROR`` event
without mutating turn state, and leaves ``error=None`` stop reasons unchanged.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest

from evalscope.agent.external.bridge import ModelProxyServer
from evalscope.api.agent.trace import EventType
from evalscope.api.messages import ChatMessageAssistant
from evalscope.api.model import ModelOutput
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner


@pytest.fixture(autouse=True)
def _release_bridge_loop():
    yield
    AsyncioLoopRunner.shutdown_for_thread()


_PROTOCOLS = ('openai', 'anthropic', 'gemini', 'responses')


def _request_spec(protocol: str) -> tuple[str, dict]:
    if protocol == 'openai':
        return (
            '/openai/v1/chat/completions',
            {'model': 'test-model', 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
    if protocol == 'anthropic':
        return (
            '/anthropic/v1/messages',
            {'model': 'test-model', 'max_tokens': 16, 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
    if protocol == 'gemini':
        return (
            '/gemini/v1beta/models/test-model:generateContent',
            {'contents': [{'role': 'user', 'parts': [{'text': 'hi'}]}]},
        )
    return (
        '/openai/v1/responses',
        {
            'model': 'test-model',
            'input': [{'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'hi'}]}],
        },
    )


def _error_body(protocol: str, message: str) -> dict:
    if protocol == 'anthropic':
        return {'type': 'error', 'error': {'type': 'api_error', 'message': message}}
    if protocol == 'gemini':
        return {'error': {'code': 502, 'message': message, 'status': 'UNAVAILABLE'}}
    return {'error': {'type': 'api_error', 'message': message}}


def _response_text(protocol: str, body: dict) -> str:
    if protocol == 'openai':
        return body['choices'][0]['message']['content']
    if protocol == 'anthropic':
        return body['content'][0]['text']
    if protocol == 'gemini':
        return body['candidates'][0]['content']['parts'][0]['text']
    return body['output'][0]['content'][0]['text']


async def _post(proxy: ModelProxyServer, session, protocol: str) -> tuple[int, object, str]:
    path, request_body = _request_spec(protocol)
    async with aiohttp.ClientSession() as client:
        async with client.post(
            f'{proxy.base_url}{path}',
            json=request_body,
            headers={'Authorization': f'Bearer {session.token}'},
        ) as response:
            raw = await response.text()
            try:
                body: object = json.loads(raw)
            except json.JSONDecodeError:
                body = raw
            return response.status, body, raw


@pytest.mark.parametrize('protocol', _PROTOCOLS)
@pytest.mark.parametrize('with_choices', [False, True])
def test_error_output_returns_protocol_502_and_records_one_error(protocol, with_choices):
    output = (
        ModelOutput.from_content('test-model', 'leaked text', error='bad request')
        if with_choices
        else ModelOutput(error='bad request')
    )

    async def _go():
        model = SimpleNamespace(name='test-model', generate_async=AsyncMock(side_effect=[output]))
        proxy = await ModelProxyServer.get_or_start()
        async with proxy.trial_session(model=model, framework='mock') as session:
            status, body, raw = await _post(proxy, session, protocol)
            return (
                status,
                body,
                raw,
                session.recorder.snapshot(),
                session.recorder.current_step,
                session.recorder.messages(),
                model,
            )

    status, body, raw, trace, current_step, messages, model = AsyncioLoopRunner.run(_go())

    assert status == 502
    assert body == _error_body(protocol, 'bad request')
    assert 'leaked text' not in raw
    assert [event.type for event in trace.events] == [EventType.ERROR]
    error = trace.events[0]
    assert error.step == 0
    assert error.latency_ms is not None
    assert error.payload == {
        'source': 'model_output',
        'mode': 'json',
        'error': 'ModelOutputError',
        'message': 'bad request',
    }
    assert current_step == -1
    assert messages == []
    assert trace.total_usage is None
    assert model.generate_async.await_count == 1


def test_long_error_message_is_preserved_in_body_and_truncated_in_trace():
    message = 'x' * 250

    async def _go():
        model = SimpleNamespace(
            name='test-model',
            generate_async=AsyncMock(side_effect=[ModelOutput(error=message)]),
        )
        proxy = await ModelProxyServer.get_or_start()
        async with proxy.trial_session(model=model, framework='mock') as session:
            status, body, _ = await _post(proxy, session, 'openai')
            return status, body, session.recorder.snapshot()

    status, body, trace = AsyncioLoopRunner.run(_go())

    assert status == 502
    assert body == _error_body('openai', message)
    assert trace.events[0].payload['message'] == message[:200]


@pytest.mark.parametrize('protocol', _PROTOCOLS)
def test_successful_retry_after_error_output_uses_same_step(protocol):
    async def _go():
        model = SimpleNamespace(
            name='test-model',
            generate_async=AsyncMock(
                side_effect=[
                    ModelOutput(error='bad request'),
                    ModelOutput.from_content('test-model', 'recovered'),
                ]
            ),
        )
        proxy = await ModelProxyServer.get_or_start()
        async with proxy.trial_session(model=model, framework='mock') as session:
            first = await _post(proxy, session, protocol)
            second = await _post(proxy, session, protocol)
            return (
                first,
                second,
                session.recorder.snapshot(),
                session.recorder.current_step,
                session.recorder.messages(),
                model,
            )

    (first_status, first_body, _), (second_status, second_body, _), trace, current_step, messages, model = (
        AsyncioLoopRunner.run(_go())
    )

    assert first_status == 502
    assert first_body == _error_body(protocol, 'bad request')
    assert second_status == 200
    assert _response_text(protocol, second_body) == 'recovered'
    assert [event.type for event in trace.events] == [EventType.ERROR, EventType.MODEL_GENERATE]
    assert [event.step for event in trace.events] == [0, 0]
    assert current_step == 0
    assert sum(isinstance(message, ChatMessageAssistant) for message in messages) == 1
    assert model.generate_async.await_count == 2


@pytest.mark.parametrize('protocol', _PROTOCOLS)
@pytest.mark.parametrize('stop_reason', ['model_length', 'content_filter'])
def test_error_none_stop_reasons_keep_existing_behavior(protocol, stop_reason):
    output = ModelOutput.from_content('test-model', 'answer', stop_reason=stop_reason)

    async def _go():
        model = SimpleNamespace(name='test-model', generate_async=AsyncMock(side_effect=[output]))
        proxy = await ModelProxyServer.get_or_start()
        async with proxy.trial_session(model=model, framework='mock') as session:
            status, body, _ = await _post(proxy, session, protocol)
            return status, body, session.recorder.snapshot(), session.recorder.current_step, session.recorder.messages()

    status, body, trace, current_step, messages = AsyncioLoopRunner.run(_go())

    assert status == 200
    assert _response_text(protocol, body) == 'answer'
    assert [event.type for event in trace.events] == [EventType.MODEL_GENERATE]
    assert trace.events[0].step == 0
    assert current_step == 0
    assert sum(isinstance(message, ChatMessageAssistant) for message in messages) == 1

    if protocol == 'openai':
        expected = {'model_length': 'length', 'content_filter': 'content_filter'}[stop_reason]
        assert body['choices'][0]['finish_reason'] == expected
    elif protocol == 'anthropic':
        expected = {'model_length': 'max_tokens', 'content_filter': 'end_turn'}[stop_reason]
        assert body['stop_reason'] == expected
    elif protocol == 'gemini':
        expected = {'model_length': 'MAX_TOKENS', 'content_filter': 'SAFETY'}[stop_reason]
        assert body['candidates'][0]['finishReason'] == expected
    else:
        assert body['status'] == 'completed'
