"""Exercise text custom tools across the Responses endpoint, model and transcript."""

import json
from collections.abc import Iterator
from unittest.mock import patch

import aiohttp
import pytest
from openai import AsyncOpenAI

from evalscope.agent.external.bridge import ModelProxyServer
from evalscope.api.agent import EventType
from evalscope.api.messages import ChatMessageAssistant
from evalscope.api.model import ChatCompletionChoice, GenerateConfig, Model, ModelOutput
from evalscope.api.tool import ToolCall, ToolFunction
from evalscope.models.mockllm import MockLLM
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner


@pytest.fixture(autouse=True)
def _release_bridge_loop() -> Iterator[None]:
    yield
    AsyncioLoopRunner.shutdown_for_thread()


def _model_call(arguments: dict, *, name: str = 'render') -> ToolCall:
    return ToolCall(id=f'call_{name}', type='function', function=ToolFunction(name=name, arguments=arguments))


def _output(*calls: ToolCall) -> ModelOutput:
    message = ChatMessageAssistant(content='', tool_calls=list(calls))
    return ModelOutput(model='mock', choices=[ChatCompletionChoice(message=message, stop_reason='tool_calls')])


@pytest.mark.parametrize('stream', [False, True])
def test_sdk_custom_tool_replay(stream: bool) -> None:
    """An SDK client can send the returned item back with a matching result."""
    pytest.importorskip('openai.types.responses.response_custom_tool_call')
    text = '  বাংলা\n{"key": "value"}\t\n'
    first = _output(_model_call({'input': text}))
    api = MockLLM(model_name='mock', custom_outputs=[first, ModelOutput.from_content('mock', 'done')])

    async def _go() -> None:
        proxy = await ModelProxyServer.get_or_start()
        model = Model(api=api, config=GenerateConfig())
        async with proxy.trial_session(model=model, framework='mock') as session:
            async with AsyncOpenAI(
                base_url=f'{proxy.base_url}/openai/v1', api_key=session.token, max_retries=0, timeout=10
            ) as client:
                request = {
                    'model': 'mock',
                    'input': [{'role': 'user', 'content': 'render this'}],
                    'tools': [{'type': 'custom', 'name': 'render'}, {'type': 'function', 'name': 'other'}],
                    'tool_choice': {'type': 'custom', 'name': 'render'},
                }
                response = await client.responses.create(**request, stream=stream)
                if stream:
                    events = [event async for event in response]
                    assert events[-1].type == 'response.completed'
                    response = events[-1].response
                    deltas = [e.delta for e in events if e.type == 'response.custom_tool_call_input.delta']
                    assert ''.join(deltas) == text

                (item,) = response.output
                assert item.type == 'custom_tool_call'
                assert (item.call_id, item.name, item.input) == ('call_render', 'render', text)
                result = {'type': 'custom_tool_call_output', 'call_id': item.call_id, 'output': 'rendered'}
                reply = await client.responses.create(
                    model='mock', input=[*request['input'], item.model_dump(exclude_none=True), result]
                )
                assert reply.output_text == 'done'

            transcript = session.recorder.messages()
            assert [message.role for message in transcript] == ['user', 'assistant', 'tool', 'assistant']
            assert transcript[1].tool_calls[0].type == 'custom'
            assert transcript[2].tool_call_id == item.call_id
            events = session.recorder.snapshot().events
            assert [(e.step, e.payload['id']) for e in events if e.type == EventType.TOOL_RESULT] == [(1, item.call_id)]

    with patch.object(api, 'generate', wraps=api.generate) as generate:
        AsyncioLoopRunner.run(_go())
    original, replay = generate.call_args_list
    assert [tool.name for tool in original.kwargs['tools']] == ['render']
    assert original.kwargs['tool_choice'] == ToolFunction(name='render', arguments={})
    _, assistant, tool = replay.kwargs['input']
    (call,) = assistant.tool_calls
    assert (call.type, call.function.arguments) == ('custom', {'input': text})
    assert (tool.tool_call_id, tool.text) == (call.id, 'rendered')
    assert first.message.tool_calls[0].type == 'function'


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('arguments', [{}, {'input': ['private text']}, {'input': 'ok', 'extra': 'private text'}])
def test_invalid_custom_call_does_not_record_partial_turn(stream: bool, arguments: dict) -> None:
    """Reject a malformed second call before a valid first call can escape."""
    bad = _output(_model_call({}, name='other'), _model_call(arguments))
    api = MockLLM(model_name='mock', custom_outputs=[bad, ModelOutput.from_content('mock', 'retried')])

    async def _go() -> None:
        proxy = await ModelProxyServer.get_or_start()
        model = Model(api=api, config=GenerateConfig())
        async with proxy.trial_session(model=model, framework='mock') as session:
            url = f'{proxy.base_url}/openai/v1/responses'
            body = {
                'model': 'mock',
                'input': 'try',
                'tools': [{'type': 'custom', 'name': 'render'}, {'type': 'function', 'name': 'other'}],
                'stream': stream,
            }
            async with aiohttp.ClientSession(headers={'Authorization': f'Bearer {session.token}'}) as client:
                async with client.post(url, json=body) as resp:
                    data = await resp.text()
                    assert 'private text' not in data
                    if stream:
                        (frame,) = [json.loads(line[6:]) for line in data.splitlines() if line.startswith('data: ')]
                        assert frame['type'] == 'error'
                    else:
                        assert resp.status == 502
                        assert json.loads(data)['error']['type'] == 'api_error'

                assert not session.recorder.messages()
                events = session.recorder.snapshot().events
                assert [e.type for e in events] == [EventType.ERROR]
                assert 'private text' not in str(events[0].payload)
                async with client.post(url, json={**body, 'stream': False}) as resp:
                    assert resp.status == 200
                    assert (await resp.json())['output'][0]['content'][0]['text'] == 'retried'
                assert [(e.type, e.step) for e in session.recorder.snapshot().events] == [
                    (EventType.ERROR, 0),
                    (EventType.MODEL_GENERATE, 0),
                ]

    AsyncioLoopRunner.run(_go())
