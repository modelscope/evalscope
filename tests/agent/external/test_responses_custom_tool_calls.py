"""Plain-text custom tools through the Responses translator, SSE synthesizer and recorder.

The model layer only knows functions, so a text ``custom`` tool is advertised as
a function with one string ``input`` and its calls are turned back into
``custom_tool_call`` items using the declarations of the same request.
"""

import asyncio
import json
from typing import Any, Dict, List, Optional, Tuple

import pytest

from evalscope.agent.external.bridge.sse_responses import stream_responses_payload
from evalscope.agent.external.bridge.trace_recorder import BridgeTraceRecorder
from evalscope.agent.external.bridge.translate_responses import (
    model_output_to_responses_payload,
    responses_request_to_messages,
    responses_tool_choice,
    responses_tools_to_tool_infos,
    restore_custom_tool_calls,
)
from evalscope.api.agent import EventType
from evalscope.api.messages import ChatMessageAssistant
from evalscope.api.model import ModelOutput
from evalscope.api.model.model_output import ChatCompletionChoice
from evalscope.api.tool import ToolCall, ToolFunction

VERBATIM_TEXT = '  বাংলা\n{"a":"b"}\n'
GRAMMAR_FORMAT = {'type': 'grammar', 'syntax': 'regex', 'definition': '[a-z]+'}
RENDER_TEXT = {'type': 'custom', 'name': 'render_text', 'description': 'Render text.'}
LOOKUP = {
    'type': 'function',
    'name': 'lookup',
    'description': 'Look up.',
    'parameters': {'type': 'object', 'properties': {'input': {'type': 'string'}}, 'required': ['input']},
}


def _call(call_id: str, name: str, text: str, call_type: Optional[str] = None) -> ToolCall:
    return ToolCall(id=call_id, function=ToolFunction(name=name, arguments={'input': text}), type=call_type)


def _output(message: ChatMessageAssistant) -> ModelOutput:
    return ModelOutput(model='mock', choices=[ChatCompletionChoice(message=message, stop_reason='tool_calls')])


def _drain(payload: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    async def _collect() -> List[bytes]:
        return [chunk async for chunk in stream_responses_payload(payload)]

    frames: List[Tuple[str, Dict[str, Any]]] = []
    for chunk in asyncio.run(_collect()):
        event_line, data_line = chunk.decode('utf-8').rstrip('\n').split('\n')
        frames.append((event_line.removeprefix('event: '), json.loads(data_line.removeprefix('data: '))))
    return frames


def test_only_plain_text_custom_tools_are_advertised() -> None:
    infos = responses_tools_to_tool_infos(
        [
            LOOKUP,
            RENDER_TEXT,
            {'type': 'custom', 'name': 'explicit_text', 'format': {'type': 'text'}},
            {'type': 'custom', 'name': 'constrained', 'format': GRAMMAR_FORMAT},
            {'type': 'custom', 'name': 'future_format', 'format': {'type': 'unheard_of'}},
            {'type': 'custom', 'name': 'ambiguous'},
            {'type': 'custom', 'name': 'ambiguous', 'format': GRAMMAR_FORMAT},
            {'type': 'custom', 'name': 'deferred', 'defer_loading': True},
            {'type': 'custom', 'name': 'async_only', 'async': True},
            {'type': 'custom', 'name': 'program_only', 'allowed_callers': ['programmatic']},
            {'type': 'web_search'},
        ]
    )

    assert [(info.name, info.description) for info in infos] == [
        ('lookup', 'Look up.'),
        ('render_text', 'Render text.'),
        ('explicit_text', ''),
    ]
    for info in infos[1:]:
        assert info.parameters.model_dump(exclude_none=True) == {
            'type': 'object',
            'properties': {'input': {'type': 'string'}},
            'required': ['input'],
            'additionalProperties': False,
        }


def test_name_declared_as_function_and_custom_stays_a_function() -> None:
    tools = [{'type': 'custom', 'name': 'lookup'}, LOOKUP]
    output = _output(ChatMessageAssistant(content='', tool_calls=[_call('call_1', 'lookup', 'x')]))

    assert [info.description for info in responses_tools_to_tool_infos(tools)] == ['Look up.']
    payload = model_output_to_responses_payload(restore_custom_tool_calls(output, tools))
    assert payload['output'][0]['type'] == 'function_call'


@pytest.mark.parametrize(
    ('raw', 'expected'),
    [
        ({'type': 'custom', 'name': 'render_text'}, ToolFunction(name='render_text', arguments={})),
        ({'type': 'custom', 'name': 'constrained'}, None),
        ({'type': 'custom', 'name': 'undeclared'}, None),
        ({'type': 'custom'}, None),
        ('required', 'any'),
    ],
)
def test_tool_choice(raw: Any, expected: Any) -> None:
    tools = [LOOKUP, RENDER_TEXT, {'type': 'custom', 'name': 'constrained', 'format': GRAMMAR_FORMAT}]
    assert responses_tool_choice(raw, tools) == expected


@pytest.mark.parametrize('text', [VERBATIM_TEXT, '{"input": "not a wrapper"}', ''])
def test_replayed_custom_call_renders_back_verbatim_without_a_declaration(text: str) -> None:
    item = {'type': 'custom_tool_call', 'call_id': 'call_A', 'name': 'render_text', 'input': text}
    message = responses_request_to_messages({'input': [item]})[0]
    assert isinstance(message, ChatMessageAssistant)

    rendered = model_output_to_responses_payload(_output(message))['output'][0]

    assert rendered.pop('id').startswith('ctc_')
    assert rendered == item  # No status or arguments.


def test_mixed_calls_use_request_declarations_only() -> None:
    message = ChatMessageAssistant(
        content='',
        tool_calls=[
            _call('call_A', 'render_text', VERBATIM_TEXT),
            _call('call_B', 'lookup', VERBATIM_TEXT, 'function'),
        ],
    )
    output = _output(message)
    before = output.model_dump()
    body = {'input': 'go', 'tools': [RENDER_TEXT, LOOKUP]}

    restored = restore_custom_tool_calls(output, body['tools'])
    custom_item, function_item = model_output_to_responses_payload(restored)['output']
    assert (custom_item['type'], custom_item['call_id'], custom_item['input']) == (
        'custom_tool_call',
        'call_A',
        VERBATIM_TEXT,
    )
    assert (function_item['type'], function_item['call_id']) == ('function_call', 'call_B')
    assert function_item['id'].startswith('fc_')
    assert function_item['status'] == 'completed'
    assert json.loads(function_item['arguments']) == {'input': VERBATIM_TEXT}

    recorder = BridgeTraceRecorder(trial_id='t', framework='mock')
    recorder.record_responses_turn(body, restored)
    recorded = recorder.messages()[-1]
    assert isinstance(recorded, ChatMessageAssistant)
    assert [tc.type for tc in recorded.tool_calls or []] == ['custom', 'function']
    assert [ev.payload for ev in recorder.snapshot().events if ev.type == EventType.TOOL_CALL] == [
        {'name': 'render_text', 'arguments': {'input': VERBATIM_TEXT}, 'id': 'call_A'},
        {'name': 'lookup', 'arguments': {'input': VERBATIM_TEXT}, 'id': 'call_B'},
    ]

    chat_recorder = BridgeTraceRecorder(trial_id='chat', framework='mock')
    chat_recorder.record_openai_turn({'messages': []}, restored)
    assert [tc.type for tc in chat_recorder.messages()[-1].tool_calls] == ['function', 'function']

    # The provider output is untouched, so a request without the declaration sees plain functions.
    assert output.model_dump() == before
    undeclared = model_output_to_responses_payload(restore_custom_tool_calls(output, [LOOKUP]))
    assert [item['type'] for item in undeclared['output']] == ['function_call', 'function_call']


@pytest.mark.parametrize(
    ('text', 'expected_deltas'),
    [
        (VERBATIM_TEXT * 5, 2),
        ('', 1),
    ],
)
def test_custom_call_stream_events(text: str, expected_deltas: int) -> None:
    message = ChatMessageAssistant(
        content='',
        tool_calls=[_call('call_B', 'lookup', 'x', 'function'), _call('call_A', 'render_text', text, 'custom')],
    )
    payload = model_output_to_responses_payload(_output(message))
    item = payload['output'][1]

    frames = _drain(payload)

    assert [data['sequence_number'] for _, data in frames] == list(range(1, len(frames) + 1))
    assert [event for event, _ in frames] == [
        'response.created',
        'response.in_progress',
        'response.output_item.added',
        'response.function_call_arguments.delta',
        'response.function_call_arguments.done',
        'response.output_item.done',
        'response.output_item.added',
        *['response.custom_tool_call_input.delta'] * expected_deltas,
        'response.custom_tool_call_input.done',
        'response.output_item.done',
        'response.completed',
    ]
    added, *deltas, done, item_done = [data for _, data in frames[6:-1]]
    assert added['item'] == {**item, 'input': ''}
    assert ''.join(data['delta'] for data in deltas) == text
    assert done['input'] == text
    assert all((data['item_id'], data['output_index']) == (item['id'], 1) for data in [*deltas, done])
    assert item_done['item'] == item
    assert frames[-1][1]['response'] == payload
