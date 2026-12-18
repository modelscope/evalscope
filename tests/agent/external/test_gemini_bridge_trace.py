"""Regression tests for Gemini bridge message translation and trace recording."""

from typing import Any

import pytest

from evalscope.agent.external.bridge.trace_recorder import BridgeTraceRecorder
from evalscope.agent.external.bridge.translate_gemini import gemini_request_to_messages
from evalscope.analysis.trace.reader import build_view
from evalscope.api.agent.trace import EventType
from evalscope.api.analysis import SampleRef, TraceView
from evalscope.api.evaluator import ReviewResult
from evalscope.api.messages import ChatMessageAssistant, ChatMessageSystem, ChatMessageTool, ChatMessageUser
from evalscope.api.metric import SampleScore, Score
from evalscope.api.model import ChatCompletionChoice, ModelOutput
from evalscope.api.tool import ToolCall, ToolFunction


def _make_output(text: str = '', tool_calls: list[ToolCall] | None = None) -> ModelOutput:
    return ModelOutput(
        model='mock-gemini',
        choices=[
            ChatCompletionChoice(
                message=ChatMessageAssistant(content=text, tool_calls=tool_calls),
                stop_reason='tool_calls' if tool_calls else 'stop',
            )
        ],
    )


def _build_trace_view(recorder: BridgeTraceRecorder) -> TraceView:
    review = ReviewResult(
        index=0,
        input={},
        target='',
        sample_score=SampleScore(score=Score(value={'acc': 1.0})),
        messages=recorder.messages(),
        agent_trace=recorder.snapshot(),
    )
    ref = SampleRef(run_dir='run', model='mock-gemini', benchmark='test', subset='default', index=0)
    return build_view(review, ref)


def test_gemini_multi_turn_pairs_tool_results_in_build_view() -> None:
    """Multi-turn Gemini tool results pair with recorded ToolCall IDs in messages, events, and build_view."""
    recorder = BridgeTraceRecorder(trial_id='gem-1', framework='gemini-cli', model_name='mock-gemini')
    call = ToolCall(id='call_1', function=ToolFunction(name='bash', arguments={'cmd': 'ls'}), type='function')

    turn1_body = {
        'systemInstruction': {'parts': [{'text': 'You are a shell agent.'}]},
        'contents': [{'role': 'user', 'parts': [{'text': 'List files'}]}],
    }
    recorder.record_gemini_turn(turn1_body, _make_output('', tool_calls=[call]))

    turn2_body = {
        'systemInstruction': {'parts': [{'text': 'You are a shell agent.'}]},
        'contents': [
            {'role': 'user', 'parts': [{'text': 'List files'}]},
            {'role': 'model', 'parts': [{'functionCall': {'name': 'bash', 'args': {'cmd': 'ls'}}}]},
            {
                'role': 'user',
                'parts': [{'functionResponse': {'name': 'bash', 'response': {'output': 'README.md', 'exit_code': 0}}}],
            },
        ],
    }
    recorder.record_gemini_turn(turn2_body, _make_output('Found README.md'))

    turn3_body = {
        'systemInstruction': {'parts': [{'text': 'You are a shell agent.'}]},
        'contents': [
            *turn2_body['contents'],
            {'role': 'model', 'parts': [{'text': 'Found README.md'}]},
            {'role': 'user', 'parts': [{'text': 'Thanks'}]},
        ],
    }
    recorder.record_gemini_turn(turn3_body, _make_output('You are welcome.'))

    msgs = recorder.messages()
    assert [m.role for m in msgs] == ['system', 'user', 'assistant', 'tool', 'assistant', 'assistant']
    tool_msg = msgs[3]
    assert isinstance(tool_msg, ChatMessageTool)
    assert tool_msg.tool_call_id == 'call_1'
    assert tool_msg.text == '{"output": "README.md", "exit_code": 0}'

    tool_result_events = [ev for ev in recorder.snapshot().events if ev.type == EventType.TOOL_RESULT]
    assert len(tool_result_events) == 1
    assert tool_result_events[0].payload['id'] == 'call_1'

    view = _build_trace_view(recorder)
    assert view.system_text == 'You are a shell agent.'
    assert view.user_text == 'List files'
    assert len(view.tool_calls) == 1
    assert view.tool_calls[0].call_id == 'call_1'
    assert view.tool_calls[0].result_text == '{"output": "README.md", "exit_code": 0}'
    assert view.tool_calls[0].result_message_index == 3
    assert view.tool_calls[0].result_event_index is not None


def test_gemini_parallel_tool_calls_out_of_order_explicit_ids() -> None:
    """Out-of-order parallel functionResponse items match explicit functionCall IDs and mixed user parts."""
    recorder = BridgeTraceRecorder(trial_id='gem-2', framework='gemini-cli', model_name='mock-gemini')
    c1 = ToolCall(id='upstream_1', function=ToolFunction(name='read_file', arguments={'path': 'a.py'}), type='function')
    c2 = ToolCall(id='upstream_2', function=ToolFunction(name='read_file', arguments={'path': 'b.py'}), type='function')

    recorder.record_gemini_turn(
        {'systemInstruction': 'Be concise.', 'contents': [{'parts': [{'text': 'Read a.py and b.py'}]}]},
        _make_output('', tool_calls=[c1, c2]),
    )

    turn2_body = {
        'systemInstruction': 'Be concise.',
        'contents': [
            {'parts': [{'text': 'Read a.py and b.py'}]},
            {
                'role': 'model',
                'parts': [
                    {'functionCall': {'id': 'wire_1', 'name': 'read_file', 'args': {'path': 'a.py'}}},
                    {'functionCall': {'id': 'wire_2', 'name': 'read_file', 'args': {'path': 'b.py'}}},
                ],
            },
            {
                'parts': [
                    {'functionResponse': {'id': 'wire_2', 'name': 'read_file', 'response': {'body': 'B'}}},
                    {'functionResponse': {'id': 'wire_1', 'name': 'read_file', 'response': {'body': 'A'}}},
                    {'text': 'Summarize both files'},
                ]
            },
        ],
    }

    wire_msgs = gemini_request_to_messages(turn2_body)
    assistant_wire = next(m for m in wire_msgs if isinstance(m, ChatMessageAssistant))
    tool_wire = [m for m in wire_msgs if isinstance(m, ChatMessageTool)]
    user_wire = [m for m in wire_msgs if isinstance(m, ChatMessageUser)]
    assert [tc.id for tc in assistant_wire.tool_calls or []] == ['wire_1', 'wire_2']
    assert [(m.tool_call_id, m.text) for m in tool_wire] == [
        ('wire_2', '{"body": "B"}'),
        ('wire_1', '{"body": "A"}'),
    ]
    assert [m.text for m in user_wire] == ['Read a.py and b.py', 'Summarize both files']

    recorder.record_gemini_turn(turn2_body, _make_output('Summary complete'))
    view = _build_trace_view(recorder)
    assert [(c.call_id, c.result_text) for c in view.tool_calls] == [
        ('upstream_1', '{"body": "A"}'),
        ('upstream_2', '{"body": "B"}'),
    ]


def test_gemini_parallel_tool_calls_without_ids_fifo_and_snake_case() -> None:
    """Snake-case function_call/function_response and falsy response dicts pair FIFO without dropping payloads."""
    recorder = BridgeTraceRecorder(trial_id='gem-3', framework='gemini-cli', model_name='mock-gemini')
    c1 = ToolCall(id='call_a', function=ToolFunction(name='check', arguments={'idx': 1}), type='function')
    c2 = ToolCall(id='call_b', function=ToolFunction(name='check', arguments={'idx': 2}), type='function')

    recorder.record_gemini_turn(
        {'contents': [{'role': 'user', 'parts': [{'text': 'Run checks'}]}]},
        _make_output('', tool_calls=[c1, c2]),
    )

    turn2_body = {
        'contents': [
            {'role': 'user', 'parts': [{'text': 'Run checks'}]},
            {
                'role': 'model',
                'parts': [
                    {'text': None, 'function_call': {'name': 'check', 'args': {'idx': 1}}},
                    {'text': None, 'function_call': {'name': 'check', 'args': {'idx': 2}}},
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {'text': None, 'function_response': {'name': 'check', 'response': {'count': 0}}},
                    {'text': None, 'function_response': {'name': 'check', 'response': {}}},
                ],
            },
        ]
    }

    wire_msgs = gemini_request_to_messages(turn2_body)
    assistant_wire = next(m for m in wire_msgs if isinstance(m, ChatMessageAssistant))
    tool_wire = [m for m in wire_msgs if isinstance(m, ChatMessageTool)]
    assert len(assistant_wire.tool_calls or []) == 2
    assert [m.tool_call_id for m in tool_wire] == [tc.id for tc in assistant_wire.tool_calls or []]
    assert [m.text for m in tool_wire] == ['{"count": 0}', '{}']

    recorder.record_gemini_turn(turn2_body, _make_output('Checks done'))
    view = _build_trace_view(recorder)
    assert [(c.call_id, c.result_text) for c in view.tool_calls] == [
        ('call_a', '{"count": 0}'),
        ('call_b', '{}'),
    ]


@pytest.mark.parametrize('system_key', ['systemInstruction', 'system_instruction'])
@pytest.mark.parametrize(
    ('sys_value', 'expected_sys'),
    [
        ('Plain string instruction.', 'Plain string instruction.'),
        ({'parts': [{'text': 'Line 1'}, {'text': 'Line 2'}]}, 'Line 1\nLine 2'),
        ({'text': 'Single part dict.'}, 'Single part dict.'),
        (['First block.', {'text': 'Second block.'}], 'First block.\n\nSecond block.'),
    ],
)
def test_gemini_first_turn_system_instruction_shapes_and_omitted_user_role(
    system_key: str,
    sys_value: Any,
    expected_sys: str,
) -> None:
    """Both translator and trace recorder accept Gemini systemInstruction shapes and default omitted role to user."""
    body = {
        system_key: sys_value,
        'contents': [{'parts': [{'text': 'Solve the task'}]}],
    }

    wire_msgs = gemini_request_to_messages(body)
    assert [m.role for m in wire_msgs] == ['system', 'user']
    assert isinstance(wire_msgs[0], ChatMessageSystem)
    assert wire_msgs[0].text == expected_sys
    assert wire_msgs[1].text == 'Solve the task'

    recorder = BridgeTraceRecorder(trial_id='gem-4', framework='gemini-cli')
    recorder.record_gemini_turn(body, _make_output('Ready'))
    recorded_msgs = recorder.messages()
    assert [m.role for m in recorded_msgs] == ['system', 'user', 'assistant']
    assert recorded_msgs[0].text == expected_sys
    assert recorded_msgs[1].text == 'Solve the task'


def test_gemini_unmatched_client_response_id_falls_back_to_pending_tool_call() -> None:
    """If functionCall has no ID on the wire, a client-local functionResponse.id still pairs with pending ToolCall."""
    recorder = BridgeTraceRecorder(trial_id='gem-5', framework='gemini-cli')
    call = ToolCall(
        id='upstream_call_99', function=ToolFunction(name='bash', arguments={'cmd': 'pwd'}), type='function'
    )
    recorder.record_gemini_turn(
        {'contents': [{'role': 'user', 'parts': [{'text': 'Where am I?'}]}]},
        _make_output('', tool_calls=[call]),
    )

    turn2_body = {
        'contents': [
            {'role': 'user', 'parts': [{'text': 'Where am I?'}]},
            {'role': 'model', 'parts': [{'functionCall': {'name': 'bash', 'args': {'cmd': 'pwd'}}}]},
            {
                'role': 'user',
                'parts': [
                    {'functionResponse': {'id': 'client_only_id', 'name': 'bash', 'response': {'cwd': '/workspace'}}}
                ],
            },
        ]
    }

    wire_msgs = gemini_request_to_messages(turn2_body)
    assistant_wire = next(m for m in wire_msgs if isinstance(m, ChatMessageAssistant))
    tool_wire = next(m for m in wire_msgs if isinstance(m, ChatMessageTool))
    assert assistant_wire.tool_calls is not None
    assert tool_wire.tool_call_id == assistant_wire.tool_calls[0].id

    recorder.record_gemini_turn(turn2_body, _make_output('/workspace'))
    view = _build_trace_view(recorder)
    assert view.tool_calls[0].call_id == 'upstream_call_99'
    assert view.tool_calls[0].result_text == '{"cwd": "/workspace"}'


def test_gemini_edge_cases_direct_id_standalone_and_response_variants() -> None:
    """Cover direct recorded-ID match, standalone functionResponse without prior turn, and non-dict responses."""
    recorder = BridgeTraceRecorder(trial_id='gem-6', framework='gemini-cli')
    c1 = ToolCall(id='direct_1', function=ToolFunction(name='lookup', arguments={'k': 1}), type='function')
    c2 = ToolCall(id='direct_2', function=ToolFunction(name='lookup', arguments={'k': 2}), type='function')
    recorder.record_gemini_turn(
        {
            'systemInstruction': [{'parts': ['Rule A', {'text': 'Rule B'}]}],
            'contents': [{'parts': ['User prompt line']}],
        },
        _make_output('', tool_calls=[c1, c2]),
    )
    recorder.record_gemini_turn(
        {
            'contents': [
                {'parts': ['User prompt line']},
                {
                    'role': 'model',
                    'parts': [
                        {'functionCall': {'name': 'lookup', 'args': {'k': 1}}},
                        {'functionCall': {'name': 'lookup', 'args': {'k': 2}}},
                    ],
                },
                {
                    'parts': [
                        {'functionResponse': {'id': 'direct_2', 'name': 'lookup', 'response': 'scalar-ok'}},
                        {'functionResponse': {'id': 'direct_1', 'name': 'lookup', 'response': None}},
                    ]
                },
            ]
        },
        _make_output('Done'),
    )
    view = _build_trace_view(recorder)
    assert view.system_text == 'Rule A\nRule B'
    assert view.user_text == 'User prompt line'
    assert [(c.call_id, c.result_text) for c in view.tool_calls] == [('direct_1', ''), ('direct_2', 'scalar-ok')]

    standalone = BridgeTraceRecorder(trial_id='gem-7', framework='gemini-cli')
    standalone_body = {
        'systemInstruction': [{'parts': ['Solo rule']}],
        'contents': [
            {
                'role': 'user',
                'parts': [
                    'Lead text',
                    {'functionResponse': {'id': 'solo_id', 'name': 'ping', 'response': 'pong'}},
                    {'functionResponse': {'name': 'echo'}},
                ],
            }
        ],
    }
    wire_msgs = gemini_request_to_messages(standalone_body)
    wire_tools = [m for m in wire_msgs if isinstance(m, ChatMessageTool)]
    assert wire_msgs[0].text == 'Solo rule'
    assert wire_tools[0].tool_call_id == 'solo_id'
    assert wire_tools[0].text == 'pong'
    assert wire_tools[1].tool_call_id.startswith('call_echo_')

    standalone.record_gemini_turn(standalone_body, _make_output('Ack'))
    standalone_tools = [m for m in standalone.messages() if isinstance(m, ChatMessageTool)]
    assert [(m.tool_call_id, m.text) for m in standalone_tools] == [('solo_id', 'pong'), ('echo', '')]
