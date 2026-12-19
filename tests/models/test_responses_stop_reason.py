"""A truncated Responses API answer must report the truncation even when it holds a tool call."""

import pytest
from openai.types.responses import Response

from evalscope.models.utils.openai_responses import chat_choices_from_openai_response


@pytest.mark.parametrize(
    'reason,expected',
    [('max_output_tokens', 'max_tokens'), ('content_filter', 'content_filter')],
)
def test_incomplete_response_with_tool_call_keeps_stop_reason(reason: str, expected: str) -> None:
    response = Response.model_validate({
        'id': 'resp_fixture',
        'object': 'response',
        'created_at': 1,
        'model': 'fixture',
        'status': 'incomplete',
        'incomplete_details': {'reason': reason},
        'parallel_tool_calls': True,
        'tool_choice': 'auto',
        'tools': [],
        'output': [{
            'type': 'function_call',
            'id': 'fc_1',
            'call_id': 'call_1',
            'name': 'search',
            'arguments': '{"query": "trunc',
            'status': 'incomplete',
        }],
    })

    choice = chat_choices_from_openai_response(response, tools=[])[0]

    assert choice.stop_reason == expected
    # The partial call stays on the message; only the stop reason changes.
    assert [call.id for call in choice.message.tool_calls] == ['call_1']
