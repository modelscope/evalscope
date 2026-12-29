import pytest

from evalscope.api.messages import ChatMessageAssistant
from evalscope.api.model import ChatCompletionChoice, StopReason
from evalscope.models.utils.openai import openai_chat_choices, openai_finish_reason


@pytest.mark.parametrize('stop_reason,expected', [
    ('model_length', 'length'),
    ('max_tokens', 'length'),
    ('tool_calls', 'tool_calls'),
    ('stop', 'stop'),
])
def test_openai_finish_reason(stop_reason: StopReason, expected: str) -> None:
    assert openai_finish_reason(stop_reason) == expected


def test_openai_chat_choices_max_tokens_finish_reason() -> None:
    choice = ChatCompletionChoice(
        message=ChatMessageAssistant(content='partial answer'),
        stop_reason='max_tokens',
    )

    choices = openai_chat_choices([choice])

    assert choices[0].finish_reason == 'length'
