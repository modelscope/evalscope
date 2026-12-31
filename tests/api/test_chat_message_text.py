"""Text rewrites retain the position of the first text block."""

import pytest

from evalscope.api.messages import ChatMessageUser, Content, ContentImage, ContentReasoning, ContentText
from evalscope.api.model import ModelOutput
from evalscope.models.utils.openai import openai_chat_message

_IMAGE_1 = 'data:image/png;base64,YQ=='
_IMAGE_2 = 'data:image/png;base64,Yg=='


@pytest.mark.parametrize(
    ('content', 'expected'),
    [
        (
            [ContentText(text='old'), ContentImage(image=_IMAGE_1), ContentText(text='old tail')],
            [ContentText(text='new'), ContentImage(image=_IMAGE_1)],
        ),
        (
            [ContentImage(image=_IMAGE_1), ContentText(text='old'), ContentImage(image=_IMAGE_2)],
            [ContentImage(image=_IMAGE_1), ContentText(text='new'), ContentImage(image=_IMAGE_2)],
        ),
        (
            [ContentImage(image=_IMAGE_1), ContentImage(image=_IMAGE_2)],
            [ContentText(text='new'), ContentImage(image=_IMAGE_1), ContentImage(image=_IMAGE_2)],
        ),
        ([], [ContentText(text='new')]),
    ],
)
def test_text_setter_keeps_multimodal_order(content: list[Content], expected: list[Content]) -> None:
    message = ChatMessageUser(content=content)
    message.text = 'new'

    assert openai_chat_message(message) == openai_chat_message(ChatMessageUser(content=expected))
    assert message.content == expected
    assert message.text == 'new'


def test_text_setter_updates_plain_text() -> None:
    message = ChatMessageUser(content='old')
    message.text = 'new'
    assert message.content == 'new'


def test_text_round_trip_collapses_text_without_repeating_it() -> None:
    message = ChatMessageUser(
        content=[
            ContentImage(image=_IMAGE_1),
            ContentText(text='first'),
            ContentImage(image=_IMAGE_2),
            ContentText(text='second'),
        ]
    )
    text = message.text
    message.text = text
    assert message.content == [
        ContentImage(image=_IMAGE_1),
        ContentText(text='first\nsecond'),
        ContentImage(image=_IMAGE_2),
    ]
    assert message.text == text
    message.text = message.text
    assert message.text == text


def test_model_output_completion_keeps_non_text_position() -> None:
    reasoning = ContentReasoning(reasoning='analysis')
    output = ModelOutput.from_content('mock', [ContentText(text='old'), reasoning])
    output.completion = 'new'

    assert output.message.content == [ContentText(text='new'), reasoning]
    assert output.completion == 'new'
