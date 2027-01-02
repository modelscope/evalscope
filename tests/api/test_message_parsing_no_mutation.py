"""Regression tests ensuring message and OpenAI content parsing never mutate caller inputs."""
import copy
from types import MappingProxyType

import pytest
from pydantic import TypeAdapter

from evalscope.api.messages.chat_message import ChatMessage, ChatMessageAssistant
from evalscope.api.messages.content import ContentImage, ContentReasoning, ContentText
from evalscope.models.utils.openai import content_from_openai


def test_extract_reasoning_think_block_does_not_mutate_input():
    raw = {'role': 'assistant', 'content': '<think>step 1</think>final answer'}
    snapshot = copy.deepcopy(raw)

    first = ChatMessageAssistant.model_validate(raw)
    second = ChatMessageAssistant.model_validate(raw)

    assert raw == snapshot
    assert first.content == second.content
    assert first.content == [
        ContentReasoning(reasoning='step 1'),
        ContentText(text='final answer'),
    ]


def test_extract_reasoning_explicit_field_does_not_mutate_dict_or_nested_list():
    nested_content = [ContentText(text='answer')]
    raw = {'role': 'assistant', 'content': nested_content, 'reasoning': 'chain of thought'}
    snapshot = copy.deepcopy(raw)

    first = ChatMessageAssistant.model_validate(raw)
    second = ChatMessageAssistant.model_validate(raw)

    assert raw == snapshot
    assert nested_content == [ContentText(text='answer')]
    assert 'reasoning' in raw
    assert first.content == second.content
    assert first.content == [
        ContentReasoning(reasoning='chain of thought'),
        ContentText(text='answer'),
    ]


def test_extract_reasoning_both_think_and_explicit_field_idempotent():
    raw = {
        'role': 'assistant',
        'content': '<think>inner</think>answer',
        'reasoning': 'outer',
    }
    snapshot = copy.deepcopy(raw)

    adapter = TypeAdapter(ChatMessage)
    first = adapter.validate_python(raw)
    second = adapter.validate_python(raw)

    assert raw == snapshot
    assert isinstance(first, ChatMessageAssistant)
    assert isinstance(second, ChatMessageAssistant)
    assert first.content == second.content == [
        ContentReasoning(reasoning='outer'),
        ContentReasoning(reasoning='inner'),
        ContentText(text='answer'),
    ]


def test_extract_reasoning_string_content_and_empty_reasoning_do_not_mutate_input():
    raw_str = {'role': 'assistant', 'content': 'answer', 'reasoning': 'thought'}
    snap_str = copy.deepcopy(raw_str)
    msg_str = ChatMessageAssistant.model_validate(raw_str)
    assert raw_str == snap_str
    assert msg_str.content == [ContentReasoning(reasoning='thought'), ContentText(text='answer')]

    raw_empty = {'role': 'assistant', 'reasoning': ''}
    snap_empty = copy.deepcopy(raw_empty)
    msg_empty = ChatMessageAssistant.model_validate(raw_empty)
    assert raw_empty == snap_empty
    assert msg_empty.content == [ContentReasoning(reasoning='')]


@pytest.mark.parametrize(
    'part,expected',
    [
        ({'text': 'hello'}, [ContentText(text='hello')]),
        ({'reasoning': 'step'}, [ContentReasoning(reasoning='step')]),
        ({'refusal': 'cannot comply'}, [ContentText(text='cannot comply', refusal=True)]),
        (
            {'image_url': {'url': 'https://example.com/img.png'}},
            [ContentImage(image='https://example.com/img.png', detail='auto')],
        ),
    ],
)
def test_content_from_openai_single_key_does_not_mutate_input(part, expected):
    snapshot = copy.deepcopy(part)

    first = content_from_openai(part)
    second = content_from_openai(part)

    assert part == snapshot
    assert 'type' not in part
    assert first == second == expected


def test_content_from_openai_single_key_accepts_readonly_mapping_and_unknown_key():
    readonly = MappingProxyType({'text': 'immutable'})
    assert content_from_openai(readonly) == [ContentText(text='immutable')]
    assert dict(readonly) == {'text': 'immutable'}

    unknown = {'unknown_key': 'value'}
    with pytest.raises(ValueError, match="Unexpected content type 'unknown_key'"):
        content_from_openai(unknown)
    assert unknown == {'unknown_key': 'value'}
