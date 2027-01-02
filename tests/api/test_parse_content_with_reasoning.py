import pytest

from evalscope.api.messages import ChatMessageAssistant, ContentReasoning, ContentText
from evalscope.api.messages.utils import parse_content_with_reasoning


@pytest.mark.parametrize(
    'raw, expected_text, expected_reasoning, expected_signature, expected_redacted',
    [
        ('<think>step 1</think>\nFinal answer', 'Final answer', 'step 1', None, False),
        ('<think signature="sig-1">step 1</think>\nFinal answer', 'Final answer', 'step 1', 'sig-1', False),
        ('<think signature="">step 1</think>\nFinal answer', 'Final answer', 'step 1', '', False),
        ('<think redacted="true">hidden</think>\nFinal answer', 'Final answer', 'hidden', None, True),
        ('<think redacted="false">visible</think>\nFinal answer', 'Final answer', 'visible', None, False),
        (
            '<think signature="sig-1" redacted="true">hidden</think>\nFinal answer',
            'Final answer',
            'hidden',
            'sig-1',
            True,
        ),
        (
            '<think redacted="true" signature="sig-1">hidden</think>\nFinal answer',
            'Final answer',
            'hidden',
            'sig-1',
            True,
        ),
        (
            '<think  redacted="true"   signature="sig-1" >hidden</think>\nFinal answer',
            'Final answer',
            'hidden',
            'sig-1',
            True,
        ),
        (
            '<think signature="sig > 1" redacted="true">hidden</think>\nFinal answer',
            'Final answer',
            'hidden',
            'sig > 1',
            True,
        ),
    ],
)
def test_parse_content_with_reasoning_attribute_order(
    raw: str,
    expected_text: str,
    expected_reasoning: str,
    expected_signature: str | None,
    expected_redacted: bool,
) -> None:
    cleaned, reasoning = parse_content_with_reasoning(raw)

    assert cleaned == expected_text
    assert reasoning == ContentReasoning(
        reasoning=expected_reasoning,
        signature=expected_signature,
        redacted=expected_redacted,
    )


def test_parse_content_with_reasoning_multiple_blocks() -> None:
    raw = '<think>step 1</think>\n<think>step 2</think>\nFinal answer'

    cleaned, reasoning = parse_content_with_reasoning(raw)

    assert cleaned == 'Final answer'
    assert reasoning == ContentReasoning(reasoning='step 1\nstep 2', signature=None, redacted=False)


def test_parse_content_with_reasoning_multiple_blocks_merges_attributes_and_skips_empty() -> None:
    raw = (
        'Intro\n'
        '<think>   </think>\n'
        '<think signature="sig-1">step 1</think>\n'
        'Middle\n'
        '<think redacted="true" signature="sig-2">step 2</think>\n'
        'Outro'
    )

    cleaned, reasoning = parse_content_with_reasoning(raw)

    assert cleaned == 'Intro\n\n\nMiddle\n\nOutro'
    assert reasoning == ContentReasoning(reasoning='step 1\nstep 2', signature='sig-2', redacted=True)


def test_parse_content_with_reasoning_preserves_signature_when_later_block_has_none() -> None:
    raw = '<think signature="sig-1">step 1</think>\n<think>step 2</think>\nFinal answer'

    cleaned, reasoning = parse_content_with_reasoning(raw)

    assert cleaned == 'Final answer'
    assert reasoning == ContentReasoning(reasoning='step 1\nstep 2', signature='sig-1', redacted=False)


@pytest.mark.parametrize(
    'raw',
    [
        '  plain response  ',
        '<think>unclosed reasoning',
        '<thinking>not a think tag</thinking>Answer',
        '<think unknown="1">unsupported attr</think>Answer',
        '<think redacted="true"signature="sig">missing space</think>Answer',
        '<think redacted="maybe">invalid bool</think>Answer',
    ],
)
def test_parse_content_with_reasoning_ignores_non_matching_or_invalid_tags(raw: str) -> None:
    cleaned, reasoning = parse_content_with_reasoning(raw)

    assert cleaned == raw
    assert reasoning is None


def test_chat_message_assistant_parses_reversed_attrs_and_multiple_think_blocks() -> None:
    msg = ChatMessageAssistant(content='<think redacted="true" signature="sig-1">a</think>\n<think>b</think>\nDone')

    assert msg.text == 'Done'
    assert msg.content == [
        ContentReasoning(reasoning='a\nb', signature='sig-1', redacted=True),
        ContentText(text='Done'),
    ]
