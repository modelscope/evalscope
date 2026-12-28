import asyncio
from collections.abc import AsyncIterator, Iterator

import pytest
from openai.types.chat import ChatCompletionChunk

from evalscope.api.messages import ContentText
from evalscope.models.utils.openai import (
    async_collect_stream_response,
    chat_choices_from_openai,
    collect_stream_response,
)


def _chunk(
    *,
    reasoning_content: str | None = None,
    reasoning: str | None = None,
    content: str | None = None,
    finish_reason: str | None = None,
    refusal: str | None = None,
    index: int = 0,
) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate({
        'id': 'completion-id',
        'created': 1,
        'model': 'test-model',
        'object': 'chat.completion.chunk',
        'choices': [{
            'index': index,
            'finish_reason': finish_reason,
            'delta': {
                'content': content,
                'reasoning_content': reasoning_content,
                'reasoning': reasoning,
                'refusal': refusal,
            },
        }],
    })


@pytest.mark.parametrize('asynchronous', [False, True])
def test_stream_keeps_refusals_per_choice_and_counts_them_for_ttft(
    asynchronous: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [10.0]
    monkeypatch.setattr('evalscope.models.utils.openai.time.monotonic', lambda: clock[0])

    def chunks() -> Iterator[ChatCompletionChunk]:
        yield _chunk(refusal='')
        clock[0] = 10.25
        yield _chunk(refusal='I cannot')
        clock[0] = 11.0
        yield _chunk(index=1, content='answer', finish_reason='stop')
        yield _chunk(refusal=' help.', finish_reason='stop')

    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        for chunk in chunks():
            yield chunk

    if asynchronous:
        completion, ttft = asyncio.run(async_collect_stream_response(stream(), request_start=10.0))
    else:
        completion, ttft = collect_stream_response(chunks(), request_start=10.0)

    refused, answered = chat_choices_from_openai(completion, [])
    assert refused.message.content == [ContentText(text='I cannot help.', refusal=True)]
    assert answered.message.content == 'answer'
    assert ttft == pytest.approx(0.25)


def test_collects_reasoning_and_measures_ttft_from_reasoning(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr('evalscope.models.utils.openai.time.monotonic', lambda: clock[0])

    def stream():
        clock[0] = 10.25
        yield _chunk(reasoning='thinking')
        clock[0] = 11.0
        yield _chunk(content='answer', finish_reason='stop')

    completion, ttft = collect_stream_response(stream(), request_start=10.0)

    assert completion.choices[0].message.content == 'answer'
    assert (getattr(completion.choices[0].message, 'reasoning_content', None), ttft) == (
        'thinking', pytest.approx(0.25)
    )


def test_async_collects_reasoning_and_measures_ttft_from_reasoning(monkeypatch):
    clock = [20.0]
    monkeypatch.setattr('evalscope.models.utils.openai.time.monotonic', lambda: clock[0])

    async def stream():
        clock[0] = 20.25
        yield _chunk(reasoning='thinking')
        clock[0] = 21.0
        yield _chunk(content='answer', finish_reason='stop')

    completion, ttft = asyncio.run(async_collect_stream_response(stream(), request_start=20.0))

    assert completion.choices[0].message.content == 'answer'
    assert (getattr(completion.choices[0].message, 'reasoning_content', None), ttft) == (
        'thinking', pytest.approx(0.25)
    )


def test_falls_back_to_reasoning_when_reasoning_content_is_empty(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr('evalscope.models.utils.openai.time.monotonic', lambda: clock[0])

    def stream():
        clock[0] = 10.25
        yield _chunk(reasoning_content='', reasoning='thinking')
        clock[0] = 11.0
        yield _chunk(content='answer', finish_reason='stop')

    completion, ttft = collect_stream_response(stream(), request_start=10.0)

    assert completion.choices[0].message.content == 'answer'
    assert getattr(completion.choices[0].message, 'reasoning_content', None) == 'thinking'
    assert ttft == pytest.approx(0.25)


def test_async_falls_back_to_reasoning_when_reasoning_content_is_empty(monkeypatch):
    clock = [20.0]
    monkeypatch.setattr('evalscope.models.utils.openai.time.monotonic', lambda: clock[0])

    async def stream():
        clock[0] = 20.25
        yield _chunk(reasoning_content='', reasoning='thinking')
        clock[0] = 21.0
        yield _chunk(content='answer', finish_reason='stop')

    completion, ttft = asyncio.run(async_collect_stream_response(stream(), request_start=20.0))

    assert completion.choices[0].message.content == 'answer'
    assert getattr(completion.choices[0].message, 'reasoning_content', None) == 'thinking'
    assert ttft == pytest.approx(0.25)
