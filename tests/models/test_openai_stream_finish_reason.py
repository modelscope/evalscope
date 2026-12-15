import asyncio
import json
from collections.abc import AsyncIterator
from functools import partial
from typing import List, Optional, Tuple

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import GenerateConfig, ModelOutput
from evalscope.models import openai_compatible
from evalscope.models.utils.openai import async_collect_stream_response, collect_stream_response


def _packed_chunk(choices: List[Tuple[int, Optional[str], Optional[str]]]) -> ChatCompletionChunk:
    """Build a chunk packing several choices (as servers do for n > 1).

    ``choices`` is a list of ``(index, content, finish_reason)`` tuples.
    """
    return ChatCompletionChunk.model_validate(
        {
            'id': 'completion-id',
            'created': 1,
            'model': 'test-model',
            'object': 'chat.completion.chunk',
            'choices': [
                {
                    'index': index,
                    'finish_reason': finish_reason,
                    'delta': {'content': content},
                }
                for index, content, finish_reason in choices
            ],
        }
    )


def test_sync_finish_reason_restored_for_every_packed_choice() -> None:
    stream = [
        _packed_chunk([(0, 'first', None), (1, 'second', None)]),
        _packed_chunk([(0, None, 'stop'), (1, None, 'length')]),
    ]

    completion, _ttft = collect_stream_response(stream)

    finish_reasons = {choice.index: choice.finish_reason for choice in completion.choices}
    assert finish_reasons == {0: 'stop', 1: 'length'}


def test_async_finish_reason_restored_for_every_packed_choice() -> None:
    async def stream() -> None:
        yield _packed_chunk([(0, 'first', None), (1, 'second', None)])
        yield _packed_chunk([(0, None, 'tool_calls'), (1, None, 'content_filter')])

    completion, _ttft = asyncio.run(async_collect_stream_response(stream()))

    finish_reasons = {choice.index: choice.finish_reason for choice in completion.choices}
    assert finish_reasons == {0: 'tool_calls', 1: 'content_filter'}


def test_sync_finish_reason_matches_choice_beyond_first_position() -> None:
    # the matching choice is not the first element of chunk.choices
    stream = [
        _packed_chunk([(1, 'second', None), (0, 'first', None)]),
        _packed_chunk([(1, None, 'length'), (0, None, 'stop')]),
    ]

    completion, _ttft = collect_stream_response(stream)

    finish_reasons = {choice.index: choice.finish_reason for choice in completion.choices}
    assert finish_reasons == {0: 'stop', 1: 'length'}


def _collect(chunks: List[ChatCompletionChunk], asynchronous: bool) -> ChatCompletion:
    async def stream() -> AsyncIterator[ChatCompletionChunk]:
        for chunk in chunks:
            yield chunk

    if asynchronous:
        completion, _ = asyncio.run(async_collect_stream_response(stream()))
    else:
        completion, _ = collect_stream_response(chunks)
    return completion


@pytest.mark.parametrize('asynchronous', [False, True], ids=['sync', 'async'])
@pytest.mark.parametrize('content', ['unfinished', None], ids=['content', 'metadata_only'])
def test_every_observed_choice_requires_a_finish_reason(asynchronous: bool, content: Optional[str]) -> None:
    chunks = [_packed_chunk([(0, 'complete', 'stop'), (1, content, None)])]

    with pytest.raises(RuntimeError, match='choices.*1'):
        _collect(chunks, asynchronous)


@pytest.mark.parametrize('asynchronous', [False, True], ids=['sync', 'async'])
def test_trailing_metadata_does_not_erase_finish_reasons(asynchronous: bool) -> None:
    chunks = [
        _packed_chunk([(0, 'first', 'length'), (1, None, 'content_filter')]),
        _packed_chunk([(0, None, None), (1, None, None)]),
    ]

    completion = _collect(chunks, asynchronous)

    assert {choice.index: choice.finish_reason for choice in completion.choices} == {0: 'length', 1: 'content_filter'}


@pytest.mark.parametrize('asynchronous', [False, True], ids=['sync', 'async'])
@pytest.mark.parametrize('exhausted', [False, True], ids=['recover', 'exhaust'])
@pytest.mark.parametrize(
    'choice_index,extra_body', [(0, None), (1, {'n': 2})], ids=['generation_config', 'extra_body_override']
)
def test_stream_missing_requested_choice_retries(
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    exhausted: bool,
    choice_index: int,
    extra_body: Optional[dict],
) -> None:
    requests = []
    incomplete = _packed_chunk([(choice_index, 'discarded response', 'stop')])
    complete = _packed_chunk([(1, 'second response', 'length'), (0, 'first response', 'stop')])

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        chunk = incomplete if len(requests) == 1 or exhausted else complete
        return httpx.Response(
            200,
            headers={'Content-Type': 'text/event-stream'},
            content=f'data: {chunk.model_dump_json()}\n\ndata: [DONE]\n\n',
        )

    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as client:
        monkeypatch.setattr(openai_compatible, 'OpenAI', partial(OpenAI, http_client=client))
        monkeypatch.setattr(
            openai_compatible,
            'AsyncOpenAI',
            lambda **kwargs: AsyncOpenAI(http_client=httpx.AsyncClient(transport=transport), **kwargs),
        )
        api = openai_compatible.OpenAICompatibleAPI(
            model_name='test-model', base_url='http://example.test/v1', api_key='EMPTY', max_retries=0
        )
        config = GenerateConfig(
            n=3 if extra_body else 2, extra_body=extra_body, stream=True, retries=2, retry_interval=0
        )
        messages = [ChatMessageUser(content='question')]

        async def generate_async() -> ModelOutput:
            try:
                return await api.generate_async(messages, [], 'none', config)
            finally:
                await api.aclose()

        def generate() -> ModelOutput:
            if asynchronous:
                return asyncio.run(generate_async())
            return api.generate(messages, [], 'none', config)

        if exhausted:
            with pytest.raises(RuntimeError, match=r'2 requested choices'):
                generate()
        else:
            output = generate()
            assert [(choice.message.text, choice.stop_reason) for choice in output.choices] == [
                ('first response', 'stop'),
                ('second response', 'max_tokens'),
            ]

    assert len(requests) == 2
    assert requests[0] == requests[1]
    assert requests[0]['n'] == 2
