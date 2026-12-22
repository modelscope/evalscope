"""The assistant message in the next request must not include separately reported reasoning."""

import asyncio
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.core.strategies.multi_turn import MultiTurnStrategy
from evalscope.perf.plugin import ApiRegistry
from evalscope.perf.plugin.datasets.base import Turn
from evalscope.perf.utils.benchmark_util import BenchmarkData


def _two_turns(api: str, reply: dict | list[dict]) -> tuple[dict, BenchmarkData]:
    stream = isinstance(reply, list)
    args = Arguments(model='test', api=api, multi_turn=True, stream=stream, warmup_num=0)
    args.number, args.parallel, args.rate = 1, 1, -1
    plugin = ApiRegistry.get_class(api)(args)
    sent = []

    async def chunks() -> AsyncIterator[bytes]:
        for event in reply:
            yield f'data: {json.dumps(event)}\n\n'.encode()

    async def post(request: dict) -> BenchmarkData:
        sent.append(request)
        if len(sent) == 2:
            return BenchmarkData(success=True, prompt_tokens=1, completion_tokens=1)
        session = MagicMock()
        response = MagicMock()
        session.post.return_value.__aenter__.return_value = response
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream' if stream else 'application/json'}
        response.content.iter_any.return_value = chunks()
        response.json = AsyncMock(return_value=reply)
        return await plugin.process_request(session, 'http://localhost', {}, request)

    async def run() -> BenchmarkData:
        turns = [Turn(messages=[{'role': 'user', 'content': text}]) for text in ('first', 'next')]
        queue = asyncio.Queue()
        await MultiTurnStrategy(args, plugin, SimpleNamespace(post=post), queue, [turns]).run()
        return queue.get_nowait()

    first = asyncio.run(run())
    assert first.success, first.error
    assert first.response_messages == (reply if stream else [reply])
    assert (first.prompt_tokens, first.completion_tokens) == (5, 3)
    history = sent[1]['input' if api == 'openai_responses' else 'messages']
    return history[1], first


def test_legacy_completion_text_survives_the_next_turn() -> None:
    events = [
        {'object': 'text_completion', 'choices': [{'text': 'plain'}]},
        {'choices': [], 'usage': {'prompt_tokens': 5, 'completion_tokens': 3}},
    ]
    assistant, _ = _two_turns('openai', events)
    assert assistant == {'role': 'assistant', 'content': 'plain'}


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('answer', [' visible ', ''])
def test_chat_history_uses_only_message_content(stream: bool, answer: str) -> None:
    usage = {'prompt_tokens': 5, 'completion_tokens': 3}
    if stream:
        reply = [
            {'choices': [{'delta': {'reasoning_content': 'first'}}]},
            {'choices': [{'delta': {'reasoning': 'second', 'content': answer}}]},
            {'choices': [], 'usage': usage},
        ]
    else:
        reply = {'choices': [{'message': {'content': answer, 'reasoning_content': 'first'}}], 'usage': usage}

    assistant, first = _two_turns('openai', reply)

    assert assistant == {'role': 'assistant', 'content': answer}
    assert first.generated_text == ('first' + answer + 'second' if stream else answer + 'first')


@pytest.mark.parametrize(
    ('deltas', 'terminal', 'expected'),
    [
        ([{'type': 'response.output_text.delta', 'delta': 'yes'}], {}, 'yes'),
        ([{'type': 'response.refusal.delta', 'delta': 'no'}], {}, 'no'),
        ([], {'output_text': 'final answer'}, 'final answer'),
        ([], {}, ''),
    ],
)
def test_responses_history_excludes_reasoning(deltas: list[dict], terminal: dict, expected: str) -> None:
    events = [
        {'type': 'response.reasoning_summary_text.delta', 'delta': 'summary'},
        {'type': 'response.reasoning_text.delta', 'delta': 'thought'},
        *deltas,
        {'type': 'response.completed', 'response': {**terminal, 'usage': {'input_tokens': 5, 'output_tokens': 3}}},
    ]

    assistant, first = _two_turns('openai_responses', events)

    assert assistant == {'role': 'assistant', 'content': expected}
    assert first.generated_text == 'summarythought' + ''.join(event['delta'] for event in deltas)


@pytest.mark.parametrize('stream', [False, True])
def test_anthropic_history_excludes_thinking_blocks(stream: bool) -> None:
    if stream:
        reply = [
            {'type': 'message_start', 'message': {'usage': {'input_tokens': 5}}},
            {'type': 'content_block_delta', 'delta': {'type': 'thinking_delta', 'thinking': 'thought'}},
            {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': 'answer'}},
            {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 3}},
            {'type': 'message_stop'},
        ]
    else:
        reply = {
            'type': 'message',
            'content': [{'type': 'thinking', 'thinking': 'thought'}, {'type': 'text', 'text': 'answer'}],
            'usage': {'input_tokens': 5, 'output_tokens': 3},
        }

    assistant, first = _two_turns('anthropic', reply)

    assert assistant == {'role': 'assistant', 'content': [{'type': 'text', 'text': 'answer'}]}
    assert first.generated_text == 'thoughtanswer'
