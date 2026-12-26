"""Only client tool calls with valid streamed arguments should be dispatched."""

import asyncio
from typing import AsyncIterator, List
from unittest.mock import AsyncMock

import pytest

pytest.importorskip('anthropic')

from anthropic.types import (
    ContentBlockDeltaEvent,
    ContentBlockStartEvent,
    Message,
    MessageDeltaEvent,
    ServerToolUseBlock,
    ToolUseBlock,
)

from evalscope.api.agent import ToolExecutor
from evalscope.models.utils.anthropic import (
    async_collect_stream_response,
    chat_choices_from_anthropic,
    collect_stream_response,
)


def _collect(events: List[object], asynchronous: bool) -> Message:
    async def stream() -> AsyncIterator[object]:
        for event in events:
            yield event

    if asynchronous:
        message, _ = asyncio.run(async_collect_stream_response(stream()))
    else:
        message, _ = collect_stream_response(iter(events))
    return message


@pytest.mark.parametrize('asynchronous', [False, True])
def test_truncated_tool_input_does_not_dispatch_an_empty_call(asynchronous: bool) -> None:
    events: List[object] = [
        ContentBlockStartEvent(
            type='content_block_start', index=0,
            content_block=ToolUseBlock(type='tool_use', id='first', name='lookup', input={}),
        ),
        ContentBlockStartEvent(
            type='content_block_start', index=1,
            content_block=ToolUseBlock(type='tool_use', id='second', name='lookup', input={}),
        ),
        ContentBlockDeltaEvent(
            type='content_block_delta', index=1, delta={'type': 'input_json_delta', 'partial_json': '{"query":'},
        ),
        MessageDeltaEvent(
            type='message_delta', delta={'stop_reason': 'max_tokens', 'stop_sequence': None}, usage={'output_tokens': 8},
        ),
    ]

    message = _collect(events, asynchronous)

    assert 'parse_error' not in message.model_dump()['content'][1]
    (choice,) = chat_choices_from_anthropic(message, [])
    assert choice.stop_reason == 'max_tokens'
    empty, truncated = choice.message.tool_calls
    assert empty.id == 'first' and empty.function.arguments == {} and empty.parse_error is None
    assert truncated.id == 'second' and truncated.function.name == 'lookup'

    handler = AsyncMock(return_value='ok')
    executor = ToolExecutor(handlers={'lookup': handler})
    _, error, _ = asyncio.run(executor.execute(truncated))
    handler.assert_not_awaited()
    assert error is not None and error.type == 'parsing'
    assert '{"query":' in error.message
    _, error, _ = asyncio.run(executor.execute(empty))
    assert error is None
    handler.assert_awaited_once_with(empty, None)


@pytest.mark.parametrize('asynchronous', [False, True])
def test_stream_only_exposes_client_tools_for_execution(asynchronous: bool) -> None:
    events: List[object] = [
        ContentBlockStartEvent(
            type='content_block_start', index=0,
            content_block=ServerToolUseBlock(type='server_tool_use', id='srvtoolu_1', name='web_search', input={}),
        ),
        ContentBlockDeltaEvent(
            type='content_block_delta', index=0, delta={'type': 'input_json_delta', 'partial_json': '{"query":"Paris"}'},
        ),
        ContentBlockStartEvent(
            type='content_block_start', index=1,
            content_block=ToolUseBlock(type='tool_use', id='toolu_2', name='lookup', input={}),
        ),
        ContentBlockDeltaEvent(
            type='content_block_delta', index=1, delta={'type': 'input_json_delta', 'partial_json': '{"city":"Paris"}'},
        ),
        MessageDeltaEvent(
            type='message_delta', delta={'stop_reason': 'tool_use', 'stop_sequence': None}, usage={'output_tokens': 9},
        ),
    ]

    message = _collect(events, asynchronous)

    (choice,) = chat_choices_from_anthropic(message, [])
    assert choice.stop_reason == 'tool_calls'
    (call,) = choice.message.tool_calls
    assert call.id == 'toolu_2'
    assert call.function.name == 'lookup'
    assert call.function.arguments == {'city': 'Paris'}
