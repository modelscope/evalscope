"""Incomplete tool JSON must remain distinguishable from a real no-argument call."""

import asyncio
from typing import AsyncIterator, List
from unittest.mock import AsyncMock

import pytest

pytest.importorskip('anthropic')

from anthropic.types import ContentBlockDeltaEvent, ContentBlockStartEvent, MessageDeltaEvent, ToolUseBlock

from evalscope.api.agent import ToolExecutor
from evalscope.models.utils.anthropic import (
    async_collect_stream_response,
    chat_choices_from_anthropic,
    collect_stream_response,
)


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

    async def stream() -> AsyncIterator[object]:
        for event in events:
            yield event

    if asynchronous:
        message, _ = asyncio.run(async_collect_stream_response(stream()))
    else:
        message, _ = collect_stream_response(iter(events))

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
@pytest.mark.parametrize('partial_json', ['[]', '"hello"', '123', 'true', 'null'])
def test_non_object_tool_input_does_not_crash_or_dispatch_empty_call(
    asynchronous: bool,
    partial_json: str,
) -> None:
    events: List[object] = [
        ContentBlockStartEvent(
            type='content_block_start', index=0,
            content_block=ToolUseBlock(type='tool_use', id='valid', name='lookup', input={}),
        ),
        ContentBlockDeltaEvent(
            type='content_block_delta', index=0, delta={'type': 'input_json_delta', 'partial_json': '{"query": "ok"}'},
        ),
        ContentBlockStartEvent(
            type='content_block_start', index=1,
            content_block=ToolUseBlock(type='tool_use', id='invalid', name='lookup', input={}),
        ),
        ContentBlockDeltaEvent(
            type='content_block_delta', index=1, delta={'type': 'input_json_delta', 'partial_json': partial_json},
        ),
        MessageDeltaEvent(
            type='message_delta', delta={'stop_reason': 'tool_use', 'stop_sequence': None}, usage={'output_tokens': 8},
        ),
    ]

    async def stream() -> AsyncIterator[object]:
        for event in events:
            yield event

    if asynchronous:
        message, _ = asyncio.run(async_collect_stream_response(stream()))
    else:
        message, _ = collect_stream_response(iter(events))

    assert 'parse_error' not in message.model_dump()['content'][1]
    (choice,) = chat_choices_from_anthropic(message, [])
    valid, invalid = choice.message.tool_calls
    assert valid.id == 'valid' and valid.function.arguments == {'query': 'ok'} and valid.parse_error is None
    assert invalid.id == 'invalid' and invalid.function.name == 'lookup'

    handler = AsyncMock(return_value='ok')
    executor = ToolExecutor(handlers={'lookup': handler})
    _, error, _ = asyncio.run(executor.execute(invalid))
    handler.assert_not_awaited()
    assert error is not None and error.type == 'parsing'
    assert partial_json in error.message
    _, error, _ = asyncio.run(executor.execute(valid))
    assert error is None
    handler.assert_awaited_once_with(valid, None)
