"""Offline regression tests for structured-only MCP tool results.

Covers issue #2527: a successful ``tools/call`` with ``content=[]`` must
surface ``structuredContent`` as JSON so the agent can tell a hit from a
miss.  A fake ``ClientSession`` supplies canned results, so no MCP server
or ``mcp`` package is needed.
"""

import asyncio
import json
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from evalscope.api.agent.mcp import MCPServer, MCPServerConfigHTTP, mcp_tools
from evalscope.api.tool import ToolCall, ToolFunction

EMPTY_RESPONSE = '(empty MCP response)'


def _text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type='text', text=text)


def _image_block() -> SimpleNamespace:
    return SimpleNamespace(type='image', data='aW1hZ2U=', mimeType='image/png')


def _result(
    content: Optional[List[Any]] = None,
    structured: Optional[Dict[str, Any]] = None,
    is_error: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        content=[] if content is None else content,
        structuredContent=structured,
        isError=is_error,
    )


class _FakeSession:
    """Minimal stand-in for ``mcp.ClientSession`` returning a canned result."""

    def __init__(self, result: SimpleNamespace, tools: Optional[List[Any]] = None) -> None:
        self._result = result
        self._tools = tools or []
        self.calls: List[Dict[str, Any]] = []

    async def call_tool(self, *, name: str, arguments: Dict[str, Any], read_timeout_seconds: Any = None) -> Any:
        self.calls.append({'name': name, 'arguments': arguments})
        return self._result

    async def list_tools(self, cursor: Optional[str] = None) -> SimpleNamespace:
        return SimpleNamespace(tools=self._tools, nextCursor=None)


def _server(result: SimpleNamespace, tools: Optional[List[Any]] = None) -> MCPServer:
    server = MCPServer(MCPServerConfigHTTP(url='http://mcp.test/mcp'))
    server._session = _FakeSession(result, tools)
    return server


def _call(server: MCPServer) -> Any:
    return asyncio.run(server._call_tool('evidence_search', {'query': 'retryLimit'}))


def test_structured_content_is_used_when_content_is_empty() -> None:
    payload = {'results': [{'value': 3}]}

    body, is_error = _call(_server(_result(content=[], structured=payload)))

    assert is_error is False
    assert json.loads(body) == payload


def test_empty_structured_result_differs_from_a_hit() -> None:
    hit_body, _ = _call(_server(_result(content=[], structured={'results': [{'value': 3}]})))
    miss_body, _ = _call(_server(_result(content=[], structured={'results': []})))

    assert json.loads(hit_body) == {'results': [{'value': 3}]}
    assert json.loads(miss_body) == {'results': []}
    assert hit_body != miss_body
    assert miss_body != EMPTY_RESPONSE


def test_empty_structured_object_is_preserved() -> None:
    body, _ = _call(_server(_result(content=[], structured={})))

    assert body == '{}'
    assert json.loads(body) == {}


def test_text_content_wins_over_structured_content() -> None:
    payload = {'results': [{'value': 3}]}

    body, _ = _call(_server(_result(content=[_text_block('plain answer')], structured=payload)))

    assert body == 'plain answer'


def test_mixed_content_preserves_existing_format() -> None:
    payload = {'results': []}

    body, _ = _call(_server(_result(content=[_text_block('answer'), _image_block()], structured=payload)))

    assert body == 'answer\n[image content omitted]'


def test_non_text_content_preserves_existing_format() -> None:
    body, _ = _call(_server(_result(content=[_image_block()], structured={'results': []})))

    assert body == '[image content omitted]'


def test_empty_response_marker_without_content_or_structured() -> None:
    body, _ = _call(_server(_result(content=[], structured=None)))

    assert body == EMPTY_RESPONSE


def test_is_error_with_text_is_prefixed_and_flagged() -> None:
    server = _server(_result(content=[_text_block('boom')], is_error=True))

    assert asyncio.run(server.call_tool('fail', {})) == '[error] boom'
    body, is_error = _call(server)
    assert body == 'boom'
    assert is_error is True


def test_is_error_with_structured_only_body_still_fails() -> None:
    payload = {'detail': 'payload'}
    tool = SimpleNamespace(name='evidence_search', description='search', inputSchema={})
    server = _server(_result(content=[], structured=payload, is_error=True), tools=[tool])

    body, is_error = _call(server)
    assert body == EMPTY_RESPONSE
    assert is_error is True
    assert asyncio.run(server.call_tool('evidence_search', {})) == f'[error] {EMPTY_RESPONSE}'

    async def _run() -> str:
        handlers, _ = await mcp_tools(server)
        call = ToolCall(id='c0', function=ToolFunction(name='evidence_search', arguments={'query': 'x'}))
        return await handlers['evidence_search'](call, None)

    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(_run())

    assert str(exc_info.value) == f'[error] {EMPTY_RESPONSE}'
