"""Async client wrapper around the official ``mcp`` Python SDK.

Provides a single ``MCPServer`` async context manager that hides the
stdio / Streamable HTTP / SSE transport plumbing and exposes
``list_tools`` / ``call_tool`` that return EvalScope-friendly types.
"""

from __future__ import annotations

import datetime
import inspect
import json
from contextlib import AsyncExitStack
from types import TracebackType
from typing import Any, Dict, List, Optional, Tuple, Type

from evalscope.utils.import_utils import check_import
from evalscope.utils.logger import get_logger

from .types import MCPServerConfig, MCPServerConfigHTTP, MCPServerConfigSSE, MCPServerConfigStdio

logger = get_logger()

# Upper bound on ``tools/list`` pages followed, so a server that never stops returning cursors cannot hang discovery.
MAX_LIST_TOOLS_PAGES = 256


class MCPServer:
    """Async context manager wrapping a single MCP ``ClientSession``.

    Lifecycle::

        async with MCPServer(config) as server:
            tools = await server.list_tools()
            text = await server.call_tool('fetch', {'url': '...'})

    The ``mcp`` Python SDK (and its stdio / streamable_http transports)
    is imported lazily so that ``mcp`` becomes a soft optional dependency:
    benchmarks that don't use MCP servers do not need the package
    installed.
    """

    def __init__(self, config: MCPServerConfig, *, call_timeout: float = 60.0) -> None:
        self.config = config
        self._call_timeout = call_timeout
        self._stack: Optional[AsyncExitStack] = None
        self._session: Any = None  # mcp.ClientSession; typed as Any to keep import lazy

    @property
    def name(self) -> str:
        if self.config.name:
            return self.config.name
        if isinstance(self.config, MCPServerConfigStdio):
            return self.config.command
        return self.config.url

    async def __aenter__(self) -> 'MCPServer':
        check_import('mcp', extra='mcp', raise_error=True, feature_name='MCP server support')
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        self._stack = AsyncExitStack()
        try:
            if isinstance(self.config, MCPServerConfigStdio):
                params = StdioServerParameters(
                    command=self.config.command,
                    args=list(self.config.args),
                    env=dict(self.config.env) or None,
                    cwd=self.config.cwd,
                )
                read_stream, write_stream = await self._stack.enter_async_context(stdio_client(params))
            elif isinstance(self.config, MCPServerConfigHTTP):
                import httpx
                from mcp.client.streamable_http import streamable_http_client

                # Newer mcp SDK's ``streamable_http_client`` only accepts
                # ``url`` / ``http_client`` / ``terminate_on_close``: per-call
                # ``headers`` and ``timeout`` were moved to a caller-provided
                # ``httpx.AsyncClient``. We enter the client into our stack
                # so its connection pool is closed alongside the MCP session.
                http_client = httpx.AsyncClient(
                    headers=dict(self.config.headers) or None,
                    timeout=self.config.timeout,
                )
                await self._stack.enter_async_context(http_client)

                streams_ctx = streamable_http_client(
                    url=self.config.url,
                    http_client=http_client,
                )
                read_stream, write_stream, _ = await self._stack.enter_async_context(streams_ctx)
            elif isinstance(self.config, MCPServerConfigSSE):
                from mcp.client.sse import sse_client

                streams_ctx = sse_client(
                    url=self.config.url,
                    headers=dict(self.config.headers) or None,
                    timeout=self.config.timeout,
                    sse_read_timeout=self.config.sse_read_timeout,
                )
                read_stream, write_stream = await self._stack.enter_async_context(streams_ctx)
            else:
                raise TypeError(f'Unexpected MCP server config type: {type(self.config)!r}')

            self._session = await self._stack.enter_async_context(ClientSession(read_stream, write_stream))
            await self._session.initialize()
            logger.info(f'MCPServer[{self.name}]: initialised')
            return self
        except BaseException as exc:
            # MCP transport failures cancel the initializing task. Exit their
            # task groups in this same task to surface the underlying error.
            await self.__aexit__(type(exc), exc, exc.__traceback__)
            raise

    async def __aexit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> bool:
        if self._stack is not None:
            try:
                return await self._stack.__aexit__(exc_type, exc_val, exc_tb)
            finally:
                self._stack = None
                self._session = None
                logger.debug(f'MCPServer[{self.name}]: closed')
        return False

    async def list_tools(self) -> List[Any]:
        """Return the raw ``mcp.types.Tool`` list from the server, following ``nextCursor`` pages."""
        if self._session is None:
            raise RuntimeError('MCPServer not entered; use `async with MCPServer(cfg) as server:`')
        result = await self._session.list_tools()
        tools = list(result.tools)
        seen_cursors = set()
        pages = 1
        # ``cursor=`` was added in mcp 1.9; the session signature does not change across pages.
        supports_cursor = 'cursor' in inspect.signature(self._session.list_tools).parameters
        while result.nextCursor is not None:
            if result.nextCursor in seen_cursors:
                raise RuntimeError(
                    f'MCPServer[{self.name}]: tools/list repeated cursor {result.nextCursor!r}; '
                    'the server pagination is broken'
                )
            if not supports_cursor:
                logger.warning(f'MCPServer[{self.name}]: upgrade to mcp>=1.9 to list tools beyond the first page')
                break
            if pages >= MAX_LIST_TOOLS_PAGES:
                raise RuntimeError(
                    f'MCPServer[{self.name}]: tools/list still returned nextCursor after '
                    f'{MAX_LIST_TOOLS_PAGES} pages; refusing to paginate further'
                )
            seen_cursors.add(result.nextCursor)
            result = await self._session.list_tools(cursor=result.nextCursor)
            pages += 1
            tools.extend(result.tools)
        return tools

    async def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> str:
        """Invoke a tool and return a flat text observation.

        Concatenates all ``TextContent`` and text ``EmbeddedResource`` parts
        from the result; non-text content blocks are summarised by their
        ``type``.  Appends ``CallToolResult.structuredContent`` as JSON unless
        an existing text block already represents the same structured payload.
        When the MCP server signals an error (``CallToolResult.isError``),
        the textual error body is returned with an ``[error]`` prefix so the
        agent can react to it just like a normal tool failure.
        """
        body, is_error = await self._call_tool(name, arguments)
        return f'[error] {body}' if is_error else body

    async def _call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Tuple[str, bool]:
        """Like :meth:`call_tool`, but return ``(text, CallToolResult.isError)`` without the prefix."""
        if self._session is None:
            raise RuntimeError('MCPServer not entered; use `async with MCPServer(cfg) as server:`')

        result = await self._session.call_tool(
            name=name,
            arguments=arguments or {},
            read_timeout_seconds=datetime.timedelta(seconds=self._call_timeout),
        )

        body = _format_call_tool_result(result)
        return body, bool(result.isError)


def _canonical_json(value: Any) -> Optional[str]:
    """Serialize a JSON value canonically, or return ``None`` if it cannot be serialized."""
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, default=str)
    except (ValueError, TypeError, RecursionError):
        return None


def _text_matches_json(text: str, target_canonical: Optional[str]) -> bool:
    """Return True when ``text`` parses as JSON semantically equal to ``target_canonical``."""
    if target_canonical is None:
        return False
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError, RecursionError):
        return False
    return _canonical_json(parsed) == target_canonical


def _structured_content_is_redundant(text_blocks: List[str], structured: Any) -> bool:
    """Return True when ``text_blocks`` already convey ``structured`` completely."""
    if not text_blocks:
        return False

    # Check FastMCP's ``{"result": value}`` wrapper before attempting JSON parsing
    # on large or deeply nested plain-text payloads.
    if isinstance(structured, dict) and list(structured.keys()) == ['result']:
        wrapped = structured['result']
        if isinstance(wrapped, str) and text_blocks == [wrapped]:
            return True
        if isinstance(wrapped, list) and len(text_blocks) == len(wrapped):
            if all(
                (text == item if isinstance(item, str) else _text_matches_json(text, _canonical_json(item)))
                for text, item in zip(text_blocks, wrapped)
            ):
                return True

    canonical_structured = _canonical_json(structured)
    if any(_text_matches_json(text, canonical_structured) for text in text_blocks):
        return True

    if isinstance(structured, dict) and list(structured.keys()) == ['result']:
        canonical_wrapped = _canonical_json(structured['result'])
        return any(_text_matches_json(text, canonical_wrapped) for text in text_blocks)

    return False


def _format_call_tool_result(result: Any) -> str:
    """Render an MCP ``CallToolResult`` into a plain-text tool observation."""
    parts: List[str] = []
    text_blocks: List[str] = []

    for block in result.content or []:
        block_type = getattr(block, 'type', None)
        if block_type == 'text':
            text = getattr(block, 'text', None)
            if isinstance(text, str) and text.strip():
                parts.append(text)
                text_blocks.append(text)
        elif block_type == 'resource':
            resource = getattr(block, 'resource', None)
            resource_text = getattr(resource, 'text', None)
            if isinstance(resource_text, str):
                if resource_text.strip():
                    parts.append(resource_text)
                    text_blocks.append(resource_text)
            else:
                parts.append('[resource content omitted]')
        else:
            parts.append(f'[{block_type or "non-text"} content omitted]')

    structured = getattr(result, 'structuredContent', None)
    if structured is None:
        structured = getattr(result, 'structured_content', None)
    if structured is not None and not _structured_content_is_redundant(text_blocks, structured):
        parts.append(json.dumps(structured, ensure_ascii=False, default=str))

    return '\n'.join(parts) or '(empty MCP response)'


__all__ = ['MCPServer']
