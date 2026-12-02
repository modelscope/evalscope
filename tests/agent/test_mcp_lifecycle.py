"""MCP initialization failures must preserve errors and release transport resources."""

import asyncio
import unittest
from types import SimpleNamespace
from typing import List, Optional
from unittest.mock import patch

import httpx
import pytest

pytest.importorskip('mcp')

from evalscope.api.agent.mcp import MCPServer, MCPServerConfigHTTP
from evalscope.api.agent.mcp.client import MAX_LIST_TOOLS_PAGES
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner


def _exception_leaves(error: BaseException) -> List[BaseException]:
    children = getattr(error, 'exceptions', None)
    if children is None:
        return [error]
    return [leaf for child in children for leaf in _exception_leaves(child)]


class TestMCPInitialization(unittest.TestCase):
    """Exercise the real MCP SDK with deterministic HTTP transports."""

    def tearDown(self) -> None:
        AsyncioLoopRunner.shutdown_for_thread()

    def test_http_failure_preserves_cause(self) -> None:
        """The synchronous bridge must expose connection and HTTP errors, not cancellation."""
        for status in (None, 401, 500):
            with self.subTest(status=status):
                def respond(request: httpx.Request) -> httpx.Response:
                    if status is None:
                        raise httpx.ConnectError('connection refused', request=request)
                    return httpx.Response(status, request=request)

                client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
                server = MCPServer(MCPServerConfigHTTP(url='http://mcp.test/mcp'))

                async def run() -> None:
                    async with server:
                        self.fail('Initialization must fail')

                with patch('httpx.AsyncClient', return_value=client):
                    with self.assertRaises(BaseException) as caught:
                        AsyncioLoopRunner.run(run(), timeout=5)

                expected = httpx.ConnectError if status is None else httpx.HTTPStatusError
                leaves = _exception_leaves(caught.exception)
                self.assertTrue(any(isinstance(error, expected) for error in leaves), repr(caught.exception))
                self.assertTrue(client.is_closed)
                with self.assertRaisesRegex(RuntimeError, 'MCPServer not entered'):
                    AsyncioLoopRunner.run(server.list_tools(), timeout=5)

    def test_cancel_initialization_closes_transport(self) -> None:
        """External cancellation stays cancellation, while the HTTP client is closed."""
        async def run() -> None:
            started = asyncio.Event()

            async def respond(request: httpx.Request) -> httpx.Response:
                started.set()
                await asyncio.Future()
                raise AssertionError('Request must be cancelled')

            client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            server = MCPServer(MCPServerConfigHTTP(url='http://mcp.test/mcp'))

            async def connect() -> None:
                async with server:
                    self.fail('Initialization must be cancelled')

            with patch('httpx.AsyncClient', return_value=client):
                task = asyncio.create_task(connect())
                try:
                    await asyncio.wait_for(started.wait(), timeout=5)
                finally:
                    task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            self.assertTrue(client.is_closed)
            with self.assertRaisesRegex(RuntimeError, 'MCPServer not entered'):
                await server.list_tools()

        AsyncioLoopRunner.run(run(), timeout=10)


class TestMCPToolPagination(unittest.TestCase):
    """``tools/list`` is paginated: every page must reach the caller."""

    def tearDown(self) -> None:
        AsyncioLoopRunner.shutdown_for_thread()

    def test_list_tools_follows_next_cursor(self) -> None:
        from mcp import types
        from mcp.server.lowlevel import Server
        from mcp.shared.memory import create_connected_server_and_client_session

        pages = {None: ('first', 'page-2'), 'page-2': ('second', None)}
        app = Server('paged')

        @app.list_tools()
        async def list_page(request: types.ListToolsRequest) -> types.ListToolsResult:
            cursor = request.params.cursor if request.params else None
            name, next_cursor = pages[cursor]
            tool = types.Tool(name=name, inputSchema={'type': 'object'})
            return types.ListToolsResult(tools=[tool], nextCursor=next_cursor)

        async def run() -> List[str]:
            async with create_connected_server_and_client_session(app) as session:
                server = MCPServer(MCPServerConfigHTTP(url='http://mcp.test/mcp'))
                server._session = session
                return [tool.name for tool in await server.list_tools()]

        self.assertEqual(AsyncioLoopRunner.run(run(), timeout=10), ['first', 'second'])

    def test_list_tools_with_older_session_signatures(self) -> None:
        """mcp 1.9-1.17 only takes ``cursor``; earlier releases take no argument."""

        def page(name: str, next_cursor: Optional[str]) -> SimpleNamespace:
            return SimpleNamespace(tools=[SimpleNamespace(name=name)], nextCursor=next_cursor)

        class CursorSession:
            async def list_tools(self, cursor: Optional[str] = None) -> SimpleNamespace:
                return page('second', None) if cursor == 'page-2' else page('first', 'page-2')

        class NoCursorSession:
            async def list_tools(self) -> SimpleNamespace:
                return page('first', 'page-2')

        for session, expected in ((CursorSession(), ['first', 'second']), (NoCursorSession(), ['first'])):
            with self.subTest(session=type(session).__name__):
                server = MCPServer(MCPServerConfigHTTP(url='http://mcp.test/mcp'))
                server._session = session
                tools = AsyncioLoopRunner.run(server.list_tools(), timeout=10)
                self.assertEqual([tool.name for tool in tools], expected)

    def test_list_tools_page_cap(self) -> None:
        """The 256th page is accepted; a 256th page that still has a cursor is an error."""

        def make_session(last_page_cursor: Optional[str]):

            class Session:

                async def list_tools(self, cursor: Optional[str] = None) -> SimpleNamespace:
                    index = 1 if cursor is None else int(cursor)
                    next_cursor = str(index + 1) if index < MAX_LIST_TOOLS_PAGES else last_page_cursor
                    return SimpleNamespace(tools=[SimpleNamespace(name=f't{index}')], nextCursor=next_cursor)

            return Session()

        server = MCPServer(MCPServerConfigHTTP(url='http://mcp.test/mcp'))
        server._session = make_session(None)
        tools = AsyncioLoopRunner.run(server.list_tools(), timeout=10)
        self.assertEqual(len(tools), MAX_LIST_TOOLS_PAGES)

        server._session = make_session('more')
        with self.assertRaisesRegex(RuntimeError, str(MAX_LIST_TOOLS_PAGES)):
            AsyncioLoopRunner.run(server.list_tools(), timeout=10)

    def test_list_tools_repeated_cursor_raises(self) -> None:
        """A server that repeats a cursor is a discovery error, not a silent partial list."""

        class Session:

            async def list_tools(self, cursor: Optional[str] = None) -> SimpleNamespace:
                name = 'first' if cursor is None else 'second'
                return SimpleNamespace(tools=[SimpleNamespace(name=name)], nextCursor='same')

        server = MCPServer(MCPServerConfigHTTP(url='http://mcp.test/mcp'))
        server._session = Session()
        with self.assertRaisesRegex(RuntimeError, 'repeated cursor'):
            AsyncioLoopRunner.run(server.list_tools(), timeout=10)
