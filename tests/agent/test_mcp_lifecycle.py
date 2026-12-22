"""MCP initialization failures must preserve errors and release transport resources."""

import asyncio
import inspect
import json
import unittest
from types import SimpleNamespace
from typing import Any, List, Optional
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


class TestMCPToolResultFormatting(unittest.TestCase):
    """``tools/call`` preserves text embedded resources and structuredContent."""

    def tearDown(self) -> None:
        AsyncioLoopRunner.shutdown_for_thread()

    @staticmethod
    def _supports_structured_content() -> bool:
        from mcp import types

        return 'structuredContent' in getattr(types.CallToolResult, 'model_fields', {})

    def _require_memory_call_tool_support(self) -> None:
        try:
            from mcp import ClientSession
            from mcp.server.lowlevel import Server  # noqa: F401
            from mcp.shared.memory import create_connected_server_and_client_session  # noqa: F401
        except ImportError:
            self.skipTest('Installed mcp SDK lacks in-memory lowlevel server support')
        if 'read_timeout_seconds' not in inspect.signature(ClientSession.call_tool).parameters:
            self.skipTest('Installed mcp SDK ClientSession.call_tool lacks read_timeout_seconds')

    def test_embedded_text_resource_and_blob_resource(self) -> None:
        self._require_memory_call_tool_support()
        from mcp import types
        from mcp.server.lowlevel import Server
        from mcp.shared.memory import create_connected_server_and_client_session

        app = Server('resources')

        @app.list_tools()
        async def list_tools() -> List[types.Tool]:
            return [
                types.Tool(name='text_resource', inputSchema={'type': 'object'}),
                types.Tool(name='blob_resource', inputSchema={'type': 'object'}),
            ]

        @app.call_tool()
        async def handle_call(name: str, arguments: dict[str, Any]) -> Any:
            del arguments
            if name == 'text_resource':
                return [
                    types.EmbeddedResource(
                        type='resource',
                        resource=types.TextResourceContents(
                            uri='file:///notes.md',
                            mimeType='text/markdown',
                            text='embedded note body',
                        ),
                    )
                ]
            if name == 'blob_resource':
                return [
                    types.EmbeddedResource(
                        type='resource',
                        resource=types.BlobResourceContents(
                            uri='file:///blob.bin',
                            mimeType='application/octet-stream',
                            blob='YWJj',
                        ),
                    )
                ]
            raise ValueError(name)

        async def run() -> tuple[str, str]:
            async with create_connected_server_and_client_session(app) as session:
                server = MCPServer(MCPServerConfigHTTP(url='http://mcp.test/mcp'))
                server._session = session
                text_out = await server.call_tool('text_resource')
                blob_out = await server.call_tool('blob_resource')
                return text_out, blob_out

        text_out, blob_out = AsyncioLoopRunner.run(run(), timeout=10)
        self.assertEqual(text_out, 'embedded note body')
        self.assertEqual(blob_out, '[resource content omitted]')

    def test_structured_content_memory_server_roundtrip(self) -> None:
        self._require_memory_call_tool_support()
        if not self._supports_structured_content():
            self.skipTest('Installed mcp SDK does not support structuredContent')

        from mcp import types
        from mcp.server.lowlevel import Server
        from mcp.shared.memory import create_connected_server_and_client_session

        app = Server('structured')

        @app.list_tools()
        async def list_tools() -> List[types.Tool]:
            return [
                types.Tool(name='structured_only', inputSchema={'type': 'object'}),
                types.Tool(name='summary_with_structured', inputSchema={'type': 'object'}),
            ]

        @app.call_tool()
        async def handle_call(name: str, arguments: dict[str, Any]) -> Any:
            del arguments
            if name == 'structured_only':
                return ([], {'status': 'ok', 'count': 2})
            if name == 'summary_with_structured':
                return (
                    [types.TextContent(type='text', text='Found 2 items')],
                    {'ids': [7, 9], 'next': 'p2'},
                )
            raise ValueError(name)

        async def run() -> tuple[str, str]:
            async with create_connected_server_and_client_session(app) as session:
                server = MCPServer(MCPServerConfigHTTP(url='http://mcp.test/mcp'))
                server._session = session
                structured_out = await server.call_tool('structured_only')
                summary_out = await server.call_tool('summary_with_structured')
                return structured_out, summary_out

        structured_out, summary_out = AsyncioLoopRunner.run(run(), timeout=10)
        self.assertEqual(json.loads(structured_out), {'status': 'ok', 'count': 2})
        summary_lines = summary_out.splitlines()
        self.assertEqual(summary_lines[0], 'Found 2 items')
        self.assertEqual(json.loads(summary_lines[1]), {'ids': [7, 9], 'next': 'p2'})

    def test_fastmcp_wrapped_result_not_duplicated(self) -> None:
        self._require_memory_call_tool_support()
        if not self._supports_structured_content():
            self.skipTest('Installed mcp SDK does not support structuredContent')
        try:
            from mcp.server.fastmcp import FastMCP
        except ImportError:
            self.skipTest('Installed mcp SDK lacks FastMCP')
        from mcp.shared.memory import create_connected_server_and_client_session

        deep_json = '[' * 12000 + '0' + ']' * 12000
        app = FastMCP('fastmcp_shapes')

        @app.tool()
        def get_word() -> str:
            return 'hello'

        @app.tool()
        def get_words() -> List[str]:
            return ['hello', 'there']

        @app.tool()
        def get_dict() -> dict[str, str]:
            return {'word': 'hello'}

        @app.tool()
        def get_deep_json() -> str:
            return deep_json

        async def run() -> tuple[str, str, str, str]:
            async with create_connected_server_and_client_session(app._mcp_server) as session:
                server = MCPServer(MCPServerConfigHTTP(url='http://mcp.test/mcp'))
                server._session = session
                word_out = await server.call_tool('get_word')
                words_out = await server.call_tool('get_words')
                dict_out = await server.call_tool('get_dict')
                deep_out = await server.call_tool('get_deep_json')
                return word_out, words_out, dict_out, deep_out

        word_out, words_out, dict_out, deep_out = AsyncioLoopRunner.run(run(), timeout=10)
        self.assertEqual(word_out, 'hello')
        self.assertEqual(words_out, 'hello\nthere')
        self.assertEqual(json.loads(dict_out), {'word': 'hello'})
        self.assertEqual(deep_out, deep_json)

    def test_structured_content_fallback_and_deduplication(self) -> None:
        from mcp import types

        deep_json = '[' * 12000 + '0' + ']' * 12000

        def make_result(
            content: List[Any],
            structured: Any = None,
            is_error: bool = False,
        ) -> Any:
            if self._supports_structured_content():
                return types.CallToolResult(
                    content=content,
                    structuredContent=structured,
                    isError=is_error,
                )
            return SimpleNamespace(content=content, structuredContent=structured, isError=is_error)

        cases = [
            (
                'embedded_text_resource',
                make_result(
                    [
                        types.EmbeddedResource(
                            type='resource',
                            resource=types.TextResourceContents(uri='file:///notes.md', text='embedded note body'),
                        )
                    ],
                ),
                'embedded note body',
                False,
            ),
            (
                'embedded_blob_resource',
                make_result(
                    [
                        types.EmbeddedResource(
                            type='resource',
                            resource=types.BlobResourceContents(uri='file:///blob.bin', blob='YWJj'),
                        )
                    ],
                ),
                '[resource content omitted]',
                False,
            ),
            (
                'structured_only',
                make_result([], {'status': 'ok', 'count': 2}),
                '{"status": "ok", "count": 2}',
                False,
            ),
            (
                'structured_empty_dict',
                make_result([], {}),
                '{}',
                False,
            ),
            (
                'image_plus_structured',
                make_result(
                    [types.ImageContent(type='image', data='YWJj', mimeType='image/png')],
                    {'width': 800},
                ),
                '[image content omitted]\n{"width": 800}',
                False,
            ),
            (
                'text_summary_with_structured_content',
                make_result(
                    [types.TextContent(type='text', text='Found 2')],
                    {'ids': [7, 9], 'next': 'p2'},
                ),
                'Found 2\n{"ids": [7, 9], "next": "p2"}',
                False,
            ),
            (
                'embedded_resource_with_structured_content',
                make_result(
                    [
                        types.EmbeddedResource(
                            type='resource',
                            resource=types.TextResourceContents(uri='file:///note', text='notes'),
                        )
                    ],
                    {'ids': [7, 9], 'next': 'p2'},
                ),
                'notes\n{"ids": [7, 9], "next": "p2"}',
                False,
            ),
            (
                'partial_json_text_with_structured_content',
                make_result(
                    [types.TextContent(type='text', text='{"ids": [7, 9]}')],
                    {'ids': [7, 9], 'next': 'p2'},
                ),
                '{"ids": [7, 9]}\n{"ids": [7, 9], "next": "p2"}',
                False,
            ),
            (
                'equivalent_json_different_formatting',
                make_result(
                    [types.TextContent(type='text', text='{\n  "next": "p2",\n  "ids": [7, 9]\n}')],
                    {'ids': [7, 9], 'next': 'p2'},
                ),
                '{\n  "next": "p2",\n  "ids": [7, 9]\n}',
                False,
            ),
            (
                'deeply_nested_json_text_does_not_raise_recursion_error',
                make_result(
                    [types.TextContent(type='text', text=deep_json)],
                    {'note': 'extra'},
                ),
                f'{deep_json}\n{{"note": "extra"}}',
                False,
            ),
            (
                'whitespace_text_falls_back_to_structured',
                make_result(
                    [types.TextContent(type='text', text=' \t\n')],
                    {'fallback': True},
                ),
                '{"fallback": true}',
                False,
            ),
            (
                'whitespace_embedded_resource_falls_back_to_structured',
                make_result(
                    [
                        types.EmbeddedResource(
                            type='resource',
                            resource=types.TextResourceContents(uri='file:///empty', text='  '),
                        )
                    ],
                    {'fallback': True},
                ),
                '{"fallback": true}',
                False,
            ),
            (
                'mixed_content_order_preserves_indentation',
                make_result(
                    [
                        types.TextContent(type='text', text='  hello '),
                        types.EmbeddedResource(
                            type='resource',
                            resource=types.TextResourceContents(uri='file:///doc', text='doc'),
                        ),
                        types.TextContent(type='text', text='end'),
                    ],
                ),
                '  hello \ndoc\nend',
                False,
            ),
            (
                'error_with_structured_content',
                make_result([], {'code': 'E_NOT_FOUND'}, is_error=True),
                '[error] {"code": "E_NOT_FOUND"}',
                True,
            ),
            (
                'error_text_with_structured_details',
                make_result(
                    [types.TextContent(type='text', text='Failed')],
                    {'code': 'E_NOT_FOUND'},
                    is_error=True,
                ),
                '[error] Failed\n{"code": "E_NOT_FOUND"}',
                True,
            ),
        ]

        for label, result, expected_call_out, expected_is_error in cases:
            with self.subTest(case=label):

                class Session:

                    async def call_tool(self, **_kwargs: Any) -> Any:
                        return result

                server = MCPServer(MCPServerConfigHTTP(url='http://mcp.test/mcp'))
                server._session = Session()
                body, is_error = AsyncioLoopRunner.run(server._call_tool('tool'), timeout=10)
                formatted = AsyncioLoopRunner.run(server.call_tool('tool'), timeout=10)
                self.assertEqual(is_error, expected_is_error)
                self.assertEqual(formatted, expected_call_out)
                if expected_is_error:
                    self.assertEqual(f'[error] {body}', expected_call_out)
                else:
                    self.assertEqual(body, expected_call_out)
