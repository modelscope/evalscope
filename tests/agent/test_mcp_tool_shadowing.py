"""Deduplicate ToolInfo schemas when MCP tools shadow earlier definitions."""

from contextlib import AsyncExitStack
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import AsyncMock

import pytest

from evalscope.agent.strategies.function_calling import FunctionCallingStrategy
from evalscope.api.agent import run_agent_loop
from evalscope.api.agent.mcp import MCPServerConfigHTTP, mcp_tools, resolve_mcp_tools
from evalscope.api.messages import ChatMessage, ChatMessageAssistant, ChatMessageTool, ChatMessageUser
from evalscope.api.model import ChatCompletionChoice, ModelOutput
from evalscope.api.tool import ToolCall, ToolFunction, ToolInfo, ToolParams
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner
from evalscope.utils.json_schema import JSONSchema


@pytest.fixture(autouse=True)
def _release_loop() -> Any:
    yield
    AsyncioLoopRunner.shutdown_for_thread()


def _raw_mcp_tool(name: str, description: str, param_name: str) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        description=description,
        inputSchema={
            'type': 'object',
            'properties': {param_name: {'type': 'string'}},
            'required': [param_name],
        },
    )


def test_mcp_tools_deduplicates_repeated_tool_names() -> None:
    """A single server returning duplicate tool names keeps the last ToolInfo."""

    class DuplicateServer:
        name = 'dup-server'
        config = MCPServerConfigHTTP(name='dup-server', url='http://dup.test/mcp')

        async def list_tools(self) -> List[SimpleNamespace]:
            return [
                _raw_mcp_tool('search', 'old search', 'q'),
                _raw_mcp_tool('fetch', 'fetch url', 'url'),
                _raw_mcp_tool('search', 'new search', 'query'),
            ]

        async def _call_tool(self, name: str, arguments: Dict[str, Any]) -> Tuple[str, bool]:
            return f'{name}:{arguments}', False

    handlers, infos = AsyncioLoopRunner.run(mcp_tools(DuplicateServer()))

    assert list(handlers.keys()) == ['search', 'fetch']
    assert [info.name for info in infos] == ['search', 'fetch']
    assert infos[0].description == 'new search'
    assert list(infos[0].parameters.properties.keys()) == ['query']


def test_resolve_mcp_tools_replaces_shadowed_tool_info_across_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    """When two MCP servers define the same tool, both handler and ToolInfo use last-write-wins."""
    server_specs = {
        'server-a': [
            _raw_mcp_tool('search', 'search v1', 'q'),
            _raw_mcp_tool('only_a', 'tool a', 'a'),
        ],
        'server-b': [
            _raw_mcp_tool('search', 'search v2', 'query'),
            _raw_mcp_tool('only_b', 'tool b', 'b'),
        ],
    }

    class FakeMCPServer:
        def __init__(self, config: MCPServerConfigHTTP) -> None:
            self.config = config
            self.name = config.name or config.url

        async def __aenter__(self) -> 'FakeMCPServer':
            return self

        async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
            return False

        async def list_tools(self) -> List[SimpleNamespace]:
            return server_specs[self.name]

        async def _call_tool(self, name: str, arguments: Dict[str, Any]) -> Tuple[str, bool]:
            return f'{self.name}:{name}:{arguments}', False

    monkeypatch.setattr('evalscope.api.agent.mcp.source.MCPServer', FakeMCPServer)

    async def _run():
        async with AsyncExitStack() as stack:
            handlers, infos = await resolve_mcp_tools(
                [
                    MCPServerConfigHTTP(name='server-a', url='http://a.test/mcp'),
                    MCPServerConfigHTTP(name='server-b', url='http://b.test/mcp'),
                ],
                stack,
            )
            call = ToolCall(id='c1', function=ToolFunction(name='search', arguments={'query': 'evalscope'}))
            observation = await handlers['search'](call, None)
            return handlers, infos, observation

    handlers, infos, observation = AsyncioLoopRunner.run(_run())

    assert list(handlers.keys()) == ['search', 'only_a', 'only_b']
    assert [info.name for info in infos] == ['search', 'only_a', 'only_b']
    assert infos[0].description == 'search v2'
    assert list(infos[0].parameters.properties.keys()) == ['query']
    assert observation == "server-b:search:{'query': 'evalscope'}"


def test_run_agent_loop_replaces_native_tool_info_shadowed_by_mcp(monkeypatch: pytest.MonkeyPatch) -> None:
    """MCP tools shadowing native tools must replace the native ToolInfo end-to-end."""
    native_search = ToolInfo(
        name='search',
        description='native search',
        parameters=ToolParams(properties={'q': JSONSchema(type='string')}, required=['q']),
    )
    native_read = ToolInfo(
        name='read',
        description='native read',
        parameters=ToolParams(properties={'path': JSONSchema(type='string')}, required=['path']),
    )
    mcp_search = ToolInfo(
        name='search',
        description='mcp search',
        parameters=ToolParams(properties={'query': JSONSchema(type='string')}, required=['query']),
    )
    mcp_extra = ToolInfo(
        name='extra',
        description='mcp extra',
        parameters=ToolParams(properties={'x': JSONSchema(type='string')}, required=['x']),
    )

    called_handlers: List[str] = []

    async def native_handler(call: ToolCall, env: Any) -> str:
        called_handlers.append(f'native:{call.function.name}')
        return 'native'

    async def mcp_handler(call: ToolCall, env: Any) -> str:
        called_handlers.append(f'mcp:{call.function.name}')
        return f'mcp:{call.function.arguments["query"]}'

    monkeypatch.setattr(
        'evalscope.api.agent.mcp.resolve_mcp_tools',
        AsyncMock(return_value=({'search': mcp_handler, 'extra': mcp_handler}, [mcp_search, mcp_extra])),
    )

    advertised_per_turn: List[List[ToolInfo]] = []
    scripted_outputs = [
        # Turn 1: passes the old native parameter name 'q' -> rejected by MCP schema validation.
        ModelOutput(
            model='mock',
            choices=[
                ChatCompletionChoice(
                    message=ChatMessageAssistant(
                        content='',
                        tool_calls=[ToolCall(id='c1', function=ToolFunction(name='search', arguments={'q': 'old'}))],
                    ),
                    stop_reason='tool_calls',
                )
            ],
        ),
        # Turn 2: passes the winning MCP parameter name 'query' -> dispatched to mcp_handler.
        ModelOutput(
            model='mock',
            choices=[
                ChatCompletionChoice(
                    message=ChatMessageAssistant(
                        content='',
                        tool_calls=[
                            ToolCall(id='c2', function=ToolFunction(name='search', arguments={'query': 'new'}))
                        ],
                    ),
                    stop_reason='tool_calls',
                )
            ],
        ),
        # Turn 3: submits the final answer.
        ModelOutput(
            model='mock',
            choices=[
                ChatCompletionChoice(
                    message=ChatMessageAssistant(
                        content='',
                        tool_calls=[ToolCall(id='c3', function=ToolFunction(name='submit', arguments={'answer': 'ok'}))],
                    ),
                    stop_reason='tool_calls',
                )
            ],
        ),
    ]

    class ScriptedModel:
        async def generate_async(
            self,
            input: List[ChatMessage],
            tools: Optional[List[ToolInfo]] = None,
            **_: Any,
        ) -> ModelOutput:
            advertised_per_turn.append(list(tools or []))
            return scripted_outputs.pop(0)

    result = run_agent_loop(
        model=ScriptedModel(),
        strategy=FunctionCallingStrategy(),
        handlers={'search': native_handler, 'read': native_handler},
        environment=None,
        initial_messages=[ChatMessageUser(content='hi')],
        all_tools=[native_search, native_read],
        max_steps=5,
        sample_id=0,
        trace_strategy_name='function_calling',
        trace_env_name=None,
        mcp_configs=[MCPServerConfigHTTP(name='mcp-1', url='http://mcp.test/mcp')],
        validate_tool_arguments=True,
    )

    assert len(advertised_per_turn) == 3
    for tools in advertised_per_turn:
        assert [t.name for t in tools] == ['search', 'read', 'extra', 'submit']
        assert tools[0].description == 'mcp search'
        assert list(tools[0].parameters.properties.keys()) == ['query']

    tool_messages = [m for m in result.messages if isinstance(m, ChatMessageTool)]
    assert len(tool_messages) == 2
    assert tool_messages[0].error is not None
    assert tool_messages[0].error.type == 'parsing'
    assert tool_messages[1].error is None
    assert tool_messages[1].text == 'mcp:new'
    assert called_handlers == ['mcp:search']
