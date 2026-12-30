"""Regression tests for the borrowed Harbor trial workspace."""

import asyncio
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


class FakeEnvironment:
    """Record Harbor's exec kwargs and return a minimal Harbor exec result."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def exec(
        self,
        *,
        command: str,
        cwd: str | None,
        env: dict[str, str] | None,
        timeout_sec: int | None,
    ) -> Any:
        self.calls.append({'command': command, 'cwd': cwd, 'env': env, 'timeout_sec': timeout_sec})
        return SimpleNamespace(stdout='', stderr='', return_code=0)


@pytest.fixture
def workspace_cls(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import the runner with Harbor's BaseAgent stubbed out."""
    harbor = ModuleType('harbor')
    agents = ModuleType('harbor.agents')
    base = ModuleType('harbor.agents.base')
    base.BaseAgent = object
    agents.base = base
    harbor.agents = agents
    for module in (harbor, agents, base):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    from evalscope.agent.harbor.runner import TrialWorkspace

    return TrialWorkspace


@pytest.mark.parametrize(('timeout', 'expected'), [(1.5, 2), (5.9, 6), (0.4, 1), (2.0, 2)])
def test_exec_timeout_rounds_up_fractional_deadline(workspace_cls: Any, timeout: float, expected: int) -> None:
    env = FakeEnvironment()
    asyncio.run(workspace_cls(env, 'docker').exec(['true'], timeout=timeout))
    assert env.calls[0]['timeout_sec'] == expected


@pytest.mark.parametrize('timeout', [None, 0])
def test_exec_timeout_without_deadline(workspace_cls: Any, timeout: float | None) -> None:
    env = FakeEnvironment()
    asyncio.run(workspace_cls(env, 'docker').exec(['true'], timeout=timeout))
    assert env.calls[0]['timeout_sec'] is None
