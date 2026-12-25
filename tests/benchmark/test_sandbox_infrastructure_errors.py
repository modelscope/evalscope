"""A sandbox that could not run the code must not grade the solution as wrong."""

import asyncio
from types import SimpleNamespace

import aiohttp
import pytest

pytest.importorskip('ms_enclave')

from ms_enclave.sandbox.model import CommandResult, ExecutionStatus, ToolResult  # noqa: E402
from ms_enclave.sandbox.tools.sandbox_tools.python_executor import PythonExecutor  # noqa: E402

from evalscope.api.metric import MetricUnavailableError  # noqa: E402
from evalscope.api.mixin.code_execution_sandbox_mixin import (  # noqa: E402
    EnclaveCodeExecutionBackend,
    add_completion_marker,
    reached_completion_marker,
)
from evalscope.api.registry import get_benchmark  # noqa: E402
from evalscope.config import TaskConfig  # noqa: E402
from evalscope.constants import ScoreStatus  # noqa: E402

PROBLEM = {
    'task_id': 'HumanEval/0',
    'prompt': 'def add(a, b):\n',
    'test': 'def check(candidate):\n    assert candidate(2, 3) == 5\n',
    'entry_point': 'add',
}
CORRECT = '    return a + b\n'


class _DeadPool:
    async def execute_tool(self, name, params):
        raise ConnectionError('docker daemon went away')


class _Pool:
    """Runs ms-enclave's own PythonExecutor against a stand-in container."""

    def __init__(self, container, wait_timeout=None):
        self.container = container
        self.manager = SimpleNamespace(config=SimpleNamespace(timeout=wait_timeout))

    async def execute_tool(self, name, params):
        return await PythonExecutor().execute(self.container, **params)


class _Container:
    """Stand-in Docker sandbox: uploads and runs as configured instead of talking to Docker."""

    def __init__(self, put_file=True, command=None):
        self._put_file, self._command = put_file, command

    async def put_file(self, path, content):
        if isinstance(self._put_file, Exception):
            raise self._put_file
        return self._put_file

    async def execute_command(self, command, timeout=None):
        if isinstance(self._command, Exception):
            raise self._command
        return self._command


class _FullPool:
    manager = SimpleNamespace(config=SimpleNamespace(timeout=1))

    async def execute_tool(self, name, params):
        # What LocalSandboxManager.execute_tool_in_pool raises when no sandbox frees up in time.
        raise TimeoutError('Timeout waiting for available sandbox from pool after 1s')


def _adapter_with_pool(monkeypatch, pool):
    adapter = get_benchmark('humaneval', TaskConfig(model='mock', datasets=['humaneval']))
    monkeypatch.setattr(type(adapter), 'use_sandbox', property(lambda self: True))
    backend = EnclaveCodeExecutionBackend(adapter._benchmark_meta, adapter._task_config)
    backend._pool_handle = pool
    adapter._backend = backend
    return adapter


def _adapter_with_dead_sandbox(monkeypatch):
    return _adapter_with_pool(monkeypatch, _DeadPool())


def test_transport_failure_is_not_a_failed_attempt(monkeypatch):
    adapter = _adapter_with_dead_sandbox(monkeypatch)
    with pytest.raises(MetricUnavailableError, match='docker daemon went away'):
        adapter.match_score(CORRECT, CORRECT, '', SimpleNamespace(metadata=PROBLEM))


def test_transport_failure_excludes_the_sample(monkeypatch):
    adapter = _adapter_with_dead_sandbox(monkeypatch)
    state = SimpleNamespace(
        completed=True, output=SimpleNamespace(completion=CORRECT), metadata=PROBLEM, target='',
        sample_id=0, group_id=0, target_reference=None,
    )
    monkeypatch.setattr(adapter, 'filter_prediction', lambda prediction, task_state: prediction)
    score = adapter.calculate_metrics(state).score
    assert score.status is ScoreStatus.EXCLUDED
    assert not score.value


def test_failing_solution_is_still_a_failed_attempt():
    program, marker = add_completion_marker('assert False')
    assert reached_completion_marker({'status': 'error', 'output': 'AssertionError'}, marker) is False


# Failures before the program runs are excluded, whether the pool raises or the executor returns them.
@pytest.mark.parametrize(
    'pool, reason',
    [
        pytest.param(_FullPool(), 'Timeout waiting for available sandbox', id='no-free-sandbox'),
        pytest.param(_Pool(_Container(put_file=False)), 'Failed to upload Python script', id='upload-refused'),
        pytest.param(
            _Pool(_Container(put_file=ConnectionError('docker daemon went away'))),
            'Execution failed: docker daemon went away',
            id='upload-connection-error',
        ),
        pytest.param(
            _Pool(_Container(command=RuntimeError('Container is not running'))),
            'Execution failed: Container is not running',
            id='exec-not-started',
        ),
    ],
)
def test_sandbox_could_not_run_the_program__sample_excluded(monkeypatch, pool, reason):
    adapter = _adapter_with_pool(monkeypatch, pool)
    with pytest.raises(MetricUnavailableError, match=reason):
        adapter.match_score(CORRECT, CORRECT, '', SimpleNamespace(metadata=PROBLEM))


# The program ran and did not pass: these stay failed attempts.
@pytest.mark.parametrize(
    'command',
    [
        pytest.param(
            CommandResult(
                command='python x.py', status=ExecutionStatus.ERROR, exit_code=1, stdout='',
                stderr='Traceback (most recent call last):\nAssertionError',
            ),
            id='tests-fail',
        ),
        pytest.param(
            CommandResult(
                command='python x.py', status=ExecutionStatus.TIMEOUT, exit_code=-1, stdout='',
                stderr='Command timed out after 3 seconds',
            ),
            id='program-exceeds-deadline',
        ),
    ],
)
def test_program_ran_and_failed__still_a_failed_attempt(monkeypatch, command):
    adapter = _adapter_with_pool(monkeypatch, _Pool(_Container(command=command)))
    score = adapter.match_score(CORRECT, CORRECT, '', SimpleNamespace(metadata=PROBLEM))
    assert not score.value['acc']


class _RemoteTimeoutPool:
    """A remote request that times out while the program may still be running."""

    manager = SimpleNamespace(config=SimpleNamespace(timeout=None))

    def __init__(self, raised=None, returned_error=None):
        self.raised, self.returned_error = raised, returned_error

    async def execute_tool(self, name, params):
        if self.raised is not None:
            raise self.raised
        # PythonExecutor's VolcEngine branch: the request timeout is the program's deadline.
        return ToolResult(tool_name=name, status=ExecutionStatus.ERROR, output='', error=self.returned_error)


def _wrapped_read_timeout():
    try:
        raise aiohttp.SocketTimeoutError('Timeout on reading data from socket')
    except aiohttp.ClientError as exc:
        try:
            raise RuntimeError(f'Failed to execute tool in pool: {exc}')  # as HttpSandboxManager does
        except RuntimeError as wrapped:
            return wrapped


@pytest.mark.parametrize(
    'pool',
    [
        pytest.param(_RemoteTimeoutPool(raised=_wrapped_read_timeout()), id='http-pool-read-timeout'),
        pytest.param(_RemoteTimeoutPool(raised=asyncio.TimeoutError()), id='raised-timeout'),
        pytest.param(_RemoteTimeoutPool(returned_error='Execution failed: '), id='volcengine-bare-timeout'),
        pytest.param(
            _RemoteTimeoutPool(returned_error='Execution failed: Timeout on reading data from socket'),
            id='volcengine-read-timeout',
        ),
    ],
)
def test_timeout_that_may_be_the_program__still_a_failed_attempt(monkeypatch, pool):
    # Excluding these would remove a program that never finishes from the denominator.
    adapter = _adapter_with_pool(monkeypatch, pool)
    score = adapter.match_score(CORRECT, CORRECT, '', SimpleNamespace(metadata=PROBLEM))
    assert not score.value['acc']


def test_wait_budget_follows_pool_wait_timeout():
    backend = EnclaveCodeExecutionBackend(
        get_benchmark('humaneval', TaskConfig(model='mock', datasets=['humaneval']))._benchmark_meta,
        TaskConfig(model='mock', datasets=['humaneval']),
    )
    backend._pool_handle = _Pool(_Container(), wait_timeout=42)
    assert backend._wait_budget() == 42
    backend._pool_handle = _Pool(_Container())
    assert backend._wait_budget() == 3600  # ms-enclave's default pool wait
