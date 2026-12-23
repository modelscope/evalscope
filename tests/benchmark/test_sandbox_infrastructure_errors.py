"""A sandbox that could not run the code must not grade the solution as wrong."""

from types import SimpleNamespace

import pytest

pytest.importorskip('ms_enclave')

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


def _adapter_with_dead_sandbox(monkeypatch):
    adapter = get_benchmark('humaneval', TaskConfig(model='mock', datasets=['humaneval']))
    monkeypatch.setattr(type(adapter), 'use_sandbox', property(lambda self: True))
    backend = EnclaveCodeExecutionBackend(adapter._benchmark_meta, adapter._task_config)
    backend._pool_handle = _DeadPool()
    adapter._backend = backend
    return adapter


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
