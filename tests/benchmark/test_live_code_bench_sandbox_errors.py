"""Sandbox infrastructure failures must reach the caller instead of being scored as wrong answers."""
import json
from typing import Any, Dict

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.mixin import CodeExecutionSandboxMixin
from evalscope.api.registry import BENCHMARK_REGISTRY
from evalscope.benchmarks.live_code_bench.live_code_bench_adapter import LiveCodeBenchAdapter
from evalscope.benchmarks.live_code_bench.sandbox_evaluate_utils import (
    _evaluate_call_based_in_sandbox,
    _evaluate_stdio_in_sandbox,
    evaluate_in_sandbox,
)

CALL_BASED_SAMPLE = json.dumps({'inputs': ['1'], 'outputs': ['1'], 'fn_name': 'f'})
STDIO_SAMPLE = json.dumps({'inputs': ['1'], 'outputs': ['1']})


class _FailingSandbox:
    """Stand-in for an adapter whose sandbox engine is unavailable."""

    def execute_code_in_sandbox(self, code: str, timeout: int, language: str) -> Dict[str, Any]:
        raise RuntimeError('sandbox engine unavailable')


def test_call_based_sandbox_engine_error_propagates() -> None:
    with pytest.raises(RuntimeError, match='sandbox engine unavailable'):
        evaluate_in_sandbox(_FailingSandbox(), 'def f(x): return x', CALL_BASED_SAMPLE)


def test_stdio_sandbox_engine_error_propagates() -> None:
    with pytest.raises(RuntimeError, match='sandbox engine unavailable'):
        evaluate_in_sandbox(_FailingSandbox(), 'print(1)', STDIO_SAMPLE)


def test_malformed_evaluation_sample_propagates() -> None:
    with pytest.raises(ValueError):
        evaluate_in_sandbox(_FailingSandbox(), 'def f(x): return x', 'not valid json')


def test_call_based_helper_propagates_sandbox_engine_error() -> None:
    with pytest.raises(RuntimeError, match='sandbox engine unavailable'):
        _evaluate_call_based_in_sandbox(
            _FailingSandbox(), code='def f(x): return x', inputs=['1'], outputs=['1'], fn_name='f', timeout=5,
            debug=False
        )


def test_stdio_helper_propagates_sandbox_engine_error() -> None:
    with pytest.raises(RuntimeError, match='sandbox engine unavailable'):
        _evaluate_stdio_in_sandbox(
            _FailingSandbox(), code='print(1)', inputs=['1'], outputs=['1'], timeout=5, debug=False
        )


def test_match_score_reports_sandbox_infrastructure_error(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = LiveCodeBenchAdapter(benchmark_meta=BENCHMARK_REGISTRY['live_code_bench'])
    monkeypatch.setattr(CodeExecutionSandboxMixin, 'use_sandbox', True)
    monkeypatch.setattr(adapter, 'execute_code_in_sandbox', _FailingSandbox().execute_code_in_sandbox)

    sample = Sample(input='', target='', metadata={'evaluation_sample': CALL_BASED_SAMPLE})
    score = adapter.match_score('', '', '', TaskState(model='mock', sample=sample))

    assert score.value == {'acc': False}
    assert score.metadata['error'] == 'sandbox engine unavailable'
    assert score.metadata['execution_method'] == 'sandbox'
    assert score.explanation == 'Sandbox evaluation failed: sandbox engine unavailable'


def test_per_test_case_execution_failure_stays_a_wrong_answer() -> None:
    class _ErrorResultSandbox:

        def execute_code_in_sandbox(self, code: str, timeout: int, language: str) -> Dict[str, Any]:
            return {'status': 'error', 'output': ''}

    passed, details = evaluate_in_sandbox(_ErrorResultSandbox(), 'def f(x): return x', CALL_BASED_SAMPLE)

    assert passed is False
    assert 'error' not in details
    assert details['total_tests'] == 1
    assert details['failed_cases']
