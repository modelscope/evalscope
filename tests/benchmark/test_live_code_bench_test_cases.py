"""LiveCodeBench must have a verdict for a real test before it can award credit."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evalscope.benchmarks.live_code_bench.live_code_bench_adapter import LiveCodeBenchAdapter
from evalscope.benchmarks.live_code_bench.pass_k_utils import compute_metrics_from_results


@pytest.mark.parametrize('sandbox', [False, True])
@pytest.mark.parametrize('fn_name', [None, 'solve'])
@pytest.mark.parametrize('inputs,outputs', [([], []), (['1', '2'], ['1']), (['1'], ['1', '2'])])
def test_incomplete_cases_cannot_pass(
    monkeypatch: pytest.MonkeyPatch, sandbox: bool, fn_name: str | None, inputs: list[str], outputs: list[str]
) -> None:
    local = Mock(return_value=([True], {}))
    monkeypatch.setattr('evalscope.benchmarks.live_code_bench.evaluate_utils.codegen_check_correctness', local)
    remote = Mock(return_value={'status': 'success', 'output': '1'})
    adapter = SimpleNamespace(use_sandbox=sandbox, review_timeout=6, debug=False, execute_code_in_sandbox=remote)
    sample = json.dumps({'inputs': inputs, 'outputs': outputs, 'fn_name': fn_name})
    state = SimpleNamespace(metadata={'evaluation_sample': sample})
    code = 'def solve(x): return x' if fn_name else 'print(1)'

    score = LiveCodeBenchAdapter.match_score(adapter, code, code, '', state)

    assert not score.value['acc']
    details = score.metadata.get('detailed_results', score.metadata)
    assert 'test cases' in details['error']
    local.assert_not_called()
    remote.assert_not_called()


def test_empty_stdio_string_is_one_real_test() -> None:
    remote = Mock(return_value={'status': 'success', 'output': '42'})
    adapter = SimpleNamespace(use_sandbox=True, review_timeout=6, debug=False, execute_code_in_sandbox=remote)
    sample = json.dumps({'inputs': [''], 'outputs': ['42']})
    state = SimpleNamespace(metadata={'evaluation_sample': sample})

    score = LiveCodeBenchAdapter.match_score(adapter, 'print(42)', 'print(42)', '', state)

    assert score.value['acc']
    remote.assert_called_once()


def test_empty_verdict_vector_is_a_failed_generation() -> None:
    metrics = compute_metrics_from_results({0: [[], [True, True]]}, k_list=[1, 2])
    assert metrics['pass@1'] == 50
    assert metrics['pass@2'] == 100
