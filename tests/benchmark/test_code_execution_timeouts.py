import json
from unittest.mock import patch

import pytest

from evalscope.benchmarks.humaneval import utils as humaneval_utils
from evalscope.benchmarks.live_code_bench import evaluate_utils, testing_util


def test_humaneval_time_limit_without_posix_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(humaneval_utils.signal, 'setitimer', raising=False)

    with humaneval_utils.time_limit(0.01):
        pass


def test_live_code_bench_without_posix_alarm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(testing_util.signal, 'SIGALRM', raising=False)
    monkeypatch.delattr(testing_util.signal, 'alarm', raising=False)
    monkeypatch.setattr(testing_util, 'reliability_guard', lambda: None)
    sample = {
        'input_output': json.dumps({
            'fn_name': 'add',
            'inputs': ['1\n2'],
            'outputs': ['3'],
        })
    }

    results, _ = testing_util.run_test(sample, test='def add(a, b): return a + b', debug=False, timeout=1)

    assert results == [True]


def test_live_code_bench_standard_input_without_posix_alarm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(testing_util.signal, 'SIGALRM', raising=False)
    monkeypatch.delattr(testing_util.signal, 'alarm', raising=False)
    monkeypatch.setattr(testing_util, 'reliability_guard', lambda: None)
    sample = {
        'input_output': json.dumps({
            'inputs': ['1 2'],
            'outputs': ['3'],
        })
    }

    results, _ = testing_util.run_test(
        sample,
        test='a, b = map(int, input().split()); print(a + b)',
        debug=False,
        timeout=1,
    )

    assert results == [True]


def test_live_code_bench_worker_returns_verdicts_with_metadata() -> None:
    sample = {'input_output': json.dumps({'fn_name': 'add', 'inputs': ['1\n2', '3\n4'], 'outputs': ['3', '7']})}

    results, metadata = evaluate_utils.codegen_check_correctness(
        sample, 'def add(a, b): return a + b', timeout=30, debug=False
    )

    assert results == [True, True]
    assert 'execution time' in metadata


@pytest.mark.parametrize(
    ('timed_out', 'code', 'message'),
    [(True, -3, 'Time Limit Exceeded'), (False, -4, 'Runtime Error')],
)
def test_live_code_bench_worker_without_result(timed_out: bool, code: int, message: str) -> None:
    sample = {'input_output': json.dumps({'inputs': ['1', '2'], 'outputs': ['1', '2']})}

    # Model a worker that never published a result, without racing a real deadline.
    with patch.object(evaluate_utils.multiprocessing, 'get_context') as get_context:
        ctx = get_context.return_value
        manager = ctx.Manager.return_value
        manager.__enter__.return_value = manager
        manager.list.side_effect = list
        worker = ctx.Process.return_value
        worker.is_alive.return_value = timed_out
        worker.exitcode = 0

        metrics, results, metadata = evaluate_utils.codegen_metrics([sample], [['']], k_list=[1], timeout=1)

    assert metrics['pass@1'] == 0.0
    assert results[0] == [[code]]
    error = json.loads(metadata[0][0])
    assert error['error_code'] == code
    assert error['error_message'] == message
    if timed_out:
        worker.kill.assert_called_once_with()
        worker.join.assert_called_with()
    else:
        worker.kill.assert_not_called()


class _SlowChildStart:
    """Unpickles in the spawned child as a 3 s sleep, standing in for a slow interpreter and import start."""

    def __reduce__(self) -> tuple:
        import time

        return time.sleep, (3,)


def test_humaneval_time_limit_starts_when_the_child_starts() -> None:
    problem = {
        'task_id': 'HumanEval/0',
        'prompt': 'def add(a, b):\n',
        'test': 'def check(candidate):\n    assert candidate(1, 2) == 3\n',
        'entry_point': 'add',
        'slow_start': _SlowChildStart(),
    }

    result = humaneval_utils.check_correctness(problem, '    return a + b\n', timeout=1)

    assert result['result'] == 'passed'
