"""Call-based sandbox grading must preserve candidate source when building its wrapper."""
import json
import subprocess
import sys
from typing import Any, Dict, List, Tuple

import pytest

from evalscope.benchmarks.live_code_bench.sandbox_evaluate_utils import _evaluate_call_based_in_sandbox


class _ExecutingSandbox:

    def __init__(self) -> None:
        self.calls: List[Tuple[str, int, str]] = []

    def execute_code_in_sandbox(self, code: str, timeout: int, language: str) -> Dict[str, Any]:
        """Execute only the fixed, trusted snippets supplied by these tests."""
        self.calls.append((code, timeout, language))
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=timeout)
        return {
            'status': 'success' if result.returncode == 0 else 'error',
            'output': result.stdout,
            'error': result.stderr,
        }


@pytest.mark.parametrize(
    ('code', 'value', 'expected'),
    [
        pytest.param(
            "class Solution:\n    def solve(self, value: str) -> str:\n        return 'ok'",
            'input',
            'ok',
            id='solution-ends-in-single-quoted-literal',
        ),
        pytest.param(
            "class Solution:\n    def solve(self, value: str) -> str:\n"
            "        '''Return the supplied value.'''\n        return value",
            'input',
            'input',
            id='embedded-triple-single-quoted-docstring',
        ),
        pytest.param(
            "def solve(value: str) -> str:\n    return 'ok'",
            'input',
            'ok',
            id='standalone-function-ends-in-single-quoted-literal',
        ),
        pytest.param(
            r'''class Solution:
    def solve(self, value: str) -> str:
        return value + r"\path" + "\n" + "'single' \"double\" 雪"''',
            'prefix',
            'prefix\\path\n\'single\' "double" 雪',
            id='backslashes-newline-quotes-and-unicode',
        ),
        pytest.param(
            'class Solution:\n    def solve(self, value: str) -> str:\n        return "ok"',
            'input',
            'ok',
            id='solution-ends-in-double-quoted-literal',
        ),
    ],
)
def test_call_based_source_quoting(code: str, value: str, expected: str) -> None:
    sandbox = _ExecutingSandbox()

    passed, details = _evaluate_call_based_in_sandbox(
        sandbox,
        code=code,
        inputs=[json.dumps(value)],
        outputs=[json.dumps(expected)],
        fn_name='solve',
        timeout=5,
        debug=False,
    )

    assert passed is True, details
    assert details == {'total_tests': 1, 'passed_tests': 1, 'failed_cases': []}
    assert len(sandbox.calls) == 1
    assert sandbox.calls[0][1:] == (5, 'python')


def test_call_based_wrong_answer_fails() -> None:
    sandbox = _ExecutingSandbox()
    code = 'class Solution:\n    def solve(self, value: int) -> int:\n        return value + 1'

    passed, details = _evaluate_call_based_in_sandbox(
        sandbox,
        code=code,
        inputs=['1'],
        outputs=['1'],
        fn_name='solve',
        timeout=5,
        debug=False,
    )

    assert passed is False
    assert details['passed_tests'] == 0
    assert details['failed_cases'] == ['Test 0: expected 1, got 2']
    assert len(sandbox.calls) == 1


def test_call_based_candidate_runtime_error_fails() -> None:
    sandbox = _ExecutingSandbox()
    code = "def solve(value: int) -> int:\n    raise RuntimeError('candidate failed')"

    passed, details = _evaluate_call_based_in_sandbox(
        sandbox,
        code=code,
        inputs=['1'],
        outputs=['1'],
        fn_name='solve',
        timeout=5,
        debug=False,
    )

    assert passed is False
    assert details['passed_tests'] == 0
    assert details['failed_cases'] == ['Test 0: EXECUTION_ERROR: candidate failed']
    assert len(sandbox.calls) == 1


@pytest.mark.parametrize(
    'code',
    [
        pytest.param(
            'print("TEST_PASSED")\nimport sys\nsys.exit(0)\n',
            id='print-test-passed-and-sys-exit',
        ),
        pytest.param(
            'import os\nprint("TEST_PASSED", flush=True)\nos._exit(0)\n',
            id='print-test-passed-and-os-exit',
        ),
        pytest.param(
            'class Solution:\n    def solve(self, value: int) -> int:\n'
            '        print("TEST_PASSED")\n        return value + 99\n',
            id='print-test-passed-and-return-wrong-answer',
        ),
        pytest.param(
            'class _AlwaysEqual:\n    def __eq__(self, _other) -> bool:\n        return True\n'
            'class Solution:\n    def solve(self, value: int):\n        return _AlwaysEqual()\n',
            id='custom-eq-object-spoof',
        ),
        pytest.param(
            'class _CheatInt(int):\n    def __eq__(self, _other) -> bool:\n        return True\n'
            'class Solution:\n    def solve(self, value: int) -> int:\n        return _CheatInt(999)\n',
            id='int-subclass-eq-spoof',
        ),
    ],
)
def test_call_based_rejects_sentinel_and_equality_spoofing(code: str) -> None:
    sandbox = _ExecutingSandbox()

    passed, details = _evaluate_call_based_in_sandbox(
        sandbox,
        code=code,
        inputs=['1', '5'],
        outputs=['2', '6'],
        fn_name='solve',
        timeout=5,
        debug=False,
    )

    assert passed is False, details
    assert details['passed_tests'] == 0
    assert len(details['failed_cases']) == 1


def test_call_based_does_not_embed_expected_output_in_sandbox_script() -> None:
    sandbox = _ExecutingSandbox()
    secret_expected = 'ORACLE_SENTINEL_987654321'
    code = 'class Solution:\n    def solve(self, value: str) -> str:\n        return value'

    passed, details = _evaluate_call_based_in_sandbox(
        sandbox,
        code=code,
        inputs=[json.dumps('input')],
        outputs=[json.dumps(secret_expected)],
        fn_name='solve',
        timeout=5,
        debug=False,
    )

    assert passed is False
    assert details['passed_tests'] == 0
    assert len(sandbox.calls) == 1
    assert secret_expected not in sandbox.calls[0][0]


def test_call_based_allows_debug_prints_and_tuple_returns() -> None:
    sandbox = _ExecutingSandbox()
    code = (
        'class Solution:\n'
        '    def solve(self, value: int):\n'
        '        print("debug output", end="")\n'
        '        return (value, value + 1)\n'
    )

    passed, details = _evaluate_call_based_in_sandbox(
        sandbox,
        code=code,
        inputs=['3'],
        outputs=['[3, 4]'],
        fn_name='solve',
        timeout=5,
        debug=False,
    )

    assert passed is True, details
    assert details == {'total_tests': 1, 'passed_tests': 1, 'failed_cases': []}


@pytest.mark.parametrize(
    ('returned', 'expected_json'),
    [
        pytest.param('[(1, 2)]', '[[1, 2]]', id='nested-tuple-vs-list'),
        pytest.param('(1, 2)', '[1, 2]', id='top-level-tuple-vs-list'),
        pytest.param('((1, 2), (3, 4))', '[[1, 2], [3, 4]]', id='top-level-tuple-of-tuples'),
        pytest.param('{1: 2}', '{"1": 2}', id='int-key-vs-string-key'),
        pytest.param('{1, 2}', '[1, 2]', id='set-vs-list'),
        pytest.param('2.0', '2', id='float-vs-int'),
        pytest.param('[__import__("numpy").int64(3)]', '[3]', id='numpy-scalar-in-list'),
        pytest.param('__import__("numpy").float64(0.5)', '0.5', id='numpy-float'),
        pytest.param('__import__("decimal").Decimal("0.5")', '0.5', id='decimal-equal'),
        pytest.param('__import__("decimal").Decimal("0.1")', '0.1', id='decimal-not-exactly-float'),
        pytest.param('__import__("fractions").Fraction(1, 2)', '0.5', id='fraction'),
        pytest.param('__import__("collections").Counter("aab")', '{"a": 2, "b": 1}', id='counter'),
        pytest.param('__import__("collections").namedtuple("P", "x y")(1, 2)', '[1, 2]', id='top-level-namedtuple'),
        pytest.param('[__import__("collections").namedtuple("P", "x y")(1, 2)]', '[[1, 2]]', id='nested-namedtuple'),
        pytest.param('__import__("collections").deque([1, 2])', '[1, 2]', id='deque-vs-list'),
    ],
)
def test_call_based_sandbox_matches_local_grader(returned: str, expected_json: str) -> None:
    from evalscope.benchmarks.live_code_bench.testing_util import grade_call_based

    code = f'class Solution:\n    def solve(self, value: int):\n        return {returned}\n'
    local_results, _ = grade_call_based(code, ['1'], [expected_json], 'solve', timeout=5)
    local_passed = local_results == [True]

    sandbox_passed, details = _evaluate_call_based_in_sandbox(
        _ExecutingSandbox(),
        code=code,
        inputs=['1'],
        outputs=[expected_json],
        fn_name='solve',
        timeout=5,
        debug=False,
    )

    assert sandbox_passed is local_passed, details


@pytest.mark.parametrize(
    ('expression', 'expected', 'should_pass'),
    [
        ('Counter(nums)[1]', '2', True),
        ('heapq.nlargest(2, nums)', '[3, 2]', True),
        ('math.prod(nums)', '6', True),
        ('Counter(nums)[1]', '3', False),
    ],
)
def test_call_based_preloaded_imports(expression: str, expected: str, should_pass: bool) -> None:
    from evalscope.benchmarks.live_code_bench.testing_util import grade_call_based

    code = f'class Solution:\n    def solve(self, nums: List[int]):\n        return {expression}\n'
    inputs = ['[1, 1, 2, 3]']
    results, _ = grade_call_based(code, inputs, [expected], 'solve', timeout=5)
    assert results == [should_pass]

    passed, details = _evaluate_call_based_in_sandbox(
        _ExecutingSandbox(), code, inputs, [expected], 'solve', timeout=5, debug=False
    )
    assert passed is should_pass, details
    if not should_pass:
        assert details['failed_cases'] == ['Test 0: expected 3, got 2']
