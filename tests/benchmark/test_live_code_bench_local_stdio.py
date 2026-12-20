"""The local stdio grader (testing_util.grade_stdio) must feed each case to the program, whichever
way the program reaches stdin and stdout."""
import signal
from functools import partial

import pytest

from evalscope.benchmarks.live_code_bench.testing_util import grade_stdio, timeout_handler

INPUTS = ['2 3\n', '4 5\n']
OUTPUTS = ['6\n', '20\n']


@pytest.mark.parametrize(
    'code',
    [
        'a, b = map(int, input().split())\nprint(a * b)\n',
        'import sys\na, b = map(int, sys.stdin.readline().split())\nsys.stdout.write(str(a * b) + "\\n")\n',
        'from sys import stdin, stdout\na, b = map(int, stdin.readline().split())\nstdout.write(str(a * b) + "\\n")\n',
        'from sys import stdout\na, b = map(int, input().split())\nstdout.write(str(a * b) + "\\n")\n',
    ],
)
def test_correct_solution_passes_every_case(code):
    results, _ = grade_stdio(code, INPUTS, OUTPUTS, timeout=6)
    assert results == [True, True]


def test_wrong_solution_still_fails():
    code = 'from sys import stdout\na, b = map(int, input().split())\nstdout.write(str(a + b) + "\\n")\n'
    results, meta = grade_stdio(code, INPUTS, OUTPUTS, timeout=6)
    assert results == [-2]
    assert meta['error_code'] == -2


@pytest.mark.skipif(not hasattr(signal, 'SIGALRM'), reason='needs SIGALRM')
def test_infinite_loop_still_times_out():
    # run_test installs this handler before grading
    previous = signal.signal(signal.SIGALRM, partial(timeout_handler, False))
    try:
        code = 'from sys import stdin\nwhile True:\n    pass\n'
        results, meta = grade_stdio(code, INPUTS, OUTPUTS, timeout=1)
    finally:
        signal.signal(signal.SIGALRM, previous)
    assert results == [-3]
    assert meta['error_code'] == -3
