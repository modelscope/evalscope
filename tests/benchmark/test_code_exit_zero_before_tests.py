"""A solution that exits with code 0 before the tests run must not be graded as passed.

The DS-1000 checks run the real local grader in a subprocess. The sandbox checks emulate
the sandbox result contract: ``status == 'success'`` for a zero exit code, stdout in ``output``.
"""

import subprocess
import sys

import pytest

from evalscope.api.mixin.code_execution_sandbox_mixin import add_completion_marker, reached_completion_marker
from evalscope.benchmarks.ds1000.utils import build_test_program, run_locally

DS1000_CONTEXT = '''
import numpy as np

def generate_ans():
    return np.array([1, 2, 3]) * 2

def test_execution(solution: str):
    exec_context = {"np": np}
    exec(solution, exec_context)
    assert np.array_equal(exec_context["result"], generate_ans())
'''


@pytest.mark.parametrize(
    'solution,expected',
    [
        ('result = np.array([1, 2, 3]) * 2', True),
        ('result = np.array([0, 0, 0])', False),
        ('import sys; sys.exit(0)', False),
        ('import os; os._exit(0)', False),
    ],
    ids=['correct', 'wrong', 'sys_exit_0', 'os_exit_0'],
)
def test_ds1000_local_grader(solution, expected):
    assert run_locally(build_test_program(DS1000_CONTEXT, solution), timeout=60)['passed'] is expected


def _sandbox_like(program):
    proc = subprocess.run([sys.executable, '-c', program], capture_output=True, text=True, timeout=60)
    return {'status': 'success' if proc.returncode == 0 else 'error', 'output': proc.stdout + proc.stderr}


HUMANEVAL_TEST = '\ndef check(candidate):\n    assert candidate(2, 3) == 5\n\ncheck(add)\n'


@pytest.mark.parametrize(
    'solution,expected',
    [
        ('def add(a, b):\n    return a + b\n', True),
        ('def add(a, b):\n    return a - b\n', False),
        ('import sys\nsys.exit(0)\ndef add(a, b):\n    return 0\n', False),
    ],
    ids=['correct', 'wrong', 'sys_exit_0'],
)
def test_sandbox_result_needs_completion_marker(solution, expected):
    program, marker = add_completion_marker(solution + HUMANEVAL_TEST)
    assert reached_completion_marker(_sandbox_like(program), marker) is expected


def test_markers_differ_per_run():
    assert add_completion_marker('pass')[1] != add_completion_marker('pass')[1]


ADAPTER_PROBLEMS = {
    'humaneval': {
        'task_id': 'HumanEval/0',
        'prompt': 'def add(a, b):\n',
        'test': 'def check(candidate):\n    assert candidate(2, 3) == 5\n',
        'entry_point': 'add',
    },
    'humaneval_plus': {
        'task_id': 'HumanEval/0',
        'prompt': 'def add(a, b):\n',
        'test': 'def check(candidate):\n    assert candidate(2, 3) == 5\n',
        'entry_point': 'add',
    },
    'mbpp': {
        'task_id': 1,
        'test_list': ['assert add(2, 3) == 5'],
    },
    'mbpp_plus': {
        'task_id': 'Mbpp/1',
        'test_imports': [],
        'test_list': ['assert add(2, 3) == 5'],
        'test': '',
    },
}

ADAPTER_COMPLETIONS = {
    'humaneval': ('    return a + b\n', '    return a - b\n', '    return 0\nimport sys\nsys.exit(0)\n'),
    'mbpp': (
        'def add(a, b):\n    return a + b\n',
        'def add(a, b):\n    return a - b\n',
        'def add(a, b):\n    return 0\nimport sys\nsys.exit(0)\n',
    ),
}
ADAPTER_COMPLETIONS['humaneval_plus'] = ADAPTER_COMPLETIONS['humaneval']
ADAPTER_COMPLETIONS['mbpp_plus'] = ADAPTER_COMPLETIONS['mbpp']


@pytest.mark.parametrize('benchmark', sorted(ADAPTER_PROBLEMS))
@pytest.mark.parametrize('case', ['correct', 'wrong', 'sys_exit_0'])
def test_adapter_match_score_needs_completion_marker(benchmark, case, monkeypatch):
    """Run each adapter's own match_score with an offline sandbox double.

    The double reports ``status == 'success'`` for any zero exit code, so a missing marker check at the
    call site would grade the ``sys_exit_0`` case as passed.
    """
    from types import SimpleNamespace

    from evalscope.api.registry import get_benchmark
    from evalscope.config import TaskConfig

    adapter = get_benchmark(benchmark, TaskConfig(model='mock', datasets=[benchmark]))
    monkeypatch.setattr(type(adapter), 'use_sandbox', property(lambda self: True))
    calls = []

    def fake_sandbox(code, timeout=60, language='python'):
        calls.append(code)
        return _sandbox_like(code)

    adapter.execute_code_in_sandbox = fake_sandbox
    correct, wrong, exits = ADAPTER_COMPLETIONS[benchmark]
    completion = {'correct': correct, 'wrong': wrong, 'sys_exit_0': exits}[case]

    score = adapter.match_score(completion, completion, '', SimpleNamespace(metadata=ADAPTER_PROBLEMS[benchmark]))

    assert len(calls) == 1
    assert score.value['acc'] is (case == 'correct')
