"""A solution that exits with code 0 before the tests run must not be graded as passed.

The DS-1000 checks run the real local grader in a subprocess. The sandbox checks emulate
the sandbox result contract: ``status == 'success'`` for a zero exit code, stdout in ``output``.
"""

import subprocess
import sys
from pathlib import Path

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


SCICODE_CORRECT = 'def add(a, b):\n    return a + b\n'
SCICODE_WRONG = 'def add(a, b):\n    return a - b\n'
# One answer per step, then the expected verdict of each step. The script of step 2 starts with the answer to step 1.
SCICODE_CASES = {
    'correct': ([SCICODE_CORRECT, SCICODE_CORRECT], [1.0, 1.0]),
    'correct_with_main_block': (
        [f"{SCICODE_CORRECT}\nif __name__ == '__main__':\n    print(add(1, 2))\n", SCICODE_CORRECT],
        [1.0, 1.0],
    ),
    'wrong': ([SCICODE_WRONG, SCICODE_WRONG], [0.0, 0.0]),
    'wrong_with_main_block_exit_0': (
        [f"{SCICODE_WRONG}\nif __name__ == '__main__':\n    raise SystemExit(0)\n", SCICODE_WRONG],
        [0.0, 0.0],
    ),
    'exit_in_step_1_wrong_step_2': ([f'{SCICODE_CORRECT}\nexit()\n', SCICODE_WRONG], [0.0, 0.0]),
    # Accepted cost of the rule: these answers are correct, but step 1 exits before any test of either step runs.
    'correct_with_main_block_exit_0': (
        [f"{SCICODE_CORRECT}\nif __name__ == '__main__':\n    raise SystemExit(0)\n", SCICODE_CORRECT],
        [0.0, 0.0],
    ),
}


@pytest.mark.parametrize('benchmark', ['scicode', 'scicode_verified'])
@pytest.mark.parametrize('case', list(SCICODE_CASES))
def test_scicode_match_score_needs_the_tests_to_finish(
    benchmark: str, case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Grade a two-step problem through each adapter's own match_score, with the offline sandbox double."""
    from evalscope.api.dataset import Sample
    from evalscope.api.evaluator import TaskState
    from evalscope.api.messages import ChatMessageAssistant
    from evalscope.api.registry import get_benchmark
    from evalscope.benchmarks.scicode_verified import scicode_verified_adapter
    from evalscope.config import TaskConfig

    # Stand-ins for the two helper modules of the sandbox image: every target is 5.
    (tmp_path / 'process_data.py').write_text('def process_hdf5_to_tuple(step, count):\n    return [5] * count\n')
    (tmp_path / 'test_util.py').write_text('are_dicts_close = cmp_tuple_or_list = None\n')
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    monkeypatch.setattr(scicode_verified_adapter, 'GRADING_ENVS', (('2024', sys.executable), ('2025', sys.executable)))
    adapter = get_benchmark(benchmark, TaskConfig(model='mock', datasets=[benchmark]))
    adapter.execute_code_in_sandbox = lambda code, timeout, language: _sandbox_like(code)
    answers, expected = SCICODE_CASES[case]
    steps = [{'step_number': step, 'test_cases': ['assert add(2, 3) == target']} for step in ('5.1', '5.2')]
    state = TaskState(
        model='mock',
        sample=Sample(input='', metadata={'problem_id': '5', 'required_dependencies': '', 'sub_steps': steps}),
        messages=[ChatMessageAssistant(content=f'```python\n{answer}```') for answer in answers],
    )

    score = adapter.match_score('', '', '', state)

    assert [score.value['5.1'], score.value['5.2']] == expected
    assert score.value['main_problem'] == min(expected)
    for step in ('5.1', '5.2'):
        explanation = score.metadata[step]['explanation']
        assert ('All test cases passed' in explanation) is (score.value[step] == 1.0)
        # A failed step whose script exited with code 0 says why (scicode_verified's wrapper exits with code 1 instead).
        exited_with_0 = score.metadata[step]['execution_result']['status'] == 'success'
        assert ('exited with code 0' in explanation) is (exited_with_0 and score.value[step] == 0.0)
