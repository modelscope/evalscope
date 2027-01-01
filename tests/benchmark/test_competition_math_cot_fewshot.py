"""Competition-MATH few-shot demonstrations should show the reference reasoning."""

from typing import Any, Dict

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


def make_adapter():
    return get_benchmark('competition_math', TaskConfig(model='mock', datasets=['competition_math']))


def test_competition_math_fewshot_uses_full_solution():
    adapter = make_adapter()
    solution = r'First we add 2 and 2 to get 4. Thus the answer is \boxed{4}.'
    sample = adapter.record_to_sample({
        'problem': 'What is 2 + 2?',
        'solution': solution,
        'level': 'Level 1',
        'type': 'Algebra',
    })

    assert adapter.sample_to_fewshot(sample) == f'Problem:\nWhat is 2 + 2?\nSolution:\n{solution}'
    assert sample.target == '4'


@pytest.mark.parametrize('metadata', [{}, {'reasoning': ''}, {'reasoning': '  \n'}, {'reasoning': None}])
def test_competition_math_fewshot_falls_back_to_boxed_target(metadata: Dict[str, Any]):
    sample = Sample(input='What is 3 + 4?', target='7', metadata=metadata)
    expected = 'Problem:\nWhat is 3 + 4?\nSolution:\n' + r'\boxed{7}'
    assert make_adapter().sample_to_fewshot(sample) == expected


@pytest.mark.parametrize(('solution', 'expected'), [
    ('Add 3 and 4 to get 7.', 'Add 3 and 4 to get 7.\n\nANSWER: ' + r'\boxed{7}'),
    (r'Add 3 and 4. So the answer is \boxed 7.', r'Add 3 and 4. So the answer is \boxed 7.'),
    (r'  Add 3 and 4: \boxed{7}' + '\n', r'Add 3 and 4: \boxed{7}'),
])
def test_competition_math_fewshot_includes_one_boxed_answer(solution: str, expected: str):
    sample = Sample(input='What is 3 + 4?', target='7', metadata={'reasoning': solution})
    assert make_adapter().sample_to_fewshot(sample) == 'Problem:\nWhat is 3 + 4?\nSolution:\n' + expected
