"""Regression tests for Competition-MATH few-shot demonstrations."""

from typing import Any, Dict

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.competition_math.competition_math_adapter import CompetitionMathAdapter
from evalscope.config import TaskConfig


def _adapter() -> CompetitionMathAdapter:
    return get_benchmark('competition_math', TaskConfig(model='mock', datasets=['competition_math']))


def test_default_four_shot_prompt_contains_reasoning_and_boxed_demonstrations() -> None:
    adapter = _adapter()
    assert adapter.few_shot_num == 4
    example = Sample(
        input='What is 2 + 2?',
        target='4',
        metadata={'reasoning': r'We add 2 and 2 to get 4. Thus the answer is \boxed{4}.'},
    )
    adapter.fewshot_dataset = {'Level 1': [example] * adapter.few_shot_num}
    question = Sample(input='What is 3 + 3?', target='6', metadata={'reasoning': r'\boxed{6}.'})

    prompt = adapter.process_sample_input(question, subset='Level 1')

    assert prompt.count(r'\boxed{4}') == 4
    assert prompt.count('We add 2 and 2 to get 4.') == 4
    assert prompt.endswith('Please reason step by step, and put your final answer within \\boxed{}.\n')


def test_reasoning_is_used_and_existing_boxed_answer_is_not_duplicated() -> None:
    adapter = _adapter()
    sample = adapter.record_to_sample({
        'problem': 'What is 2 + 2?',
        'solution': r'First we add 2 and 2 to get 4. Thus the answer is \boxed{4}.',
        'level': 'Level 1',
        'type': 'Algebra',
    })

    demonstration = adapter.sample_to_fewshot(sample)

    assert demonstration == (
        'Problem:\nWhat is 2 + 2?\nSolution:\n'
        r'First we add 2 and 2 to get 4. Thus the answer is \boxed{4}.'
    )
    assert demonstration.count(r'\boxed{') == 1


def test_reasoning_is_stripped_before_formatting() -> None:
    sample = Sample(
        input='What is 3 + 4?',
        target='7',
        metadata={'reasoning': '  Add 3 and 4 to get 7. \\boxed{7}\n\n'},
    )

    assert _adapter().sample_to_fewshot(sample) == (
        'Problem:\nWhat is 3 + 4?\nSolution:\nAdd 3 and 4 to get 7. \\boxed{7}'
    )


@pytest.mark.parametrize('metadata', [{}, {'reasoning': ''}, {'reasoning': '   \n'}, {'reasoning': None}])
def test_missing_or_empty_reasoning_falls_back_to_target(metadata: Dict[str, Any]) -> None:
    sample = Sample(input='What is 3 + 4?', target='7', metadata=metadata)

    assert _adapter().sample_to_fewshot(sample) == 'Problem:\nWhat is 3 + 4?\nSolution:\n\\boxed{7}'


def test_reasoning_without_boxed_answer_appends_boxed_target() -> None:
    sample = Sample(
        input='What is 3 + 4?',
        target='7',
        metadata={'reasoning': 'Add 3 and 4 to get 7.'},
    )

    assert _adapter().sample_to_fewshot(sample) == (
        'Problem:\nWhat is 3 + 4?\nSolution:\nAdd 3 and 4 to get 7.\n\nANSWER: \\boxed{7}'
    )


def test_brace_less_boxed_answer_is_not_duplicated() -> None:
    sample = Sample(
        input='What is 9 + 0?',
        target='9',
        metadata={'reasoning': r'Adding 0 leaves 9, so the answer is \boxed 9.'},
    )

    assert _adapter().sample_to_fewshot(sample) == (
        'Problem:\nWhat is 9 + 0?\nSolution:\nAdding 0 leaves 9, so the answer is \\boxed 9.'
    )


def test_evaluation_version_bumped_for_fewshot_prompt_change() -> None:
    assert _adapter().benchmark_meta.evaluation_version == 'v1.3'
