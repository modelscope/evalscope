"""Foundation gold answers can be option text with meaningful punctuation or a letter, and the model's
choice is a standalone A/B/C/D letter."""

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric.scorer import Score
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.air_bench.air_bench_foundation_adapter import AIRBenchFoundationAdapter
from evalscope.config import TaskConfig


@pytest.mark.parametrize(
    ('gold', 'choices', 'expected'),
    [
        ('i. b. m.', ('how', 'i. b. m.', '@companyname', 'consumer service'), 'B'),
        ('Elevator.', ('Elevator', 'Elevator.', 'aircraft', 'metro'), 'B'),
        ('Elevator.', ('train', 'Elevator.', 'Elevator.', None), 'B'),
        (' b. ', ('train', 'elevator', None, None), 'B'),
        (' elevator. ', ('train', 'elevator', None, None), 'B'),
        ('missing', ('train', 'elevator', None, None), ''),
    ],
)
def test_foundation_gold_option(gold: str, choices: tuple[str | None, ...], expected: str) -> None:
    assert AIRBenchFoundationAdapter._answer_to_letter(gold, choices) == expected


def _score(prediction: str, target: str) -> Score:
    adapter = get_benchmark('air_bench_foundation', TaskConfig(model='mock', datasets=['air_bench_foundation']))
    state = TaskState(
        model='mock',
        sample=Sample(input='q', target=target, choices=['a', 'b', 'c', 'd']),
        completed=True,
        output=ModelOutput.from_content('mock', prediction),
    )
    return adapter.calculate_metrics(state).score


@pytest.mark.parametrize(
    ('prediction', 'target', 'credited'),
    [
        # A word after "answer" that starts with a-d is not a choice letter.
        ('Answer: Based on the audio, the speaker sounds happy, so the answer is C.', 'C', True),
        ('The answer depends on the tone; the speaker sounds angry. B', 'B', True),
        ('My answer: clearly the dog barking, option A.', 'A', True),
        ('answer - definitely option B', 'B', True),
        ('Answer: Clearly, A', 'A', True),
        # A standalone lower-case letter after the marker is still read as that choice.
        ('answer: b', 'B', True),
        ('answer: b', 'A', False),
        ('Answer: b; option C is incorrect.', 'B', True),
        # Underscores (markdown italics, snake_case keys) are not letters.
        ('_Answer: B_', 'B', True),
        ('_Answer: b._', 'B', True),
        ('final_answer: b', 'B', True),
        ('A is incorrect. final_answer: B', 'B', True),
        # camelCase keys still mark the answer.
        ('finalAnswer: B', 'B', True),
        ('correctAnswer: b', 'B', True),
        ('A is incorrect. finalAnswer: B', 'B', True),
        # Answers that were already read correctly stay the same.
        ('B', 'B', True),
        ('Answer: B', 'B', True),
        ('ANSWER: D', 'D', True),
        ('Answer:C.', 'C', True),
        ('answer - A', 'A', True),
        ('**Answer:** B', 'B', True),
        ('The answer is B.', 'B', True),
        ('(C)', 'C', True),
        ('Answer: (B)', 'B', True),
    ],
)
def test_foundation_reads_standalone_choice_letter(prediction: str, target: str, credited: bool) -> None:
    score = _score(prediction, target)
    assert (score.extracted_prediction == target) is credited
    assert score.main_value == (1.0 if credited else 0.0)


def test_foundation_evaluation_version() -> None:
    adapter = get_benchmark('air_bench_foundation', TaskConfig(model='mock', datasets=['air_bench_foundation']))
    assert adapter._benchmark_meta.evaluation_version == 'v1.2'
