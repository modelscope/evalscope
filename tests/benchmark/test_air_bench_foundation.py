"""AIR-Bench Foundation gold mapping and single-choice scoring."""

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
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


@pytest.mark.parametrize(
    ('reply', 'expected'),
    [
        ('B', 'B'),
        ('b.', 'B'),
        ('b. angry', 'B'),
        ('b because the tempo is fast', 'B'),
        ('b) angry', 'B'),
        ('b, not C', 'B'),
        ('b and c', ''),
        ('b, c', ''),
        ('b，C', ''),
        ('Answer: b，not C', 'B'),
        ('a', 'A'),
        ('a) neutral', 'A'),
        ('a dog', ''),
        ('b-side', ''),
        ("c'mon, no way", ''),
        ('b initially, but my answer D', 'D'),
        ('ANSWER: b, not C', 'B'),
        ('Answer: b. Because option A is wrong.', 'B'),
        ('Answer: b because option D is incorrect.', 'B'),
        ('Answer: a dog', ''),
        ('Answer: a, b', ''),
        ('**C**', 'C'),
        ('B. Because option A is wrong.', 'B'),
        ('The answer depends on pitch; I pick A.', 'A'),
        ('answer - definitely option B', 'B'),
        ('Option A is wrong. ANSWER: B', 'B'),
        ('The answer is a dog. ANSWER: B', 'B'),
        ('A is wrong. Answer: Based on the voice, B.', 'B'),
        ('ANSWER: A\nCorrection.\nANSWER: (b)', 'B'),
        ('Answer:B', 'B'),
        ('Answer: Cannot determine.', ''),
        ('Answer: B2', ''),
        ('ANSWER: A and B', ''),
        ('ANSWER: B\nANSWER: the second one', ''),
        # Macaw-LLM in the official Foundation example does not give a choice.
        ('because of the chair is too hot.', ''),
    ],
)
def test_foundation_scoring(reply: str, expected: str) -> None:
    adapter = get_benchmark('air_bench_foundation', TaskConfig(model='mock'))
    state = TaskState(
        model='mock',
        sample=Sample(input='Which emotion?', target='B'),
        output=ModelOutput.from_content(model='mock', content=reply),
        completed=True,
    )
    score = adapter.calculate_metrics(state).score
    assert score.extracted_prediction == expected
    assert score.value == {'acc': float(expected == 'B')}
