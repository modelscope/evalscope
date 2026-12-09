"""Foundation gold answers can be option text with meaningful punctuation or a letter."""

import pytest

from evalscope.benchmarks.air_bench.air_bench_foundation_adapter import AIRBenchFoundationAdapter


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
    ('prediction', 'expected'),
    [
        ('Answer: A', 'A'),
        ('Answer: (A)', 'A'),
        ('answer: B.', 'B'),
        ('A is wrong. answer:B', 'B'),
        ('_Answer: B_', 'B'),
        ('finalAnswer: B', 'B'),
        ('Answer: Based on the voice, A.', 'A'),
        ('The answer depends on pitch; I pick A.', 'A'),
        ('My answer: clearly A.', 'A'),
        ('Answer: Clearly, A', 'A'),
        ('answer - definitely option B', 'B'),
        # Reviewer regression: a marker later in the reply must win over a
        # rejected option mentioned earlier.
        ('A is wrong. Answer: Based on the voice, B.', 'B'),
        # Non-answers must yield no label instead of stealing a letter from
        # words like ``Answer`` or the first character.
        ('Answer: Cannot determine.', ''),
        # A digit suffix disqualifies the label.
        ('Answer: B2', ''),
        # Marker without whitespace still extracts the label.
        ('answer:B', 'B'),
    ],
)
def test_foundation_extract_answer(prediction: str, expected: str) -> None:
    adapter = AIRBenchFoundationAdapter.__new__(AIRBenchFoundationAdapter)
    assert adapter.extract_answer(prediction, None) == expected
