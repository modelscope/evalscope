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
        # Baseline: a clean "Answer: A" still extracts A.
        ('Answer: A', 'A'),
        # The word after "answer" must not be read as the choice: its first
        # letter (B/D/C) used to be captured by `answer\s*[:\-]?\s*([ABCD])`.
        # See issue #2330.
        ('Answer: Based on the voice, A.', 'A'),
        ('The answer depends on pitch; I pick A.', 'A'),
        ('My answer: clearly A.', 'A'),
        ('Answer: Clearly, A', 'A'),
        ('answer - definitely option B', 'B'),
        # A letter wrapped in parentheses or followed by punctuation is valid.
        ('Answer: (A)', 'A'),
        ('answer: B.', 'B'),
    ],
)
def test_foundation_extract_answer_word_boundary(prediction: str, expected: str) -> None:
    # extract_answer is a pure function of `prediction` (it does not read any
    # instance state), so bypass __init__ via __new__ to avoid constructing the
    # full adapter (which needs a benchmark_meta and pulls heavy deps).
    adapter = AIRBenchFoundationAdapter.__new__(AIRBenchFoundationAdapter)
    assert adapter.extract_answer(prediction, task_state=None) == expected  # type: ignore[arg-type]

