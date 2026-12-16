"""Full-width digits and the digits of other scripts are read as the number they write."""

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.metrics.math.parser import _normalize_number_formatting, extract_answer, math_equal

MATCHES = [
    (r'\boxed{１８}', '18'),  # full-width
    (r'\boxed{１８}个', '18'),
    (r'\boxed{３．５}', '3.5'),
    (r'\boxed{－５}', '-5'),
    (r'\boxed{१८}', '18'),  # Devanagari (Hindi, Marathi)
    (r'\boxed{১৮}', '18'),  # Bengali
    (r'\boxed{౧౮}', '18'),  # Telugu
    (r'\boxed{๑๘}', '18'),  # Thai
    (r'\boxed{١٨}', '18'),  # Arabic-Indic
    ('１８', '18'),
    ('१८.', '18'),
    # The Arabic decimal and thousands separators belong to the number.
    ('١٨٫٥', '18.5'),
    ('١٬٨٨٨', '1888'),
    ('١٬٢٣٤٬٥٦٧', '1234567'),
    (r'\boxed{٣٫٢٥}', '3.25'),
]

MISMATCHES = [
    (r'\boxed{１８}', '19'),
    (r'\boxed{१८}', '81'),
    # A full-width minus between digits is not read as a subtraction.
    (r'\boxed{１－５}', '-4'),
    # A number is not cut at an Arabic separator, so its first part does not match.
    ('١٨٫٥', '18'),
    ('١٬٨٨٨', '1'),
    ('١٬٢٣٤٬٥٦٧', '1'),
]


def score(benchmark: str, answer: str, gold: str) -> float:
    adapter = get_benchmark(benchmark, TaskConfig(datasets=[benchmark], judge={'strategy': 'rule'}))
    completion = f'So the answer is {answer}'
    state = TaskState(
        model='offline',
        sample=Sample(input='question', target=gold),
        output=ModelOutput.from_content('offline', completion),
        completed=True,
    )
    extracted = adapter.extract_answer(completion, state)
    return adapter.match_score(completion, extracted, gold, state).main_value


@pytest.mark.parametrize(('answer', 'gold'), MATCHES)
def test_non_ascii_digits_match_gold(answer: str, gold: str) -> None:
    assert math_equal(extract_answer(f'So the answer is {answer}'), gold)
    for benchmark in ('gsm8k', 'gsm8k_indic', 'mgsm'):
        assert score(benchmark, answer, gold) == 1.0, benchmark


@pytest.mark.parametrize(('answer', 'gold'), MISMATCHES)
def test_non_ascii_digits_keep_their_value(answer: str, gold: str) -> None:
    assert not math_equal(extract_answer(f'So the answer is {answer}'), gold)
    for benchmark in ('gsm8k', 'gsm8k_indic', 'mgsm'):
        assert score(benchmark, answer, gold) == 0.0, benchmark


def test_extracted_answer_is_written_in_ascii() -> None:
    assert extract_answer(r'उत्तर \boxed{१८} है।') == '18'


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('１８', '18'),
        # Superscripts, fractions and circled numbers are not decimal digits.
        ('x² + ½', 'x² + ½'),
        ('①', '①'),
        # A full-width point or minus sign is rewritten only where it belongs to a number.
        ('１－５', '1－5'),
        ('句点．', '句点．'),
        ('－x', '－x'),
        # An Arabic separator is rewritten only between digits.
        ('١٨٫٥', '18.5'),
        ('١٬٨٨٨', '1,888'),
        ('٫٥', '٫5'),
        ('١٨٬', '18٬'),
    ],
)
def test_normalization_rewrites_only_digits(text: str, expected: str) -> None:
    assert _normalize_number_formatting(text) == expected
