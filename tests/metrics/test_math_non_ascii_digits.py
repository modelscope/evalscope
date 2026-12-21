"""Full-width digits and the digits of other scripts are read as the whole number they write, or not at all."""

import unicodedata

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.metrics.math.parser import _normalize_number_formatting, extract_answer, math_equal

# Digits between ASCII or Arabic decimal and thousands separators are read as the whole number.
MATCHES = [
    (r'\boxed{１８}', '18'),  # full-width
    (r'\boxed{１８}个', '18'),
    (r'\boxed{१८}', '18'),  # Devanagari (Hindi, Marathi)
    (r'\boxed{১৮}', '18'),  # Bengali
    (r'\boxed{౧౮}', '18'),  # Telugu
    (r'\boxed{๑๘}', '18'),  # Thai
    (r'\boxed{١٨}', '18'),  # Arabic-Indic
    (r'\boxed{۱۸}', '18'),  # Extended Arabic-Indic (Persian, Urdu)
    ('１８', '18'),
    ('१८.', '18'),
    ('३.५', '3.5'),
    ('-١٨', '-18'),
    ('١٨٫٥', '18.5'),
    ('١٬٨٨٨', '1888'),
    ('١٬٢٣٤٬٥٦٧', '1234567'),
    ('١٬٨٨٨٫٥', '1888.5'),
    ('１,８８８', '1888'),
    (r'\boxed{٣٫٢٥}', '3.25'),
    (r'\boxed{\frac{١}{٢}}', '1/2'),
]

# Any other number is left as written, so no part of it is read. Each of these also scores 0 on main.
MISMATCHES = [
    # A grouped integer and a fraction written with full-width separators.
    ('１，８８８', '1'),
    ('１，８８８', '888'),
    ('１／２', '1'),
    ('１／２', '2'),
    # The first part of a number with Arabic separators.
    ('١٨٫٥', '18'),
    ('١٬٨٨٨', '1'),
    ('١٬٢٣٤٬٥٦٧', '1'),
    # Separators that do not make a plain decimal number.
    ('١ ٨٨٨', '1'),
    ('１．５', '1'),
    ('١٫٫٥', '1'),
    ('١,٢', '1'),
    ('١e٥', '1'),
    ('١:٢', '1'),
    # A sign or decimal separator before the number, or a digit-like character after it.
    ('－５', '5'),
    ('−٥', '5'),
    ('٫٥', '5'),
    ('١٨²', '18'),
    ('１８万', '18'),
    (r'\boxed{１８}', '19'),
    (r'\boxed{१८}', '81'),
]

PLAIN_NUMBER_SEPARATORS = {'.': '.', ',': ',', '٫': '.', '٬': ','}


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
def test_no_part_of_a_number_matches_gold(answer: str, gold: str) -> None:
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
        # A number is rewritten whole, Arabic separators included, or left as written.
        ('١٨٫٥', '18.5'),
        ('١٬٨٨٨', '1,888'),
        ('١٨٫', '18٫'),
        ('１，８８８', '１，８８８'),
        ('１／２', '１／２'),
        ('١ ٨٨٨', '١ ٨٨٨'),
        ('٫٥', '٫٥'),
        ('１８万', '１８万'),
        # Words, line breaks and bracket pairs separate numbers.
        (r'\frac{١}{٢}', r'\frac{1}{2}'),
        ('١٨ و ٢٠', '18 و 20'),
        ('١٨\n٢٠', '18\n20'),
    ],
)
def test_normalization_rewrites_whole_numbers(text: str, expected: str) -> None:
    assert _normalize_number_formatting(text) == expected


@pytest.mark.parametrize(('first', 'rest'), [('١', '٢٣٤'), ('１', '２３４')])
def test_every_separator_keeps_a_number_whole(first: str, rest: str) -> None:
    # Every punctuation mark, symbol, space and format character between two digit groups either joins them into
    # a plain number or leaves the number as written; no ASCII digit is produced for a part of it.
    for code in range(0x20, 0x10000):
        separator = chr(code)
        if unicodedata.category(separator)[0] not in 'PSZ' and unicodedata.category(separator) != 'Cf':
            continue
        normalized = _normalize_number_formatting(f'{first}{separator}{rest}')
        if separator in PLAIN_NUMBER_SEPARATORS:
            assert normalized == f'1{PLAIN_NUMBER_SEPARATORS[separator]}234', f'U+{code:04X}'
        else:
            assert not any(char in '0123456789' for char in normalized), f'U+{code:04X}: {normalized!r}'
