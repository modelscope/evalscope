"""The English WER normalizer spells out only a standalone 1, as Whisper's normalizer does since openai/whisper#2836."""

import pytest

from evalscope.metrics.utils.text_normalizer.english import EnglishNumberNormalizer
from evalscope.metrics.utils.text_normalizer.wer import normalize_text, word_errors


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('3 point 1', '3.1'),
        ('one point five', '1.5'),
        ('one percent', '1%'),
        ('minus one', '-1'),
        ('one dollar and one cent', '$1.01'),
        ('one', 'one'),
        ('ones', 'ones'),
        ('3 point 2', '3.2'),
        # A standalone 1 is still spelled out; only the embedded forms are kept.
        ('1', 'one'),
        ('1s', 'ones'),
        ('$1', '$1'),
        ('1%', '1%'),
    ],
)
def test_number_normalizer_rewrites_only_a_standalone_one(text: str, expected: str) -> None:
    assert EnglishNumberNormalizer()(text) == expected


@pytest.mark.parametrize(
    ('reference', 'hypothesis', 'expected'),
    [
        # A dropped unit is an error; spelling "$1" as "one" used to hide it.
        ('IT COSTS ONE DOLLAR', 'it costs one', (1, 3)),
        ('THE RATE ROSE ONE PERCENT', 'the rate rose one', (1, 4)),
        # "3.1" is one reference word, as "3.2" is.
        ('VERSION THREE POINT ONE', 'version three point one', (0, 2)),
        # "0.1" counts as one reference word, so a dropped unit is one error out of two.
        ('0.1 seconds', '0.1', (1, 2)),
    ],
)
def test_english_word_errors_keep_the_digit_one(reference: str, hypothesis: str, expected: tuple[int, int]) -> None:
    references = [normalize_text(reference, 'en')]
    hypotheses = [normalize_text(hypothesis, 'en')]
    assert word_errors(references, hypotheses, 'en') == expected
