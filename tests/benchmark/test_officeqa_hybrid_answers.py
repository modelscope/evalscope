import pytest

from evalscope.benchmarks.officeqa.utils import score_answer


@pytest.mark.parametrize(
    ('reference', 'wrong_text', 'missing_text'),
    [
        ('March 3, 1977', 'April 3, 1977', '3, 1977'),
        ('August 1986', 'September 1986', '1986'),
        ('[0.012, surplus]', '[0.012, deficit]', '0.012'),
        ('[37.48, unusual]', '[37.48, normal]', '37.48'),
        ('[2.59%, 2.34%, Decreased]', '[2.59%, 2.34%, Increased]', '[2.59%, 2.34%]'),
    ],
)
def test_matching_numbers_require_the_reference_text(reference: str, wrong_text: str, missing_text: str) -> None:
    assert score_answer(reference, reference) == 1.0
    assert score_answer(reference, wrong_text) == 0.0
    assert score_answer(reference, missing_text) == 0.0


@pytest.mark.parametrize(
    ('reference', 'prediction', 'expected'),
    [
        ('[0.012, surplus]', '[0.0121, SURPLUS]', 1.0),
        ('[0.012, surplus]', '[0.5, surplus]', 0.0),
        ('August 1986', 'Aug 1986', 1.0),
        ('August 1986', 'Published in August 1986', 1.0),
        ('[0, deficit]', '[0, surplus]', 0.0),
        ('$140.9 Billion', '140.9', 1.0),
        ('-1,667.86 millions', '-1667.86', 1.0),
        ('25 percent', '25%', 1.0),
    ],
)
def test_hybrid_scoring_preserves_numeric_and_text_matching(reference: str, prediction: str, expected: float) -> None:
    assert score_answer(reference, prediction) == expected
