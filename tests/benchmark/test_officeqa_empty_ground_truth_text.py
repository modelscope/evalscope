import pytest

from evalscope.benchmarks.officeqa.utils import score_answer


@pytest.mark.parametrize('reference', ['(1945)', '(approx)'])
def test_parenthesized_only_reference_does_not_match_any_prediction(reference: str) -> None:
    assert score_answer(reference, 'no numeric answer here') == 0.0
    assert score_answer(reference, 'banana') == 0.0


def test_text_substring_matching_still_works() -> None:
    assert score_answer('surplus', 'surplus') == 1.0
    assert score_answer('surplus', 'a clear surplus') == 1.0
