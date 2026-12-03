"""exact_match must compare the stripped gold and prediction strings directly.

A prior version special-cased an empty prediction and returned 0 for it before ever
comparing against gold, so a gold reference that itself normalizes to an empty string
(e.g. after upstream punctuation/stopword stripping) could never be scored as a match
even when the prediction was also empty.
"""
from evalscope.metrics.utils.functions import exact_match


def test_exact_match_identical_strings_score_one() -> None:
    assert exact_match('paris', 'paris') == 1


def test_exact_match_different_strings_score_zero() -> None:
    assert exact_match('paris', 'london') == 0


def test_exact_match_strips_surrounding_whitespace() -> None:
    assert exact_match('  paris  ', 'paris') == 1
    assert exact_match('paris', '  paris  ') == 1


def test_exact_match_both_empty_scores_one() -> None:
    # Gold normalized down to an empty string and the prediction is also empty:
    # this is a genuine exact match, not an automatic miss.
    assert exact_match('', '') == 1


def test_exact_match_empty_prediction_against_nonempty_gold_scores_zero() -> None:
    assert exact_match('paris', '') == 0


def test_exact_match_empty_gold_against_nonempty_prediction_scores_zero() -> None:
    assert exact_match('', 'paris') == 0
