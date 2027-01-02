import pytest

from evalscope.api.filter import build_filter_ensemble
from evalscope.filters.selection import TakeKFilter


def test_take_k_filter_missing_k_raises_type_error() -> None:
    with pytest.raises(TypeError, match='k'):
        TakeKFilter()


@pytest.mark.parametrize('invalid_k', [True, False, 1.5, '2', None, [1]])
def test_take_k_filter_non_int_raises_type_error(invalid_k) -> None:
    with pytest.raises(TypeError, match='must be an integer'):
        TakeKFilter(k=invalid_k)


@pytest.mark.parametrize('negative_k', [-1, -5])
def test_take_k_filter_negative_k_raises_value_error(negative_k: int) -> None:
    with pytest.raises(ValueError, match='non-negative integer'):
        TakeKFilter(k=negative_k)


def test_take_k_filter_valid_k_values() -> None:
    assert TakeKFilter(k=0).apply(['a', 'b']) == []
    assert TakeKFilter(k=0).apply([]) == []
    assert TakeKFilter(k=2).apply(['a', 'b', 'c']) == ['a', 'b']
    assert TakeKFilter(2).apply(['a', 'b', 'c']) == ['a', 'b']

    with pytest.raises(AssertionError, match='Need at least 3 responses'):
        TakeKFilter(k=3).apply(['a', 'b'])


def test_take_k_filter_via_build_filter_ensemble() -> None:
    ensemble_dict = build_filter_ensemble(filters={'take_first_k': {'k': 2}})
    assert ensemble_dict.apply(['a', 'b', 'c']) == ['a', 'b']

    ensemble_positional = build_filter_ensemble(filters={'take_first_k': 2})
    assert ensemble_positional.apply(['a', 'b', 'c']) == ['a', 'b']
