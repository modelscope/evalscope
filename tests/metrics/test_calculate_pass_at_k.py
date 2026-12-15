import numpy as np
import pytest

from evalscope.metrics.utils import calculate_pass_at_k


def test_pass_at_k_requires_enough_samples_for_each_problem() -> None:
    # The last problem has no successes and cannot support a draw of two.
    with pytest.raises(ValueError, match='k'):
        calculate_pass_at_k(np.array([4, 1]), np.array([2, 0]), k=2)


@pytest.mark.parametrize(('correct', 'k'), [(0, 0), (0, -1), (-1, 1), (4, 1)])
def test_pass_at_k_rejects_impossible_counts(correct: int, k: int) -> None:
    with pytest.raises(ValueError):
        calculate_pass_at_k(3, [correct], k=k)


def test_pass_at_k_distinguishes_guaranteed_and_partial_success() -> None:
    np.testing.assert_allclose(calculate_pass_at_k(4, [0, 2, 3], k=2), [0, 5 / 6, 1])
