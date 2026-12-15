"""Bradley-Terry fitting shared by the arena benchmarks."""

import numpy as np

from evalscope.utils.argument_utils import get_supported_params


def fit_bradley_terry(design: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Fit the unregularized Bradley-Terry coefficients without an intercept."""
    from sklearn.linear_model import LogisticRegression

    # scikit-learn 1.10 removed penalty and introduced alpha in place of inverse strength C.
    unpenalized = {'alpha': 0.0} if 'alpha' in get_supported_params(LogisticRegression) else {'C': np.inf}
    model = LogisticRegression(fit_intercept=False, tol=1e-8, **unpenalized)
    return model.fit(design, outcomes).coef_[0]
