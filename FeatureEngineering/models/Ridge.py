"""
Ridge (L2-regularised linear) regression for the match-ratio predictor.

A linear baseline: fast, fully interpretable (one signed coefficient per
feature), and it extrapolates outside the training range where the tree models
cannot -- useful as a reference point and when generalising across graph types.
Wrapped in a StandardScaler because the L2 penalty is only meaningful when the
features share a scale (the scaler is fit inside each CV fold, so no leakage).
``compute_feature_importance`` reports ``abs(coef_)`` for it.
"""

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_ridge(alpha=1.0, **kwargs):
    """
    Ridge behind a StandardScaler. ``alpha`` is the L2 strength (sklearn default
    1.0); raise it for more shrinkage. For a data-driven choice, pass a
    ``RidgeCV(alphas=...)`` as the estimator instead, or sweep ``alpha`` the way
    ``KNN.knn_k_sweep`` sweeps ``k``.
    """
    return Pipeline([
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=alpha, **kwargs)),
    ])
