"""Ridge regression builder."""

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_ridge(alpha=1.0, **kwargs):
    """StandardScaler + Ridge. alpha = L2 strength."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=alpha, **kwargs)),
    ])
