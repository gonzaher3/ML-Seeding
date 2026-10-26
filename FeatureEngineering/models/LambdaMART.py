"""LambdaMART ranker (LightGBM lambdarank): learns the order of seed sets within each graph."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker
from sklearn.base import BaseEstimator

from FeatureEngineering.model import DEFAULT_RANDOM_STATE

N_NODES = 400  # match_ratio is a multiple of 1/N_NODES


def _grades(y, groups, grading):
    """Integer relevance grades and the matching label_gain table."""
    if grading == "gain":
        # grade k <-> match_ratio k/400; NDCG gain = match_ratio
        scaled = y * N_NODES
        if (y < 0).any() or not np.allclose(scaled, np.round(scaled)):
            raise ValueError("grading='gain' needs raw match_ratio (>= 0, multiple of 1/400)")
        return np.round(scaled).astype(int), list(np.arange(N_NODES + 1) / N_NODES)
    if grading == "rank":
        # within-graph rank 0..K-1, ties share the lower rank; linear gain
        ranks = pd.Series(y).groupby(groups).rank(method="min").to_numpy() - 1
        return ranks.astype(int), list(np.arange(N_NODES + 1, dtype=float))
    raise ValueError(f"Unknown grading {grading!r}")


class LambdaMARTRanker(BaseEstimator):
    """
    LGBMRanker on within-graph relevance grades. fit needs groups (graph_id per row).
    grading="gain": grade = match_ratio (raw label); "rank": within-graph rank.
    All settings are explicit __init__ args so sklearn's clone keeps them.
    """

    needs_groups = True

    def __init__(
        self,
        grading="gain",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=7,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        lambdarank_truncation_level=20,
        group_size=20,
        random_state=DEFAULT_RANDOM_STATE,
    ):
        self.grading = grading
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.subsample_freq = subsample_freq
        self.colsample_bytree = colsample_bytree
        self.lambdarank_truncation_level = lambdarank_truncation_level
        self.group_size = group_size
        self.random_state = random_state

    def fit(self, X, y, groups=None):
        if groups is None:
            raise ValueError("LambdaMARTRanker.fit needs groups (graph_id per row)")
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        groups = np.asarray(groups)

        order = np.argsort(groups, kind="stable")
        X, y, groups = X[order], y[order], groups[order]
        _, sizes = np.unique(groups, return_counts=True)  # sorted, so blocks are contiguous
        if (sizes != self.group_size).any():
            raise ValueError(f"expected {self.group_size} rows per graph, got sizes {set(sizes)}")

        grades, label_gain = _grades(y, groups, self.grading)
        self.model_ = LGBMRanker(
            objective="lambdarank",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=self.subsample_freq,
            colsample_bytree=self.colsample_bytree,
            lambdarank_truncation_level=self.lambdarank_truncation_level,
            label_gain=label_gain,
            random_state=self.random_state,
            deterministic=True,
            force_row_wise=True,
            n_jobs=-1,
            verbose=-1,
        )
        self.model_.fit(X, grades, group=sizes)
        return self

    def predict(self, X, num_iteration=None):
        """Ranking scores (higher = better); only the order within a graph is meaningful."""
        return self.model_.predict(np.asarray(X, dtype=float), num_iteration=num_iteration)


def make_lambdamart(grading="gain", **kwargs):
    """LambdaMARTRanker; defaults = the pre-declared headline config."""
    return LambdaMARTRanker(grading=grading, **kwargs)
