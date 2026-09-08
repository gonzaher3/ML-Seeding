"""
Training / evaluation for the match-ratio predictor.

Everything here is estimator-agnostic: pass any scikit-learn regressor (or
Pipeline) as ``estimator`` and it is trained / cross-validated on the cached
feature dataset. ``make_random_forest()`` (the default) and ``make_knn()`` are
convenience builders -- KNN is wrapped in a StandardScaler because it is
distance-based and the seed features are on very different scales.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.inspection import permutation_importance

from FeatureEngineering.data import compute_seed_features


DEFAULT_RANDOM_STATE = 42
DEFAULT_TARGET = "match_ratio"


# --------------------------------------------------------------------------- #
# Estimator builders
# --------------------------------------------------------------------------- #
def make_random_forest(n_estimators=200, random_state=DEFAULT_RANDOM_STATE, **kwargs):
    """RandomForestRegressor. Scale-invariant, so no preprocessing needed."""
    return RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        **kwargs,
    )


def make_knn(n_neighbors=10, weights="distance", **kwargs):
    """
    KNeighborsRegressor behind a StandardScaler. KNN is distance-based and the
    seed features span very different scales (raw counts vs ratios vs degrees),
    so unscaled KNN would be dominated by a few large-magnitude columns. The
    scaler is fit inside each CV fold, so there is no train/test leakage.
    """
    return Pipeline([
        ("scale", StandardScaler()),
        ("knn", KNeighborsRegressor(
            n_neighbors=n_neighbors, weights=weights, **kwargs
        )),
    ])


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
def _resolve_estimator(estimator, random_state):
    """Fall back to the default RandomForest when no estimator is given."""
    if estimator is None:
        return make_random_forest(random_state=random_state)
    return estimator


def compute_feature_importance(
    model, X, y, feature_names, n_repeats=5, random_state=DEFAULT_RANDOM_STATE
):
    """
    Feature importance for any fitted estimator, as a descending pandas.Series:

      * tree models   -> native ``feature_importances_``
      * linear models -> ``abs(coef_)``
      * anything else (e.g. KNN) -> permutation importance on ``(X, y)``

    For a Pipeline the final step decides which branch is taken; permutation
    importance is always run through the whole pipeline so preprocessing applies.
    """
    final = model.steps[-1][1] if isinstance(model, Pipeline) else model

    if hasattr(final, "feature_importances_"):
        values = np.asarray(final.feature_importances_, dtype=float)
    elif hasattr(final, "coef_"):
        values = np.abs(np.ravel(final.coef_)).astype(float)
    else:
        values = permutation_importance(
            model, X, y, n_repeats=n_repeats, random_state=random_state
        ).importances_mean

    return pd.Series(values, index=list(feature_names)).sort_values(ascending=False)


def train_model(
    df,
    estimator=None,
    target_column=DEFAULT_TARGET,
    test_size=0.2,
    random_state=DEFAULT_RANDOM_STATE,
):
    """
    Fit ``estimator`` (any sklearn regressor / Pipeline; default RandomForest)
    on an 80/20 split of ``df`` and report holdout metrics + feature importance.

    Returns
    -------
    model              : the fitted estimator
    metrics            : dict -- r2, mse, rmse, mae on the holdout split
    feature_importance : pandas.Series (see compute_feature_importance)
    predictions        : np.ndarray -- predictions on the holdout split
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = clone(_resolve_estimator(estimator, random_state))
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)

    metrics = {
        "r2": r2_score(y_test, predictions),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": mean_absolute_error(y_test, predictions),
    }

    feature_importance = compute_feature_importance(
        model, X_test, y_test, X.columns, random_state=random_state
    )

    return model, metrics, feature_importance, predictions


def cross_validate_model(
    df,
    estimator=None,
    target_column=DEFAULT_TARGET,
    n_splits=5,
    random_state=DEFAULT_RANDOM_STATE,
    return_train_score=True,
):
    """
    K-fold cross-validation of ``estimator`` (default RandomForest).

    A single 80/20 split (train_model) gives one R^2 that swings noticeably with
    the split on a dataset this size; k-fold refits on ``n_splits`` folds and
    reports the spread, so you can judge real predictive power before relying on
    the model to guide seed selection.

    ``return_train_score=False`` skips scoring the training folds -- worth it in
    tight loops (e.g. a KNN k-sweep), where the training-fold prediction is the
    bulk of the cost and the number is not needed.

    Returns
    -------
    dict
        test_r2_folds / test_r2_mean / test_r2_std
        test_rmse_folds / test_rmse_mean
        train_r2_mean   (overfit reference; NaN if return_train_score=False)
        n_splits, n_rows
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]

    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    scores = cross_validate(
        _resolve_estimator(estimator, random_state),
        X,
        y,
        cv=splitter,
        scoring=["r2", "neg_mean_squared_error"],
        return_train_score=return_train_score,
    )

    test_r2 = scores["test_r2"]
    test_rmse = np.sqrt(-scores["test_neg_mean_squared_error"])

    return {
        "test_r2_folds": test_r2,
        "test_r2_mean": float(test_r2.mean()),
        "test_r2_std": float(test_r2.std()),
        "test_rmse_folds": test_rmse,
        "test_rmse_mean": float(test_rmse.mean()),
        "train_r2_mean": (
            float(scores["train_r2"].mean())
            if return_train_score else float("nan")
        ),
        "n_splits": n_splits,
        "n_rows": len(df),
    }


def predict_seed_score(model, G1_nx, G2_nx, seeds_G1):
    """
    Predict the match ratio of a candidate seed set with a trained match-ratio
    model (any estimator returned by train_model). A model must have been
    trained / broadcast to this process first.

    Only the G1 seed vertices are needed: features never depend on where the
    seeds land in G2 (see compute_seed_features).
    """
    features = compute_seed_features(
        G1_nx,
        G2_nx,
        seeds_G1
    )

    features["num_seeds"] = len(seeds_G1)

    X = pd.DataFrame([features])

    return model.predict(X)[0]
