"""
Training / evaluation for the match-ratio predictor.

Everything here is estimator-agnostic: pass any scikit-learn regressor (or
Pipeline) as ``estimator`` and it is trained / cross-validated on the cached
feature dataset. Concrete estimators live in their own modules under
``FeatureEngineering/models/`` (e.g. ``models.RandomForest.make_random_forest``,
``models.KNN.make_knn``); when ``estimator`` is left as ``None`` a default
RandomForest is used.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import (
    train_test_split,
    KFold,
    StratifiedKFold,
    GroupKFold,
    StratifiedGroupKFold,
    GroupShuffleSplit,
    cross_validate,
)
from sklearn.inspection import permutation_importance

from FeatureEngineering.data import compute_seed_features
from config import SUCCESS_THRESHOLD, FAIL_THRESHOLD


DEFAULT_RANDOM_STATE = 42
DEFAULT_TARGET = "match_ratio"


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
def _resolve_estimator(estimator, random_state):
    """Fall back to the default RandomForest when no estimator is given."""
    if estimator is None:
        # Imported lazily so model.py carries no import-time dependency on the
        # models/ package (models/*.py import from here).
        from FeatureEngineering.models.RandomForest import make_random_forest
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


def make_classification_labels(
    df,
    target_column=DEFAULT_TARGET,
    success_threshold=SUCCESS_THRESHOLD,
    fail_threshold=FAIL_THRESHOLD,
    label_column="match_success",
    drop_target=True,
):
    """
    Reframe the match_ratio regression target as binary success/fail
    classification: rows with ``target_column >= success_threshold`` are
    labeled 1, rows with ``target_column <= fail_threshold`` are labeled 0,
    and rows strictly between the two (the ambiguous middle band, with no
    well-defined ground-truth label) are dropped.

    ``drop_target=True`` (the default; used when training a plain match_ratio
    classifier) also drops ``target_column`` from the returned frame, since
    otherwise it would leak the label directly into the features. Callers
    that still need the real match_ratio afterward (e.g. ranking_eval.py,
    which measures regret in match_ratio units regardless of task) should
    pass ``drop_target=False``.
    """
    success = df[target_column] >= success_threshold
    fail = df[target_column] <= fail_threshold
    labeled = df[success | fail].copy()
    labeled[label_column] = (labeled[target_column] >= success_threshold).astype(int)

    if drop_target:
        labeled = labeled.drop(columns=[target_column])

    return labeled


def train_model(
    df,
    estimator=None,
    target_column=DEFAULT_TARGET,
    test_size=0.2,
    random_state=DEFAULT_RANDOM_STATE,
    group_column=None,
):
    """
    Fit ``estimator`` (any sklearn regressor/classifier or Pipeline; default
    RandomForest regressor) on an 80/20 split of ``df`` and report holdout
    metrics + feature importance.

    ``group_column`` (e.g. "graph_id" for the grouped dataset): dropped from
    the features and used to split by group (GroupShuffleSplit) so every row
    of a given graph lands entirely in train or entirely in test. The split is
    not stratified in this mode. Default None keeps the row-level split.

    For a classifier (e.g. FeatureEngineering.models.RandomForest
    .make_random_forest_classifier trained on a make_classification_labels
    frame), the holdout split is stratified and metrics are
    accuracy/precision/recall/f1 (+roc_auc when predict_proba is available)
    instead of r2/mse/rmse/mae.

    Returns
    -------
    model              : the fitted estimator
    metrics            : dict -- regression: r2, mse, rmse, mae
                                  classification: accuracy, precision, recall,
                                  f1, confusion_matrix (2x2 ndarray, rows =
                                  actual fail/success, cols = predicted),
                                  (roc_auc)
    feature_importance : pandas.Series (see compute_feature_importance)
    predictions        : np.ndarray -- predictions on the holdout split
    """
    X = df.drop(columns=[c for c in (target_column, group_column) if c is not None])
    y = df[target_column]

    resolved = _resolve_estimator(estimator, random_state)
    is_clf = is_classifier(resolved)

    if group_column is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X, y, df[group_column]))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state,
            stratify=y if is_clf else None,
        )

    model = clone(resolved)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    if is_clf:
        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            # Rows = actual (0 fail, 1 success), columns = predicted; fixed
            # label order so the layout is stable even if a class is missing.
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]),
        }
        if hasattr(model, "predict_proba"):
            metrics["roc_auc"] = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    else:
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
    group_column=None,
):
    """
    K-fold cross-validation of ``estimator`` (default RandomForest regressor).

    ``group_column`` (e.g. "graph_id" for the grouped dataset): dropped from
    the features and folds are split by group (GroupKFold for regression,
    StratifiedGroupKFold for classification) so no graph spans train and test.
    Default None keeps the row-level KFold / StratifiedKFold.

    A single 80/20 split (train_model) gives one R^2 that swings noticeably with
    the split on a dataset this size; k-fold refits on ``n_splits`` folds and
    reports the spread, so you can judge real predictive power before relying on
    the model to guide seed selection.

    For a classifier, folds are stratified (StratifiedKFold) and scored on
    accuracy/f1/roc_auc instead of r2/rmse.

    ``return_train_score=False`` skips scoring the training folds -- worth it in
    tight loops (e.g. a KNN k-sweep), where the training-fold prediction is the
    bulk of the cost and the number is not needed.

    Returns
    -------
    dict
        regression:     test_r2_folds / test_r2_mean / test_r2_std
                         test_rmse_folds / test_rmse_mean
                         train_r2_mean (overfit reference; NaN if return_train_score=False)
        classification: test_accuracy_folds / test_accuracy_mean / test_accuracy_std
                         test_f1_mean / test_roc_auc_mean
                         train_accuracy_mean (NaN if return_train_score=False)
        both:           n_splits, n_rows
    """
    X = df.drop(columns=[c for c in (target_column, group_column) if c is not None])
    y = df[target_column]
    groups = df[group_column] if group_column is not None else None

    resolved = _resolve_estimator(estimator, random_state)
    is_clf = is_classifier(resolved)

    if is_clf:
        if groups is not None:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scoring = ["accuracy", "f1", "roc_auc"]
    else:
        if groups is not None:
            splitter = GroupKFold(n_splits=n_splits)
        else:
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scoring = ["r2", "neg_mean_squared_error"]

    scores = cross_validate(
        resolved,
        X,
        y,
        groups=groups,
        cv=splitter,
        scoring=scoring,
        return_train_score=return_train_score,
    )

    if is_clf:
        test_accuracy = scores["test_accuracy"]
        return {
            "test_accuracy_folds": test_accuracy,
            "test_accuracy_mean": float(test_accuracy.mean()),
            "test_accuracy_std": float(test_accuracy.std()),
            "test_f1_mean": float(scores["test_f1"].mean()),
            "test_roc_auc_mean": float(scores["test_roc_auc"].mean()),
            "train_accuracy_mean": (
                float(scores["train_accuracy"].mean())
                if return_train_score else float("nan")
            ),
            "n_splits": n_splits,
            "n_rows": len(df),
        }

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
    Score a candidate seed set with a trained match-ratio model (any
    estimator returned by train_model). A model must have been trained /
    broadcast to this process first.

    Only the G1 seed vertices are needed: features never depend on where the
    seeds land in G2 (see compute_seed_features).

    Returns the predicted match_ratio for a regressor, or predicted
    P(success) (predict_proba) for a classifier -- either way a single
    continuous value, so callers (rf_random_seeds, rf_greedy_seeds,
    RFHillClimber in utils/SeedingMethods.py) can keep ranking candidates
    with a plain ``>`` regardless of which task the model was trained on.
    """
    features = compute_seed_features(
        G1_nx,
        G2_nx,
        seeds_G1
    )

    X = pd.DataFrame([features])

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[0, 1]

    return model.predict(X)[0]
