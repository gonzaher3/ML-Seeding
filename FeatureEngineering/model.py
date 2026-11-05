"""
Training / evaluation for the match-ratio predictor. Works with any sklearn
regressor, classifier or Pipeline; estimator=None uses the default RandomForest.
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

from FeatureEngineering.cheater_features import CHEAT_PREFIX
from FeatureEngineering.data import compute_seed_features
from config import SUCCESS_THRESHOLD, FAIL_THRESHOLD


DEFAULT_RANDOM_STATE = 42
DEFAULT_TARGET = "match_ratio"

# Columns that are labels, ids or bookkeeping -- never model inputs.
# round1_* come from the traced matcher (they use S2 and the true permutation).
NON_FEATURE_COLUMNS = (
    "match_ratio",
    "match_ratio_centered",
    "match_success",
    "round1_coverage",
    "round1_coverage_centered",
    "round1_correct",
    "seeds",
    "graph_id",
)


def feature_frame(df, exclude=(), allow_cheat=False):
    """
    df without NON_FEATURE_COLUMNS and any extra `exclude` columns.
    cheat_* columns (use S2 / the true permutation) are dropped unless allow_cheat=True.
    """
    drop = set(NON_FEATURE_COLUMNS) | {c for c in exclude if c is not None}
    return df.drop(columns=[c for c in df.columns
                            if c in drop or (not allow_cheat and c.startswith(CHEAT_PREFIX))])


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
def _resolve_estimator(estimator, random_state):
    """Return estimator, or the default RandomForest if None."""
    if estimator is None:
        # Lazy import: models/*.py import from this module.
        from FeatureEngineering.models.RandomForest import make_random_forest
        return make_random_forest(random_state=random_state)
    return estimator


def compute_feature_importance(
    model, X, y, feature_names, n_repeats=5, random_state=DEFAULT_RANDOM_STATE
):
    """
    Feature importance as a descending Series: feature_importances_ for trees,
    abs(coef_) for linear models, permutation importance otherwise.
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
    Label rows success (1) if target >= success_threshold, fail (0) if
    <= fail_threshold, and drop the rows in between. drop_target=True also
    drops target_column so it can't leak into the features.
    """
    success = df[target_column] >= success_threshold
    fail = df[target_column] <= fail_threshold
    labeled = df[success | fail].copy()
    labeled[label_column] = (labeled[target_column] >= success_threshold).astype(int)

    if drop_target:
        labeled = labeled.drop(columns=[target_column])

    return labeled


def center_target_by_group(
    df,
    target_column=DEFAULT_TARGET,
    group_column="graph_id",
    centered_column="match_ratio_centered",
    drop_target=True,
):
    """
    Add centered_column = target minus its group's mean (e.g. per graph).
    drop_target=True removes the original target so it can't leak into the features.
    """
    centered = df.copy()
    centered[centered_column] = (
        df[target_column] - df.groupby(group_column)[target_column].transform("mean")
    )

    if drop_target:
        centered = centered.drop(columns=[target_column])

    return centered


def make_target(df, label, group_column="graph_id"):
    """
    Build the y column for `label`. Returns (train_df, target_column).
      "match_ratio"  -- raw match_ratio
      "centered"     -- match_ratio minus its graph's mean
      "success_fail" -- 1 / 0 success label, ambiguous rows dropped (classification)
      "round1"          -- round1_coverage (traced datasets): fraction matched in round 1
      "round1_centered" -- round1_coverage minus its graph's mean
    Add new labels as new branches here.
    """
    if label == "match_ratio":
        return df, "match_ratio"
    if label == "centered":
        return center_target_by_group(df, group_column=group_column), "match_ratio_centered"
    if label == "success_fail":
        return make_classification_labels(df), "match_success"
    if label == "round1":
        return df, "round1_coverage"
    if label == "round1_centered":
        centered = center_target_by_group(
            df, target_column="round1_coverage", group_column=group_column,
            centered_column="round1_coverage_centered",
        )
        return centered, "round1_coverage_centered"
    raise ValueError(f"Unknown label {label!r}")


def train_model(
    df,
    estimator=None,
    target_column=DEFAULT_TARGET,
    test_size=0.2,
    random_state=DEFAULT_RANDOM_STATE,
    group_column=None,
):
    """
    Fit estimator on an 80/20 split (by group_column if given, e.g. graph_id).

    Returns (model, metrics, feature_importance, holdout predictions).
    metrics: r2 / mse / rmse / mae for regression; accuracy / precision /
    recall / f1 / confusion_matrix (/ roc_auc) for classification.
    """
    X = feature_frame(df, exclude=(target_column, group_column))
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
            # Rows = actual (0 fail, 1 success), columns = predicted.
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
    K-fold CV of estimator (GroupKFold / StratifiedGroupKFold if group_column
    is given). Returns per-fold and mean test scores (r2 / rmse, or accuracy /
    f1 / roc_auc) plus mean train score. return_train_score=False skips the
    train score.
    """
    X = feature_frame(df, exclude=(target_column, group_column))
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
    Score one G1 seed set with a trained model: predicted match_ratio, or
    P(success) for a classifier. Used by the ML seeders.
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
