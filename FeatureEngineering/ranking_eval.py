"""
Ranking evaluation on the grouped dataset: can a model pick the best seed
set among several drawn on the same graph? Splits are always by graph_id.
"""

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from FeatureEngineering.model import (
    DEFAULT_RANDOM_STATE,
    _resolve_estimator,
    feature_frame,
    make_classification_labels,
)


DEFAULT_TARGET = "match_ratio"
DEFAULT_GROUP_COLUMN = "graph_id"


def _rank_metrics(y_true, y_pred, groups):
    """
    Per graph: does argmax(y_pred) pick argmax(y_true)? Returns top1_accuracy,
    mean_regret (best - picked match_ratio), chance_top1 (1/K),
    mean_random_regret (best - mean), n_groups, k.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)

    hits = []
    regrets = []
    random_regrets = []
    group_sizes = []

    for group_id in np.unique(groups):

        mask = groups == group_id
        true_vals = y_true[mask]
        pred_vals = y_pred[mask]

        if len(true_vals) < 2:
            continue

        best_idx = np.argmax(true_vals)
        picked_idx = np.argmax(pred_vals)

        hits.append(picked_idx == best_idx)
        regrets.append(true_vals[best_idx] - true_vals[picked_idx])
        random_regrets.append(true_vals[best_idx] - true_vals.mean())
        group_sizes.append(len(true_vals))

    n_groups = len(hits)
    k = int(round(np.mean(group_sizes))) if group_sizes else 0

    return {
        "top1_accuracy": float(np.mean(hits)) if hits else float("nan"),
        "mean_regret": float(np.mean(regrets)) if regrets else float("nan"),
        "chance_top1": (1.0 / k) if k else float("nan"),
        "mean_random_regret": (
            float(np.mean(random_regrets)) if random_regrets else float("nan")
        ),
        "n_groups": n_groups,
        "k": k,
    }


def _score(model, X):
    """Ranking score: P(success) for a classifier, predicted match_ratio otherwise."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def cross_validate_ranking(
    df,
    estimator=None,
    target_column=DEFAULT_TARGET,
    group_column=DEFAULT_GROUP_COLUMN,
    label_column=None,
    n_splits=5,
    random_state=DEFAULT_RANDOM_STATE,
    score_column=None,
):
    """
    GroupKFold (by graph_id) ranking CV of estimator (default RandomForest).
    Returns the mean / std of top1_accuracy and mean_regret across folds, plus
    oof_predictions: each row's score from the fold that held its graph out
    (array aligned with df's rows).

    label_column (e.g. "match_success"): train a classifier on success/fail
    labels of the training folds only. Test folds keep every seed set and
    are always scored against the real match_ratio.

    score_column (e.g. "match_ratio"): train a regressor on target_column but
    score the picks on score_column (default: target_column).
    """
    X = feature_frame(df, exclude=(target_column, group_column, label_column, score_column))
    y_true = df[target_column]
    y_score = df[score_column] if score_column else y_true
    groups = df[group_column]

    splitter = GroupKFold(n_splits=n_splits)

    fold_metrics = []
    oof_predictions = np.empty(len(df))

    for train_idx, test_idx in splitter.split(X, y_true, groups):

        X_test = X.iloc[test_idx]
        y_test_true = y_score.iloc[test_idx]

        if label_column:
            train_labeled = make_classification_labels(
                df.iloc[train_idx],
                target_column=target_column,
                label_column=label_column,
                drop_target=False,
            )
            X_train = feature_frame(train_labeled, exclude=(target_column, group_column, label_column))
            y_train = train_labeled[label_column]
        else:
            X_train = X.iloc[train_idx]
            y_train = y_true.iloc[train_idx]

        model = clone(_resolve_estimator(estimator, random_state))
        if getattr(model, "needs_groups", False):
            # Rankers (e.g. LambdaMART) need each row's graph_id.
            if label_column:
                raise ValueError("label_column drops rows; not supported for rankers")
            model.fit(X_train, y_train, groups=groups.iloc[train_idx].values)
        else:
            model.fit(X_train, y_train)

        predictions = _score(model, X_test)
        oof_predictions[test_idx] = predictions
        fold_metrics.append(
            _rank_metrics(y_test_true, predictions, groups.iloc[test_idx])
        )

    def _agg(key):
        values = np.array([m[key] for m in fold_metrics])
        return float(values.mean()), float(values.std())

    top1_mean, top1_std = _agg("top1_accuracy")
    regret_mean, regret_std = _agg("mean_regret")

    return {
        "top1_accuracy_mean": top1_mean,
        "top1_accuracy_std": top1_std,
        "mean_regret_mean": regret_mean,
        "mean_regret_std": regret_std,
        "chance_top1": fold_metrics[0]["chance_top1"],
        "mean_random_regret": float(
            np.mean([m["mean_random_regret"] for m in fold_metrics])
        ),
        "n_splits": n_splits,
        "fold_metrics": fold_metrics,
        "oof_predictions": oof_predictions,
    }
