"""
Evaluation for the graph-grouped seed-set ranking experiment.

Where model.py's train_model/cross_validate_model score match_ratio
regression accuracy across independent trials, this module scores whether a
model can correctly RANK several seed sets drawn on the SAME graph (see
FeatureEngineering.data.generate_grouped_feature_dataset) -- the question
that actually matters for the ML-driven seeders in utils/SeedingMethods.py,
which only ever compare candidates within one graph.

Train/test splitting here is always done by graph_id (sklearn's
GroupShuffleSplit / GroupKFold), never by row -- splitting rows at random
would let seed-set rows from the same graph land on both sides, leaking that
graph's whole-graph features into "held out" data (see the "Avoid data
leakage between training and test graphs" rule in CLAUDE.md).
"""

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit, GroupKFold

from FeatureEngineering.model import (
    DEFAULT_RANDOM_STATE,
    _resolve_estimator,
    compute_feature_importance,
    make_classification_labels,
)


DEFAULT_TARGET = "match_ratio"
DEFAULT_GROUP_COLUMN = "graph_id"


def _rank_metrics(y_true, y_pred, groups):
    """
    Groups (y_true, y_pred) by groups (graph_id) and scores each group's
    ranking: does the model's top pick (argmax y_pred) match the true best
    (argmax y_true)? How much match_ratio is lost by trusting it (regret)?
    What would a uniformly random pick have lost on average (baseline)?

    Returns
    -------
    dict
        top1_accuracy, mean_regret, chance_top1 (1/K), mean_random_regret,
        n_groups, k (seed sets per group; assumed constant across groups).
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
    """
    Rank-ordering score for a candidate seed set: predicted P(success)
    (predict_proba) for a classifier, else the plain predicted match_ratio --
    mirrors FeatureEngineering.model.predict_seed_score so ranking here
    matches what the real rf_* seeders would do with this model.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def evaluate_pretrained(
    model,
    df,
    target_column=DEFAULT_TARGET,
    group_column=DEFAULT_GROUP_COLUMN,
    label_column=None,
):
    """
    Scores an ALREADY-TRAINED model (no fitting here) against every graph in
    df -- meant for a model trained on a separate, independent-trial dataset
    (FeatureEngineering.data.generate_feature_dataset), so every graph_id
    here is guaranteed unseen by it. Tests whether a model with weak
    regression R^2 nonetheless ranks seed sets correctly within a graph.

    ``label_column`` should be set (e.g. "match_success") when ``model`` is a
    classifier trained via FeatureEngineering.model.make_classification_labels,
    so that column -- if present in df -- is excluded from the features
    fed to the model, matching what it was trained on. Ranking is always
    scored against ``target_column`` (real match_ratio), never the label.
    """
    exclude = {target_column, group_column}
    if label_column:
        exclude.add(label_column)
    X = df.drop(columns=[c for c in exclude if c in df.columns])
    y_true = df[target_column]

    predictions = _score(model, X)

    return _rank_metrics(y_true, predictions, df[group_column])


def evaluate_ranking(
    df,
    estimator=None,
    target_column=DEFAULT_TARGET,
    group_column=DEFAULT_GROUP_COLUMN,
    label_column=None,
    test_size=0.2,
    random_state=DEFAULT_RANDOM_STATE,
):
    """
    Fits estimator (any sklearn regressor/classifier or Pipeline; default
    RandomForest regressor -- see FeatureEngineering.model._resolve_estimator)
    on a graph-level 80/20 split of df (every row of a given graph_id lands
    entirely in train or entirely in test via GroupShuffleSplit -- see module
    docstring), and reports ranking metrics on the held-out graphs.

    label_column=None (default): regression, fits directly on target_column,
    unchanged behavior.

    label_column set (e.g. "match_success"): classification -- only the
    TRAINING fold is passed through
    FeatureEngineering.model.make_classification_labels (dropping the
    ambiguous middle band; see config.SUCCESS_THRESHOLD/FAIL_THRESHOLD)
    before fitting on label_column. The TEST fold is left intact (every
    candidate, including ambiguous ones) so top1/regret still reflect the
    full realistic distribution of candidates a real seeder would see;
    ranking is always scored via _score (predict_proba) against true
    target_column (match_ratio) values, never the binary label.

    Returns
    -------
    model, metrics (see _rank_metrics), feature_importance (pandas.Series)
    """
    exclude = {target_column, group_column}
    if label_column:
        exclude.add(label_column)
    X = df.drop(columns=[c for c in exclude if c in df.columns])
    y_true = df[target_column]
    groups = df[group_column]

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y_true, groups))

    X_test = X.iloc[test_idx]
    y_test_true = y_true.iloc[test_idx]

    if label_column:
        train_labeled = make_classification_labels(
            df.iloc[train_idx],
            target_column=target_column,
            label_column=label_column,
            drop_target=False,
        )
        X_train = train_labeled.drop(columns=[c for c in exclude if c in train_labeled.columns])
        y_train = train_labeled[label_column]
    else:
        X_train = X.iloc[train_idx]
        y_train = y_true.iloc[train_idx]

    model = clone(_resolve_estimator(estimator, random_state))
    model.fit(X_train, y_train)

    predictions = _score(model, X_test)
    metrics = _rank_metrics(y_test_true, predictions, groups.iloc[test_idx])

    feature_importance = compute_feature_importance(
        model, X_test, y_test_true, X.columns, random_state=random_state
    )

    return model, metrics, feature_importance


def cross_validate_ranking(
    df,
    estimator=None,
    target_column=DEFAULT_TARGET,
    group_column=DEFAULT_GROUP_COLUMN,
    label_column=None,
    n_splits=5,
    random_state=DEFAULT_RANDOM_STATE,
):
    """
    GroupKFold version of evaluate_ranking: refits on n_splits folds (split
    by graph_id, never by row) and reports the mean/std of each ranking
    metric across folds -- mirrors cross_validate_model's
    report-mean-and-std-across-folds pattern, for the ranking task instead
    of regression R^2.

    See evaluate_ranking's docstring for label_column (classification mode):
    each fold's TRAINING portion only is filtered/labeled via
    make_classification_labels; the held-out portion keeps every candidate
    and is always scored against real target_column (match_ratio) values.
    """
    exclude = {target_column, group_column}
    if label_column:
        exclude.add(label_column)
    X = df.drop(columns=[c for c in exclude if c in df.columns])
    y_true = df[target_column]
    groups = df[group_column]

    splitter = GroupKFold(n_splits=n_splits)

    fold_metrics = []

    for train_idx, test_idx in splitter.split(X, y_true, groups):

        X_test = X.iloc[test_idx]
        y_test_true = y_true.iloc[test_idx]

        if label_column:
            train_labeled = make_classification_labels(
                df.iloc[train_idx],
                target_column=target_column,
                label_column=label_column,
                drop_target=False,
            )
            X_train = train_labeled.drop(columns=[c for c in exclude if c in train_labeled.columns])
            y_train = train_labeled[label_column]
        else:
            X_train = X.iloc[train_idx]
            y_train = y_true.iloc[train_idx]

        model = clone(_resolve_estimator(estimator, random_state))
        model.fit(X_train, y_train)

        predictions = _score(model, X_test)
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
    }
