"""
RandomForest estimator for the match-ratio predictor.

Model-specific code lives under FeatureEngineering/models/ so that model.py
stays estimator-agnostic. Pass ``make_random_forest()`` (or any sklearn
regressor / Pipeline) to ``train_model`` / ``cross_validate_model``.
"""

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from FeatureEngineering.model import DEFAULT_RANDOM_STATE


def make_random_forest(
    n_estimators=200,
    min_samples_leaf=50,
    max_features="sqrt",
    random_state=DEFAULT_RANDOM_STATE,
    **kwargs,
):
    """
    RandomForestRegressor. Scale-invariant, so no preprocessing needed.

    Regularised by default (min_samples_leaf=50, max_features="sqrt"): the
    sklearn defaults grow full-depth trees on every feature and memorise the
    matcher's per-trial noise (train R^2 ~0.91 vs CV R^2 ~0.24 on the grouped
    gen_PAPER_graphs dataset). Graph-level 5-fold ranking regret, 1000 graphs
    x 20 seed sets at 9 seeds:
        gen_PAPER_graphs: 0.1263 (old default) -> 0.1180
        gen_ER_graphs:    0.3825 (old default) -> 0.3712 (fold std 0.042 -> 0.011)
    Chosen on those same CV folds (small optimistic bias). max_depth 7-10 or
    depth 8 + sqrt + leaf 20 performed within fold noise of this.

    Results produced before this change used the sklearn defaults; reproduce
    them with make_random_forest(min_samples_leaf=1, max_features=1.0).
    """
    return RandomForestRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
        n_jobs=-1,
        **kwargs,
    )


def make_random_forest_classifier(n_estimators=200, random_state=DEFAULT_RANDOM_STATE, **kwargs):
    """
    RandomForestClassifier counterpart to make_random_forest, for the
    success/fail framing of match_ratio (see config.SUCCESS_THRESHOLD /
    FAIL_THRESHOLD and FeatureEngineering.model.make_classification_labels).
    """
    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        **kwargs,
    )
