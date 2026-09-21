"""
RandomForest estimator for the match-ratio predictor.

Model-specific code lives under FeatureEngineering/models/ so that model.py
stays estimator-agnostic. Pass ``make_random_forest()`` (or any sklearn
regressor / Pipeline) to ``train_model`` / ``cross_validate_model``.
"""

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from FeatureEngineering.model import DEFAULT_RANDOM_STATE


def make_random_forest(n_estimators=200, random_state=DEFAULT_RANDOM_STATE, **kwargs):
    """RandomForestRegressor. Scale-invariant, so no preprocessing needed."""
    return RandomForestRegressor(
        n_estimators=n_estimators,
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
