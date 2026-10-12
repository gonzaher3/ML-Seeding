"""RandomForest regressor / classifier builders."""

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
    Regularised RandomForestRegressor (min_samples_leaf=50, max_features="sqrt").
    Results from before this default used make_random_forest(min_samples_leaf=1, max_features=1.0).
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
    """RandomForestClassifier for the success/fail task."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        **kwargs,
    )
