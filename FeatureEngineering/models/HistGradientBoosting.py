"""HistGradientBoosting regressor builder."""

from sklearn.ensemble import HistGradientBoostingRegressor

from FeatureEngineering.model import DEFAULT_RANDOM_STATE


def make_hist_gradient_boosting(
    max_iter=300,
    learning_rate=0.05,
    max_leaf_nodes=31,
    random_state=DEFAULT_RANDOM_STATE,
    **kwargs,
):
    """
    HistGradientBoostingRegressor with max_iter=300, learning_rate=0.05.
    Extra sklearn parameters pass through **kwargs.
    """
    return HistGradientBoostingRegressor(
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        random_state=random_state,
        **kwargs,
    )
