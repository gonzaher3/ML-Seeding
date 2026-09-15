"""
HistGradientBoosting estimator for the match-ratio predictor.

Histogram-based gradient-boosted trees (scikit-learn's LightGBM-style
implementation). Usually the strongest tabular baseline and predicts much faster
than a RandomForest of similar accuracy -- relevant because predict_seed_score
runs in the inner loop of the ML-driven seeders. Tree-based, so scale-invariant
(no preprocessing pipeline needed).

Note: HistGradientBoostingRegressor has no native ``feature_importances_``, so
``compute_feature_importance`` falls back to permutation importance for it.
"""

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
    HistGradientBoostingRegressor with a longer, gentler boosting schedule than
    the sklearn defaults (``max_iter=100``, ``learning_rate=0.1``); other
    parameters are left at their defaults. ``early_stopping`` stays at its
    default ``"auto"``, which is off for training sets this size, so the model
    runs the full ``max_iter`` deterministically.

    Pass ``l2_regularization=``, ``max_depth=``, ``early_stopping=True``,
    ``monotonic_cst=`` etc. through ``**kwargs``.
    """
    return HistGradientBoostingRegressor(
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        random_state=random_state,
        **kwargs,
    )
