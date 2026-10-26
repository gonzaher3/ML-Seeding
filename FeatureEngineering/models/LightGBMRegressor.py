"""LightGBM regressor builder (same settings as LambdaMART, regression loss)."""

from lightgbm import LGBMRegressor

from FeatureEngineering.model import DEFAULT_RANDOM_STATE


def make_lgbm_regressor(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=7,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    random_state=DEFAULT_RANDOM_STATE,
    **kwargs,
):
    """LGBMRegressor with the LambdaMART headline settings. Extra LightGBM parameters pass through **kwargs."""
    return LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        subsample=subsample,
        subsample_freq=subsample_freq,
        colsample_bytree=colsample_bytree,
        random_state=random_state,
        deterministic=True,
        force_row_wise=True,
        n_jobs=-1,
        verbose=-1,
        **kwargs,
    )
