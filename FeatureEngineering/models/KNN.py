"""
KNN estimator for the match-ratio predictor, plus its neighbour-count sweep.

Everything KNN-specific lives here so model.py stays estimator-agnostic and new
model types can be added as sibling modules under FeatureEngineering/models/.
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from FeatureEngineering.model import cross_validate_model


def make_knn(n_neighbors=10, weights="distance", **kwargs):
    """
    KNeighborsRegressor behind a StandardScaler. KNN is distance-based and the
    seed features span very different scales (raw counts vs ratios vs degrees),
    so unscaled KNN would be dominated by a few large-magnitude columns. The
    scaler is fit inside each CV fold, so there is no train/test leakage.
    """
    return Pipeline([
        ("scale", StandardScaler()),
        ("knn", KNeighborsRegressor(
            n_neighbors=n_neighbors, weights=weights, **kwargs
        )),
    ])


def knn_k_sweep(
    df,
    k_values=range(1, 51),
    weights=("uniform", "distance"),
    n_splits=5,
    show=True,
):
    """
    Cross-validate a KNN match-ratio regressor across neighbour counts and plot
    predictive accuracy vs. k.

    Every k is scored on the same folds (cross_validate_model fixes the KFold
    random_state), so differences along the curve reflect k, not fold luck. KNN
    is standardised inside make_knn's pipeline and refit per fold -> no leakage.
    Distance-weighted KNN has train R^2 ~ 1 by construction, so only the
    cross-validated (test) score is meaningful; that is what is plotted.

    Parameters
    ----------
    df : pandas.DataFrame
        Cached feature dataset (feature columns + 'match_ratio').
    k_values : iterable of int
        Neighbour counts to evaluate.
    weights : iterable of {"uniform", "distance"}
        One curve per weighting scheme.
    n_splits : int
        Folds per k. Raise to 10 (or switch to RepeatedKFold) if the curve looks
        jagged.
    show : bool
        Draw the matplotlib figure.

    Returns
    -------
    pandas.DataFrame
        One row per (weights, k): r2_mean, r2_std, rmse_mean.
    """
    k_values = list(k_values)
    weights = list(weights)

    rows = []
    for w in weights:
        print(f"KNN k-sweep (weights={w!r}), {len(k_values)} values of k...", flush=True)
        for k in k_values:
            cv = cross_validate_model(
                df,
                make_knn(n_neighbors=k, weights=w),
                n_splits=n_splits,
                return_train_score=False,
            )
            rows.append({
                "weights": w,
                "k": k,
                "r2_mean": cv["test_r2_mean"],
                "r2_std": cv["test_r2_std"],
                "rmse_mean": cv["test_rmse_mean"],
            })

    res = pd.DataFrame(rows)

    for w in weights:
        sub = res[res["weights"] == w]
        best = sub.loc[sub["r2_mean"].idxmax()]
        within_1se = sub[
            (sub["r2_mean"] >= best["r2_mean"] - best["r2_std"])
            & (sub["k"] >= best["k"])
        ]
        print(
            f"  weights={w:<8} best k = {int(best['k'])} "
            f"(CV R^2 {best['r2_mean']:.3f} +/- {best['r2_std']:.3f}, "
            f"RMSE {best['rmse_mean']:.3f});  "
            f"largest k within 1 SE = {int(within_1se['k'].max())}"
        )

    if show:
        _plot_knn_k_sweep(res, weights, n_splits)

    return res


def _plot_knn_k_sweep(res, weights, n_splits):
    fig, (ax_r2, ax_rmse) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

    for w in weights:
        sub = res[res["weights"] == w].sort_values("k")

        line, = ax_r2.plot(
            sub["k"], sub["r2_mean"], marker="o", ms=3, label=f"weights={w}"
        )
        colour = line.get_color()
        ax_r2.fill_between(
            sub["k"],
            sub["r2_mean"] - sub["r2_std"],
            sub["r2_mean"] + sub["r2_std"],
            color=colour, alpha=0.15,
        )

        best = sub.loc[sub["r2_mean"].idxmax()]
        ax_r2.axvline(best["k"], color=colour, ls="--", lw=1, alpha=0.7)
        ax_r2.annotate(
            f"k={int(best['k'])}",
            xy=(best["k"], best["r2_mean"]),
            xytext=(4, 6), textcoords="offset points",
            color=colour, fontsize=9,
        )

        ax_rmse.plot(
            sub["k"], sub["rmse_mean"], marker="o", ms=3, color=colour,
            label=f"weights={w}",
        )

    ax_r2.set_ylabel(f"Mean {n_splits}-fold CV $R^2$")
    ax_r2.set_title("KNN neighbour count vs. match-ratio predictive accuracy")
    ax_r2.grid(True, alpha=0.3)
    ax_r2.legend()

    ax_rmse.set_xlabel("k (number of neighbours)")
    ax_rmse.set_ylabel(f"Mean {n_splits}-fold CV RMSE")
    ax_rmse.grid(True, alpha=0.3)
    ax_rmse.legend()

    fig.tight_layout()
    plt.show()
