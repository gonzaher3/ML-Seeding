"""KNN regressor builder and neighbour-count sweep."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from FeatureEngineering.model import cross_validate_model


def make_knn(n_neighbors=10, weights="distance", **kwargs):
    """StandardScaler + KNeighborsRegressor."""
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
    CV R^2 / RMSE of make_knn for each k and weighting scheme; prints the
    best k per scheme and plots the curves if show=True.
    Returns a DataFrame with one row per (weights, k).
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
