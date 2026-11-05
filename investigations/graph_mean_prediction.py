"""
Can the model tell easy graphs from hard ones? One point per graph:
x = mean out-of-fold RF prediction over its 20 seed sets, y = its mean true
match_ratio. RF trained on the raw match_ratio (a centered-label model or a
ranker has graph means ~0 by construction). 5-fold GroupKFold by graph.
One hexbin panel per generator. This is graph difficulty, not seed choice.

Run from the project root (features: 40 = v6 caches, 66 = traced caches):
    python -m investigations.graph_mean_prediction 40
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from ExpandWhenStuck import graph_match_percolation
from FeatureEngineering.dataset_cache import load_grouped_training_dataset
from FeatureEngineering.models.RandomForest import make_random_forest
from FeatureEngineering.ranking_eval import cross_validate_ranking
from utils.Graphs import IERGraphs, gen_chung_lu_graphs, gen_ER_graphs, gen_PAPER_graphs
from utils.SeedingMethods import random_seeds

OUT_DIR = os.path.join("outputs", "labelled_outputs", "graph_mean_prediction")
CASES = [  # (name, generator, training seed count), densest first
    ("IER b10", IERGraphs(beta_b=10), 8), ("ER", gen_ER_graphs, 9),
    ("IER b20", IERGraphs(beta_b=20), 10), ("IER b30", IERGraphs(beta_b=30), 13),
    ("IER b40", IERGraphs(beta_b=40), 14), ("IER b60", IERGraphs(beta_b=60), 22),
    ("IER b100", IERGraphs(beta_b=100), 50), ("PAPER", gen_PAPER_graphs, 12),
    ("Chung-Lu", gen_chung_lu_graphs, 22),
]
CMAP = LinearSegmentedColormap.from_list("blue", ["#dbe8f8", "#2a78d6", "#0b2f5e"])


def graph_means(df):
    """Per-graph mean of the out-of-fold prediction and of the true match_ratio."""
    oof = cross_validate_ranking(df, make_random_forest(), target_column="match_ratio")["oof_predictions"]
    d = pd.DataFrame({"graph_id": df["graph_id"].values, "pred": oof, "match_ratio": df["match_ratio"].values})
    return d.groupby("graph_id")[["pred", "match_ratio"]].mean()


def stats(m):
    x, y = m["pred"].values, m["match_ratio"].values
    return {"corr": np.corrcoef(x, y)[0, 1],
            "graph_r2": 1 - ((y - x) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
            "sd_true": y.std(), "sd_pred": x.std(), "slope": np.polyfit(x, y, 1)[0]}


def plot(means, table, features):
    fig, axes = plt.subplots(3, 3, figsize=(13, 12), layout="constrained")
    hbs = []
    for ax, (name, _, k) in zip(axes.flat, CASES):
        m = means[name]
        lo, hi = m.min().min(), m.max().max()
        pad = 0.04 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        hbs.append(ax.hexbin(m["pred"], m["match_ratio"], gridsize=25, cmap=CMAP, mincnt=1,
                             extent=(lo, hi, lo, hi), linewidths=0.2, edgecolors="white"))
        ax.plot([lo, hi], [lo, hi], ls="--", color="#555", lw=1, label="y = x (average predicted exactly)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        r = table.loc[name]
        ax.text(0.03, 0.97, f"corr {r['corr']:.2f}\ngraph-level R² {r['graph_r2']:.2f}\n"
                            f"SD of graph means {r['sd_true']:.3f}",
                transform=ax.transAxes, va="top", fontsize=8.5, color="#1a1a19",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
        ax.set_title(f"{name} ({k} seeds)", fontsize=11)
        ax.set_xlabel("Model's average prediction", fontsize=9)
        ax.set_ylabel("Average true match ratio", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    vmax = max(h.get_array().max() for h in hbs)
    for h in hbs:
        h.set_norm(LogNorm(vmin=1, vmax=vmax))
    fig.colorbar(hbs[0], ax=axes, shrink=0.5, label="Number of graphs in hexagon")
    axes.flat[0].legend(loc="lower right", fontsize=7.5, frameon=False)
    fig.suptitle(f"Per-graph average: model prediction vs true match ratio "
                 f"(RF, {features} features, held-out graphs; one point = one graph)",
                 fontsize=12, x=0.01, ha="left")
    fig.savefig(os.path.join(OUT_DIR, f"graph_mean_prediction_{features}.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    features = sys.argv[1] if len(sys.argv) > 1 else "40"
    os.makedirs(OUT_DIR, exist_ok=True)
    means, rows = {}, []
    for name, gen, k in CASES:
        df = load_grouped_training_dataset([gen], [random_seeds], [k], [graph_match_percolation],
                                           1000, 20, traced=(features == "66"))
        means[name] = graph_means(df)
        rows.append({"dataset": name, **stats(means[name])})
        print(f"{name}: " + ", ".join(f"{k}={v:.3f}" for k, v in rows[-1].items() if k != "dataset"), flush=True)
    table = pd.DataFrame(rows).set_index("dataset")
    table.to_csv(os.path.join(OUT_DIR, f"graph_mean_stats_{features}.csv"))
    pd.concat(means, names=["dataset"]).to_csv(os.path.join(OUT_DIR, f"graph_means_{features}.csv"))
    plot(means, table, features)
