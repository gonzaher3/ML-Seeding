"""
Round-1 coverage as a training label: does a model trained to predict
round1_coverage (centered per graph) pick seed sets with a higher *final*
match_ratio than a model trained on match_ratio itself?

Uses the traced 1000x20 datasets (build_grouped_training_dataset(traced=True);
generated on a cache miss, ~35-40 min per generator). For each generator:
  - checks the traced rows equal the v6 cache (features + match_ratio), if cached
  - CV R^2 of each label (is coverage easier to predict?)
  - ranking CV scored on match_ratio: label {match_ratio, round1_coverage} x
    features {base 40, base 40 + extra_*}
  - references (use S2, not models): pick the seed set with the highest true
    round1_coverage / round1_correct

gain captured = 1 - model regret / random-pick regret.

Run from the project root:
    python -m investigations.round1_label
"""
import matplotlib
matplotlib.use("Agg")  # file-only backend; Tk crashes alongside the worker pool
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ExpandWhenStuck import graph_match_percolation
from FeatureEngineering.dataset_cache import (
    build_grouped_training_dataset,
    load_grouped_training_dataset,
)
from FeatureEngineering.extra_features import EXTRA_PREFIX
from FeatureEngineering.model import cross_validate_model, make_target
from FeatureEngineering.models.RandomForest import make_random_forest
from FeatureEngineering.ranking_eval import _rank_metrics, cross_validate_ranking
from utils.Graphs import IERGraphs, gen_PAPER_graphs
from utils.Plotting import _get_run_dir, _save_and_close
from utils.SeedingMethods import random_seeds

CASES = [
    ("IER b30", IERGraphs(beta_b=30), 13),
    ("IER b40", IERGraphs(beta_b=40), 14),
    ("IER b100", IERGraphs(beta_b=100), 50),
    ("PAPER", gen_PAPER_graphs, 12),
]
N_GRAPHS = 1000
K_SEED_SETS = 20
LABELS = {"match_ratio": "centered", "round1_coverage": "round1_centered"}

LABEL_COLORS = {"match_ratio": "#2a78d6", "round1_coverage": "#eb6834"}


def load_case(gen, n_seeds):
    args = ([gen], [random_seeds], [n_seeds], [graph_match_percolation], N_GRAPHS, K_SEED_SETS)
    traced = build_grouped_training_dataset(*args, traced=True)
    try:
        base = load_grouped_training_dataset(*args)
    except FileNotFoundError:
        print(f"[check] no v6 cache for {gen.__name__}; skipping row check")
        return traced
    same = base.equals(traced[list(base.columns)])
    print(f"[check] {gen.__name__}: traced rows equal v6 cache: {same}")
    if not same:
        raise RuntimeError("Traced dataset does not reproduce the v6 cache")
    return traced


def within_graph_spearman(y, p, groups):
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "g": np.asarray(groups)})
    rhos = [g["y"].corr(g["p"], method="spearman") for _, g in d.groupby("g")
            if g["y"].nunique() > 1 and g["p"].nunique() > 1]
    return float(np.mean(rhos)) if rhos else np.nan


def gain(metrics):
    return 1 - metrics["mean_regret"] / metrics["mean_random_regret"]


def evaluate(name, df):
    extra_cols = [c for c in df.columns if c.startswith(EXTRA_PREFIX)]
    feature_sets = {"base 40": df.drop(columns=extra_cols), "base 40 + extra": df}
    y, groups = df["match_ratio"], df["graph_id"]

    rows = []
    for feat_name, data in feature_sets.items():
        for raw_label, label in LABELS.items():
            tdf, tcol = make_target(data, label)
            cv = cross_validate_model(tdf, make_random_forest(), target_column=tcol,
                                      group_column="graph_id", return_train_score=False)
            score_col = None if raw_label == "match_ratio" else "match_ratio"
            rk = cross_validate_ranking(tdf, make_random_forest(), target_column=tcol,
                                        score_column=score_col)
            oof = rk["oof_predictions"]
            m = _rank_metrics(y, oof, groups)
            rows.append({
                "graph": name, "features": feat_name, "trained_on": raw_label,
                "label_test_r2": cv["test_r2_mean"],
                "label_wg_spearman": within_graph_spearman(df[raw_label], oof, groups),
                "gain_captured": gain(m),
                "top1": m["top1_accuracy"],
                "wg_spearman_vs_match_ratio": within_graph_spearman(y, oof, groups),
            })
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)

    refs = {
        "graph": name,
        "mean_match_ratio": y.mean(),
        "median_round1_coverage": df["round1_coverage"].median(),
        "wg_spearman_coverage_vs_mr": within_graph_spearman(y, df["round1_coverage"], groups),
        "gain_true_coverage": gain(_rank_metrics(y, df["round1_coverage"], groups)),
        "gain_true_round1_correct": gain(_rank_metrics(y, df["round1_correct"], groups)),
    }
    return rows, refs


def plot_gains(results, refs):
    fig, axes = plt.subplots(1, len(CASES), figsize=(4 * len(CASES), 4.2), sharey=True)
    feature_names = ["base 40", "base 40 + extra"]
    width = 0.36
    for ax, (name, _, n_seeds) in zip(axes, CASES):
        r = results[results["graph"] == name]
        for i, raw_label in enumerate(LABELS):
            vals = [r[(r["features"] == f) & (r["trained_on"] == raw_label)]["gain_captured"].iloc[0]
                    for f in feature_names]
            x = np.arange(len(feature_names)) + (i - 0.5) * width
            ax.bar(x, vals, width * 0.92, color=LABEL_COLORS[raw_label],
                   label=f"trained on {raw_label}")
            for xi, v in zip(x, vals):
                ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
        ref = refs.loc[refs["graph"] == name, "gain_true_coverage"].iloc[0]
        ax.axhline(ref, color="#555", ls="--", lw=1.2, label="pick by true round-1 coverage")
        ax.axhline(0, color="#999", lw=0.8)
        ax.set_xticks(np.arange(len(feature_names)), feature_names)
        ax.set_title(f"{name} ({n_seeds} seeds)", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Gain captured on final match_ratio")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Training label: match_ratio vs round-1 coverage (both centered per graph)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save_and_close("round1_label_gain")


if __name__ == "__main__":
    all_rows, all_refs = [], []
    for name, gen, n_seeds in CASES:
        print(f"\n=== {name} ({n_seeds} seeds) ===")
        df = load_case(gen, n_seeds)
        rows, refs = evaluate(name, df)
        all_rows.extend(rows)
        all_refs.append(refs)

    results = pd.DataFrame(all_rows)
    refs = pd.DataFrame(all_refs)
    results.to_csv(_get_run_dir() / "round1_label_results.csv", index=False)
    refs.to_csv(_get_run_dir() / "round1_label_references.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== models ===")
    print(results.round(3).to_string(index=False))
    print("\n=== references (use S2; not models) ===")
    print(refs.round(3).to_string(index=False))
    plot_gains(results, refs)
