"""
How much better could seed sets be ranked with S2 / the true permutation?
"Cheater" features (FeatureEngineering/cheater_features.py) on PAPER, as a
diagnostic upper bound for G1-only features. Never for seed selection.

1. Add-on: regenerate each PAPER graph from its job seed, read S1 from the
   traced cache, compute cheat_* columns for every row; also recompute the
   honest features and require them to equal the cache. Saved to
   data/extended/ (existing caches untouched); loaded if already there.
2. Honest (66 G1-only features) vs cheater (honest + all cheat_* columns):
   default RF, centered label, 5-fold GroupKFold by graph, 3 RF random_states.
   Figure: for each graph, the true rank (1 = best of 20) of each model's
   top pick; cumulative "% of graphs where the pick is in the true top k".

Run from the project root:
    python -m investigations.paper_cheater
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from Experiments import run_parallel
from ExpandWhenStuck import graph_match_percolation
from FeatureEngineering.cheater_features import (
    CHEAT_FEATURE_VERSION, CHEAT_PREFIX, compute_cheater_context, compute_cheater_features,
)
from FeatureEngineering.data import (
    build_grouped_jobs, compute_single_graph_seed_features, compute_whole_graph_features,
)
from FeatureEngineering.dataset_cache import _fingerprint, grouped_dataset_metadata, load_grouped_training_dataset
from FeatureEngineering.extra_features import EXTRA_PREFIX, compute_extra_seed_features, compute_graph_context
from FeatureEngineering.model import feature_frame
from FeatureEngineering.models.RandomForest import make_random_forest
from investigations.lambdamart import K, per_graph, wg_spearman
from utils.Graphs import gen_PAPER_graphs
from utils.SeedingMethods import random_seeds

ARGS = ([gen_PAPER_graphs], [random_seeds], [12], [graph_match_percolation], 1000, 20)
EXT_DIR = os.path.join("data", "extended")
OUT_DIR = os.path.join("outputs", "labelled_outputs", "paper_cheater")
RF_SEEDS = [42, 1, 2]
P = CHEAT_PREFIX
MODELS = ["honest", "cheater"]
COLORS = {"honest": "#2a78d6", "cheater": "#1baf7a"}
LABELS = {"honest": "Honest (G1 + S1, 66 features)", "cheater": "Cheater (+ S2 + true matching, 165)"}


def addon_path():
    meta = grouped_dataset_metadata(ARGS[0][0], *ARGS[1:], traced=True)
    return os.path.join(EXT_DIR, f"{meta['graph_gen_func']}__{_fingerprint(meta)}__cheat_v{CHEAT_FEATURE_VERSION}.pkl")


def cheater_job(job):
    """Regenerate one graph, check its honest features, compute cheat_* for its seed sets."""
    np.random.seed(job["seed"])
    G1, G2, perm = job["graph_gen_func"]()
    G1_nx, G2_nx = nx.from_numpy_array(G1), nx.from_numpy_array(G2)
    whole, clustering = compute_whole_graph_features(G1_nx, G2_nx)
    g1_ctx = compute_graph_context(G1)
    ctx = compute_cheater_context(G1, G2, perm)

    rows, mismatches = [], []
    for set_index, (seeds, cached) in enumerate(zip(job["seed_sets"], job["cached"])):
        honest = dict(whole)
        honest.update({f"G1_{k}": v for k, v in compute_single_graph_seed_features(G1_nx, seeds, clustering).items()})
        honest.update({f"{EXTRA_PREFIX}{k}": v for k, v in compute_extra_seed_features(g1_ctx, seeds).items()})
        mismatches += [c for c, v in honest.items() if not (v == cached[c] or (np.isnan(v) and np.isnan(cached[c])))]
        rows.append({"graph_id": job["index"], "set_index": set_index, **compute_cheater_features(ctx, seeds)})
    return job["index"], (rows, mismatches)


def build_addon(df):
    jobs = build_grouped_jobs(*ARGS)
    honest_cols = list(feature_frame(df).columns)
    for job in jobs:
        g = df[df["graph_id"] == job["index"]]
        job["seed_sets"] = [np.array(s.split(), dtype=int) for s in g["seeds"]]
        job["cached"] = g[honest_cols].to_dict("records")
    results = run_parallel(jobs, cheater_job, label="graphs")
    mismatches = [m for _, ms in results for m in ms]
    if mismatches:
        raise RuntimeError(f"regenerated honest features differ from the cache: {sorted(set(mismatches))[:10]}")
    print(f"[check] honest features recomputed for {len(df)} rows: all equal the cache")
    return pd.DataFrame([r for rows, _ in results for r in rows])


def load_with_addon():
    df = load_grouped_training_dataset(*ARGS, traced=True).reset_index(drop=True)
    df["set_index"] = df.groupby("graph_id").cumcount()
    path = addon_path()
    if os.path.exists(path):
        addon = pd.read_pickle(path)
    else:
        addon = build_addon(df)
        os.makedirs(EXT_DIR, exist_ok=True)
        addon.to_pickle(path)
        print(f"[addon] wrote {len(addon)} rows -> {path}")
    merged = df.merge(addon, on=["graph_id", "set_index"], how="left", validate="one_to_one")
    assert merged[[c for c in addon.columns if c.startswith(P)]].notna().all().all()
    return merged.drop(columns="set_index")


def feature_columns(df, model):
    return list(feature_frame(df, allow_cheat=(model == "cheater")).columns)


def evaluate(df):
    """Out-of-fold predictions and metrics for honest / cheater, 3 RF seeds."""
    mr = df["match_ratio"].to_numpy()
    centered = mr - df.groupby("graph_id")["match_ratio"].transform("mean").to_numpy()
    folds = list(GroupKFold(n_splits=5).split(np.zeros((len(df), 1)), mr, df["graph_id"]))
    rows, oof_all = [], {}
    for model in MODELS:
        X = df[feature_columns(df, model)].to_numpy(dtype=float)
        for seed in RF_SEEDS:
            oof = np.empty(len(df))
            for tr, te in folds:
                oof[te] = make_random_forest(random_state=seed).fit(X[tr], centered[tr]).predict(X[te])
            oof_all[(model, seed)] = oof
            reg, rand, hit = per_graph(mr, oof)
            rows.append({"model": model, "n_features": X.shape[1], "rf_seed": seed,
                         "gain_captured": 1 - reg.sum() / rand.sum(),
                         "gain_se": reg.std(ddof=1) / np.sqrt(len(reg)) / rand.mean(),
                         "wg_spearman": wg_spearman(mr, oof), "top1": hit.mean()})
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    return pd.DataFrame(rows), oof_all


def pick_true_rank(y, scores):
    """Per graph: true rank (1 = best; ties share the better rank) of the top-scored seed set."""
    picked = y[np.arange(len(y)), scores.argmax(1)]
    return 1 + (y > picked[:, None]).sum(1)


def plot_pick_rank(df, res, oof):
    """Cumulative % of graphs whose top pick is in the true top k, honest vs cheater vs random."""
    y = df["match_ratio"].to_numpy().reshape(-1, K)
    ks = np.arange(1, K + 1)
    rank_of_set = 1 + (y[:, None, :] > y[:, :, None]).sum(2)  # true rank of every seed set
    table = {"k": ks, "random": [(rank_of_set <= k).mean() for k in ks]}
    for m in MODELS:
        curves = np.array([[(pick_true_rank(y, oof[(m, s)].reshape(-1, K)) <= k).mean() for k in ks]
                           for s in RF_SEEDS])
        table[m], table[f"{m}_min"], table[f"{m}_max"] = curves.mean(0), curves.min(0), curves.max(0)
    t = pd.DataFrame(table)
    t.to_csv(os.path.join(OUT_DIR, "paper_cheater_pick_rank.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    ax.plot(ks, 100 * t["random"], color="#9a9a96", ls="--", lw=1.5, label="Random pick")
    for m in MODELS:
        ax.fill_between(ks, 100 * t[f"{m}_min"], 100 * t[f"{m}_max"], color=COLORS[m], alpha=0.2, lw=0)
        ax.plot(ks, 100 * t[m], color=COLORS[m], lw=2.2, marker="o", ms=4, label=LABELS[m])
    for k in [1, 3, 5]:
        r = t[t["k"] == k].iloc[0]
        ax.annotate(f"top {k}: {100 * r['cheater']:.0f}%", (k, 100 * r["cheater"]), xytext=(8, 6),
                    textcoords="offset points", fontsize=9, color=COLORS["cheater"], fontweight="bold")
        ax.annotate(f"top {k}: {100 * r['honest']:.0f}%", (k, 100 * r["honest"]), xytext=(8, -14),
                    textcoords="offset points", fontsize=9, color=COLORS["honest"], fontweight="bold")
    gains = res.groupby("model")["gain_captured"].mean()
    ax.set_xticks([1, 3, 5, 10, 15, 20])
    ax.set_xlim(0.5, K + 0.5)
    ax.set_ylim(0, 102)
    ax.set_xlabel("k: the pick counts if it is among the true best k of the graph's 20 seed sets")
    ax.set_ylabel("% of graphs")
    ax.set_title("PAPER: how often each model's top pick lands in the true top k\n"
                 f"(1000 graphs × 20 seed sets; gain captured: honest {gains['honest']:.2f}, "
                 f"cheater {gains['cheater']:.2f})", fontsize=11)
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "paper_cheater.png"), dpi=150)
    plt.close(fig)
    return t


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_with_addon()
    assert not any(c.startswith(P) for c in feature_frame(df).columns)
    res, oof = evaluate(df)
    res.to_csv(os.path.join(OUT_DIR, "paper_cheater_results.csv"), index=False)
    print(res.groupby("model")[["gain_captured", "wg_spearman", "top1"]].agg(["mean", "std"]).round(3).to_string())
    print(plot_pick_rank(df, res, oof).round(3).to_string(index=False))
