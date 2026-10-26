"""
Does a ranking loss (LambdaMART) pick better seed sets than regression?
Uses the v6 1000x20 caches (40 features) and the traced caches (66 features);
no matcher runs. Same 5-fold GroupKFold as cross_validate_ranking.

Models (pre-declared; headline config = num_leaves 7, min_child_samples 100,
500 trees, truncation 20):
  RF            -- current default, centered label
  LGBM reg      -- LightGBM regressor, centered label
  rank control  -- LightGBM regressor on within-graph rank (headline only)
  LambdaMART    -- grading "gain" (match_ratio) or "rank"; grid:
                   truncation {3, 20} x min_child {20, 100} x trees {150, 500}

Primary test: LambdaMART-gain vs LGBM reg at the headline config, pooled mean
paired delta-gain over the 9 v6 datasets; "helps" if > 2 pooled SE.
gain captured = 1 - sum(regret) / sum(random-pick regret) over graphs.

Run from the project root:
    python -m investigations.lambdamart
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

from ExpandWhenStuck import graph_match_percolation
from FeatureEngineering.dataset_cache import load_grouped_training_dataset
from FeatureEngineering.model import feature_frame
from FeatureEngineering.models.LambdaMART import make_lambdamart
from FeatureEngineering.models.LightGBMRegressor import make_lgbm_regressor
from FeatureEngineering.models.RandomForest import make_random_forest
from investigations.rf_hyperparam_sweep import load_datasets
from investigations.round1_label import CASES, K_SEED_SETS, N_GRAPHS
from utils.SeedingMethods import random_seeds

OUT_DIR = os.path.join("outputs", "labelled_outputs", "lambdamart")
K = 20
HEAD = {"trunc": 20, "min_child": 100, "trees": 500}
TRUNCS, MIN_CHILDS, TREES = [3, 20], [20, 100], [150, 500]
EXTRA_SEEDS = [1, 2]  # headline LambdaMART-gain / LGBM reg refit with these random_states

DISPLAY = {"IER_a1_b10": "IER b10", "ER": "ER", "IER_a1_b20": "IER b20", "IER_a1_b30": "IER b30",
           "IER_a1_b40": "IER b40", "IER_a1_b60": "IER b60", "IER_a1_b100": "IER b100",
           "PAPER": "PAPER", "chung_lu": "Chung-Lu"}
RF_REF = {"IER b30": 0.1860, "PAPER": 0.3240}  # ranking_baseline.csv, 40 features
RF_REF_EXTRA = {"IER b30": 0.167, "IER b40": 0.174, "IER b100": 0.363, "PAPER": 0.413}  # round1_label, 66 features

COMPARISONS = [  # (name, A, B): delta = gain(A) - gain(B)
    ("ranking loss: LambdaMART-gain - LGBM reg", "lm_gain", "reg"),
    ("top focus: truncation 3 - 20 (LambdaMART-gain)", "lm_gain_t3", "lm_gain"),
    ("total: LambdaMART-gain - RF", "lm_gain", "rf"),
    ("boosting: LGBM reg - RF", "reg", "rf"),
    ("rank loss: LambdaMART-rank - rank control", "lm_rank", "rank_ctrl"),
]
MODEL_COLORS = {"rf": "#2a78d6", "reg": "#eb6834", "rank_ctrl": "#1baf7a",
                "lm_rank": "#eda100", "lm_gain": "#e87ba4"}
MODEL_LABELS = {"rf": "RF (current)", "reg": "LGBM regressor", "rank_ctrl": "LGBM reg on rank (control)",
                "lm_rank": "LambdaMART-rank", "lm_gain": "LambdaMART-gain"}


def load_traced():
    for name, gen, n_seeds in CASES:
        args = ([gen], [random_seeds], [n_seeds], [graph_match_percolation], N_GRAPHS, K_SEED_SETS)
        yield name, load_grouped_training_dataset(*args, traced=True)


def within_graph_rank(y):
    """Within-graph rank 0..K-1 (ties share the lower rank); y is (n_graphs, K)."""
    return rankdata(y, method="min", axis=1) - 1


def run_models(df):
    """Out-of-fold scores for every model / config: {key: oof array}."""
    if not (df["graph_id"].groupby(df["graph_id"]).size() == K).all() or \
            not df["graph_id"].is_monotonic_increasing:
        raise ValueError("expected sorted, contiguous blocks of 20 rows per graph")
    X = feature_frame(df).to_numpy(dtype=float)
    mr = df["match_ratio"].to_numpy()
    groups = df["graph_id"].to_numpy()
    centered = mr - df.groupby("graph_id")["match_ratio"].transform("mean").to_numpy()
    rank = within_graph_rank(mr.reshape(-1, K)).ravel().astype(float)

    oof = {}

    def put(key, idx, values):
        oof.setdefault(key, np.empty(len(df)))[idx] = values

    for tr, te in GroupKFold(n_splits=5).split(X, mr, groups):
        put("rf", te, make_random_forest().fit(X[tr], centered[tr]).predict(X[te]))
        for mc in MIN_CHILDS:
            m = make_lgbm_regressor(min_child_samples=mc).fit(X[tr], centered[tr])
            for t in TREES:
                put(("reg", None, mc, t), te, m.predict(X[te], num_iteration=t))
        m = make_lgbm_regressor().fit(X[tr], rank[tr])
        put("rank_ctrl", te, m.predict(X[te]))
        for grading in ["gain", "rank"]:
            for trunc in TRUNCS:
                for mc in MIN_CHILDS:
                    m = make_lambdamart(grading, lambdarank_truncation_level=trunc,
                                        min_child_samples=mc).fit(X[tr], mr[tr], groups=groups[tr])
                    for t in TREES:
                        put((f"lm_{grading}", trunc, mc, t), te, m.predict(X[te], num_iteration=t))
        for seed in EXTRA_SEEDS:
            put(("reg_seed", seed), te,
                make_lgbm_regressor(random_state=seed).fit(X[tr], centered[tr]).predict(X[te]))
            put(("lm_gain_seed", seed), te,
                make_lambdamart("gain", random_state=seed).fit(X[tr], mr[tr], groups=groups[tr]).predict(X[te]))
    return oof


def per_graph(mr, oof):
    """Per-graph regret and random-pick regret (argmax picks the first of tied scores)."""
    y, p = mr.reshape(-1, K), oof.reshape(-1, K)
    best = y.max(axis=1)
    picked = y[np.arange(len(y)), p.argmax(axis=1)]
    return best - picked, best - y.mean(axis=1), picked == best


def wg_spearman(mr, oof):
    """Mean within-graph Spearman (average ranks; graphs with a constant y or score skipped)."""
    ry = rankdata(mr.reshape(-1, K), axis=1)
    rp = rankdata(oof.reshape(-1, K), axis=1)
    ry, rp = ry - ry.mean(axis=1, keepdims=True), rp - rp.mean(axis=1, keepdims=True)
    den = np.sqrt((ry ** 2).sum(axis=1) * (rp ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.nanmean((ry * rp).sum(axis=1) / den))


def key_fields(key):
    """Column values for an oof key."""
    if isinstance(key, str):
        return {"model": key, "truncation": None, "min_child_samples": None, "n_estimators": None, "seed": 42}
    if len(key) == 2:  # (model_seed, seed): headline config, other random_state
        return {"model": key[0].replace("_seed", ""), "truncation": HEAD["trunc"] if "lm" in key[0] else None,
                "min_child_samples": HEAD["min_child"], "n_estimators": HEAD["trees"], "seed": key[1]}
    return {"model": key[0], "truncation": key[1], "min_child_samples": key[2], "n_estimators": key[3], "seed": 42}


def headline_keys():
    h = (HEAD["min_child"], HEAD["trees"])
    return {"rf": "rf", "reg": ("reg", None, *h), "rank_ctrl": "rank_ctrl",
            "lm_rank": ("lm_rank", HEAD["trunc"], *h), "lm_gain": ("lm_gain", HEAD["trunc"], *h),
            "lm_gain_t3": ("lm_gain", 3, *h)}


def evaluate(name, features, df, oof):
    mr = df["match_ratio"].to_numpy()
    fold_of_graph = np.empty(len(mr) // K, dtype=int)
    for f, (_, te) in enumerate(GroupKFold(n_splits=5).split(np.zeros((len(mr), 1)), mr, df["graph_id"])):
        fold_of_graph[te[::K] // K] = f

    hk = headline_keys()
    head_of = {v: k for k, v in hk.items()}
    grid_rows, regrets = [], {}
    for key, scores in oof.items():
        reg, rand, hit = per_graph(mr, scores)
        regrets[key] = reg
        fold_gains = [1 - reg[fold_of_graph == f].sum() / rand[fold_of_graph == f].sum() for f in range(5)]
        grid_rows.append({"dataset": name, "features": features, **key_fields(key),
                          "headline_as": head_of.get(key),
                          "gain_captured": 1 - reg.sum() / rand.sum(), "gain_sd_folds": np.std(fold_gains),
                          "gain_se": reg.std(ddof=1) / np.sqrt(len(reg)) / rand.mean(),
                          "top1": hit.mean(), "wg_spearman": wg_spearman(mr, scores)})
    rand_mean = rand.mean()

    diff_rows = []
    for comp, a, b in COMPARISONS:
        d = -(regrets[hk[a]] - regrets[hk[b]]) / rand_mean
        diff_rows.append({"dataset": name, "features": features, "comparison": comp, "seed": 42,
                          "delta_gain": d.mean(), "se": d.std(ddof=1) / np.sqrt(len(d)),
                          "share_graphs_different_pick": np.mean(d != 0)})
    for seed in EXTRA_SEEDS:
        d = -(regrets[("lm_gain_seed", seed)] - regrets[("reg_seed", seed)]) / rand_mean
        diff_rows.append({"dataset": name, "features": features, "comparison": COMPARISONS[0][0],
                          "seed": seed, "delta_gain": d.mean(), "se": d.std(ddof=1) / np.sqrt(len(d)),
                          "share_graphs_different_pick": np.mean(d != 0)})

    y = mr.reshape(-1, K)
    tie_share = np.mean((y == y.max(axis=1, keepdims=True)).sum(axis=1) > 1)
    return grid_rows, diff_rows, tie_share


def pooled(diffs):
    """Mean of per-dataset deltas; SE = sqrt(sum SE^2) / n."""
    return diffs.groupby(["comparison", "seed"]).apply(
        lambda d: pd.Series({"delta_gain": d["delta_gain"].mean(),
                             "se": np.sqrt((d["se"] ** 2).sum()) / len(d), "n_datasets": len(d)}),
        include_groups=False).reset_index()


def plot_gain_by_dataset(grid, features, fname, title):
    sub = grid[grid["features"] == features]
    names = list(dict.fromkeys(sub["dataset"]))
    models = ["rf", "reg", "rank_ctrl", "lm_rank", "lm_gain"]
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(names) + 2), 4.6))
    for i, m in enumerate(models):
        rows = [sub[(sub["dataset"] == n) & (sub["headline_as"] == m)].iloc[0] for n in names]
        x = np.arange(len(names)) + (i - (len(models) - 1) / 2) * width
        vals = [r["gain_captured"] for r in rows]
        ax.bar(x, vals, width * 0.9, color=MODEL_COLORS[m], label=MODEL_LABELS[m],
               yerr=[r["gain_se"] for r in rows], error_kw={"elinewidth": 0.8, "ecolor": "#555"})
        for xi, v in zip(x, vals):
            ax.text(xi, max(v, 0) + 0.035, f"{v:.2f}", ha="center", fontsize=6, rotation=90, color="#333")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xticks(np.arange(len(names)), names, fontsize=9)
    ax.set_ylabel("Gain captured (±1 SE over graphs)")
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper left")
    ax.set_ylim(top=ax.get_ylim()[1] + 0.08)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=150)
    plt.close(fig)


def plot_pooled(pool, pool_extra):
    comps = [c for c, _, _ in COMPARISONS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, p, title in [(axes[0], pool, "9 graph types, 40 features (decision set)"),
                         (axes[1], pool_extra, "4 graph types, 66 features (descriptive)")]:
        p = p[p["seed"] == 42].set_index("comparison").loc[comps]
        yy = np.arange(len(comps))[::-1]
        ax.errorbar(p["delta_gain"], yy, xerr=2 * p["se"], fmt="o", color="#2a78d6",
                    ms=8, capsize=3, lw=2)
        for yi, (v, s) in zip(yy, zip(p["delta_gain"], p["se"])):
            ax.text(v, yi + 0.22, f"{v:+.3f} ± {2 * s:.3f}", ha="center", fontsize=8, color="#333")
        ax.axvline(0, color="#999", lw=0.8)
        ax.set_ylim(-0.6, len(comps) - 0.2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Pooled Δ gain captured (A − B), bars = ±2 SE")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(np.arange(len(comps))[::-1], comps, fontsize=8)
    fig.suptitle("Pre-declared comparisons at the headline config", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "pooled_effect.png"), dpi=150)
    plt.close(fig)


def plot_grid(grid):
    sub = grid[(grid["features"] == "40") & (grid["seed"] == 42)
               & grid["model"].isin(["reg", "lm_gain", "lm_rank"])]
    names = list(dict.fromkeys(sub["dataset"]))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, model in zip(axes, ["reg", "lm_gain", "lm_rank"]):
        s = sub[sub["model"] == model]
        for j, n in enumerate(names):
            d = s[s["dataset"] == n]
            ax.scatter(np.full(len(d), j) + np.random.default_rng(j).uniform(-0.15, 0.15, len(d)),
                       d["gain_captured"], s=14, color="#9a9a96", zorder=2)
            h = d[d["headline_as"] == model]
            ax.scatter([j], h["gain_captured"], s=48, color=MODEL_COLORS[model], zorder=3,
                       edgecolor="white", linewidth=1.5)
        ax.set_xticks(np.arange(len(names)), names, rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{MODEL_LABELS[model]} ({len(s) // len(names)} configs)", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Gain captured")
    fig.suptitle("Grid sweep (grey = every config, coloured = pre-declared headline)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "grid_sweep.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    v6 = {DISPLAY[name]: df for name, _, df in load_datasets()}
    datasets = [(n, "40", v6[n]) for n in DISPLAY.values()]
    datasets += [(name, "66", df) for name, df in load_traced()]

    grid_rows, diff_rows, ties = [], [], {}
    for name, features, df in datasets:
        t0 = time.time()
        oof = run_models(df)
        g, d, tie = evaluate(name, features, df, oof)
        grid_rows += g
        diff_rows += d
        ties[name] = tie
        rf = next(r["gain_captured"] for r in g if r["model"] == "rf")
        ref = (RF_REF if features == "40" else RF_REF_EXTRA).get(name)
        print(f"{name} ({features} feat): RF gain {rf:.4f}" + (f" (ref {ref})" if ref else "")
              + f"  [{time.time() - t0:.0f}s]", flush=True)

    grid = pd.DataFrame(grid_rows)
    diffs = pd.DataFrame(diff_rows)
    pool = pooled(diffs[diffs["features"] == "40"])
    pool_extra = pooled(diffs[diffs["features"] == "66"])
    grid.to_csv(os.path.join(OUT_DIR, "results_grid.csv"), index=False)
    diffs.to_csv(os.path.join(OUT_DIR, "paired_diffs.csv"), index=False)
    pd.concat([pool.assign(features="40"), pool_extra.assign(features="66")]).to_csv(
        os.path.join(OUT_DIR, "pooled_effect.csv"), index=False)
    pd.Series(ties, name="share_graphs_tied_best").to_csv(os.path.join(OUT_DIR, "tied_best.csv"))

    plot_gain_by_dataset(grid, "40", "gain_by_dataset.png",
                         "Gain captured at the headline config (40 features)")
    plot_gain_by_dataset(grid, "66", "gain_by_dataset_extra.png",
                         "Gain captured at the headline config (66 features, traced caches)")
    plot_pooled(pool, pool_extra)
    plot_grid(grid)

    pd.set_option("display.width", 250)
    print("\n=== pooled (40 features, 9 datasets) ===")
    print(pool.round(4).to_string(index=False))
    print("\n=== pooled (66 features, 4 datasets; descriptive) ===")
    print(pool_extra.round(4).to_string(index=False))
