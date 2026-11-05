"""
f(features) vs true match ratio on fresh graphs, thousands of random seed sets per graph.
PAPER (12 seeds) and Chung-Lu (22 seeds): 5 fresh graphs each (base_seed = BASE_SEED + 2, so
neither the cached training graphs nor compare_seeding's), 3000 random_seeds sets per graph,
one matcher run per set. No model selection on these graphs.

Two scores per set, both from the 44 seed-set features:
  f1 = extra_cascade_r2_step3 (share of vertices reached, no fitting)
  A  = ridge weights fit once on the 1000-graph traced cache: features and match_ratio centered
       within graph, features divided by their training SD, RidgeCV, no intercept. On a fresh graph
       features are centered on its own 3000 sets, so A = predicted match ratio minus graph mean.

Raw rows (seeds, features, match_ratio, f1, A) -> data/extended/f_vs_match_ratio_<name>.pkl.
Plots + summary -> outputs/labelled_outputs/f_vs_match_ratio/.

Run from the project root:
    python -m investigations.f_vs_match_ratio test      # timing: 1 graph x 40 sets per generator
    python -m investigations.f_vs_match_ratio compute   # full run (skips generators already saved)
    python -m investigations.f_vs_match_ratio plot
"""
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from config import BASE_SEED
from Experiments import build_jobs, run_parallel
from ExpandWhenStuck import graph_match_percolation
from FeatureEngineering.data import compute_single_graph_seed_features, compute_whole_graph_features
from FeatureEngineering.dataset_cache import load_grouped_training_dataset
from FeatureEngineering.extra_features import EXTRA_PREFIX, compute_extra_seed_features, compute_graph_context
from FeatureEngineering.model import feature_frame
from utils.Graphs import gen_chung_lu_graphs, gen_PAPER_graphs
from utils.SeedingMethods import random_seeds

CASES = {"PAPER": (gen_PAPER_graphs, 12), "Chung-Lu": (gen_chung_lu_graphs, 22)}
N_GRAPHS, N_SETS, CHUNK = 5, 3000, 150
FRESH_BASE_SEED = BASE_SEED + 2
F1 = f"{EXTRA_PREFIX}cascade_r2_step3"
ALPHAS = np.logspace(-2, 5, 15)
DATA_DIR = os.path.join("data", "extended")
OUT_DIR = os.path.join("outputs", "labelled_outputs", "f_vs_match_ratio")
COLORS = {"f1": "#eb6834", "A": "#2a78d6"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def data_path(name):
    return os.path.join(DATA_DIR, f"f_vs_match_ratio_{name}.pkl")


def load_cache(name):
    gen, k = CASES[name]
    return load_grouped_training_dataset([gen], [random_seeds], [k], [graph_match_percolation], 1000, 20,
                                         traced=True).reset_index(drop=True)


def seed_set_features(df):
    """Features that vary within graphs in the cache (the 44 seed-set features)."""
    X = feature_frame(df)
    const = X.groupby(df["graph_id"].to_numpy()).nunique().max() == 1
    return list(const.index[~const])


# ---------------------------------------------------------------- compute

def set_rng_seed(graph_seed, j):
    """RNG seed for seed set j of a graph (independent of chunking)."""
    return int(np.random.SeedSequence([graph_seed, j]).generate_state(1)[0])


def chunk_job(job):
    """Regenerate the graph, then for sets [start, stop): draw S1, compute features, run the matcher."""
    np.random.seed(job["graph_seed"])
    G1, G2, perm = job["graph_gen_func"]()
    G1_nx, G2_nx = nx.from_numpy_array(G1), nx.from_numpy_array(G2)
    _, clustering = compute_whole_graph_features(G1_nx, G2_nx)
    ctx = compute_graph_context(G1)
    rows = []
    for j in range(job["start"], job["stop"]):
        np.random.seed(set_rng_seed(job["graph_seed"], j))
        s1, s2 = random_seeds(G1, G2, job["seed_count"], perm)
        f = {f"G1_{key}": v for key, v in compute_single_graph_seed_features(G1_nx, s1, clustering).items()}
        f.update({f"{EXTRA_PREFIX}{key}": v for key, v in compute_extra_seed_features(ctx, s1).items()})
        f["match_ratio"] = float(np.mean(graph_match_percolation(G1, G2, np.column_stack((s1, s2))) == perm))
        f.update({"graph": job["graph"], "set": j, "seeds": " ".join(str(int(s)) for s in s1)})
        rows.append(f)
    return job["index"], rows


def make_jobs(name, n_graphs, n_sets, chunk):
    gen, k = CASES[name]
    graphs = build_jobs([gen], [random_seeds], [k], [graph_match_percolation], n_graphs, base_seed=FRESH_BASE_SEED)
    jobs = []
    for g in graphs:
        for start in range(0, n_sets, chunk):
            jobs.append({"index": len(jobs), "graph": g["index"], "graph_seed": g["seed"], "graph_gen_func": gen,
                         "seed_count": k, "start": start, "stop": min(start + chunk, n_sets)})
    return jobs


def generate(name, n_graphs, n_sets, chunk):
    res = run_parallel(make_jobs(name, n_graphs, n_sets, chunk), chunk_job, label="chunks")
    return pd.DataFrame([r for rows in res for r in rows])


def fit_ridge(cache, feats):
    """Ridge on within-graph centered, SD-scaled features -> (coef, sd, alpha)."""
    g = cache["graph_id"].to_numpy()
    X = cache[feats].astype(float)
    Xc = (X - X.groupby(g).transform("mean")).to_numpy()
    yc = (cache["match_ratio"] - cache.groupby("graph_id")["match_ratio"].transform("mean")).to_numpy()
    sd = Xc.std(0)
    sd[sd == 0] = 1.0
    r = RidgeCV(alphas=ALPHAS, fit_intercept=False).fit(Xc / sd, yc)
    return r.coef_, sd, float(r.alpha_)


def score(df, feats, coef, sd):
    X = df[feats].astype(float)
    Xc = (X - X.groupby(df["graph"].to_numpy()).transform("mean")).to_numpy()
    df = df.copy()
    df["f1"] = df[F1].astype(float)
    df["A"] = (Xc / sd) @ coef
    return df


def compute(test=False):
    os.makedirs(DATA_DIR, exist_ok=True)
    for name in CASES:
        if not test and os.path.exists(data_path(name)):
            print(f"[{name}] already saved: {data_path(name)}")
            continue
        cache = load_cache(name)
        feats = seed_set_features(cache)
        assert len(feats) == 44 and F1 in feats, len(feats)
        coef, sd, alpha = fit_ridge(cache, feats)
        t0 = time.time()
        df = generate(name, 1, 40, 5) if test else generate(name, N_GRAPHS, N_SETS, CHUNK)
        dt = time.time() - t0
        missing = set(feats) - set(df.columns)
        assert not missing, missing
        df = score(df, feats, coef, sd)
        print(f"[{name}] {len(df)} sets in {dt:.0f}s ({dt / len(df):.3f}s per set wall clock); "
              f"ridge alpha {alpha:.1f}; mean match_ratio {df.match_ratio.mean():.3f}")
        if test:
            print(f"  full run estimate: {dt / len(df) * N_GRAPHS * N_SETS / 60:.0f} min")
            continue
        assert df.groupby("graph").size().eq(N_SETS).all()
        df.attrs.update({"ridge_alpha": alpha, "ridge_coef": dict(zip(feats, coef)), "train_sd": dict(zip(feats, sd)),
                         "base_seed": FRESH_BASE_SEED, "seed_count": CASES[name][1]})
        df.to_pickle(data_path(name))
        print(f"  saved {data_path(name)}")


# ---------------------------------------------------------------- plot

def spearman(x, y):
    return pd.Series(x).rank().corr(pd.Series(y).rank())


def graph_stats(d, cache_sd):
    """Per-graph numbers for the summary table / annotations."""
    out = {"graph": int(d.graph.iloc[0]), "mean_mr": d.match_ratio.mean(), "sd_mr": d.match_ratio.std(),
           "sd_pct_vs_cache": float((cache_sd < d.match_ratio.std()).mean() * 100), "best_mr": d.match_ratio.max()}
    top = max(1, int(round(len(d) * 0.01)))
    for f in ("f1", "A"):
        out[f"spearman_{f}"] = spearman(d[f], d.match_ratio)
        out[f"top1pct_mr_{f}"] = d.nlargest(top, f).match_ratio.mean()
    return out


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def plot_graph(name, d, st, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    top = max(1, int(round(len(d) * 0.01)))
    panels = [("f1", "Cascade size after 3 steps, share of vertices (f₁, no fitting)"),
              ("A", "Weighted sum A (ridge): predicted match ratio − graph mean")]
    for ax, (f, xlabel) in zip(axes, panels):
        ax.scatter(d[f], d.match_ratio, s=5, alpha=0.25, color=COLORS[f], lw=0, rasterized=True)
        cut = d[f].nlargest(top).min()
        ax.axvline(cut, color=MUTED, lw=1, ls="--")
        ax.axhline(st["mean_mr"], color=MUTED, lw=1, ls=":")
        ax.text(0.02, 0.97, f"Spearman {st[f'spearman_{f}']:.2f}\n"
                            f"top 1% by score ({top} sets): mean {st[f'top1pct_mr_{f}']:.3f}\n"
                            f"all sets: mean {st['mean_mr']:.3f}, best {st['best_mr']:.3f}",
                transform=ax.transAxes, va="top", fontsize=9, color=INK,
                bbox=dict(facecolor="white", edgecolor=GRID, alpha=0.9))
        ax.set_xlabel(xlabel, color=INK, fontsize=10)
        style(ax)
    axes[0].set_ylabel("True match ratio (one matcher run)", color=INK, fontsize=10)
    fig.suptitle(f"{name}, fresh graph {st['graph']}: {len(d)} random seed sets "
                 f"(match ratio SD {st['sd_mr']:.3f}, {st['sd_pct_vs_cache']:.0f}th percentile of cached graphs)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Dashed: top-1% cut-off of the score. Dotted: graph mean match ratio.",
             color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_summary(summ, path):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = []
    for i, r in enumerate(summ.itertuples()):
        y = len(summ) - 1 - i
        ax.plot([r.spearman_f1, r.spearman_A], [y, y], color=GRID, lw=2, zorder=1)
        ax.scatter(r.spearman_f1, y, s=60, color=COLORS["f1"], zorder=2, label="f₁ cascade step 3" if i == 0 else None)
        ax.scatter(r.spearman_A, y, s=60, color=COLORS["A"], zorder=2, label="A weighted sum (ridge)" if i == 0 else None)
        labels.append(f"{r.dataset} graph {r.graph}")
    ax.set_yticks(range(len(summ)))
    ax.set_yticklabels(labels[::-1], color=INK, fontsize=9)
    ax.set_xlabel("Spearman correlation of score with true match ratio (3000 sets per graph)", color=INK)
    ax.set_xlim(0, max(0.6, summ[["spearman_f1", "spearman_A"]].max().max() + 0.05))
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot():
    os.makedirs(OUT_DIR, exist_ok=True)
    summ = []
    for name in CASES:
        df = pd.read_pickle(data_path(name))
        cache = load_cache(name)
        cache_sd = cache.groupby("graph_id")["match_ratio"].std().to_numpy()
        sub = os.path.join(OUT_DIR, name.replace("-", ""))
        os.makedirs(sub, exist_ok=True)
        for g, d in df.groupby("graph"):
            st = {"dataset": name, **graph_stats(d, cache_sd)}
            summ.append(st)
            plot_graph(name, d, st, os.path.join(sub, f"graph_{g}.png"))
        w = pd.Series(df.attrs["ridge_coef"]).sort_values(key=abs, ascending=False)
        w.rename("ridge_weight").to_csv(os.path.join(sub, "ridge_weights.csv"))
    summ = pd.DataFrame(summ)
    summ.round(4).to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    plot_summary(summ, os.path.join(OUT_DIR, "summary_spearman.png"))
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "plot"
    {"test": lambda: compute(test=True), "compute": compute, "plot": plot}[mode]()
