"""
Feature shrinking for the tuned forest T1 (forest_tuning: random + constructed training rows, centered label,
min_samples_leaf 50, max_features 1.0, 300 trees). Question: how few of the 66 features keep its ranking quality?
PAPER (12 seeds) and Chung-Lu (22).

Stages (python -m investigations.feature_shrink <stage> [cases]):
  start   66 vs 44 (whole-graph features dropped): T1 fit on all 1000 training graphs, scored on the DEV library
  elim    backward elimination from the 44 seed-set features (whole-graph ones dropped, see start). Each step: fit
          T1 with ELIM_TREES trees on training graphs 0-799, permutation importance (N_SHUFFLES shuffles) on graphs
          800-999 = drop in mean within-graph Spearman, remove the least important feature (BIG_STEP at once while
          more than BIG_UNTIL remain). Every step is also scored on the DEV library (60 graphs, BASE_SEED + 3),
          which the elimination never sees. Resumable (one CSV row per step).
  live    hill climb from highest degree + pick among heuristic sets, with the full 66-feature and the shrunk
          forest (both 300 trees, refit on all 1000 graphs), on 50 fresh graphs (BASE_SEED + 8), 1 matcher run per set
  plot    curve: DEV ranking score vs number of features

Chosen size, declared before running: the smallest feature count whose DEV rho_core is >= KEEP x the 44-feature
value on the same curve (KEEP = 0.97; the forest-seed noise in the forest_tuning screen was ~1% PAPER, ~3% Chung-Lu).
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from config import BASE_SEED
from Experiments import run_parallel, get_worker_model
from investigations import model_seeding as M
from investigations import forest_tuning as FT

OUT_DIR = os.path.join("outputs", "labelled_outputs", "feature_shrink")
CASES = M.CASES
T1 = dict(msl=50, mf=1.0, trees=300, seed=42)
VAL_FROM = 800          # training graphs >= this are the elimination's validation graphs
N_SHUFFLES = 3
ELIM_TREES = 100
BIG_STEP, BIG_UNTIL = 3, 20
KEEP = 0.97
LIVE_BASE_SEED = BASE_SEED + 8
LIVE_STRATEGIES = ["hc_deg", "pick_heur"]


# ---------------------------------------------------------------- forest on a feature subset

def centered_label(df):
    rand_mean = df[df.source == "random"].groupby("graph_id").match_ratio.mean()
    return (df.match_ratio - df.graph_id.map(rand_mean)).to_numpy()


class SubsetForest:
    """T1 on a given feature list. Same interface as forest_tuning.Forest for forest_scorer / build_strategy."""

    def __init__(self, case, cols, train, n_jobs=-1, trees=T1["trees"]):
        from sklearn.ensemble import RandomForestRegressor
        self.case, self.cols = case, list(cols)
        self.f44 = FT.columns(case)[1]
        train = train.reset_index(drop=True)
        self.model = RandomForestRegressor(n_estimators=trees, min_samples_leaf=T1["msl"],
                                           max_features=T1["mf"], random_state=T1["seed"], n_jobs=n_jobs)
        self.model.fit(train[self.cols].astype(float), centered_label(train))

    def score(self, X, mean=None, sd=None):
        return self.model.predict(X[self.cols].astype(float).fillna(FT.FILL))


def within_rho(graph, y, s):
    """Mean over graphs of the Spearman correlation between s and y within each graph."""
    d = pd.DataFrame({"g": np.asarray(graph), "a": np.asarray(s, float), "b": np.asarray(y, float)})
    r = d.groupby("g")[["a", "b"]].rank()
    r = r - r.groupby(d.g).transform("mean")
    num = (r.a * r.b).groupby(d.g).sum()
    den = np.sqrt((r.a ** 2).groupby(d.g).sum() * (r.b ** 2).groupby(d.g).sum())
    return float((num[den > 0] / den[den > 0]).mean())


def dev_metrics(forest, lib):
    e = FT.evaluate_scores(lib, forest.score(lib))
    return {"dev_rho_core": e["rho_core"], "dev_pick_heur": e["pick_heur"], "dev_rho_all": e["rho_all"]}


# ---------------------------------------------------------------- stages

def stage_start(*cases):
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for case in cases or CASES:
        c66, f44, _ = FT.columns(case)
        train, (lib, _, _) = FT.load_training(case), FT.dev_library(case)
        for name, cols in (("f66", c66), ("f44", f44)):
            t0 = time.time()
            r = {"case": case, "features": name, "n": len(cols), **dev_metrics(SubsetForest(case, cols, train), lib),
                 "fit_s": time.time() - t0}
            rows.append(r)
            print(f"[{case}] {name}: rho_core {r['dev_rho_core']:.3f}, rho_all {r['dev_rho_all']:.3f}, "
                  f"pick_heur {r['dev_pick_heur']:+.4f} ({r['fit_s']:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "start_66_vs_44.csv"), index=False)


def elim_path(case):
    return os.path.join(OUT_DIR, f"elimination_{case.replace('-', '')}.csv")


def stage_elim(*cases):
    os.makedirs(OUT_DIR, exist_ok=True)
    for case in cases or CASES:
        f44 = FT.columns(case)[1]
        train = FT.load_training(case)
        fit_df = train[train.graph_id < VAL_FROM].reset_index(drop=True)
        val = train[train.graph_id >= VAL_FROM].reset_index(drop=True)
        Xv = val[f44].astype(float).fillna(FT.FILL)
        lib, _, _ = FT.dev_library(case)
        path = elim_path(case)
        log = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
        feats = list(f44)
        for removed in log.get("removed", pd.Series(dtype=object)).dropna():
            for c in removed.split():
                feats.remove(c)
        while feats:
            t0 = time.time()
            f = SubsetForest(case, feats, fit_df, trees=ELIM_TREES)
            base = within_rho(val.graph_id, val.match_ratio, f.score(Xv))
            row = {"n": len(feats), "val_rho": base, **dev_metrics(f, lib), "features": " ".join(feats)}
            if len(feats) > 1:
                rng = np.random.default_rng([T1["seed"], len(feats)])
                drop = {}
                for c in feats:
                    vals = []
                    for _ in range(N_SHUFFLES):
                        X = Xv.copy()
                        X[c] = rng.permutation(X[c].to_numpy())
                        vals.append(base - within_rho(val.graph_id, val.match_ratio, f.score(X)))
                    drop[c] = float(np.mean(vals))
                n_drop = BIG_STEP if len(feats) - BIG_STEP >= BIG_UNTIL else 1
                removed = sorted(drop, key=drop.get)[:n_drop]
                row.update({"removed": " ".join(removed), "removed_importance": max(drop[c] for c in removed)})
            row["step_s"] = time.time() - t0
            log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
            log.to_csv(path, index=False)
            print(f"[{case}] {len(feats):2d} features: val {base:.3f}, DEV rho_core {row['dev_rho_core']:.3f}, "
                  f"pick_heur {row['dev_pick_heur']:+.4f}; remove {row.get('removed', '-')} "
                  f"({row['step_s']:.0f} s)", flush=True)
            if len(feats) == 1:
                break
            for c in removed:
                feats.remove(c)


def chosen(case):
    """Smallest feature list whose DEV rho_core >= KEEP x the first (44-feature) value."""
    log = pd.read_csv(elim_path(case))
    full = log.loc[log.n == log.n.max(), "dev_rho_core"].iloc[0]
    ok = log[log.dev_rho_core >= KEEP * full]
    best = ok.loc[ok.n.idxmin()]
    return best["features"].split(), full, best


def live_path(case):
    return os.path.join(M.DATA_DIR, f"feature_shrink_live_{case}.pkl")


def live_job(job):
    gen, k = CASES[job["case"]]
    forests = get_worker_model()
    g = M.load_graph(gen, job["graph_seed"])
    heur, rand, R = FT.graph_context(g, k)
    sets = {"casc_t3": heur["casc_t3"], "deg_top": heur["deg_top"]}
    for key in ("full", "small"):
        score = FT.forest_scorer(g, forests[(job["case"], key)], R)
        for st in LIVE_STRATEGIES:
            sets[f"{st}:{key}"] = FT.build_strategy(st, g, k, heur, score, key)
    rows = []
    for name, s in sets.items():
        s = np.asarray(s, int)
        assert len(set(s.tolist())) == k, name
        for r in range(job["repeats"]):
            rows.append({"graph": job["graph"], "method": name, "seeds": FT.set_key(s), "rep": r,
                         "match_ratio": M.match_ratio(g, s, FT.set_run_seed(g, s, r))})
    return job["index"], rows


def stage_live(*cases, n_graphs=50, repeats=1):
    os.makedirs(OUT_DIR, exist_ok=True)
    for case in cases or CASES:
        t0 = time.time()
        small, _, best = chosen(case)
        print(f"[{case}] shrunk forest: {len(small)} features: {small}", flush=True)
        if os.path.exists(live_path(case)):
            df = pd.read_pickle(live_path(case))
        else:
            train = FT.load_training(case)
            forests = {(case, "full"): SubsetForest(case, FT.columns(case)[0], train, n_jobs=1),
                       (case, "small"): SubsetForest(case, small, train, n_jobs=1)}
            jobs = M.graph_jobs(case, n_graphs, LIVE_BASE_SEED)
            for j in jobs:
                j["repeats"] = repeats
            res = run_parallel(jobs, live_job, model=forests, n_procs=M.N_PROCS, label=f"{case} live")
            df = pd.DataFrame([r for rows in res for r in rows])
            df.to_pickle(live_path(case))
        summ = FT.summarize(df.drop(columns="seeds"))
        summ.round(4).to_csv(os.path.join(OUT_DIR, f"live_{case.replace('-', '')}.csv"))
        m = df.groupby(["graph", "method"]).match_ratio.mean().unstack()
        for st in LIVE_STRATEGIES:
            d = m[f"{st}:small"] - m[f"{st}:full"]
            print(f"  {st}: small - full = {d.mean():+.4f} +- {1.96 * d.std() / np.sqrt(len(d)):.4f} (95% CI)")
        print(summ.sort_values("mr", ascending=False).round(3).to_string())
        print(f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)


def stage_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"
    cases = [c for c in CASES if os.path.exists(elim_path(c))]
    fig, axes = plt.subplots(1, len(cases), figsize=(6.5 * len(cases), 5.6), squeeze=False)
    for ax, case in zip(axes[0], cases):
        log = pd.read_csv(elim_path(case)).sort_values("n")
        small, full, best = chosen(case)
        ax.axhline(KEEP * full, color="#c2c2c2", lw=1, ls="--", zorder=0)
        ax.text(log.n.max(), KEEP * full, f"{KEEP:.0%} of the 44-feature score", ha="left", va="top",
                fontsize=8, color=MUTED)
        ax.plot(log.n, log.dev_rho_core, color=BLUE, lw=2, marker="o", ms=3)
        ax.scatter([best.n], [best.dev_rho_core], s=70, color=BLUE, zorder=3, edgecolor="white", lw=1.5)
        ax.annotate(f"chosen: {int(best.n)} features", (best.n, best.dev_rho_core), xytext=(10, 12),
                    textcoords="offset points", fontsize=9, color=INK)
        ax.set_xlim(log.n.max() + 1, 0)
        lo = log.dev_rho_core.min()
        ax.set_ylim(lo - 0.02, log.dev_rho_core.max() + 0.02)
        ax.set_title(f"{case} ({CASES[case][1]} seeds)", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Number of features (least useful removed first)", color=MUTED)
        ax.set_ylabel("Ranking quality on DEV graphs\n(within-graph rank correlation)", color=MUTED)
        ax.grid(axis="y", color=GRID)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED)
        kept = "\n".join(c.replace("extra_", "").replace("G1_", "") for c in small)
        ax.text(0.0, -0.2, f"kept ({len(small)}):\n" + kept, transform=ax.transAxes, va="top", fontsize=8,
                color=MUTED, family="monospace")
    fig.suptitle("How many features does the forest need to rank seed sets?", x=0.01, ha="left", fontsize=12,
                 color=INK)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.42, wspace=0.25)
    path = os.path.join(OUT_DIR, "feature_shrink_curve.png")
    fig.savefig(path, dpi=150)
    print(path)


if __name__ == "__main__":
    stage, *cases = sys.argv[1:]
    {"start": stage_start, "elim": stage_elim, "live": stage_live, "plot": lambda *c: stage_plot()}[stage](*cases)
