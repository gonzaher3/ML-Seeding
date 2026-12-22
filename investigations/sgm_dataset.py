"""SGM dataset: the 1000 training graphs per family at SGM's own seed counts (PAPER 17, Chung-Lu 34; see
sgm_seed_sweep). Per graph: 20 fresh random sets + the 20 hand-built sets of seed_set_feature_spread (same recipes),
66 features each, graspologic SGM match ratio and percolation match ratio on the same set.

Seeds: random set i = rng_for(graph seed, "sgm_rand:i"); both matchers get run_seed(graph seed, "set:<sorted seeds>").
Output: data/extended/sgm_dataset_<case>.pkl (saved in blocks of 100 graphs, then joined). Features are raw (NaN kept).

Run: python -m investigations.sgm_dataset test [cases]   (10 graphs, checks against the cache, timing)
     python -m investigations.sgm_dataset build [cases]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from config import BASE_SEED
from Experiments import run_parallel
from investigations import model_seeding as M
from investigations.sgm_seed_sweep import perc_ratio, sgm_ratio

sys.path.insert(0, os.path.join("outputs", "labelled_outputs", "seed_set_feature_spread", "code"))
import spread_compute as SC  # noqa: E402

SEEDS = {"PAPER": 17, "Chung-Lu": 34}
BLOCK = 100


def out_path(case, part=None):
    tag = case.replace("-", "")
    name = f"sgm_dataset_{tag}.pkl" if part is None else f"sgm_dataset_{tag}_part{part:02d}.pkl"
    return os.path.join(M.DATA_DIR, name)


def hand_built(g, k):
    """The 20 constructed sets of spread_compute.worker, at seed count k."""
    ctx, clustering = g["ctx"], g["clustering"]
    A, deg, n = ctx["A"], ctx["deg"].astype(float), ctx["A"].shape[0]
    clust = np.array([clustering[v] for v in range(n)])
    with np.errstate(invalid="ignore", divide="ignore"):
        nd = np.where(deg > 0, (A @ deg) / deg, np.nan)
    in_lcc = np.zeros(n, bool)
    in_lcc[list(ctx["lcc"])] = True
    sets = {
        "deg_top": SC.by_value(deg, k, True, deg), "deg_bottom": SC.by_value(deg, k, False, deg),
        "nbrdeg_top": SC.nbrdeg_extreme(nd, k, True), "nbrdeg_bottom": SC.nbrdeg_extreme(nd, k, False),
        "clust_top": SC.by_value(clust, k, True, deg), "clust_bottom": SC.by_value(clust, k, False, deg),
        "harm_top": SC.by_value(ctx["harmonic"], k, True, deg),
        "harm_bottom": SC.by_value(ctx["harmonic"], k, False, deg),
        "outlcc_max": SC.by_value((~in_lcc).astype(float), k, True, deg),
        "outlcc_min": SC.by_value(in_lcc.astype(float), k, True, deg),
        "cascade_max": SC.greedy(SC.cascade3_scores(A), n, k, deg, True),
        "cascade_min": SC.greedy(SC.cascade3_scores(A), n, k, deg, False),
        "strong2_max": SC.greedy(SC.strong2_scores(A), n, k, deg, True),
        "strong2_min": SC.greedy(SC.strong2_scores(A), n, k, deg, False),
    }
    sets["degstd_max"], sets["degstd_min"] = SC.std_extremes(deg, k)
    sets["cluststd_max"], sets["cluststd_min"] = SC.std_extremes(clust, k)
    sets["spread_max"], sets["spread_min"] = SC.spread_sets(ctx["D"], ctx["lcc"], k)
    return sets


def key(s):
    return " ".join(map(str, sorted(int(v) for v in s)))


def same(a, b):
    return np.isclose(a, b, rtol=1e-9, atol=1e-12) or (np.isnan(a) and np.isnan(b))


def check(g, k, cache_rows, cols):
    """Mismatching columns: whole-graph + seed-set features of the cached random sets, and fast vs full features."""
    bad = set()
    for _, row in cache_rows.iterrows():
        f = M.set_features(g, row["seeds"].split())
        bad |= {c for c in cols if not same(float(f[c]), float(row[c]))}
    s = M.rng_for(g["seed"], "sgm_rand:0").choice(len(g["perm"]), k, replace=False)
    fa, fs = M.set_features(g, s), M.set_features(g, s, fast=False)
    bad |= {f"fast:{c}" for c in cols if not same(float(fa[c]), float(fs[c]))}
    return sorted(bad)


def job_fn(job):
    gen, _ = M.CASES[job["case"]]
    k, cols = SEEDS[job["case"]], job["cols"]
    t0 = time.time()
    g = M.load_graph(gen, job["graph_seed"])
    n = len(g["perm"])
    sets = {f"random_{i}": M.rng_for(g["seed"], f"sgm_rand:{i}").choice(n, k, replace=False) for i in range(20)}
    sets.update(hand_built(g, k))
    t_build = time.time() - t0
    rows, seen, t_sgm, t_perc = [], {}, 0.0, 0.0
    for name, s in sets.items():
        s = np.asarray(s, dtype=int)
        assert len(set(s.tolist())) == k, name
        sk = key(s)
        r = M.run_seed(g["seed"], "set:" + sk, 0)
        f = M.set_features(g, s)
        t1 = time.time()
        sgm = sgm_ratio(g["G1"], g["G2"], g["perm"], s, r)
        t2 = time.time()
        perc = perc_ratio(g["G1"], g["G2"], g["perm"], s, r)
        t_sgm, t_perc = t_sgm + t2 - t1, t_perc + time.time() - t2
        rows.append({"graph_id": job["graph"], "set_name": name, "source": "random" if name.startswith("random_")
                     else "constructed", "seeds": sk, "duplicate_of": seen.get(sk), "sgm_match_ratio": sgm,
                     "perc_match_ratio": perc, **{c: f[c] for c in cols}})
        seen.setdefault(sk, name)
    out = {"rows": rows, "time": {"build": t_build, "sgm": t_sgm, "perc": t_perc, "total": time.time() - t0}}
    if job.get("cache_rows") is not None:
        out["mismatch"] = check(g, k, job["cache_rows"], cols)
    return job["index"], out


def make_jobs(case, graphs, with_check=False):
    from investigations.forest_tuning import columns
    from investigations.f_vs_match_ratio import load_cache
    cols = columns(case)[0]
    jobs = [j for j in M.graph_jobs(case, 1000, BASE_SEED) if j["graph"] in set(graphs)]
    cache = load_cache(case) if with_check else None
    for i, j in enumerate(jobs):
        j["index"] = i  # run_parallel slot; graph id stays in j["graph"]
        j["cols"] = cols
        j["cache_rows"] = cache[cache["graph_id"] == j["graph"]].head(3)[cols + ["seeds"]] if with_check else None
    return jobs


def run(case, graphs, label, with_check=False):
    res = run_parallel(make_jobs(case, graphs, with_check), job_fn, n_procs=M.N_PROCS, label=label)
    return pd.DataFrame([r for o in res for r in o["rows"]]), res


def stage_test(*cases, n_graphs=10):
    for case in cases or SEEDS:
        t0 = time.time()
        df, res = run(case, range(n_graphs), f"{case} SGM test", with_check=True)
        mism = sorted({m for o in res for m in o["mismatch"]})
        T = pd.DataFrame([o["time"] for o in res]).mean()
        wall = time.time() - t0
        print(f"\n[{case}] {SEEDS[case]} seeds, {n_graphs} graphs, {len(df)} rows, wall {wall:.0f} s", flush=True)
        print(f"  check vs cache: {'OK' if not mism else mism}")
        print(f"  per graph (s): build {T['build']:.1f}, sgm {T['sgm']:.1f}, perc {T['perc']:.1f}, "
              f"total {T['total']:.1f}  -> 1000 graphs on {M.N_PROCS} procs ~ "
              f"{1000 * T['total'] / M.N_PROCS / 3600:.1f} h")
        print(df.groupby("source")[["sgm_match_ratio", "perc_match_ratio"]].mean().round(3).to_string())
        print(f"  duplicate rows: {df['duplicate_of'].notna().sum()}")


def stage_build(*cases):
    for case in cases or SEEDS:
        for b in range(1000 // BLOCK):
            if os.path.exists(out_path(case, b)):
                continue
            df, _ = run(case, range(b * BLOCK, (b + 1) * BLOCK), f"{case} SGM block {b + 1}/{1000 // BLOCK}")
            df.to_pickle(out_path(case, b))
        df = pd.concat([pd.read_pickle(out_path(case, b)) for b in range(1000 // BLOCK)], ignore_index=True)
        df.to_pickle(out_path(case))
        print(f"[{case}] saved {out_path(case)}: {df.shape}", flush=True)
        print(df.groupby("source")[["sgm_match_ratio", "perc_match_ratio"]].mean().round(3).to_string(), flush=True)


REPORT_DIR = os.path.join("outputs", "labelled_outputs", "sgm_dataset")


def graph_rho(d, a, b):
    """Mean over graphs of the within-graph Spearman between columns a and b."""
    r = d.groupby("graph_id")[[a, b]].rank()
    r = r - r.groupby(d.graph_id).transform("mean")
    num = (r[a] * r[b]).groupby(d.graph_id).sum()
    den = np.sqrt((r[a] ** 2).groupby(d.graph_id).sum() * (r[b] ** 2).groupby(d.graph_id).sum())
    return float((num[den > 0] / den[den > 0]).mean())


def stage_report():
    """Summary table + SGM vs percolation hexbins (raw, and centered on the graph's random-set mean)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
    os.makedirs(REPORT_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    rows = []
    for c, case in enumerate(SEEDS):
        df = pd.read_pickle(out_path(case))
        df = df[df.duplicate_of.isna()].copy()
        rm = df[df.source == "random"].groupby("graph_id")[["sgm_match_ratio", "perc_match_ratio"]].mean()
        for col in ("sgm", "perc"):
            df[f"{col}_c"] = df[f"{col}_match_ratio"] - df.graph_id.map(rm[f"{col}_match_ratio"])
        rnd = df[df.source == "random"]
        best = df.loc[df.groupby("graph_id").perc_match_ratio.idxmax()]
        row = {"case": case, "seeds": SEEDS[case], "rows": len(df),
               "sgm_mean_random": rnd.sgm_match_ratio.mean(), "perc_mean_random": rnd.perc_match_ratio.mean(),
               "sgm_mean_constructed": df[df.source == "constructed"].sgm_match_ratio.mean(),
               "perc_mean_constructed": df[df.source == "constructed"].perc_match_ratio.mean(),
               "pearson_all": df.sgm_match_ratio.corr(df.perc_match_ratio),
               "pearson_graph_means": rm.sgm_match_ratio.corr(rm.perc_match_ratio),
               "within_graph_spearman_all": graph_rho(df, "sgm_match_ratio", "perc_match_ratio"),
               "within_graph_spearman_random": graph_rho(rnd, "sgm_match_ratio", "perc_match_ratio"),
               "sgm_of_perc_best_minus_random": (best.sgm_match_ratio - best.graph_id.map(rm.sgm_match_ratio)).mean(),
               "sgm_best_minus_random": (df.groupby("graph_id").sgm_match_ratio.max() - rm.sgm_match_ratio).mean()}
        rows.append(row)
        for r, (x, y, lab, txt) in enumerate([
                ("perc_match_ratio", "sgm_match_ratio", "match ratio",
                 f"correlation {row['pearson_all']:.2f}"),
                ("perc_c", "sgm_c", "match ratio minus the graph's random-set mean",
                 f"within-graph rank correlation {row['within_graph_spearman_all']:.2f}")]):
            ax = axes[r, c]
            ax.hexbin(df[x], df[y], gridsize=45, cmap="Blues", mincnt=1, bins="log", linewidths=0.2)
            lo, hi = min(df[x].min(), df[y].min()), max(df[x].max(), df[y].max())
            ax.plot([lo, hi], [lo, hi], color="#9a9a9a", lw=1, ls="--")
            ax.set_xlabel(f"Percolation: {lab}", color=MUTED, fontsize=9)
            ax.set_ylabel(f"SGM: {lab}", color=MUTED, fontsize=9)
            ax.set_title(f"{case} ({SEEDS[case]} seeds): {txt}", loc="left", fontsize=10, color=INK)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8)
    fig.suptitle("Do SGM and percolation agree on which seed sets are good?\n"
                 "1000 training graphs x (20 random + up to 20 hand-built sets); dashed = equal", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = os.path.join(REPORT_DIR, "sgm_vs_percolation.png")
    fig.savefig(path, dpi=150)
    summ = pd.DataFrame(rows).set_index("case").T
    summ.to_csv(os.path.join(REPORT_DIR, "summary.csv"))
    print(summ.round(3).to_string())
    print(path)


if __name__ == "__main__":
    stage, *cases = sys.argv[1:]
    {"test": stage_test, "build": stage_build, "report": lambda *c: stage_report()}[stage](*cases)
