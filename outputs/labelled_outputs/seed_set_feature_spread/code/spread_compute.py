"""
Seed-set feature spread, compute step. For every cached graph (PAPER 12 seeds, Chung-Lu 22):
regenerate G1, check all 20 cached sets' features against the cache, build a library of
constructed extreme seed sets (LIBRARY_SETS) and compute all seed-set features on each.
No matcher runs. Output: spread_library_<name>.pkl (one row per graph x constructed set).
"""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = r"C:\Users\chito\Desktop\Projects\ML-Seeding"
sys.path.insert(0, ROOT)
from Experiments import run_parallel
from ExpandWhenStuck import graph_match_percolation
from FeatureEngineering.data import (build_grouped_jobs, compute_single_graph_seed_features,
                                     compute_whole_graph_features)
from FeatureEngineering.extra_features import EXTRA_PREFIX, compute_extra_seed_features, compute_graph_context
from FeatureEngineering.model import feature_frame
from utils.Graphs import gen_chung_lu_graphs, gen_PAPER_graphs
from utils.SeedingMethods import random_seeds

OUT = Path(__file__).parent
GENS = {"PAPER": (gen_PAPER_graphs, 12), "Chung-Lu": (gen_chung_lu_graphs, 22)}

# name -> how it is built (all on G1 of the same graph)
LIBRARY_SETS = {
    "deg_top": "k highest-degree vertices",
    "deg_bottom": "k lowest-degree vertices",
    "degstd_max": "j lowest + (k-j) highest degree, j maximising the SD of seed degrees",
    "degstd_min": "k consecutive vertices in degree order with the smallest SD",
    "nbrdeg_top": "highest mean-neighbour-degree vertices (+ isolated vertices if that raises the mean)",
    "nbrdeg_bottom": "lowest mean-neighbour-degree vertices (+ isolated vertices if that lowers the mean)",
    "clust_top": "k highest local-clustering vertices",
    "clust_bottom": "k lowest local-clustering vertices",
    "cluststd_max": "j lowest + (k-j) highest clustering, j maximising the SD",
    "cluststd_min": "k consecutive vertices in clustering order with the smallest SD",
    "harm_top": "k highest harmonic-centrality vertices",
    "harm_bottom": "k lowest harmonic-centrality vertices",
    "outlcc_max": "vertices outside the largest component first",
    "outlcc_min": "vertices inside the largest component first",
    "cascade_max": "greedy: add the vertex that most grows the 2-neighbour cascade after 3 steps (ties: higher degree)",
    "cascade_min": "greedy: add the vertex that least grows it (ties: lower degree)",
    "spread_max": "greedy from every start in the largest component: add the vertex farthest (total distance) from the chosen seeds; keep the start with the largest mean seed-seed distance",
    "spread_min": "same, adding the nearest vertex; keep the smallest mean seed-seed distance",
    "strong2_max": "greedy: add the vertex that most increases non-seeds with >= 2 seed neighbours (ties: higher degree)",
    "strong2_min": "greedy: add the vertex that least increases it (ties: lower degree)",
}


def by_value(v, k, top, tie):
    """k vertices with the highest (top) / lowest values; ties by `tie` then index."""
    n = len(v)
    order = np.lexsort((np.arange(n), -tie if top else tie, -v if top else v))
    return order[:k]


def std_extremes(v, k):
    """(max-SD set, min-SD set) for a subset of size k of values v (exact)."""
    o = np.argsort(v, kind="stable")
    s = v[o]
    n = len(v)
    j_best = max(range(k + 1), key=lambda j: np.concatenate([s[:j], s[n - (k - j):]]).std())
    hi = np.concatenate([o[:j_best], o[n - (k - j_best):]])
    i_best = min(range(n - k + 1), key=lambda i: s[i:i + k].std())
    return hi, o[i_best:i_best + k]


def nbrdeg_extreme(nd, k, top):
    """Exact extreme of the mean over non-isolated seeds of mean neighbour degree (0 if all isolated)."""
    iso = np.flatnonzero(np.isnan(nd))
    non = np.flatnonzero(~np.isnan(nd))
    non = non[np.argsort(-nd[non] if top else nd[non], kind="stable")]
    options = []
    for m in range(max(1, k - len(iso)), min(k, len(non)) + 1):
        options.append((nd[non[:m]].mean(), np.concatenate([non[:m], iso[:k - m]])))
    if len(iso) >= k:
        options.append((0.0, iso[:k]))
    return (max if top else min)(options, key=lambda t: t[0])[1]


def greedy(score_fn, n, k, deg, top):
    """Add k vertices one at a time; score_fn(mask) -> score of adding each candidate."""
    chosen = np.zeros(n, bool)
    for _ in range(k):
        sc = score_fn(chosen).astype(float)
        sc[chosen] = -np.inf if top else np.inf
        best = sc.max() if top else sc.min()
        cand = np.flatnonzero(np.isclose(sc, best, rtol=0, atol=1e-12))
        cand = cand[np.lexsort((cand, -deg[cand] if top else deg[cand]))]
        chosen[cand[0]] = True
    return np.flatnonzero(chosen)


def cascade3_scores(A):
    def f(chosen):
        M = np.repeat(chosen[:, None], len(chosen), axis=1)
        M[np.arange(len(chosen)), np.arange(len(chosen))] = True  # column c = chosen + c
        for _ in range(3):
            M |= A @ M.astype(np.int32) >= 2
        return M.mean(0)
    return f


def strong2_scores(A):
    n = A.shape[0]
    def f(chosen):
        k = A[:, chosen].sum(1)
        K = k[:, None] + A
        nonseed = (~chosen)[:, None] & ~np.eye(n, dtype=bool)
        return ((K >= 2) & nonseed).sum(0)
    return f


def spread_sets(D, lcc, k):
    """(max, min) mean seed-seed distance sets, greedy from every start in the LCC."""
    L = np.array(sorted(lcc))
    Dl = D[np.ix_(L, L)]
    out = []
    for top in (True, False):
        m = len(L)
        chosen = np.eye(m, dtype=bool)
        tot = Dl.copy()
        for _ in range(k - 1):
            masked = np.where(chosen, -np.inf if top else np.inf, tot)
            pick = masked.argmax(1) if top else masked.argmin(1)
            chosen[np.arange(m), pick] = True
            tot += Dl[pick]
        pair_mean = ((chosen.astype(float) @ Dl) * chosen).sum(1) / 2 / (k * (k - 1) / 2)
        best = pair_mean.argmax() if top else pair_mean.argmin()
        out.append(L[np.flatnonzero(chosen[best])])
    return out


def all_features(G1_nx, clustering, ctx, seeds):
    seeds = [int(s) for s in seeds]
    f = {f"G1_{k}": v for k, v in compute_single_graph_seed_features(G1_nx, seeds, clustering).items()}
    f.update({f"{EXTRA_PREFIX}{k}": v for k, v in compute_extra_seed_features(ctx, seeds).items()})
    return f


def worker(job):
    np.random.seed(job["seed"])
    G1, G2, _ = job["graph_gen_func"]()
    k = job["seed_count"]
    G1_nx, G2_nx = nx.from_numpy_array(G1), nx.from_numpy_array(G2)
    _, clustering = compute_whole_graph_features(G1_nx, G2_nx)
    ctx = compute_graph_context(G1)
    A, deg, n = ctx["A"], ctx["deg"].astype(float), ctx["A"].shape[0]

    # Check: cached features recomputed on the regenerated graph
    mismatches = []
    for seeds, cached in zip(job["seed_sets"], job["cached"]):
        f = all_features(G1_nx, clustering, ctx, seeds)
        mismatches += [c for c in cached if c in f and not (f[c] == cached[c] or (np.isnan(f[c]) and np.isnan(cached[c])))]

    clust = np.array([clustering[v] for v in range(n)])
    with np.errstate(invalid="ignore", divide="ignore"):
        nd = np.where(deg > 0, (A @ deg) / deg, np.nan)
    in_lcc = np.zeros(n, bool)
    in_lcc[list(ctx["lcc"])] = True
    sets = {
        "deg_top": by_value(deg, k, True, deg), "deg_bottom": by_value(deg, k, False, deg),
        "nbrdeg_top": nbrdeg_extreme(nd, k, True), "nbrdeg_bottom": nbrdeg_extreme(nd, k, False),
        "clust_top": by_value(clust, k, True, deg), "clust_bottom": by_value(clust, k, False, deg),
        "harm_top": by_value(ctx["harmonic"], k, True, deg), "harm_bottom": by_value(ctx["harmonic"], k, False, deg),
        "outlcc_max": by_value((~in_lcc).astype(float), k, True, deg),
        "outlcc_min": by_value(in_lcc.astype(float), k, True, deg),
        "cascade_max": greedy(cascade3_scores(A), n, k, deg, True),
        "cascade_min": greedy(cascade3_scores(A), n, k, deg, False),
        "strong2_max": greedy(strong2_scores(A), n, k, deg, True),
        "strong2_min": greedy(strong2_scores(A), n, k, deg, False),
    }
    sets["degstd_max"], sets["degstd_min"] = std_extremes(deg, k)
    sets["cluststd_max"], sets["cluststd_min"] = std_extremes(clust, k)
    sets["spread_max"], sets["spread_min"] = spread_sets(ctx["D"], ctx["lcc"], k)

    rows = []
    for name, seeds in sets.items():
        assert len(set(seeds.tolist())) == k, name
        rows.append({"graph_id": job["index"], "set_name": name, "seeds": " ".join(map(str, sorted(seeds))),
                     **all_features(G1_nx, clustering, ctx, seeds)})
    return job["index"], (rows, mismatches)


if __name__ == "__main__":
    from single_feature_pickers import load
    for name, (gen, k) in GENS.items():
        df = load(gen.__name__)
        seed_cols = [c for c in feature_frame(df).columns if c.startswith(("G1_", EXTRA_PREFIX))
                     and df.groupby("graph_id")[c].nunique().max() > 1]
        jobs = build_grouped_jobs([gen], [random_seeds], [k], [graph_match_percolation], 1000, 20)
        for job in jobs:
            g = df[df["graph_id"] == job["index"]]
            job["seed_sets"] = [np.array(s.split(), dtype=int) for s in g["seeds"]]
            job["cached"] = g[seed_cols].to_dict("records")
        results = run_parallel(jobs, worker, label="graphs")
        mism = [m for _, ms in results for m in ms]
        print(f"[{name}] check: {len(df)} cached sets recomputed, {len(mism)} mismatching values "
              f"{sorted(set(mism))[:10]}")
        lib = pd.DataFrame([r for rows, _ in results for r in rows])
        lib.to_pickle(OUT / f"spread_library_{name}.pkl")
        print(f"[{name}] library: {lib.shape}")
