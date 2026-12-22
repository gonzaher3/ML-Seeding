"""
Scratch: 5 best vs 5 worst ER (graph, seed set) rows, compared on as many features as possible.

Run from the repo root with PYTHONPATH=<repo root>:
    python <this file> replay | luck_ties | features | expensive
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import time
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from config import BASE_SEED, EDGE_PROBABILITY, ER_RHO
from ExpandWhenStuck import graph_match_percolation
from Experiments import run_parallel
from FeatureEngineering.data import build_grouped_jobs
from utils.Graphs import gen_ER_graphs
from utils.SeedingMethods import random_seeds

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
CACHE = Path("data/feature_cache/gen_ER_graphs__973e70e00b16.pkl")

N_SEEDS, N_GRAPHS, K = 9, 1000, 20
NPROC = 12
P_EDGE, RHO = EDGE_PROBABILITY, ER_RHO
Q1 = P_EDGE + RHO * (1 - P_EDGE)  # P(G2 edge | G1 edge)
Q0 = P_EDGE * (1 - RHO)           # P(G2 edge | G1 non-edge)


def cache_jobs():
    """Same jobs (and per-job RNG seeds) that built the v6 ER cache."""
    return build_grouped_jobs(
        [gen_ER_graphs], [random_seeds], [N_SEEDS], [graph_match_percolation], N_GRAPHS, K
    )


def regen_graph(job_seed):
    """G1, G2_shuffled, optimal_perm of a cache job (graph generation is its first RNG use)."""
    np.random.seed(job_seed)
    return gen_ER_graphs()


# ---------------------------------------------------------------- matcher copy

def neighbor_lists(A):
    """Adjacency lists and degrees, as graph_match_percolation builds them."""
    A = np.asarray(A)
    return [np.flatnonzero(A[i]) for i in range(A.shape[0])], np.sum(A, axis=1)


def traced_match(A, B, seeds, r=2, max_matches=None, pre=None):
    """
    Copy of graph_match_percolation with the same RNG calls (same perm).
    Also returns per-match records (round, score, a, b, n_candidates, n_best)
    and propagating-pair counts per round. max_matches stops early (simulations only).
    pre = (neighbor_lists(A), neighbor_lists(B)) skips rebuilding them.
    """
    A = np.asarray(A)
    B = np.asarray(B)
    n = A.shape[0]
    seeds = np.asarray(seeds, dtype=int)

    M = np.zeros((n, n), dtype=np.int16)
    (nA, dA), (nB, dB) = pre if pre is not None else (neighbor_lists(A), neighbor_lists(B))

    for a, b in seeds:
        M[a, :] = -n*n
        M[:, b] = -n*n

    perm = np.full(n, -1, dtype=int)
    perm[seeds[:, 0]] = seeds[:, 1]
    cur = seeds.copy()
    recs, round_sizes, rnd = [], [], 0

    while len(cur) > 0:
        rnd += 1
        round_sizes.append(len(cur))
        for a_s, b_s in cur:
            Aa, Bb = nA[a_s], nB[b_s]
            if len(Aa) == 0 or len(Bb) == 0:
                continue
            M[np.ix_(Aa, Bb)] += 1

        while np.max(M) >= r:
            ms = np.max(M)
            cand = np.argwhere(M == ms)
            if len(cand) > 1:
                dd = np.abs(dA[cand[:, 0]] - dB[cand[:, 1]])
                best = np.where(dd == np.min(dd))[0]
                ch = cand[np.random.choice(best)]
                nbest = len(best)
            else:
                ch = cand[0]
                nbest = 1
            a_m, b_m = ch
            recs.append((rnd, int(ms), int(a_m), int(b_m), len(cand), nbest))

            Aa, Bb = nA[a_m], nB[b_m]
            if len(Aa) > 0 and len(Bb) > 0:
                M[np.ix_(Aa, Bb)] += 1
            M[a_m, :] = -n*n
            M[:, b_m] = -n*n
            perm[a_m] = b_m
            if max_matches is not None and len(recs) >= max_matches:
                return perm, recs, round_sizes

        old = cur.copy()
        cur = np.argwhere((M > 0) & (M < r))
        if len(cur) == len(old) and np.array_equal(cur, old):
            break

    return perm, recs, round_sizes


def run_summary(perm, recs, round_sizes, opt):
    """Run diagnostics (tier C) from one traced run."""
    corr = np.array([opt[a] == b for _, _, a, b, _, _ in recs], dtype=bool)
    rounds = np.array([x[0] for x in recs], dtype=int)
    scores = np.array([x[1] for x in recs], dtype=float)
    ncand = np.array([x[4] for x in recs], dtype=float)
    nbest = np.array([x[5] for x in recs], dtype=float)
    wrong = np.flatnonzero(~corr)
    r1 = rounds == 1
    nan = float("nan")
    out = {
        "match_ratio": float(np.mean(perm == opt)),
        "run_n_rounds": len(round_sizes),
        "run_round2_propagating_pairs": round_sizes[1] if len(round_sizes) > 1 else 0,
        "run_n_matches": len(recs),
        "run_unmatched": int((perm == -1).sum()),
        "run_precision": corr.mean() if len(corr) else nan,
        "run_round1_matches": int(r1.sum()),
        "run_round1_precision": corr[r1].mean() if r1.any() else nan,
        "run_later_precision": corr[~r1].mean() if (~r1).any() else nan,
        "run_first_wrong_match": int(wrong[0]) + 1 if len(wrong) else len(recs) + 1,
        "run_first_score": scores[0] if len(scores) else 0,
        "run_mean_score_first10": scores[:10].mean() if len(scores) else 0,
        "run_max_score": scores.max() if len(scores) else 0,
        "run_ties_first20": int((ncand[:20] > 1).sum()),
        "run_random_ties_first20": int((nbest[:20] > 1).sum()),
        "run_first_pick_candidates": ncand[0] if len(ncand) else 0,
        "run_first_pick_degree_tied": nbest[0] if len(nbest) else 0,
        "run_mean_candidates_first10": ncand[:10].mean() if len(ncand) else 0,
        "run_mean_degree_tied_first10": nbest[:10].mean() if len(nbest) else 0,
        "early_correct": corr[:60].astype(np.int8),
    }
    for k in (1, 3, 5, 10, 20, 50):
        out[f"run_correct_first{k}"] = int(corr[:k].sum())
    return out


# ---------------------------------------------------------------- phase: replay

def replay_job(job):
    """Replays one cache graph: same seed sets and runs as the cache, traced."""
    G1, G2, opt = regen_graph(job["seed"])
    rows = []
    for k in range(job["k_seed_sets"]):
        s1, s2 = random_seeds(G1, G2, job["seed_count"], opt)
        perm, recs, round_sizes = traced_match(G1, G2, np.column_stack((s1, s2)))
        row = run_summary(perm, recs, round_sizes, opt)
        row.update(graph_id=job["index"], seed_set=k, seeds_G1=np.array(s1), seeds_G2=np.array(s2))
        rows.append(row)
    return job["index"], rows


def phase_replay():
    jobs = cache_jobs()
    t0 = time.time()
    res = run_parallel(jobs, replay_job, n_procs=NPROC, label="graphs")
    runs = pd.DataFrame([r for rows in res for r in rows])

    cache = pd.read_pickle(CACHE)
    cache["seed_set"] = cache.groupby("graph_id").cumcount()
    merged = runs[["graph_id", "seed_set", "match_ratio"]].merge(
        cache[["graph_id", "seed_set", "match_ratio"]], on=["graph_id", "seed_set"], suffixes=("", "_cache"))
    ok = np.isclose(merged["match_ratio"], merged["match_ratio_cache"])
    print(f"replay matches cache on {ok.sum()}/{len(merged)} runs ({time.time() - t0:.0f}s)")
    assert ok.all()
    runs.to_pickle(OUT / "replay.pkl")


# ---------------------------------------------------------------- luck re-runs

def rerun_seed(graph_id, seed_set, rep):
    return int(np.random.SeedSequence([BASE_SEED, 77, graph_id, seed_set, rep]).generate_state(1)[0])


def luck_job(job):
    """Re-runs the real matcher R times on one (graph, seed set) with fresh tie-break RNG."""
    G1, G2, opt = regen_graph(job["seed"])
    pm = np.column_stack((job["seeds_G1"], job["seeds_G2"]))
    ratios = []
    for rep in range(job["reps"]):
        np.random.seed(rerun_seed(job["graph_id"], job["seed_set"], rep))
        ratios.append(float(np.mean(graph_match_percolation(G1, G2, pm) == opt)))
    return job["index"], ratios


def luck_jobs(rows, reps):
    """Jobs for luck_job from replay rows."""
    seeds = {j["index"]: j["seed"] for j in cache_jobs()}
    return [
        {"index": i, "seed": seeds[r.graph_id], "graph_id": int(r.graph_id), "seed_set": int(r.seed_set),
         "seeds_G1": r.seeds_G1, "seeds_G2": r.seeds_G2, "reps": reps}
        for i, r in enumerate(rows.itertuples())
    ]


def phase_luck_ties(reps=20):
    runs = pd.read_pickle(OUT / "replay.pkl")
    tied = runs[(runs.match_ratio == runs.match_ratio.max()) | (runs.match_ratio == runs.match_ratio.min())]
    tied = tied.reset_index(drop=True)
    print(f"{len(tied)} tied extreme rows, {reps} re-runs each")
    res = run_parallel(luck_jobs(tied, reps), luck_job, n_procs=NPROC, label="rows")
    tied["rerun_ratios"] = res
    tied["rerun_mean"] = [np.mean(x) for x in res]
    tied["rerun_success"] = [np.mean(np.array(x) >= 0.9) for x in res]
    tied[["graph_id", "seed_set", "match_ratio", "rerun_mean", "rerun_success", "rerun_ratios",
          "seeds_G1", "seeds_G2"]].to_pickle(OUT / "luck_ties.pkl")
    print(tied.groupby("match_ratio")[["rerun_mean", "rerun_success"]].describe().T.round(3))


# ---------------------------------------------------------------- features

N_EARLYSIM = 10


def sim_seed(graph_id, seed_set, rep, tag):
    return int(np.random.SeedSequence([BASE_SEED, tag, graph_id, seed_set, rep]).generate_state(1)[0])


def features_job(job):
    """All features for the 20 seed sets of one graph."""
    import xfeat
    G1, G2, opt = regen_graph(job["seed"])
    ctx = xfeat.graph_context(G1, G2, opt, [BASE_SEED, 5, job["graph_id"]], Q1, Q0, n_sims=20, n_thin=20)
    pre_A = neighbor_lists(ctx["Af"])
    pre_sims = [neighbor_lists(Sm) for Sm in ctx["sims"][:N_EARLYSIM]]
    rows = []
    for k, (S, T) in enumerate(job["seed_sets"]):
        f = {"graph_id": job["graph_id"], "seed_set": k}
        f.update(ctx["graph_level"])
        f.update(xfeat.seed_set_features(ctx, S, T))

        # earlysim: first 20 greedy matches on simulated G2 | G1
        corr = []
        for i, Sm in enumerate(ctx["sims"][:N_EARLYSIM]):
            np.random.seed(sim_seed(job["graph_id"], k, i, 11))
            _, recs, _ = traced_match(ctx["Af"], Sm, np.column_stack((S, S)), max_matches=20,
                                      pre=(pre_A, pre_sims[i]))
            c = np.array([a == b for _, _, a, b, _, _ in recs], dtype=float)
            corr.append(np.pad(c, (0, 20 - len(c))))
        corr = np.array(corr)
        f.update({
            "earlysim.p_first_correct": corr[:, 0].mean(),
            "earlysim.correct_first5_mean": corr[:, :5].sum(1).mean(),
            "earlysim.correct_first10_mean": corr[:, :10].sum(1).mean(),
            "earlysim.correct_first20_mean": corr.sum(1).mean(),
            "earlysim.p_first10_ge8": (corr[:, :10].sum(1) >= 8).mean(),
        })

        rng = np.random.default_rng([BASE_SEED, 999, job["graph_id"], k])
        f["placebo.mean_seed_label"] = np.mean(S) / ctx["n"]
        for i, v in enumerate(rng.standard_normal(20), start=1):
            f[f"placebo.noise_{i:02d}"] = v
        rows.append(f)
    return job["index"], rows


N_POP_GRAPHS = 500  # graphs 0..499 = the reference population


def phase_features():
    """Features for graphs 0..N_POP_GRAPHS-1 plus every graph holding a tied extreme row."""
    runs = pd.read_pickle(OUT / "replay.pkl")
    seeds = {j["index"]: j["seed"] for j in cache_jobs()}
    tied = runs[(runs.match_ratio == runs.match_ratio.max()) | (runs.match_ratio == runs.match_ratio.min())]
    graph_ids = sorted(set(range(N_POP_GRAPHS)) | set(tied.graph_id))
    jobs = []
    for i, g in enumerate(graph_ids):
        r = runs[runs.graph_id == g].sort_values("seed_set")
        jobs.append({"index": i, "seed": seeds[g], "graph_id": int(g),
                     "seed_sets": list(zip(r.seeds_G1, r.seeds_G2))})
    t0 = time.time()
    res = run_parallel(jobs, features_job, n_procs=NPROC, label="graphs")
    feats = pd.DataFrame([r for rows in res for r in rows])
    feats.to_pickle(OUT / "features.pkl")
    print(f"{feats.shape} features in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- choose + expensive

def phase_choose():
    """5 best / 5 worst: tied extreme rows, ties broken by re-run reliability, one row per graph."""
    t = pd.read_pickle(OUT / "luck_ties.pkl")
    best = t[t.match_ratio == t.match_ratio.max()].sort_values(
        ["rerun_mean", "rerun_success", "graph_id"], ascending=[False, False, True])
    worst = t[t.match_ratio == t.match_ratio.min()].sort_values(
        ["rerun_mean", "rerun_success", "graph_id"], ascending=[True, True, True])
    chosen = pd.concat([
        best.drop_duplicates("graph_id").head(5).assign(group="best"),
        worst.drop_duplicates("graph_id").head(5).assign(group="worst"),
    ]).reset_index(drop=True)
    chosen.to_pickle(OUT / "chosen.pkl")
    print(chosen[["group", "graph_id", "seed_set", "match_ratio", "rerun_mean", "rerun_success"]])


N_SUBSET_GRAPHS = 60  # graphs 0..59 get luck + self-simulation re-runs


def expensive_job(job):
    """Luck (real pair, fresh tie-break RNG) and self-simulation (simulated G2 | G1) re-runs for one row."""
    G1, G2, opt = regen_graph(job["seed"])
    g, k, reps = job["graph_id"], job["seed_set"], job["reps"]
    S, T = job["seeds_G1"], job["seeds_G2"]
    n = len(G1)
    luck, selfsim = [], []
    for rep in range(reps):
        np.random.seed(rerun_seed(g, k, rep))
        luck.append(float(np.mean(graph_match_percolation(G1, G2, np.column_stack((S, T))) == opt)))

        rng = np.random.default_rng([BASE_SEED, 13, g, k, rep])
        iu = np.triu_indices(n, 1)
        u = rng.random(len(iu[0]))
        Sm = np.zeros((n, n))
        Sm[iu] = np.where(G1[iu] == 1, u < Q1, u < Q0)
        Sm = Sm + Sm.T
        np.random.seed(sim_seed(g, k, rep, 12))
        selfsim.append(float(np.mean(graph_match_percolation(G1, Sm, np.column_stack((S, S))) == np.arange(n))))
    return job["index"], (luck, selfsim)


def phase_expensive():
    runs = pd.read_pickle(OUT / "replay.pkl")
    chosen = pd.read_pickle(OUT / "chosen.pkl")
    seeds = {j["index"]: j["seed"] for j in cache_jobs()}
    todo = [(r, 100, "chosen") for r in chosen.itertuples()]
    todo += [(r, 10, "subset") for r in runs[runs.graph_id < N_SUBSET_GRAPHS].itertuples()]
    jobs = [{"index": i, "seed": seeds[r.graph_id], "graph_id": int(r.graph_id), "seed_set": int(r.seed_set),
             "seeds_G1": r.seeds_G1, "seeds_G2": r.seeds_G2, "reps": reps}
            for i, (r, reps, _) in enumerate(todo)]
    t0 = time.time()
    res = run_parallel(jobs, expensive_job, n_procs=NPROC, label="rows")
    out = pd.DataFrame({
        "graph_id": [j["graph_id"] for j in jobs], "seed_set": [j["seed_set"] for j in jobs],
        "which": [w for _, _, w in todo],
        "luck_ratios": [x[0] for x in res], "selfsim_ratios": [x[1] for x in res],
    })
    out.to_pickle(OUT / "expensive.pkl")
    print(f"{len(out)} rows in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    phase = sys.argv[1]
    {"replay": phase_replay, "luck_ties": phase_luck_ties, "features": phase_features,
     "choose": phase_choose, "expensive": phase_expensive}[phase]()
