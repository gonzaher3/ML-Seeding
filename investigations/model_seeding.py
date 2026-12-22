"""
Model-guided seed selection: use models trained on random seed sets as *validators* to pick or
build seed sets, compared with heuristics. PAPER (12 seeds) and Chung-Lu (22 seeds).

Validators (fit on all 1000 cached graphs x 20 random sets, centered label):
  rf40 / rf66   default RF on the 40 base / 66 traced features (rf40 = the compare_seeding model)
  ridge / shapf linear scores on the 44 seed-set features (ridge A; signed mean |SHAP| weights)
  rf66+lin      rf66 plus the ridge term on the part of each feature beyond the training range
  f1            cascade size after 3 steps alone (no model; reference)

Stages (graphs never used for training):
  dev     DEV graphs (base_seed = BASE_SEED + 3): per graph a candidate library (families below),
          features + one matcher run per candidate -> data/extended/model_seeding_dev_<gen>.pkl
  search  model-driven search (hill climb, cross-entropy, vertex values, rollout greedy) on DEV graphs
  test    finalists + baselines on the 100 compare_seeding test graphs (BASE_SEED + 1)

Run from the project root:  python -m investigations.model_seeding <stage>
"""
import os
import sys
import time
import zlib

import networkx as nx
import numpy as np
import pandas as pd

from config import BASE_SEED
from Experiments import build_jobs, run_parallel, get_worker_model
from ExpandWhenStuck import graph_match_percolation
from FeatureEngineering.data import (compute_single_graph_seed_features, compute_whole_graph_features,
                                     signature_entropy)
from FeatureEngineering.extra_features import EXTRA_PREFIX, compute_extra_seed_features, compute_graph_context
from utils.Graphs import gen_chung_lu_graphs, gen_PAPER_graphs
from utils.SeedingMethods import random_seeds, betweenness_seeds

CASES = {"PAPER": (gen_PAPER_graphs, 12), "Chung-Lu": (gen_chung_lu_graphs, 22)}
DEV_BASE_SEED = BASE_SEED + 3
TEST_BASE_SEED = BASE_SEED + 1
DATA_DIR = os.path.join("data", "extended")
OUT_DIR = os.path.join("outputs", "labelled_outputs", "model_seeding")
N_PROCS = int(os.environ.get("MODEL_SEEDING_PROCS", 12))

# Candidate library per DEV graph: family -> number of sets (deterministic families = 1 each).
LIBRARY = {"rand": 100, "degp1": 60, "degp2": 60, "top3n": 60, "grasp3": 40, "grasp6": 40,
           "grasp3_t2": 30, "grasp3_t4": 30, "pert_casc": 60, "pert_deg": 60}


# ---------------------------------------------------------------- graph + features

def stable_id(name):
    return zlib.crc32(name.encode())


def rng_for(graph_seed, name):
    return np.random.RandomState(np.random.SeedSequence([graph_seed, stable_id(name)]).generate_state(1)[0])


def load_graph(gen, graph_seed):
    """Regenerate a graph pair exactly as build_jobs / compare_seeding do, plus per-graph context."""
    np.random.seed(graph_seed)
    G1, G2, perm = gen()
    return graph_dict(G1, G2, perm, graph_seed)


def graph_dict(G1, G2, perm, graph_seed):
    """Per-graph context used by the seeding code, for any graph pair (G2 shuffled, perm = truth)."""
    G1_nx, G2_nx = nx.from_numpy_array(G1), nx.from_numpy_array(G2)
    whole, clustering = compute_whole_graph_features(G1_nx, G2_nx)
    ctx = compute_graph_context(G1)
    A = ctx["A"]
    deg = A.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        nbr_mean = np.where(deg > 0, (A @ deg) / np.maximum(deg, 1), np.nan)
    fast = {"nbr_mean": nbr_mean, "T": (A @ A) > 0,
            "clust": np.array([clustering[v] for v in range(len(deg))])}
    return {"G1": G1, "G2": G2, "perm": perm, "G1_nx": G1_nx, "whole": whole, "clustering": clustering,
            "ctx": ctx, "Af": A.astype(np.float32), "deg": deg.astype(float), "seed": graph_seed, "fast": fast}


def fast_base_features(g, seeds):
    """Same values as compute_single_graph_seed_features (checked in stage 'check'), from precomputed arrays."""
    A, D, fz = g["ctx"]["A"], g["ctx"]["D"], g["fast"]
    deg = g["ctx"]["deg"]
    n, s = A.shape[0], len(seeds)
    S = np.asarray(seeds, dtype=int)
    non_seed = np.ones(n, bool)
    non_seed[S] = False
    d = deg[S]
    nm = fz["nbr_mean"][S]
    nm = nm[deg[S] > 0]
    two_hop = fz["T"][S].sum(1) - fz["T"][np.ix_(S, S)].sum(1)
    cl = fz["clust"][S]
    pair = D[np.ix_(S, S)][np.triu_indices(s, 1)]
    pair = pair[np.isfinite(pair)]
    dmin = D[:, S].min(1)
    cov = np.where(np.isfinite(dmin), dmin, n)[non_seed]
    counts = A[:, S].sum(1).astype(float)
    p = counts[non_seed] / s
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = np.nan_to_num(-p * np.log2(p) - (1 - p) * np.log2(1 - p), nan=0.0)
    C = A[np.ix_(S, np.flatnonzero(non_seed))]
    inter = C @ C.T
    sizes = C.sum(1)
    iu = np.triu_indices(s, 1)
    union = (sizes[:, None] + sizes[None, :] - inter)[iu]
    jac = np.where(union > 0, inter[iu] / np.maximum(union, 1), 0.0)
    sig = C.T.astype(np.uint8)
    f = {
        "avg_seed_deg": d.mean(), "max_seed_deg": d.max(), "min_seed_deg": d.min(), "seed_deg_std": d.std(),
        "avg_seed_neighbor_deg": nm.mean() if len(nm) else 0,
        "avg_seed_two_hop_size": two_hop.mean() if s else 0,
        "avg_seed_clustering": cl.mean(), "seed_clustering_std": cl.std(),
        "avg_seed_pairwise_dist": pair.mean() if len(pair) else 0,
        "max_seed_pairwise_dist": pair.max() if len(pair) else 0,
        "min_seed_pairwise_dist": pair.min() if len(pair) else 0,
        "seed_exposure": int((dmin == 1).sum()) / n,
        "max_dist_to_seeds": cov.max(), "avg_dist_to_seeds": cov.mean(), "std_dist_to_seeds": cov.std(),
        "seed_coverage_entropy": float(ent.sum()),
        "avg_seed_pair_jaccard": float(jac.mean()) if len(jac) else 0.0,
        "seed_signature_entropy": signature_entropy(sig),
        "seed_signature_entropy_active": signature_entropy(sig[sig.sum(1) >= 2]),
    }
    return f


def set_features(g, seeds, fast=True):
    seeds = [int(s) for s in seeds]
    f = dict(g["whole"])
    base = fast_base_features(g, seeds) if fast else compute_single_graph_seed_features(g["G1_nx"], seeds, g["clustering"])
    f.update({f"G1_{k}": v for k, v in base.items()})
    f.update({f"{EXTRA_PREFIX}{k}": v for k, v in compute_extra_seed_features(g["ctx"], seeds).items()})
    return f


def match_ratio(g, seeds, rng_seed):
    np.random.seed(rng_seed)
    seeds = np.asarray(seeds, dtype=int)
    perm_hat = graph_match_percolation(g["G1"], g["G2"], np.column_stack((seeds, g["perm"][seeds])))
    return float(np.mean(perm_hat == g["perm"]))


def run_seed(graph_seed, tag, r=0):
    """Matcher RNG seed for one (graph, candidate tag, repeat)."""
    return int(np.random.SeedSequence([graph_seed, stable_id(tag), r]).generate_state(1)[0])


# ---------------------------------------------------------------- heuristic seed sets (G1 only)

def top_k(values, k, deg):
    """k highest values; ties by higher degree, then lower index."""
    n = len(values)
    return np.lexsort((np.arange(n), -deg, -np.asarray(values, float)))[:k]


def cascade_scores(Af, chosen, steps):
    """Share of vertices active after `steps` threshold-2 steps for chosen + each candidate (column c)."""
    n = len(chosen)
    M = np.repeat(chosen[:, None], n, axis=1)
    M[np.arange(n), np.arange(n)] = True
    if steps is None:
        while True:
            new = M | ((Af @ M.astype(np.float32)) >= 2)
            if (new == M).all():
                break
            M = new
    else:
        for _ in range(steps):
            M |= (Af @ M.astype(np.float32)) >= 2
    return M.mean(0)


def robust_cascade_scores(Af_samples, chosen, steps=3):
    """Mean over edge-deleted copies of G1 of cascade_scores (cascade that survives missing edges)."""
    return np.mean([cascade_scores(Af, chosen, steps) for Af in Af_samples], axis=0)


def edge_samples(g, keep, n_samples, name):
    """n_samples copies of G1 keeping each edge with prob keep (symmetric), own RNG."""
    rng = rng_for(g["seed"], name)
    A = g["ctx"]["A"]
    out = []
    for _ in range(n_samples):
        U = np.triu(rng.rand(*A.shape) < keep, 1)
        out.append((A * (U | U.T)).astype(np.float32))
    return out


def strong2_scores(A, chosen):
    """Non-seeds with >= 2 seed neighbours for chosen + each candidate."""
    n = A.shape[0]
    k = A[:, chosen].sum(1)
    K = k[:, None] + A
    nonseed = (~chosen)[:, None] & ~np.eye(n, dtype=bool)
    return ((K >= 2) & nonseed).sum(0).astype(float)


def greedy(score_fn, n, k, deg, rcl=1, rng=None):
    """Add k vertices by score_fn(chosen); rcl > 1 = pick uniformly among the rcl best (GRASP)."""
    chosen = np.zeros(n, bool)
    for _ in range(k):
        sc = score_fn(chosen).astype(float)
        sc[chosen] = -np.inf
        order = np.lexsort((np.arange(n), -deg, -sc))
        if rcl == 1:
            v = order[0]
        else:
            v = order[rng.randint(min(rcl, n - chosen.sum()))]
        chosen[v] = True
    return np.flatnonzero(chosen)


def spread_degree(g, k, min_dist):
    """Highest degree first, skipping vertices closer than min_dist to a chosen seed (relaxed if needed)."""
    D, deg = g["ctx"]["D"], g["deg"]
    order = top_k(deg, len(deg), deg)
    chosen = []
    for d in range(min_dist, 0, -1):
        for v in order:
            if len(chosen) == k:
                break
            if v not in chosen and all(D[v, c] >= d for c in chosen):
                chosen.append(v)
    return np.array(chosen[:k])


def heuristic_sets(g, k):
    deg, Af, A, G1_nx = g["deg"], g["Af"], g["ctx"]["A"], g["G1_nx"]
    n = len(deg)
    btw = betweenness_seeds(g["G1"], g["G2"], k, g["perm"])[0]
    out = {
        "deg_top": top_k(deg, k, deg),
        "betweenness": np.asarray(btw, int),
        "closeness": top_k([c for _, c in sorted(nx.closeness_centrality(G1_nx).items())], k, deg),
        "pagerank": top_k([c for _, c in sorted(nx.pagerank(G1_nx).items())], k, deg),
        "harmonic": top_k(g["ctx"]["harmonic"], k, deg),
        "kcore": top_k([c for _, c in sorted(nx.core_number(G1_nx).items())], k, deg),
        "deg_spread2": spread_degree(g, k, 2),
        "deg_spread3": spread_degree(g, k, 3),
        "strong2_max": greedy(lambda ch: strong2_scores(A, ch), n, k, deg),
    }
    for steps in (2, 3, 4, 5, None):
        out[f"casc_t{steps if steps else 'final'}"] = greedy(lambda ch: cascade_scores(Af, ch, steps), n, k, deg)
    for keep in (0.6, 0.8):
        samples = edge_samples(g, keep, 8, f"rcasc{keep}")
        out[f"rcasc_q{keep}"] = greedy(lambda ch: robust_cascade_scores(samples, ch), n, k, deg)
    return out


# ---------------------------------------------------------------- random candidate families

def sample_weighted(rng, w, k):
    p = w / w.sum()
    return rng.choice(len(w), k, replace=False, p=p)


def perturb(rng, base, k, pool, n_swaps):
    s = list(base)
    out_idx = rng.choice(k, n_swaps, replace=False)
    avail = [v for v in pool if v not in s]
    ins = rng.choice(avail, n_swaps, replace=False)
    for i, v in zip(out_idx, ins):
        s[i] = v
    return np.array(s)


def family_sets(g, k, fam, count, heur):
    rng = rng_for(g["seed"], fam)
    deg, n = g["deg"], len(g["deg"])
    if fam == "rand":
        return [rng.choice(n, k, replace=False) for _ in range(count)]
    if fam in ("degp1", "degp2"):
        w = deg ** (1 if fam == "degp1" else 2) + 1e-9
        return [sample_weighted(rng, w, k) for _ in range(count)]
    if fam == "top3n":
        top = top_k(deg, 3 * k, deg)
        return [rng.choice(top, k, replace=False) for _ in range(count)]
    if fam.startswith("grasp"):
        rcl = 6 if fam == "grasp6" else 3
        steps = {"grasp3_t2": 2, "grasp3_t4": 4}.get(fam, 3)
        return [greedy(lambda ch: cascade_scores(g["Af"], ch, steps), n, k, deg, rcl=rcl, rng=rng) for _ in range(count)]
    if fam in ("pert_casc", "pert_deg"):
        base = heur["casc_t3" if fam == "pert_casc" else "deg_top"]
        pool = top_k(deg, 4 * k, deg)
        return [perturb(rng, base, k, pool, rng.randint(1, 4)) for _ in range(count)]
    raise ValueError(fam)


def library_job(job):
    """One DEV graph: all candidate sets, their features and one matcher run each."""
    gen, k = CASES[job["case"]]
    g = load_graph(gen, job["graph_seed"])
    heur = heuristic_sets(g, k)
    cands = [(name, 0, s) for name, s in heur.items()]
    for fam, count in LIBRARY.items():
        cands += [(fam, i, s) for i, s in enumerate(family_sets(g, k, fam, count, heur))]
    rows = []
    for fam, i, s in cands:
        s = np.asarray(s, int)
        assert len(set(s.tolist())) == k, fam
        f = set_features(g, s)
        tag = f"{fam}:{i}"
        f.update({"graph": job["graph"], "family": fam, "idx": i, "seeds": " ".join(map(str, sorted(s))),
                  "match_ratio": match_ratio(g, s, run_seed(g["seed"], tag))})
        rows.append(f)
    return job["index"], rows


def graph_jobs(case, n_graphs, base_seed):
    gen, k = CASES[case]
    jobs = build_jobs([gen], [random_seeds], [k], [graph_match_percolation], n_graphs, base_seed=base_seed)
    return [{"index": j["index"], "graph": j["index"], "graph_seed": j["seed"], "case": case} for j in jobs]


def dev_path(case):
    return os.path.join(DATA_DIR, f"model_seeding_dev_{case}.pkl")


def stage_dev(n_graphs=60):
    os.makedirs(DATA_DIR, exist_ok=True)
    for case in CASES:
        if os.path.exists(dev_path(case)):
            print(f"[{case}] DEV library exists: {dev_path(case)}")
            continue
        t0 = time.time()
        res = run_parallel(graph_jobs(case, n_graphs, DEV_BASE_SEED), library_job, n_procs=N_PROCS, label="dev graphs")
        df = pd.DataFrame([r for rows in res for r in rows])
        df.to_pickle(dev_path(case))
        print(f"[{case}] {len(df)} candidates on {n_graphs} graphs in {(time.time() - t0) / 60:.1f} min -> {dev_path(case)}")


# ---------------------------------------------------------------- validators

class Validators:
    """Models / scores trained on the cached random sets of one generator (all 1000 graphs)."""

    def __init__(self, case, shap_rows=3000):
        import shap
        from sklearn.linear_model import RidgeCV
        from FeatureEngineering.model import feature_frame
        from FeatureEngineering.models.RandomForest import make_random_forest
        from investigations.f_vs_match_ratio import load_cache, seed_set_features
        cache = load_cache(case).sort_values("graph_id", kind="stable").reset_index(drop=True)
        self.f44 = seed_set_features(cache)
        self.c66 = list(feature_frame(cache).columns)
        self.c40 = [c for c in self.c66 if not c.startswith(EXTRA_PREFIX)]
        g = cache["graph_id"].to_numpy()
        yc = (cache["match_ratio"] - cache.groupby("graph_id")["match_ratio"].transform("mean")).to_numpy()
        self.rf40 = make_random_forest().fit(cache[self.c40], yc)
        self.rf66 = make_random_forest().fit(cache[self.c66], yc)
        X = cache[self.f44].astype(float)
        Xc = (X - X.groupby(g).transform("mean")).to_numpy()
        self.sd = Xc.std(0)
        self.sd[self.sd == 0] = 1.0
        Z = Xc / self.sd
        self.ridge = RidgeCV(alphas=np.logspace(-2, 5, 15), fit_intercept=False).fit(Z, yc).coef_
        rfz = make_random_forest().fit(Z, yc)
        sub = np.random.RandomState(0).choice(len(Z), shap_rows, replace=False)
        phi = shap.TreeExplainer(rfz).shap_values(Z[sub])
        sign = np.sign([np.corrcoef(Z[sub, j], phi[:, j])[0, 1] if phi[:, j].std() > 0 else 0 for j in range(Z.shape[1])])
        self.shapw = sign * np.abs(phi).mean(0)
        self.lo, self.hi = X.min().to_numpy(float), X.max().to_numpy(float)
        for m in (self.rf40, self.rf66):
            m.set_params(n_jobs=1)

    def score(self, df, which=None):
        """dict name -> score array for a DataFrame of feature rows (higher = predicted better)."""
        which = which or ["rf40", "rf66", "ridge", "shapf", "rf66+lin", "f1"]
        X44 = df[self.f44].to_numpy(float)
        out = {}
        if "rf40" in which:
            out["rf40"] = self.rf40.predict(df[self.c40])
        if "rf66" in which or "rf66+lin" in which:
            out["rf66"] = self.rf66.predict(df[self.c66])
        if "ridge" in which or "rf66+lin" in which:
            out["ridge"] = (X44 / self.sd) @ self.ridge
        if "shapf" in which:
            out["shapf"] = (X44 / self.sd) @ self.shapw
        if "rf66+lin" in which:
            excess = (X44 - np.clip(X44, self.lo, self.hi)) / self.sd
            out["rf66+lin"] = out["rf66"] + excess @ self.ridge
        if "f1" in which:
            out["f1"] = df[f"{EXTRA_PREFIX}cascade_r2_step3"].to_numpy(float)
        return {k: out[k] for k in which}


# ---------------------------------------------------------------- screen (offline, DEV library)

HEURISTICS = ["deg_top", "betweenness", "closeness", "pagerank", "harmonic", "kcore", "deg_spread2",
              "deg_spread3", "strong2_max", "casc_t2", "casc_t3", "casc_t4", "casc_t5", "casc_tfinal",
              "rcasc_q0.6", "rcasc_q0.8"]
GRASP = ["grasp3", "grasp6", "grasp3_t2", "grasp3_t4"]
POOLS = {
    "R20": lambda d: (d.family == "rand") & (d.idx < 20),
    "R100": lambda d: d.family == "rand",
    "degp": lambda d: d.family.isin(["degp1", "degp2"]),
    "top3n": lambda d: d.family == "top3n",
    "heur": lambda d: d.family.isin(HEURISTICS),
    "grasp": lambda d: d.family.isin(GRASP),
    "pert_casc": lambda d: d.family.isin(["pert_casc", "casc_t3"]),
    "pert_deg": lambda d: d.family.isin(["pert_deg", "deg_top"]),
    "casc_nbhd": lambda d: d.family.isin(GRASP + ["pert_casc"] + [h for h in HEURISTICS if "casc" in h]),
    "all": lambda d: d.family == d.family,
}


def pick_mr(d, s):
    """Per graph: mean match ratio over the rows with the top score (ties averaged)."""
    t = d[["graph", "match_ratio"]].assign(s=s)
    top = t["s"] >= t.groupby("graph")["s"].transform("max") - 1e-12
    return t[top].groupby("graph")["match_ratio"].mean()


def paired(a, b):
    d = (a - b.loc[a.index]).to_numpy()
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def stage_screen(*cases):
    os.makedirs(OUT_DIR, exist_ok=True)
    for case in cases or CASES:
        lib = pd.read_pickle(dev_path(case)).reset_index(drop=True)
        V = Validators(case)
        scores = V.score(lib)
        # rank ensembles (within graph)
        rk = {k: pd.Series(v).groupby(lib["graph"]).rank(pct=True).to_numpy() for k, v in scores.items()}
        scores["rf66*ridge"] = rk["rf66"] + rk["ridge"]
        scores["rf66*f1"] = rk["rf66"] + rk["f1"]
        lib[["graph", "family", "idx", "seeds", "match_ratio"]].assign(**{f"score_{k}": v for k, v in scores.items()}) \
            .to_pickle(os.path.join(DATA_DIR, f"model_seeding_dev_scores_{case}.pkl"))
        ref = {h: lib[lib.family == h].set_index("graph")["match_ratio"] for h in HEURISTICS}
        base = ref["casc_t3"]
        rows = []
        for h in HEURISTICS:
            m, ci = paired(ref[h], base)
            rows.append({"method": h, "pool": "-", "validator": "-", "mr": ref[h].mean(), "vs_casc": m, "ci": ci})
        for p, mask in POOLS.items():
            d = lib[mask(lib)]
            m_or, _ = paired(d.groupby("graph")["match_ratio"].max(), base)
            rows.append({"method": f"oracle:{p}", "pool": p, "validator": "oracle",
                         "mr": d.groupby("graph")["match_ratio"].max().mean(), "vs_casc": m_or, "ci": np.nan})
            rows.append({"method": f"mean:{p}", "pool": p, "validator": "mean",
                         "mr": d.groupby("graph")["match_ratio"].mean().mean(),
                         "vs_casc": paired(d.groupby("graph")["match_ratio"].mean(), base)[0], "ci": np.nan})
            for v, s in scores.items():
                r = pick_mr(d, s[mask(lib).to_numpy()])
                m, ci = paired(r, base)
                rows.append({"method": f"{v}:{p}", "pool": p, "validator": v, "mr": r.mean(), "vs_casc": m, "ci": ci})
            # two-stage: top 10% by cascade (f1) within the pool, then the validator picks
            f1 = scores["f1"][mask(lib).to_numpy()]
            keep = pd.Series(f1, index=d.index).groupby(d["graph"]).rank(ascending=False, pct=True) <= 0.10
            for v in ("rf40", "rf66", "ridge", "shapf"):
                r = pick_mr(d[keep.to_numpy()], scores[v][mask(lib).to_numpy()][keep.to_numpy()])
                m, ci = paired(r, base)
                rows.append({"method": f"f1top10%>{v}:{p}", "pool": p, "validator": f"f1top10%>{v}", "mr": r.mean(),
                             "vs_casc": m, "ci": ci})
        out = pd.DataFrame(rows)
        out.to_csv(os.path.join(OUT_DIR, f"screen_{case}.csv"), index=False)
        pd.set_option("display.width", 250)
        print(f"\n=== {case} DEV: {lib.graph.nunique()} graphs; casc_t3 {base.mean():.3f} ===")
        print(out[out.validator == "-"].sort_values("mr", ascending=False).round(3).to_string(index=False))
        piv = out[~out.validator.isin(["-"])].pivot(index="validator", columns="pool", values="mr")
        print(piv[list(POOLS)].round(3).to_string())


# ---------------------------------------------------------------- model-driven search (one set per method)

def make_scorer(g, V, which):
    def score(sets):
        df = pd.DataFrame([set_features(g, s) for s in sets])
        return V.score(df, [which])[which]
    return score


def hill_climb(score, rng, start, swap_pool, iters=25, props=40, patience=4):
    """Best-of-props single swaps per iteration, accepted while the score improves."""
    S = np.array(start)
    best = score([S])[0]
    fails = 0
    for _ in range(iters):
        cands = []
        for _ in range(props):
            T = S.copy()
            avail = np.setdiff1d(swap_pool, T)
            T[rng.randint(len(T))] = avail[rng.randint(len(avail))]
            cands.append(T)
        sc = score(cands)
        j = int(np.argmax(sc))
        if sc[j] > best + 1e-12:
            S, best, fails = cands[j], sc[j], 0
        else:
            fails += 1
            if fails >= patience:
                break
    return S


def cem(score, rng, deg, k, iters=6, samples=150, elite=15, alpha=0.6):
    """Cross-entropy method on vertex inclusion weights; returns the best-scoring set seen."""
    n = len(deg)
    p = (deg + 1e-3) / (deg + 1e-3).sum()
    best_s, best = None, -np.inf
    for _ in range(iters):
        sets = [rng.choice(n, k, replace=False, p=p) for _ in range(samples)]
        sc = score(sets)
        order = np.argsort(-sc)
        if sc[order[0]] > best:
            best, best_s = sc[order[0]], sets[order[0]]
        freq = np.zeros(n)
        for i in order[:elite]:
            freq[sets[i]] += 1
        p = alpha * freq / freq.sum() + (1 - alpha) * p
        p = (p + 1e-6) / (p + 1e-6).sum()
    return best_s


def vertex_values(score, rng, n, k, samples=600):
    """Score uniform random sets, regress score on vertex inclusion, take the k highest-valued vertices."""
    from sklearn.linear_model import Ridge
    sets = [rng.choice(n, k, replace=False) for _ in range(samples)]
    sc = score(sets)
    X = np.zeros((samples, n))
    for i, s in enumerate(sets):
        X[i, s] = 1
    beta = Ridge(alpha=1.0).fit(X, sc).coef_
    return np.argsort(-beta, kind="stable")[:k]


def rollout_greedy(score, rng, deg, k, cands=25, rollouts=2):
    """Add one vertex per step: candidates = 15 highest degree + 10 random; value = mean score of
    full sets completed by degree-weighted random fill."""
    n = len(deg)
    chosen = []
    w = deg + 1e-3
    for _ in range(k):
        free = np.setdiff1d(np.arange(n), chosen)
        top = free[np.lexsort((free, -deg[free]))][:15]
        rest = np.setdiff1d(free, top)
        cand = np.concatenate([top, rng.choice(rest, cands - 15, replace=False)])
        sets, owner = [], []
        for c in cand:
            base = chosen + [c]
            pool = np.setdiff1d(free, [c])
            for _ in range(rollouts):
                need = k - len(base)
                fill = rng.choice(pool, need, replace=False, p=w[pool] / w[pool].sum()) if need else []
                sets.append(np.array(base + list(fill)))
                owner.append(c)
        sc = pd.Series(score(sets)).groupby(owner).mean()
        chosen.append(int(sc.idxmax()))
    return np.array(chosen)


def lookahead_cascade(score, g, k, top=4):
    """Greedy cascade, but at each step the validator chooses among the `top` best cascade candidates
    by scoring each candidate's greedy completion to a full set."""
    Af, deg = g["Af"], g["deg"]
    n = len(deg)
    chosen = np.zeros(n, bool)

    def complete(ch):
        ch = ch.copy()
        while ch.sum() < k:
            sc = cascade_scores(Af, ch, 3)
            sc[ch] = -np.inf
            ch[np.lexsort((np.arange(n), -deg, -sc))[0]] = True
        return ch

    for _ in range(k):
        sc = cascade_scores(Af, chosen, 3)
        sc[chosen] = -np.inf
        cand = np.lexsort((np.arange(n), -deg, -sc))[:top]
        comps = []
        for c in cand:
            ch = chosen.copy()
            ch[c] = True
            comps.append(complete(ch))
        vals = score([np.flatnonzero(c) for c in comps])
        chosen[cand[int(np.argmax(vals))]] = True
    return np.flatnonzero(chosen)


SEARCH_VALIDATORS = ["rf40", "rf66", "ridge", "shapf"]


def search_job(job):
    gen, k = CASES[job["case"]]
    V = get_worker_model()[job["case"]]
    g = load_graph(gen, job["graph_seed"])
    heur = {h: s for h, s in heuristic_sets(g, k).items() if h in ("casc_t3", "deg_top", "betweenness")}
    n = len(g["deg"])
    swap_pool = top_k(g["deg"], 4 * k, g["deg"])
    sets = dict(heur)
    for v in job["validators"]:
        score = make_scorer(g, V, v)
        sets[f"hc_casc:{v}"] = hill_climb(score, rng_for(g["seed"], f"hc_casc:{v}"), heur["casc_t3"], swap_pool)
        sets[f"hc_deg:{v}"] = hill_climb(score, rng_for(g["seed"], f"hc_deg:{v}"), heur["deg_top"], swap_pool)
        sets[f"hc_casc_any:{v}"] = hill_climb(score, rng_for(g["seed"], f"hc_casc_any:{v}"), heur["casc_t3"], np.arange(n))
        sets[f"cem:{v}"] = cem(score, rng_for(g["seed"], f"cem:{v}"), g["deg"], k)
        sets[f"vv:{v}"] = vertex_values(score, rng_for(g["seed"], f"vv:{v}"), n, k)
        sets[f"rollout:{v}"] = rollout_greedy(score, rng_for(g["seed"], f"rollout:{v}"), g["deg"], k)
        sets[f"lookahead:{v}"] = lookahead_cascade(score, g, k)
    rows = []
    for name, s in sets.items():
        s = np.asarray(s, int)
        assert len(set(s.tolist())) == k, name
        f = set_features(g, s)
        for r in range(job["repeats"]):
            rows.append({"graph": job["graph"], "method": name, "rep": r, "seeds": " ".join(map(str, sorted(s))),
                         "cascade3": f[f"{EXTRA_PREFIX}cascade_r2_step3"], "avg_seed_deg": f["G1_avg_seed_deg"],
                         "match_ratio": match_ratio(g, s, run_seed(g["seed"], f"search:{name}", r))})
    return job["index"], rows


def search_path(case):
    return os.path.join(DATA_DIR, f"model_seeding_search_{case}.pkl")


def stage_search(*cases, n_graphs=60, repeats=2):
    cases = cases or tuple(CASES)
    models = {case: Validators(case) for case in cases}
    for case in cases:
        jobs = graph_jobs(case, n_graphs, DEV_BASE_SEED)
        for j in jobs:
            j.update({"validators": SEARCH_VALIDATORS, "repeats": repeats})
        t0 = time.time()
        res = run_parallel(jobs, search_job, model=models, n_procs=N_PROCS, label="dev graphs (search)")
        df = pd.DataFrame([r for rows in res for r in rows])
        df.to_pickle(search_path(case))
        m = df.groupby(["graph", "method"]).match_ratio.mean().unstack()
        d = m.sub(m["casc_t3"], axis=0)
        summ = pd.DataFrame({"mr": m.mean(), "vs_casc": d.mean(), "ci": 1.96 * d.std(ddof=1) / np.sqrt(len(d)),
                             "cascade3": df.groupby("method").cascade3.mean(),
                             "avg_seed_deg": df.groupby("method").avg_seed_deg.mean()})
        print(f"\n=== {case} search on {n_graphs} DEV graphs ({(time.time() - t0) / 60:.1f} min) ===")
        print(summ.sort_values("mr", ascending=False).round(3).to_string())


# ---------------------------------------------------------------- test (finalists on the compare_seeding graphs)

# Finalists, fixed from the DEV results (screen: both generators; search: PAPER) before any test graph
# was generated. Model-guided: best pick method by mean DEV gain over both generators, the most consistent
# one, and the two best search methods. Heuristics: the references plus the best heuristic variant on DEV.
FINALISTS = {
    "vote_nbhd": ("pick", ("rf66*shapf", None)),       # pool = cascade neighbourhood (set below)
    "vote_heur": ("pick", ("rf66*ridge", None)),       # pool = the 16 heuristic sets (set below)
    "lookahead_ridge": ("search", ("lookahead", "ridge")),
    "hc_deg_ridge": ("search", ("hc_deg", "ridge")),
    "casc_t3": ("heuristic", "casc_t3"),
    "casc_t5": ("heuristic", "casc_t5"),
    "deg_top": ("heuristic", "deg_top"),
    "betweenness": ("heuristic", "betweenness"),
}


NBHD_FAMILIES = GRASP + ["pert_casc"] + [h for h in HEURISTICS if "casc" in h]
FINALISTS["vote_nbhd"] = ("pick", ("rf66*shapf", NBHD_FAMILIES))
FINALISTS["vote_heur"] = ("pick", ("rf66*ridge", HEURISTICS))
ORIGINAL_FINALISTS = list(FINALISTS)
# Same strategies with the forest (RF-40, the compare_seeding model) as the only validator; run on TEST
# after the ridge results (stage test_forest); heuristic rows are reused from the original test.
FOREST_FINALISTS = {
    "hc_deg_rf40": ("search", ("hc_deg", "rf40")),
    "lookahead_rf40": ("search", ("lookahead", "rf40")),
    "pick_heur_rf40": ("pick", ("rf40", HEURISTICS)),
}
# Dropped from the forest graphic (unintuitive "generate many, keep one"): forest pick among the 207
# cascade-like sets. Its PAPER test rows exist in model_seeding_test_forest_PAPER.pkl (0.637).
FINALISTS.update(FOREST_FINALISTS)


def pool_pick(g, V, cands, validator):
    """Index of the candidate the validator picks; 'a*b' = sum of within-pool percentile ranks of a and b."""
    df = pd.DataFrame([set_features(g, s) for s in cands])
    parts = validator.split("*")
    sc = V.score(df, parts)
    if len(parts) == 1:
        total = sc[parts[0]]
    else:
        total = sum(pd.Series(sc[p]).rank(pct=True).to_numpy() for p in parts)
    return int(np.argmax(total))


def build_finalist(name, g, k, V, heur):
    kind, arg = FINALISTS[name]
    if kind == "heuristic":
        return heur[arg]
    if kind == "pick":  # validator picks from a family pool generated as on DEV
        validator, families = arg
        cands = []
        for fam in families:
            if fam in heur:
                cands.append(heur[fam])
            else:
                cands += family_sets(g, k, fam, LIBRARY[fam], heur)
        return cands[pool_pick(g, V, cands, validator)]
    if kind == "search":
        method, validator = arg
        score = make_scorer(g, V, validator)
        rng = rng_for(g["seed"], f"{method}:{validator}")
        if method == "hc_casc":
            return hill_climb(score, rng, heur["casc_t3"], top_k(g["deg"], 4 * k, g["deg"]))
        if method == "hc_deg":
            return hill_climb(score, rng, heur["deg_top"], top_k(g["deg"], 4 * k, g["deg"]))
        if method == "cem":
            return cem(score, rng, g["deg"], k)
        if method == "vv":
            return vertex_values(score, rng, len(g["deg"]), k)
        if method == "rollout":
            return rollout_greedy(score, rng, g["deg"], k)
        if method == "lookahead":
            return lookahead_cascade(score, g, k)
    raise ValueError(name)


def test_job(job):
    gen, k = CASES[job["case"]]
    V = get_worker_model()[job["case"]]
    g = load_graph(gen, job["graph_seed"])
    heur = heuristic_sets(g, k)
    rows = []
    if job.get("baselines", True):
        # current method: rf40 pick of 20 uniform random sets (+ their mean = random baseline)
        rand = family_sets(g, k, "rand", 20, heur)
        mr = [match_ratio(g, s, run_seed(g["seed"], f"rand:{i}")) for i, s in enumerate(rand)]
        sc = make_scorer(g, V, "rf40")(rand)
        rows.append({"graph": job["graph"], "method": "random", "rep": 0, "match_ratio": float(np.mean(mr))})
        rows.append({"graph": job["graph"], "method": "rf40_pick20", "rep": 0, "match_ratio": mr[int(np.argmax(sc))]})
    for name in job["methods"]:
        s = np.asarray(build_finalist(name, g, k, V, heur), int)
        for r in range(job["repeats"]):
            rows.append({"graph": job["graph"], "method": name, "rep": r,
                         "match_ratio": match_ratio(g, s, run_seed(g["seed"], f"test:{name}", r))})
    return job["index"], rows


def stage_test(*cases, n_graphs=100, repeats=3):
    cases = cases or tuple(CASES)
    models = {case: Validators(case) for case in cases}
    for case in cases:
        jobs = graph_jobs(case, n_graphs, TEST_BASE_SEED)
        for j in jobs:
            j.update({"methods": ORIGINAL_FINALISTS, "repeats": repeats})
        res = run_parallel(jobs, test_job, model=models, n_procs=N_PROCS, label="test graphs")
        df = pd.DataFrame([r for rows in res for r in rows])
        df.to_pickle(os.path.join(DATA_DIR, f"model_seeding_test_{case}.pkl"))
        m = df.groupby(["graph", "method"]).match_ratio.mean().unstack()
        for ref in ("casc_t3", "deg_top"):
            d = m.sub(m[ref], axis=0)
            print(f"[{case}] vs {ref}: " + ", ".join(f"{c} {d[c].mean():+.3f}±{1.96 * d[c].std(ddof=1) / np.sqrt(len(d)):.3f}"
                                                    for c in m.columns))
        print(m.mean().sort_values(ascending=False).round(3).to_string())


def stage_test_forest(*cases, n_graphs=100, repeats=3):
    """Forest-only versions of the model-guided finalists on the same TEST graphs."""
    cases = cases or tuple(CASES)
    models = {case: Validators(case) for case in cases}
    for case in cases:
        jobs = graph_jobs(case, n_graphs, TEST_BASE_SEED)
        for j in jobs:
            j.update({"methods": list(FOREST_FINALISTS), "repeats": repeats, "baselines": False})
        res = run_parallel(jobs, test_job, model=models, n_procs=N_PROCS, label="test graphs (forest)")
        df = pd.DataFrame([r for rows in res for r in rows])
        df.to_pickle(os.path.join(DATA_DIR, f"model_seeding_test_forest_{case}.pkl"))
        print(f"[{case}]", df.groupby("method").match_ratio.mean().round(3).to_dict())


# ---------------------------------------------------------------- plots

INK, MUTED, GRID = "#0b0b0b", "#898781", "#e6e5e1"
GROUP_COLORS = {"current": "#eb6834", "heuristic": "#898781", "model": "#2a78d6"}


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("div", ["#eb6834", "#f1f0ec", "#2a78d6"])


def plot_heatmaps(tables, title, path, vmax=0.1, row_labels=None, col_labels=None):
    """tables: list of (panel title, DataFrame rows x cols of 'minus greedy max cascade'), stacked vertically."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nr, nc = tables[0][1].shape
    fig, axes = plt.subplots(len(tables), 1, figsize=(0.95 * nc + 3.6, (0.36 * nr + 1.3) * len(tables) + 0.8),
                             squeeze=False, layout="constrained")
    for ax, (name, t) in zip(axes.flat, tables):
        im = ax.imshow(t.to_numpy(float), cmap=diverging_cmap(), vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(t.shape[1]))
        ax.set_xticklabels([(col_labels or {}).get(c, c) for c in t.columns], fontsize=8, color=INK)
        ax.set_yticks(range(t.shape[0]))
        ax.set_yticklabels([(row_labels or {}).get(r, r) for r in t.index], fontsize=8.5, color=INK)
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                v = t.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:+.3f}".replace("+0.", "+.").replace("-0.", "−."), ha="center",
                            va="center", fontsize=7, color=INK)
        ax.set_title(name, fontsize=10.5, loc="left", color=INK)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, pad=0.02)
    cb.set_label("mean match ratio minus greedy max cascade", color=MUTED, fontsize=8.5)
    cb.outline.set_visible(False)
    fig.suptitle(title, fontsize=11, x=0.01, ha="left", color=INK)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_methods(panels, labels, groups, path, ref="casc_t3"):
    """panels: list of (title, DataFrame graph x method of mean match ratio). One row per method:
    mean (dot) and 95% CI over graphs; footnote-free, the paired differences go in the README."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = list(labels)
    fig, axes = plt.subplots(1, len(panels), figsize=(7.4 * len(panels) + 1.2, 0.42 * len(methods) + 1.8),
                             sharex=True, squeeze=False)
    lo, hi = np.inf, -np.inf
    for ax, (name, m) in zip(axes.flat, panels):
        for y, meth in enumerate(reversed(methods)):
            if meth not in m:
                continue
            col = m[meth]
            mu, ci = col.mean(), 1.96 * col.std(ddof=1) / np.sqrt(col.notna().sum())
            d = m[meth] - m[ref]
            lo, hi = min(lo, mu - ci), max(hi, mu + ci)
            c = GROUP_COLORS[groups[meth]]
            ax.plot([mu - ci, mu + ci], [y, y], color=c, linewidth=2, solid_capstyle="round")
            ax.plot(mu, y, "o", markersize=7.5, color=c)
            txt = f"{mu:.3f}" if meth == ref else f"{mu:.3f}  ({d.mean():+.3f} ± {1.96 * d.std(ddof=1) / np.sqrt(d.notna().sum()):.3f})"
            ax.text(mu + ci, y, "  " + txt, va="center", fontsize=7.8, color=INK)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([labels[mm] for mm in reversed(methods)], fontsize=8.8, color=INK)
        ax.set_title(name, fontsize=11, loc="left", color=INK)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes.flat[0].set_xlim(lo - 0.01, hi + 0.115)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=GROUP_COLORS[gk], marker="o", linewidth=2, label=gl) for gk, gl in
               (("model", "Model-guided (new)"), ("current", "Model, current use"), ("heuristic", "Heuristic (no model)"))]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.text(0.01, 0.005, "Dot = mean match ratio over test graphs, line = 95% CI. In brackets: paired difference "
             "to greedy max cascade (± 95% CI).", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- report

SCREEN_ROWS = ["rf40", "rf66", "rf66+lin", "ridge", "shapf", "f1", "rf66*ridge", "rf66*shapf", "rf66*f1",
               "rf40*ridge", "f1top10%>rf66", "f1top10%>shapf"]
SCREEN_COLS = ["R20", "R100", "degp", "top3n", "pert_deg", "heur", "pert_casc", "grasp", "casc_nbhd", "all"]
SEARCH_ROWS = ["hc_casc", "hc_casc_any", "hc_deg", "lookahead", "rollout", "cem", "vv"]
VALIDATOR_LABELS = {"rf40": "RF-40 (comparison model)", "rf66": "RF-66", "rf66+lin": "RF-66 + linear tail",
                    "ridge": "Ridge (44 seed features)", "shapf": "SHAP-weighted f", "f1": "Cascade alone (no model)",
                    "rf66*ridge": "Vote: RF-66 + ridge", "rf66*shapf": "Vote: RF-66 + SHAP-f",
                    "rf66*f1": "Vote: RF-66 + cascade", "rf40*ridge": "Vote: RF-40 + ridge",
                    "f1top10%>rf66": "Top 10% cascade, then RF-66", "f1top10%>shapf": "Top 10% cascade, then SHAP-f"}
POOL_LABELS = {"R20": "20 random\n(current)", "R100": "100\nrandom", "degp": "120 degree-\nweighted",
               "top3n": "60 subsets\nof top-3k\ndegree", "pert_deg": "60 tweaks\nof highest\ndegree",
               "heur": "16\nheuristic\nsets", "pert_casc": "60 tweaks\nof max\ncascade",
               "grasp": "140 random-\nized greedy\ncascade", "casc_nbhd": "cascade\nneighbour-\nhood (207)",
               "all": "everything\n(556)"}
SEARCH_LABELS = {"hc_casc": "Hill climb from max cascade\n(swaps with top-degree)",
                 "hc_casc_any": "Hill climb from max cascade\n(swaps with any vertex)",
                 "hc_deg": "Hill climb from highest degree", "lookahead": "Greedy cascade, model breaks\nnear-ties (lookahead)",
                 "rollout": "Rollout greedy\n(model scores random completions)",
                 "cem": "Cross-entropy search", "vv": "Vertex values from\nmodel-scored random sets"}


def dev_screen_table(case):
    """validator x pool: mean (pick - greedy max cascade) on DEV; ensembles / two-stage ranked within the pool."""
    s = pd.read_pickle(os.path.join(DATA_DIR, f"model_seeding_dev_scores_{case}.pkl"))
    base = s[s.family == "casc_t3"].set_index("graph")["match_ratio"]
    out = pd.DataFrame(index=SCREEN_ROWS, columns=SCREEN_COLS, dtype=float)
    for p in SCREEN_COLS:
        d = s[POOLS[p](s)]
        rk = lambda c: d.groupby("graph")[f"score_{c}"].rank(pct=True).to_numpy()
        for v in SCREEN_ROWS:
            if "*" in v:
                sc = sum(rk(c) for c in v.split("*"))
                dd = d
            elif v.startswith("f1top10%>"):
                keep = (d.groupby("graph")["score_f1"].rank(ascending=False, pct=True) <= 0.10).to_numpy()
                dd, sc = d[keep], d[f"score_{v.split('>')[1]}"].to_numpy()[keep]
            else:
                dd, sc = d, d[f"score_{v}"].to_numpy()
            out.loc[v, p] = paired(pick_mr(dd, sc), base)[0]
    return out


def dev_search_table(case):
    df = pd.read_pickle(search_path(case))
    m = df.groupby(["graph", "method"]).match_ratio.mean().unstack()
    d = m.sub(m["casc_t3"], axis=0).mean()
    out = pd.DataFrame(index=SEARCH_ROWS, columns=SEARCH_VALIDATORS, dtype=float)
    for meth in SEARCH_ROWS:
        for v in SEARCH_VALIDATORS:
            out.loc[meth, v] = d.get(f"{meth}:{v}", np.nan)
    return out


def stage_report():
    os.makedirs(OUT_DIR, exist_ok=True)
    tabs = [(f"{c} (DEV, 60 graphs)", dev_screen_table(c)) for c in CASES]
    for (name, t), c in zip(tabs, CASES):
        t.round(4).to_csv(os.path.join(OUT_DIR, f"dev_screen_table_{c}.csv"))
    plot_heatmaps(tabs, "Model picks one set from a candidate pool: match ratio minus greedy max cascade "
                  "(blue = better, orange = worse)", os.path.join(OUT_DIR, "dev_screen_heatmap.png"),
                  row_labels=VALIDATOR_LABELS, col_labels=POOL_LABELS)
    if all(os.path.exists(search_path(c)) for c in CASES):
        tabs = [(f"{c} (DEV, 60 graphs, 2 runs per set)", dev_search_table(c)) for c in CASES]
        for (name, t), c in zip(tabs, CASES):
            t.round(4).to_csv(os.path.join(OUT_DIR, f"dev_search_table_{c}.csv"))
        plot_heatmaps(tabs, "Model builds the set by search: match ratio minus greedy max cascade "
                      "(blue = better, orange = worse)", os.path.join(OUT_DIR, "dev_search_heatmap.png"),
                      row_labels=SEARCH_LABELS,
                      col_labels={"rf40": "RF-40\n(comparison model)", "rf66": "RF-66", "ridge": "Ridge",
                                  "shapf": "SHAP-\nweighted f"})
    test_paths = {c: os.path.join(DATA_DIR, f"model_seeding_test_{c}.pkl") for c in CASES}
    if any(os.path.exists(p) for p in test_paths.values()):
        panels, rows = [], []
        for c, p in test_paths.items():
            if not os.path.exists(p):
                continue
            m = pd.read_pickle(p).groupby(["graph", "method"]).match_ratio.mean().unstack()
            panels.append((f"{c} ({CASES[c][1]} seeds), {len(m)} test graphs", m))
            for meth in m.columns:
                for ref in ("casc_t3", "deg_top"):
                    d = m[meth] - m[ref]
                    rows.append({"dataset": c, "method": meth, "ref": ref, "mr": m[meth].mean(),
                                 "diff": d.mean(), "ci": 1.96 * d.std(ddof=1) / np.sqrt(len(d)),
                                 "win_share": float((d > 0).mean()), "tie_share": float((d == 0).mean())})
        pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT_DIR, "test_summary.csv"), index=False)
        plot_methods(panels, TEST_LABELS, TEST_GROUPS, os.path.join(OUT_DIR, "test_methods.png"))
    forest_paths = {c: os.path.join(DATA_DIR, f"model_seeding_test_forest_{c}.pkl") for c in CASES}
    if all(os.path.exists(p) for p in list(forest_paths.values()) + list(test_paths.values())):
        panels, rows = [], []
        for c in CASES:
            df = pd.concat([pd.read_pickle(test_paths[c]), pd.read_pickle(forest_paths[c])])
            m = df.groupby(["graph", "method"]).match_ratio.mean().unstack()[list(FOREST_TEST_LABELS)]
            panels.append((f"{c} ({CASES[c][1]} seeds), {len(m)} test graphs", m))
            for meth in m.columns:
                for ref in ("casc_t3", "deg_top", "rf40_pick20"):
                    d = m[meth] - m[ref]
                    rows.append({"dataset": c, "method": meth, "ref": ref, "mr": m[meth].mean(), "diff": d.mean(),
                                 "ci": 1.96 * d.std(ddof=1) / np.sqrt(len(d)), "win_share": float((d > 0).mean())})
        pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT_DIR, "test_summary_forest.csv"), index=False)
        plot_methods(panels, FOREST_TEST_LABELS, FOREST_TEST_GROUPS, os.path.join(OUT_DIR, "test_methods_forest.png"))
    print("report written to", OUT_DIR)


TEST_LABELS = {
    "random": "Random set (average of 20)",
    "rf40_pick20": "RF picks best of 20 random (current)",
    "betweenness": "Highest betweenness",
    "deg_top": "Highest degree",
    "casc_t3": "Greedy max cascade (3 steps)",
    "casc_t5": "Greedy max cascade (5 steps)",
    "hc_deg_ridge": "Hill climb from highest degree (ridge)",
    "vote_heur": "RF-66 + ridge vote among 16 heuristic sets",
    "vote_nbhd": "RF-66 + SHAP-f vote among 207 cascade-like sets",
    "lookahead_ridge": "Greedy cascade + ridge lookahead",
}
TEST_GROUPS = {"random": "heuristic", "rf40_pick20": "current", "betweenness": "heuristic", "deg_top": "heuristic",
               "casc_t3": "heuristic", "casc_t5": "heuristic", "hc_deg_ridge": "model", "vote_heur": "model",
               "vote_nbhd": "model", "lookahead_ridge": "model"}
FOREST_TEST_LABELS = {
    "random": "Random set (average of 20)",
    "rf40_pick20": "Forest picks best of 20 random (current)",
    "betweenness": "Highest betweenness",
    "deg_top": "Highest degree",
    "casc_t3": "Greedy max cascade (3 steps)",
    "casc_t5": "Greedy max cascade (5 steps)",
    "hc_deg_rf40": "Hill climb from highest degree (forest)",
    "pick_heur_rf40": "Forest picks among 16 heuristic sets",
    "lookahead_rf40": "Greedy cascade + forest lookahead",
}
FOREST_TEST_GROUPS = {k: ("current" if k == "rf40_pick20" else "model" if k.endswith("rf40") else "heuristic")
                      for k in FOREST_TEST_LABELS}


if __name__ == "__main__":
    {"dev": stage_dev, "screen": stage_screen, "search": stage_search, "test": stage_test, "test_forest": stage_test_forest,
     "report": stage_report}[sys.argv[1]](*sys.argv[2:])
