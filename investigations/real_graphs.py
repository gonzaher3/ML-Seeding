"""
Seed selection on real graph pairs (Fishkind et al., "Seeded graph matching", Pattern Recognition 87, 2019):
C. elegans chemical vs gap-junction synapses, Enron emails week 130 vs 131, Wikipedia English vs French.
Percolation only. Forests are transferred unchanged from the synthetic families (forest_tuning T1, trained on PAPER /
Chung-Lu); nothing is fit on the real pairs. Design: outputs/labelled_outputs/final_push/DESIGN.md, Part 2.

Data: data-5-6.mat from the Phantom Alignment Strength paper's site (URL below), kept out of git in data/real/.
Each graph is symmetrized and binarized; vertices isolated in either graph are dropped; G2 is shuffled.

Matcher size: ExpandWhenStuck stores its -n*n mask in int16, which wraps (positive for n = 184, 253, 1323).
real_percolation pads both graphs with isolated dummy vertices to a size whose wrapped mask is <= MASK_MAX and scores
only the real vertices. Dummies never get marks, so the matcher's candidates and RNG draws are unchanged.

Stages (python -m investigations.real_graphs <stage>):
  fetch     download the zip, keep only data-5-6.mat, record its SHA-256
  describe  pairs.csv: sizes, degrees, edge correlation (descriptive, uses the truth), padding
  check     padding equivalence, seconds per run, Wikipedia method timings, dense vs sparse cascade
  sweep     seed-count sweep per pair (random sets) -> proposed seed count
  test      all methods at the confirmed seed counts (SEED_COUNTS below)
  report    figure + tables
"""
import functools
import hashlib
import io
import os
import sys
import time

import numpy as np
import pandas as pd

from config import BASE_SEED
from Experiments import run_parallel, get_worker_model
from ExpandWhenStuck import graph_match_percolation
from investigations import forest_tuning as FT
from investigations import model_seeding as M

URL = "https://www.cs.jhu.edu/~fparker9/phantom-alignment-strength/results/data-5-6.zip"
REAL_DIR = os.path.join("data", "real")
MAT = os.path.join(REAL_DIR, "data-5-6.mat")
OUT_DIR = os.path.join("outputs", "labelled_outputs", "real_graphs")
WRITEUP_DIR = os.path.join("outputs", "labelled_outputs", "final_writeup", "figures")
PAIRS = {"C. elegans": ("A_elegans_chem", "A_elegans_gap"),
         "Enron": ("A_enron_week130", "A_enron_week131"),
         "Wikipedia": ("A_wiki_english", "A_wiki_french")}
REAL_BASE_SEED = BASE_SEED + 7
MASK_MAX = -30000                 # padded size must store the -n*n mask at or below this
SEED_COUNTS = {"C. elegans": 63, "Enron": 3, "Wikipedia": 270}   # sweep rule, confirmed by the user 2026-12-22
FORESTS = ["PAPER", "Chung-Lu"]   # transfer forests (forest_tuning T1, percolation labels)


def tag(name):
    return name.replace(". ", "").replace(" ", "")


def pair_seed(name):
    return int(np.random.SeedSequence([REAL_BASE_SEED, M.stable_id(name)]).generate_state(1)[0])


# ---------------------------------------------------------------- data

def stage_fetch():
    import urllib.request
    import zipfile
    if os.path.exists(MAT):
        print(f"{MAT} exists, sha256 {sha256(open(MAT, 'rb').read())}")
        return
    os.makedirs(REAL_DIR, exist_ok=True)
    data = urllib.request.urlopen(URL, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        raw = z.read("data-5-6.mat")
    with open(MAT, "wb") as fh:
        fh.write(raw)
    with open(os.path.join(REAL_DIR, "SOURCE.txt"), "w") as fh:
        fh.write(f"Downloaded {time.strftime('%Y-%m-%d')} from {URL}\n"
                 f"zip sha256 {sha256(data)}\ndata-5-6.mat sha256 {sha256(raw)} ({len(raw)} bytes)\n\n"
                 "Graph pairs of Fishkind et al., Seeded graph matching, Pattern Recognition 87 (2019) 203-215,\n"
                 "as used in Fishkind, Parker, Sawczuk, Meng, Bridgeford, Athreya, Priebe, Lyzinski, The phantom\n"
                 "alignment strength conjecture (arXiv 2103.00624); code github.com/flixpar/phantom-alignment-strength.\n"
                 "C. elegans: Varshney et al., Structural properties of the Caenorhabditis elegans neuronal network,\n"
                 "PLoS Comput. Biol. 7(2) (2011). Enron: Priebe et al., Scan statistics on Enron graphs,\n"
                 "Comput. Math. Organ. Theory 11(3) (2005) 229-247.\n")
    print(f"saved {MAT}: sha256 {sha256(raw)}")


def sha256(b):
    return hashlib.sha256(b).hexdigest()


@functools.lru_cache(maxsize=None)
def raw_graphs():
    """All graphs in the .mat file, symmetrized, binarized, no self-loops (as the Phantom code loads them)."""
    import scipy.io as sio
    out = {}
    for k, v in sio.loadmat(MAT).items():
        if k.startswith("__"):
            continue
        A = v.toarray() if hasattr(v, "toarray") else np.asarray(v)
        A = ((A + A.T) > 0).astype(int)
        np.fill_diagonal(A, 0)
        out[k] = A
    return out


def load_pair(name):
    """(G1, G2 shuffled, true permutation, kept mask): vertices isolated in either graph dropped."""
    a, b = PAIRS[name]
    A, B = raw_graphs()[a], raw_graphs()[b]
    keep = (A.sum(1) > 0) & (B.sum(1) > 0)
    A, B = A[np.ix_(keep, keep)], B[np.ix_(keep, keep)]
    p = np.random.RandomState(pair_seed(name)).permutation(len(A))
    return A, B[p][:, p], np.argsort(p), keep


# ---------------------------------------------------------------- matcher with padding

def int16_mask(n):
    """Value ExpandWhenStuck stores for its -n*n mask (int16 wraps)."""
    return int(np.array(-n * n, dtype=np.int64).astype(np.int16))


def padded_size(n):
    m = n
    while int16_mask(m) > MASK_MAX:
        m += 1
    return m


def pad(A, m):
    P = np.zeros((m, m), dtype=A.dtype)
    P[:len(A), :len(A)] = A
    return P


def real_percolation(P1, P2, n, seeds_pairs):
    """Unmodified matcher on padded graphs; returns the permutation of the n real vertices (-1 = unmatched)."""
    perm = graph_match_percolation(P1, P2, seeds_pairs)[:n]
    assert (perm < n).all(), "real vertex matched to a dummy"
    return perm


@functools.lru_cache(maxsize=None)
def context(name, sparse=False):
    """Per-pair graph dict (model_seeding.graph_dict) + padded matrices; cached per process."""
    G1, G2, perm, _ = load_pair(name)
    g = M.graph_dict(G1, G2, perm, pair_seed(name))
    n = len(perm)
    g["n"], g["m"] = n, padded_size(n)
    g["P1"], g["P2"] = pad(G1, g["m"]), pad(G2, g["m"])
    if sparse:
        from scipy.sparse import csr_matrix
        g["Af"] = csr_matrix(g["Af"])
    return g


def match(g, seeds, rng_seed):
    """Match ratio over the real vertices, plus whether any G2 vertex was matched twice."""
    np.random.seed(rng_seed)
    s = np.asarray(seeds, dtype=int)
    perm = real_percolation(g["P1"], g["P2"], g["n"], np.column_stack((s, g["perm"][s])))
    hit = perm[perm >= 0]
    return float(np.mean(perm == g["perm"])), len(hit) != len(np.unique(hit))


def run_mr(g, s, r):
    return match(g, s, FT.set_run_seed(g, s, r))[0]


# ---------------------------------------------------------------- describe

def stage_describe():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for name, (a, b) in PAIRS.items():
        G1, G2, perm, keep = load_pair(name)
        B = G2[np.ix_(perm, perm)]          # G2 back in G1's vertex order
        iu = np.triu_indices(len(G1), 1)
        x, y = G1[iu], B[iu]
        d1, d2 = G1.sum(1), G2.sum(1)
        import networkx as nx
        rows.append({"pair": name, "G1": a, "G2": b, "n_raw": len(keep), "n": len(G1),
                     "edges_G1": int(x.sum()), "edges_G2": int(y.sum()), "shared_edges": int((x * y).sum()),
                     "shared_share_G1": (x * y).sum() / x.sum(), "shared_share_G2": (x * y).sum() / y.sum(),
                     "edge_correlation": float(np.corrcoef(x, y)[0, 1]),
                     "mean_deg_G1": d1.mean(), "max_deg_G1": int(d1.max()), "mean_deg_G2": d2.mean(),
                     "max_deg_G2": int(d2.max()), "isolated_G1": int((d1 == 0).sum()), "isolated_G2": int((d2 == 0).sum()),
                     "clustering_G1": nx.average_clustering(nx.from_numpy_array(G1)),
                     "int16_mask_n": int16_mask(len(G1)), "padded_n": padded_size(len(G1)),
                     "int16_mask_padded": int16_mask(padded_size(len(G1)))})
    df = pd.DataFrame(rows).set_index("pair")
    df.round(4).to_csv(os.path.join(OUT_DIR, "pairs.csv"))
    print(df.T.round(3).to_string())


# ---------------------------------------------------------------- check

PROVISIONAL_K = {"C. elegans": 25, "Enron": 10, "Wikipedia": 150}


def stage_check():
    from utils.Graphs import gen_PAPER_graphs
    # 1. padding changes nothing: padded vs unpadded, same RNG seed, 30 random sets
    cases = [("PAPER (n = 400)", M.load_graph(gen_PAPER_graphs, M.graph_jobs("PAPER", 1, FT.TEST_BASE_SEED)[0]["graph_seed"]), 12),
             ("Enron (n = 145)", context("Enron"), 10)]
    for label, g, k in cases:
        G1, G2, perm = g["G1"], g["G2"], g["perm"]
        n, m = len(perm), padded_size(len(perm))
        P1, P2 = pad(G1, m), pad(G2, m)
        same = 0
        for i in range(30):
            s = M.rng_for(g["seed"], f"padcheck:{i}").choice(n, k, replace=False)
            pairs = np.column_stack((s, perm[s]))
            np.random.seed(i)
            a = graph_match_percolation(G1, G2, pairs)
            np.random.seed(i)
            b = real_percolation(P1, P2, n, pairs)
            same += int(np.array_equal(a, b))
        print(f"[padding] {label}: padded to {m} (mask {int16_mask(n)} -> {int16_mask(m)}): "
              f"identical permutation on {same} / 30 seed sets", flush=True)
    # 2. seconds per matcher run, and duplicate-match check, at provisional seed counts
    for name, k in PROVISIONAL_K.items():
        g = context(name)
        t0, out = time.time(), []
        for i in range(5):
            s = M.rng_for(g["seed"], f"timecheck:{i}").choice(g["n"], k, replace=False)
            out.append(match(g, s, i))
        print(f"[run] {name} n = {g['n']} (padded {g['m']}), k = {k}: {(time.time() - t0) / 5:.2f} s per run, "
              f"match ratios {[round(o[0], 3) for o in out]}, duplicate G2 matches in {sum(o[1] for o in out)} / 5",
              flush=True)
    # 3. dense vs sparse cascade: identical greedy max cascade sets, and timing
    for name, k in PROVISIONAL_K.items():
        gd, gs = context(name), context(name, sparse=True)
        n = gd["n"]
        times = {}
        for lab, g in (("dense", gd), ("sparse", gs)):
            ch = np.zeros(n, bool)
            ch[M.top_k(g["deg"], k // 2, g["deg"])] = True
            t0 = time.time()
            sc = M.cascade_scores(g["Af"], ch, 3)
            times[lab] = (time.time() - t0, sc)
        same_sc = np.array_equal(times["dense"][1], times["sparse"][1])
        line = (f"[cascade] {name}: one cascade_scores call dense {times['dense'][0]:.2f} s, sparse "
                f"{times['sparse'][0]:.2f} s, identical {same_sc}")
        if name != "Wikipedia":
            sd = M.greedy(lambda c: M.cascade_scores(gd["Af"], c, 3), n, k, gd["deg"])
            ss = M.greedy(lambda c: M.cascade_scores(gs["Af"], c, 3), n, k, gs["deg"])
            line += f"; greedy max cascade sets identical {np.array_equal(sd, ss)}"
        t_call = min(times["dense"][0], times["sparse"][0])
        line += (f"; lookahead ~ {4 * k * (k + 1) / 2 * t_call / 3600:.1f} h, greedy cascade ~ "
                 f"{k * t_call / 60:.1f} min (faster version)")
        print(line, flush=True)
    # 4. Wikipedia method timings at the provisional count (1 core)
    name, k = "Wikipedia", PROVISIONAL_K["Wikipedia"]
    g = context(name, sparse=True)
    t0 = time.time()
    heur = M.heuristic_sets(g, k)
    print(f"[wiki] 16 heuristic sets: {(time.time() - t0) / 60:.1f} min", flush=True)
    forest = FT.fit_forests("PAPER", {"T1": FT.SEARCH_SETTINGS["s1"]["T1"]})[("PAPER", "T1")]
    rand = [M.rng_for(g["seed"], f"rand:{i}").choice(g["n"], k, replace=False) for i in range(20)]
    R = pd.DataFrame([M.set_features(g, s) for s in rand]).fillna(FT.FILL)
    score = FT.forest_scorer(g, forest, R)
    t0 = time.time()
    score(rand)
    t40 = (time.time() - t0) * 2
    print(f"[wiki] scoring 40 candidate sets: {t40:.1f} s -> hill climb (~10-25 rounds) ~ "
          f"{10 * t40 / 60:.0f}-{25 * t40 / 60:.0f} min", flush=True)
    t0 = time.time()
    hc = M.hill_climb(score, M.rng_for(g["seed"], "hc_check"), heur["deg_top"], M.top_k(g["deg"], 4 * k, g["deg"]))
    print(f"[wiki] one hill climb: {(time.time() - t0) / 60:.1f} min, kept {len(set(hc) & set(heur['deg_top']))} "
          f"of {k} highest-degree seeds", flush=True)


# ---------------------------------------------------------------- seed-count sweep

SWEEP_COUNTS = {"C. elegans": [5, 10, 15, 20, 25, 30, 40, 50, 63],     # up to n/4
                "Enron": [3, 5, 8, 10, 12, 15, 20, 25, 30, 36],
                "Wikipedia": [25, 50, 100, 150, 200, 250, 330]}
SWEEP_SETS, FINE_SETS, CHUNK = 100, 300, 10


def sweep_job(job):
    g = context(job["pair"])
    k, rows = job["k"], []
    for i in job["sets"]:
        s = M.rng_for(g["seed"], f"{job['stage']}:{k}:{i}").choice(g["n"], k, replace=False)
        mr, dup = match(g, s, FT.set_run_seed(g, s, 0))
        rows.append({"pair": job["pair"], "stage": job["stage"], "k": k, "set": i, "match_ratio": mr, "dup": dup})
    return job["index"], rows


def run_sweep(pair, counts, n_sets, stage):
    jobs = [{"pair": pair, "k": k, "stage": stage, "sets": list(range(c, min(c + CHUNK, n_sets)))}
            for k in counts for c in range(0, n_sets, CHUNK)]
    for i, j in enumerate(jobs):
        j["index"] = i
    res = run_parallel(jobs, sweep_job, n_procs=M.N_PROCS, label=f"{pair} {stage} sweep")
    return pd.DataFrame([r for rows in res for r in rows])


def sweep_stats(df):
    g = df.groupby("k").match_ratio
    return pd.DataFrame({"mean": g.mean(), "sd": g.std(), "n": g.count(), "ci": 1.96 * g.std() / np.sqrt(g.count())})


def choose_k(pair, coarse):
    """Fine counts around the coarse 0.5 crossing, or None + fallback k (largest SD) if 0.5 is not reached."""
    st = sweep_stats(coarse)
    ks, mu = st.index.to_numpy(), st["mean"].to_numpy()
    if not (mu >= 0.5).any():
        return None, int(st["sd"].idxmax())
    i = int(np.argmax(mu >= 0.5))
    lo, hi = (2, ks[0]) if i == 0 else (ks[i - 1], ks[i])
    return sorted({int(round(x)) for x in np.linspace(lo, hi, 5)}), None


def stage_sweep(*pairs):
    os.makedirs(OUT_DIR, exist_ok=True)
    choice = {}
    for pair in pairs or PAIRS:
        path = os.path.join(OUT_DIR, f"sweep_{tag(pair)}.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
        else:
            t0 = time.time()
            df = run_sweep(pair, SWEEP_COUNTS[pair], SWEEP_SETS, "coarse")
            fine, fallback = choose_k(pair, df)
            if fine:
                df = pd.concat([df, run_sweep(pair, fine, FINE_SETS, "fine")], ignore_index=True)
            df.to_csv(path, index=False)
            print(f"[{pair}] sweep done in {(time.time() - t0) / 60:.1f} min", flush=True)
        fine, fallback = choose_k(pair, df[df.stage == "coarse"])
        if fine:
            st = sweep_stats(df[df.stage == "fine"])
            k, rule = int((st["mean"] - 0.5).abs().idxmin()), "closest to 0.5"
        else:
            k, rule = fallback, "fallback: largest SD (0.5 not reached by n/4)"
        choice[pair] = {"k": k, "rule": rule}
        print(f"\n[{pair}] coarse:\n{sweep_stats(df[df.stage == 'coarse']).round(3).to_string()}")
        if fine:
            print(f"fine:\n{sweep_stats(df[df.stage == 'fine']).round(3).to_string()}")
        print(f"-> proposed k = {k} ({rule}); duplicate G2 matches in {int(df.dup.sum())} of {len(df)} runs", flush=True)
    import json
    path = os.path.join(OUT_DIR, "sweep_choice.json")
    if os.path.exists(path):   # keep the other pairs' choices
        choice = {**json.load(open(path)), **choice}
    with open(path, "w") as fh:
        json.dump(choice, fh, indent=1)
    plot_sweep(choice)


# ---------------------------------------------------------------- test (all methods at the confirmed seed counts)

B, RUNS_DET, RUNS_REP, N_REF, REF_CHUNK = 20, 20, 5, 500, 25
USE_SPARSE = {"Wikipedia": True}   # check: identical cascade scores, 0.06 vs 0.11 s per call
SKIP = {("Wikipedia", "lookahead")}   # ~2.6 h per run at k = 270 (> 2 h limit); user chose to drop it 2026-12-22
METHOD_LABELS = {"random_ref": "Random set (500 random sets)", "betweenness": "Highest betweenness",
                 "deg_top": "Highest degree", "casc_t3": "Greedy max cascade"}
STRAT_LABELS = {"pick20": "Forest picks best of 20 random sets", "pick_heur": "Forest picks among 16 heuristic sets",
                "lookahead": "Greedy cascade + forest lookahead", "hc_deg": "Hill climb from highest degree (forest)"}
for _f in FORESTS:
    for _s, _l in STRAT_LABELS.items():
        METHOD_LABELS[f"{_s}:{_f}"] = f"{_l}, {_f}-trained"


def heur_path(pair, k):
    return os.path.join(M.DATA_DIR, f"real_graphs_heur_{tag(pair)}_k{k}.pkl")


@functools.lru_cache(maxsize=None)
def heur_sets(pair, k):
    return pd.read_pickle(heur_path(pair, k))


@functools.lru_cache(maxsize=None)
def scorer(pair, k, forest):
    """Transfer forest's score function on this pair (R = 20 random sets; T1 does not normalise by them)."""
    g = context(pair, USE_SPARSE.get(pair, False))
    rand = [M.rng_for(g["seed"], f"rand:{i}").choice(g["n"], k, replace=False) for i in range(20)]
    R = pd.DataFrame([M.set_features(g, s) for s in rand]).fillna(FT.FILL)
    return FT.forest_scorer(g, get_worker_model()[(forest, "T1")], R)


def build_unit(pair, k, unit):
    """(method name, repeat index, list of seed sets, runs per set) for one test unit."""
    g, heur = context(pair, USE_SPARSE.get(pair, False)), heur_sets(pair, k)
    kind = unit[0]
    if kind == "ref":
        sets = [M.rng_for(g["seed"], f"ref:{i}").choice(g["n"], k, replace=False)
                for i in range(unit[1] * REF_CHUNK, (unit[1] + 1) * REF_CHUNK)]
        return "random_ref", unit[1], sets, 1
    if kind == "heur":
        return unit[1], 0, [heur[unit[1]]], RUNS_DET
    forest = unit[1]
    score = scorer(pair, k, forest)
    if kind == "pick_heur":
        cands = list(heur.values())
        return f"pick_heur:{forest}", 0, [cands[int(np.argmax(score(cands)))]], RUNS_DET
    if kind == "lookahead":
        return f"lookahead:{forest}", 0, [M.lookahead_cascade(score, g, k)], RUNS_DET
    b = unit[2]
    if kind == "pick20":   # same 20-set pool for both forests at the same b
        pool = [M.rng_for(g["seed"], f"pool:{b}:{i}").choice(g["n"], k, replace=False) for i in range(20)]
        return f"pick20:{forest}", b, [pool[int(np.argmax(score(pool)))]], RUNS_REP
    if kind == "hc_deg":
        s = M.hill_climb(score, M.rng_for(g["seed"], f"hc_deg:{forest}:{b}"), heur["deg_top"],
                         M.top_k(g["deg"], 4 * k, g["deg"]))
        return f"hc_deg:{forest}", b, [s], RUNS_REP
    raise ValueError(unit)


def test_job(job):
    pair, k = job["pair"], job["k"]
    t0 = time.time()
    method, rep, sets, runs = build_unit(pair, k, job["unit"])
    t_build = time.time() - t0
    g = context(pair, USE_SPARSE.get(pair, False))
    rows = []
    for j, s in enumerate(sets):
        s = np.asarray(s, int)
        assert len(set(s.tolist())) == k, method
        for r in range(runs):
            mr, dup = match(g, s, FT.set_run_seed(g, s, r))
            rows.append({"pair": pair, "k": k, "method": method, "rep": rep * len(sets) + j, "run": r,
                         "seeds": FT.set_key(s), "match_ratio": mr, "dup": dup, "build_s": t_build})
    return job["index"], rows


def test_units(pair):
    units = []
    for f in FORESTS:   # slow units first (imap hands out jobs in order)
        units += [(s, f) for s in ("lookahead",) if (pair, s) not in SKIP]
        units += [("hc_deg", f, b) for b in range(B)] if (pair, "hc_deg") not in SKIP else []
    units += [("heur", m) for m in ("casc_t3", "deg_top", "betweenness")]
    units += [("pick_heur", f) for f in FORESTS]
    units += [("pick20", f, b) for f in FORESTS for b in range(B)]
    units += [("ref", c) for c in range(N_REF // REF_CHUNK)]
    return units


def test_path(pair):
    return os.path.join(M.DATA_DIR, f"real_graphs_test_{tag(pair)}.pkl")


def stage_test(*pairs):
    todo = [p for p in pairs or PAIRS if not os.path.exists(test_path(p))]
    for pair in set(pairs or PAIRS) - set(todo):
        print(f"[{pair}] exists: {test_path(pair)}")
    if not todo:
        return
    models = FT.fit_forests("PAPER", {"T1": FT.SEARCH_SETTINGS["s1"]["T1"]})
    models.update(FT.fit_forests("Chung-Lu", {"T1": FT.SEARCH_SETTINGS["s1"]["T1"]}))   # keys (case, "T1")
    for pair in todo:
        k = SEED_COUNTS[pair]
        t0 = time.time()
        if not os.path.exists(heur_path(pair, k)):
            pd.to_pickle(M.heuristic_sets(context(pair, USE_SPARSE.get(pair, False)), k), heur_path(pair, k))
            print(f"[{pair}] 16 heuristic sets at k = {k}: {(time.time() - t0) / 60:.1f} min", flush=True)
        jobs = [{"index": i, "pair": pair, "k": k, "unit": u} for i, u in enumerate(test_units(pair))]
        res = run_parallel(jobs, test_job, model=models, n_procs=M.N_PROCS, label=f"{pair} test units")
        df = pd.DataFrame([r for rows in res for r in rows])
        df.to_pickle(test_path(pair))
        print(f"[{pair}] k = {k}: {len(df)} matcher runs in {(time.time() - t0) / 60:.1f} min; duplicate G2 matches "
              f"in {int(df.dup.sum())}", flush=True)
        print(summarize(df).round(3).to_string(), flush=True)


# ---------------------------------------------------------------- report

def set_table(df):
    """Each distinct seed set's runs, pooled over methods: runs are seeded by the set, so run r of a set is the
    same whichever method returned it (checked), and a set is scored on all its runs."""
    return df.drop_duplicates(["seeds", "run"]).groupby("seeds").match_ratio.agg(["mean", "var", "count"])


def method_stats(d, sets):
    """Mean and SE of one method. Repeats count equally; a set returned by several repeats counts its matcher
    luck once."""
    reps = d.groupby("rep").seeds.first()
    w = reps.value_counts() / len(reps)                      # share of repeats per distinct set
    s = sets.loc[w.index]
    noise = s["var"].fillna(0) / s["count"]                  # matcher-luck variance of each set's mean
    mu = (w * s["mean"]).sum()
    between = max((w * (s["mean"] - mu) ** 2).sum() - (w * noise).sum(), 0)   # method randomness
    return pd.Series({"mean": mu, "se": np.sqrt(between / len(reps) + (w ** 2 * noise).sum()),
                      "repeats": len(reps), "runs_used": int(s["count"].sum())})


def summarize(df):
    """Per method: mean, 95% CI, difference to greedy max cascade, percentile among the random sets."""
    sets = set_table(df)
    st = df.groupby("method")[["rep", "seeds"]].apply(lambda d: method_stats(d, sets))
    st["ci"] = 1.96 * st["se"]
    c = st.loc["casc_t3"]
    st["vs_casc"] = st["mean"] - c["mean"]
    st["vs_casc_ci"] = 1.96 * np.sqrt(st["se"] ** 2 + c["se"] ** 2)
    st.loc["casc_t3", "vs_casc_ci"] = 0.0
    ref = df[df.method == "random_ref"].match_ratio.to_numpy()
    st["pct_of_random_below"] = [(ref < v).mean() for v in st["mean"]]
    st["distinct_sets"] = df.groupby("method").seeds.nunique()
    return st.reindex([m for m in METHOD_LABELS if m in st.index])


def stage_report():
    import json
    os.makedirs(OUT_DIR, exist_ok=True)
    tabs = {}
    for pair in PAIRS:
        if os.path.exists(test_path(pair)):
            df = pd.read_pickle(test_path(pair))
            tabs[pair] = (df, summarize(df))
    out = pd.concat({p: t for p, (_, t) in tabs.items()}, names=["pair", "method"])
    out.round(4).to_csv(os.path.join(OUT_DIR, "real_graphs_summary.csv"))
    print(out.round(3).to_string())
    plot_methods(tabs, os.path.join(OUT_DIR, "real_graphs_methods.png"))
    for pair in tabs:   # one figure per pair as well
        plot_methods({pair: tabs[pair]}, os.path.join(OUT_DIR, f"real_graphs_methods_{tag(pair)}.png"))
    choice = json.load(open(os.path.join(OUT_DIR, "sweep_choice.json")))
    plot_sweep(choice)
    import shutil
    copies = [("real_graphs_methods.png", "fig13_real_graphs.png"),
              ("seed_sweep.png", "fig13a_real_graph_seed_sweep.png")]
    copies += [(f"real_graphs_methods_{tag(p)}.png", f"fig13_real_graphs_{tag(p)}.png") for p in tabs]
    for src, dst in copies:
        shutil.copyfile(os.path.join(OUT_DIR, src), os.path.join(WRITEUP_DIR, dst))
    print("report written to", OUT_DIR)


INK, MUTED, GRID, AXIS = FT.INK, FT.MUTED, FT.GRID, FT.AXIS
COLORS = {"heuristic": "#9a9a9a", "PAPER": "#257de0", "Chung-Lu": "#f47230"}   # project colours (validated pair)


def method_group(m):
    return m.split(":")[1] if ":" in m else "heuristic"


def plot_methods(tabs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import textwrap
    skipped = lambda p, m: (p, m.split(":")[0]) in SKIP
    methods = [m for m in METHOD_LABELS if any(m in t.index or skipped(p, m) for p, (_, t) in tabs.items())]
    n, single = len(methods), len(tabs) == 1
    fig, axes = plt.subplots(1, len(tabs), figsize=(6.4 * len(tabs) + 3.6 * single + 3.2 * (not single),
                                                     0.42 * n + 2.4 + 0.5 * single), sharey=True, squeeze=False)
    for ax, (pair, (df, st)) in zip(axes.flat, tabs.items()):
        ref = df[df.method == "random_ref"].match_ratio
        ax.axvspan(ref.quantile(0.1), ref.quantile(0.9), color="#efefef", lw=0, zorder=0)
        ax.axvline(st.loc["casc_t3", "mean"], color=AXIS, lw=0.9, zorder=0)
        lo, hi = ref.quantile(0.1), ref.quantile(0.9)
        for i, m in enumerate(methods):
            y = n - 1 - i
            if m not in st.index:
                if skipped(pair, m):
                    ax.text(0.01, y, "not run (too slow at this seed count)", transform=ax.get_yaxis_transform(),
                            va="center", fontsize=7.6, color=MUTED, style="italic")
                continue
            mu, ci = st.loc[m, "mean"], st.loc[m, "ci"]
            c = COLORS[method_group(m)]
            ax.plot([mu - ci, mu + ci], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.plot(mu, y, "o", ms=8, color=c, mec="white", mew=1.5)
            txt = f"{mu:.3f}  (the bar)" if m == "casc_t3" else \
                f"{mu:.3f}  ({st.loc[m, 'vs_casc']:+.3f} ± {st.loc[m, 'vs_casc_ci']:.3f})"
            ax.text(mu + ci, y, "  " + txt, va="center", fontsize=7.6, color=INK)
            lo, hi = min(lo, mu - ci), max(hi, mu + ci)
        ax.set_xlim(lo - 0.02 * max(hi - lo, 0.05), hi + 0.55 * max(hi - lo, 0.05))
        k = int(df.k.iloc[0])
        ax.set_title(f"{pair} ({k} seeds)", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Match ratio", fontsize=9, color=MUTED)
        FT.style_axis(ax)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0, 0].set_yticks(range(n))
    axes[0, 0].set_yticklabels([METHOD_LABELS[m] for m in reversed(methods)], fontsize=8.8, color=INK)
    axes[0, 0].set_ylim(-0.6, n - 0.4)
    fig.legend(handles=[Line2D([], [], color=COLORS["heuristic"], marker="o", lw=2, label="Heuristic (no model)"),
                        Line2D([], [], color=COLORS["PAPER"], marker="o", lw=2, label="Forest trained on PAPER graphs"),
                        Line2D([], [], color=COLORS["Chung-Lu"], marker="o", lw=2,
                               label="Forest trained on Chung-Lu graphs"),
                        Patch(color="#efefef", label="10th-90th percentile of 500 random seed sets")],
               loc="upper center", ncol=2 if single else 4, frameon=False, fontsize=8.8, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.955 if single else 0.95))
    title = ("Seed selection on a real graph pair (percolation; forests transferred unchanged)" if single else
             "Seed selection on real graph pairs, percolation matching (forests transferred unchanged from the "
             "synthetic families)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    note = ("Dot = mean match ratio, line = 95% CI over matcher runs and, for best of 20 and hill climb, over 20 "
            "repeats of the method (a set returned by several repeats counts its runs once). One graph pair each, so "
            "no variation across graphs. In brackets: difference to greedy max cascade (±\u00a095%\u00a0CI).")
    fig.text(0.01, 0.008, textwrap.fill(note, 165) if single else note, color=MUTED, fontsize=7.8)
    fig.tight_layout(rect=(0, 0.045, 1, 0.94) if single else (0, 0.03, 1, 0.91))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sweep(choice):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pairs = [p for p in PAIRS if p in choice and os.path.exists(os.path.join(OUT_DIR, f"sweep_{tag(p)}.csv"))]
    n_of = pd.read_csv(os.path.join(OUT_DIR, "pairs.csv")).set_index("pair")["n"]
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.6 * len(pairs), 4.4), squeeze=False)
    for ax, pair in zip(axes.flat, pairs):
        df = pd.read_csv(os.path.join(OUT_DIR, f"sweep_{tag(pair)}.csv"))
        st = sweep_stats(df)
        x = st.index.to_numpy()
        ax.fill_between(x, st["mean"] - st["sd"], st["mean"] + st["sd"], color="#257de0", alpha=0.12, lw=0,
                        label="mean ± 1 SD across random sets")
        ax.errorbar(x, st["mean"], yerr=st["ci"], color="#257de0", marker="o", ms=4, lw=2, capsize=2,
                    label="mean (95% CI)")
        ax.axhline(0.5, color=AXIS, lw=1, zorder=0)
        ax.plot(x, x / n_of[pair], color=MUTED, lw=1, ls=":", label="seeds alone (k / n)")
        k = choice[pair]["k"]
        ax.axvline(k, color=INK, lw=1, ls="--")
        ax.text(k, 0.98, f" k = {k}", transform=ax.get_xaxis_transform(), va="top", fontsize=8.5, color=INK)
        ax.set_ylim(0, 1)
        ax.set_title(f"{pair}", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Number of seeds (random seed sets)", fontsize=9, color=MUTED)
        ax.set_ylabel("Match ratio", fontsize=9, color=MUTED)
        FT.style_axis(ax, "y")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.9))
    fig.suptitle("Real graph pairs: percolation match ratio vs number of random seeds (dashed = seed count used)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT_DIR, "seed_sweep.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    stage, *args = sys.argv[1:]
    {"fetch": stage_fetch, "describe": stage_describe, "check": stage_check, "sweep": stage_sweep,
     "test": stage_test, "report": lambda *a: stage_report()}[stage](*args)
