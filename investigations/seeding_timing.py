"""
Seed-selection time of the 8 methods in the final test figure (forest_tuning FINAL_LABELS), PAPER (12 seeds) and
Chung-Lu (22). Wall clock from the graph pair to a finished seed set, each method from scratch (no shared work),
one process, one thread (run with OMP/MKL/OPENBLAS_NUM_THREADS=1), on the first test graphs (BASE_SEED + 5).
Graph generation is not timed; the forest is trained once beforehand (its fit time is reported separately).
Every produced set is checked against the set stored by the test run, so the timed code is the tested code.

Run: python -m investigations.seeding_timing pilot | run [n_graphs] | plot
"""
import os
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd

from investigations import model_seeding as M
from investigations import forest_tuning as FT
from FeatureEngineering.data import compute_whole_graph_features
from FeatureEngineering.extra_features import compute_graph_context
from utils.SeedingMethods import betweenness_seeds

OUT_DIR = os.path.join("outputs", "labelled_outputs", "seeding_timing")
METHODS = list(FT.FINAL_LABELS)
FOREST_METHODS = ["pick20:T1", "pick_heur:T1", "lookahead:T1", "hc_deg:T1"]


def prepare(G1, G2, perm, graph_seed):
    """Same dict as model_seeding.load_graph, from an already generated pair (the forest methods' graph prep)."""
    G1_nx, G2_nx = nx.from_numpy_array(G1), nx.from_numpy_array(G2)
    whole, clustering = compute_whole_graph_features(G1_nx, G2_nx)
    ctx = compute_graph_context(G1)
    A = ctx["A"]
    deg = A.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        nbr_mean = np.where(deg > 0, (A @ deg) / np.maximum(deg, 1), np.nan)
    fast = {"nbr_mean": nbr_mean, "T": (A @ A) > 0, "clust": np.array([clustering[v] for v in range(len(deg))])}
    return {"G1": G1, "G2": G2, "perm": perm, "G1_nx": G1_nx, "whole": whole, "clustering": clustering,
            "ctx": ctx, "Af": A.astype(np.float32), "deg": deg.astype(float), "seed": graph_seed, "fast": fast}


class Counter:
    """Forest score function (T1 uses raw features, so no random-set normalisation needed) + call count."""

    def __init__(self, g, forest):
        self.g, self.forest, self.n = g, forest, 0

    def __call__(self, sets):
        self.n += len(sets)
        return self.forest.score(pd.DataFrame([M.set_features(self.g, s) for s in sets]))


def run_method(method, G1, G2, perm, graph_seed, k, forest):
    """-> (seed set, forest evaluations, seconds of graph prep, total seconds)."""
    t0 = time.perf_counter()
    prep, evals = 0.0, 0
    if method == "random":
        s = np.random.default_rng(graph_seed).choice(len(perm), k, replace=False)
    elif method == "deg_top":
        deg = G1.sum(1).astype(float)
        s = M.top_k(deg, k, deg)
    elif method == "betweenness":
        s = np.asarray(betweenness_seeds(G1, G2, k, perm)[0], int)
    elif method == "casc_t3":
        deg = G1.sum(1).astype(float)
        Af = G1.astype(np.float32)
        s = M.greedy(lambda ch: M.cascade_scores(Af, ch, 3), len(deg), k, deg)
    else:
        g = prepare(G1, G2, perm, graph_seed)
        prep = time.perf_counter() - t0
        score = Counter(g, forest)
        strat = method.split(":")[0]
        if strat == "pick20":
            rand = M.family_sets(g, k, "rand", 20, None)
            s = rand[int(np.argmax(score(rand)))]
        elif strat == "pick_heur":
            s = FT.build_strategy(strat, g, k, M.heuristic_sets(g, k), score, "T1")
        else:
            s = FT.build_strategy(strat, g, k, {"deg_top": M.top_k(g["deg"], k, g["deg"])}, score, "T1")
        evals = score.n
    return np.asarray(s, int), evals, prep, time.perf_counter() - t0


def stored_sets(case):
    test = pd.read_pickle(FT.test_path(case)).drop_duplicates(["graph", "method"]).set_index(["graph", "method"])
    ov = pd.read_pickle(FT.overlap_path(case)).set_index("graph")
    return test.seeds, ov["pick20:T1"]


def time_case(case, n_graphs, warmup=True):
    gen, k = M.CASES[case]
    t0 = time.perf_counter()
    forest = FT.fit_forests(case, {"T1": FT.SEARCH_SETTINGS["s1"]["T1"]})[(case, "T1")]
    fit_s = time.perf_counter() - t0
    test_seeds, pick20 = stored_sets(case)
    jobs = M.graph_jobs(case, n_graphs, FT.TEST_BASE_SEED)
    rows = []
    runs = ([(jobs[0], True)] if warmup else []) + [(j, False) for j in jobs]
    for j, is_warm in runs:
        np.random.seed(j["graph_seed"])
        G1, G2, perm = gen()
        for method in METHODS:
            s, evals, prep, total = run_method(method, G1, G2, perm, j["graph_seed"], k, forest)
            assert len(set(s.tolist())) == k, method
            if method == "random":
                match = None
            else:
                ref = pick20.loc[j["graph"]] if method == "pick20:T1" else test_seeds.loc[(j["graph"], method)]
                match = FT.set_key(s) == ref
            rows.append({"case": case, "graph": j["graph"], "method": method, "seconds": total, "prep_s": prep,
                         "forest_evals": evals, "same_as_test": match, "warmup": is_warm})
        g0 = time.perf_counter()
        M.match_ratio({"G1": G1, "G2": G2, "perm": perm}, M.top_k(G1.sum(1), k, G1.sum(1)), 0)
        rows.append({"case": case, "graph": j["graph"], "method": "matcher_run", "seconds": time.perf_counter() - g0,
                     "prep_s": 0.0, "forest_evals": 0, "same_as_test": None, "warmup": is_warm})
        print(f"[{case}] graph {j['graph']}{' (warm-up)' if is_warm else ''}: "
              + ", ".join(f"{r['method']} {r['seconds']:.2f}s" for r in rows[-len(METHODS) - 1:]), flush=True)
    df = pd.DataFrame(rows)
    df = df[~df.warmup].drop(columns="warmup")
    return df, fit_s


def summarize(df):
    g = df.groupby("method")
    out = pd.DataFrame({"median_s": g.seconds.median(), "q25_s": g.seconds.quantile(0.25),
                        "q75_s": g.seconds.quantile(0.75), "median_prep_s": g.prep_s.median(),
                        "forest_evals_median": g.forest_evals.median(),
                        "same_as_test": g.same_as_test.apply(lambda x: x.dropna().mean() if x.notna().any() else np.nan)})
    out["in_matcher_runs"] = out.median_s / out.loc["matcher_run", "median_s"]
    return out.reindex(METHODS + ["matcher_run"])


def stage(n_graphs, tag):
    os.makedirs(OUT_DIR, exist_ok=True)
    for case in M.CASES:
        df, fit_s = time_case(case, n_graphs)
        df.to_csv(os.path.join(OUT_DIR, f"timing_{tag}_{case.replace('-', '')}.csv"), index=False)
        s = summarize(df)
        s.round(4).to_csv(os.path.join(OUT_DIR, f"summary_{tag}_{case.replace('-', '')}.csv"))
        print(f"\n=== {case}: {n_graphs} graph(s); forest fit {fit_s:.0f} s (all cores, one-off)")
        print(s.round(3).to_string(), flush=True)


FLOOR = 1e-4   # times below this are drawn at the floor
LABEL_POS = {("PAPER", "pick20:T1"): (-10, -3, "right"), ("PAPER", "lookahead:T1"): (-10, 2, "right"), ("Chung-Lu", "pick_heur:T1"): (-10, 4, "right"),
             ("Chung-Lu", "hc_deg:T1"): (8, -14, "left"), ("Chung-Lu", "lookahead:T1"): (8, 6, "left")}


def plot(tag="full"):
    """Time per seed set (log) vs mean match ratio on the 200 test graphs, one panel per family."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    BLUE, GRAY, ORANGE = "#257de0", "#9a9a9a", "#f47230"
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    for ax, case in zip(axes, M.CASES):
        t = pd.read_csv(os.path.join(OUT_DIR, f"summary_{tag}_{case.replace('-', '')}.csv"), index_col=0)
        n_t = pd.read_csv(os.path.join(OUT_DIR, f"timing_{tag}_{case.replace('-', '')}.csv")).graph.nunique()
        mr = FT.final_table(case)
        for m in METHODS:
            x = max(t.loc[m, "median_s"], FLOOR)
            lo, hi = max(t.loc[m, "q25_s"], FLOOR), max(t.loc[m, "q75_s"], FLOOR)
            y, ci = mr[m].mean(), 1.96 * mr[m].std() / np.sqrt(mr[m].notna().sum())
            c = BLUE if m in FOREST_METHODS else ORANGE if m == "casc_t3" else GRAY
            ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], yerr=ci, fmt="o", ms=8, color=c, mec="white", mew=1.5,
                        elinewidth=1.4, capsize=0, zorder=3)
            dx, dy, ha = LABEL_POS.get((case, m), (9, 4, "left"))
            ax.annotate(FT.OVERLAP_TAGS[m].replace("F: ", "Forest: "), (x, y), xytext=(dx, dy), ha=ha,
                        textcoords="offset points", fontsize=8.5, color=INK)
        run = t.loc["matcher_run", "median_s"]
        ax.axvline(run, color=AXIS, lw=1, ls="--", zorder=0)
        ax.text(run, ax.get_ylim()[0], f" one matcher run ({run:.2f} s)", rotation=90, va="bottom", ha="right",
                fontsize=8, color=MUTED)
        ax.set_xscale("log")
        ax.set_xlim(FLOOR / 2, 60)
        ticks = [1e-4, 1e-3, 1e-2, 0.1, 1, 10]
        ax.set_xticks(ticks)
        ax.set_xticklabels(["< 0.1 ms", "1 ms", "10 ms", "0.1 s", "1 s", "10 s"])
        ax.set_title(f"{case} ({M.CASES[case][1]} seeds)", loc="left", fontsize=11, color=INK)
        ax.set_xlabel(f"Time to choose one seed set (median over {n_t} graphs, bar = middle 50%; log scale)",
                      fontsize=9, color=MUTED)
        ax.set_ylabel(f"Mean match ratio on {len(mr)} test graphs (bar = 95% CI)", fontsize=9, color=MUTED)
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8.5)
    fig.suptitle("Seed selection: quality vs cost (gray = heuristics, orange = greedy max cascade, blue = forest)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, "One process, one thread; research code (features in Python), so ratios between methods "
             "matter more than absolute times. Forest training (~20 s, once per family) not included.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = os.path.join(OUT_DIR, "seeding_time_vs_quality.png")
    fig.savefig(path, dpi=150)
    print(path)


if __name__ == "__main__":
    st, *args = sys.argv[1:]
    if st == "pilot":
        stage(1, "pilot")
    elif st == "run":
        stage(int(args[0]) if args else 20, "full")
    elif st == "plot":
        plot(*args)
