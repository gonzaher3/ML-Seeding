"""
Seed-selection time of the 4 forest methods with the 11-feature forest (feature_shrink.chosen), computing only those
11 features per candidate set, vs the 66-feature T1 forest (all 66 computed), on the same graphs.

Stages:
  check          lean features == full features (all 11 columns) on random + heuristic + perturbed sets
  test [n]       11-forest methods on the forest_tuning test graphs (BASE_SEED + 5), same runs as the 66-forest
                 test (best of 20 = 1 run, others 3), for the plot's y-axis
  time [n]       timing, 1 process / 1 thread, 66 and 11 versions interleaved per graph (+ one warm-up graph);
                 each 11-forest set is checked against the set from 'test'
  plot           seeding_time_vs_quality_small.png

Run: python -m investigations.seeding_timing_small check | test [200] | time [20] | plot
"""
import os
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd

from Experiments import run_parallel, get_worker_model
from FeatureEngineering.data import signature_entropy
from FeatureEngineering.extra_features import compute_graph_context, _cascade
from investigations import model_seeding as M
from investigations import forest_tuning as FT
from investigations import feature_shrink as FS
from investigations import seeding_timing as ST

OUT_DIR = ST.OUT_DIR
FOREST_METHODS = ST.FOREST_METHODS
DATA_DIR = os.path.join("data", "extended")


# ---------------------------------------------------------------- lean features

def lean_features(g, seeds, cols):
    """Only the requested columns (G1_* base / extra_* names), same values as M.set_features."""
    ctx, fz = g["ctx"], g["fast"]
    A, D, deg = ctx["A"], ctx["D"], ctx["deg"]
    S = np.asarray([int(s) for s in seeds], dtype=int)
    n, s = A.shape[0], len(S)
    non_seed = np.ones(n, bool)
    non_seed[S] = False
    ns_idx = np.flatnonzero(non_seed)
    memo = {}

    def C():
        if "C" not in memo:
            memo["C"] = A[np.ix_(S, ns_idx)]
        return memo["C"]

    def casc():
        if "casc" not in memo:
            memo["casc"] = _cascade(A, S, 2)
        return memo["casc"]

    def at(i):
        fr, final = casc()
        return fr[i] if i < len(fr) else final

    out = {}
    for c in cols:
        if c == "G1_seed_deg_std":
            v = deg[S].std()
        elif c == "G1_avg_seed_neighbor_deg":
            nm = fz["nbr_mean"][S]
            nm = nm[deg[S] > 0]
            v = nm.mean() if len(nm) else 0
        elif c == "G1_avg_seed_two_hop_size":
            v = (fz["T"][S].sum(1) - fz["T"][np.ix_(S, S)].sum(1)).mean() if s else 0
        elif c == "G1_avg_seed_pairwise_dist":
            pair = D[np.ix_(S, S)][np.triu_indices(s, 1)]
            pair = pair[np.isfinite(pair)]
            v = pair.mean() if len(pair) else 0
        elif c == "G1_avg_dist_to_seeds":
            dmin = D[:, S].min(1)
            v = np.where(np.isfinite(dmin), dmin, n)[non_seed].mean()
        elif c == "G1_seed_coverage_entropy":
            p = A[:, S].sum(1).astype(float)[non_seed] / s
            with np.errstate(divide="ignore", invalid="ignore"):
                v = float(np.nan_to_num(-p * np.log2(p) - (1 - p) * np.log2(1 - p), nan=0.0).sum())
        elif c == "G1_avg_seed_pair_jaccard":
            inter = C() @ C().T
            sizes = C().sum(1)
            iu = np.triu_indices(s, 1)
            union = (sizes[:, None] + sizes[None, :] - inter)[iu]
            jac = np.where(union > 0, inter[iu] / np.maximum(union, 1), 0.0)
            v = float(jac.mean()) if len(jac) else 0.0
        elif c == "G1_seed_signature_entropy":
            v = signature_entropy(C().T.astype(np.uint8))
        elif c == "G1_seed_signature_entropy_active":
            sig = C().T.astype(np.uint8)
            v = signature_entropy(sig[sig.sum(1) >= 2])
        elif c == "extra_cascade_r2_step2":
            v = at(1)
        elif c == "extra_cascade_r2_step3":
            v = at(2)
        elif c == "extra_cascade_r2_final":
            v = casc()[1]
        elif c == "extra_signature_unique_r3":
            Dn = D[np.ix_(ns_idx, S)]
            _, inv, counts = np.unique(np.where(Dn > 3, 4, Dn).astype(np.int8), axis=0,
                                       return_inverse=True, return_counts=True)
            v = float((counts[inv.ravel()] == 1).mean())
        elif c == "extra_seeds_deg_le1":
            v = int((deg[S] <= 1).sum())
        elif c == "extra_seed_nonseed_deg_mean":
            v = float(C().sum(1).mean())
        elif c == "extra_crowding_deg":
            sd = deg[S]
            v = float((sd ** 2).sum() / sd.sum()) if sd.sum() else 0.0
        elif c == "extra_seed_seed_edges":
            v = int(A[np.ix_(S, S)].sum() // 2)
        else:
            raise KeyError(f"no lean version of {c}")
        out[c] = v
    return out


def lean_prepare(G1, G2, perm, graph_seed):
    """Graph prep for the 11-feature forest: no whole-graph features / clustering (G1_nx built only for pick_heur)."""
    ctx = compute_graph_context(G1)
    A = ctx["A"]
    deg = A.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        nbr_mean = np.where(deg > 0, (A @ deg) / np.maximum(deg, 1), np.nan)
    return {"G1": G1, "G2": G2, "perm": perm, "ctx": ctx, "Af": A.astype(np.float32), "deg": deg.astype(float),
            "seed": graph_seed, "fast": {"nbr_mean": nbr_mean, "T": (A @ A) > 0}}


class LeanCounter:
    """11-feature forest score function on lean features + call count."""

    def __init__(self, g, forest):
        self.g, self.forest, self.n = g, forest, 0

    def __call__(self, sets):
        self.n += len(sets)
        return self.forest.score(pd.DataFrame([lean_features(self.g, s, self.forest.cols) for s in sets]))


def small_forest(case):
    small, _, _ = FS.chosen(case)
    f = FS.SubsetForest(case, small, FT.load_training(case), n_jobs=-1)
    f.model.set_params(n_jobs=1)
    return f


def build(method, g, k, score):
    strat = method.split(":")[0]
    if strat == "pick20":
        rand = M.family_sets(g, k, "rand", 20, None)
        return rand[int(np.argmax(score(rand)))]
    if strat == "pick_heur":
        if "G1_nx" not in g:
            g["G1_nx"] = nx.from_numpy_array(g["G1"])
        return FT.build_strategy(strat, g, k, M.heuristic_sets(g, k), score, "T1")
    return FT.build_strategy(strat, g, k, {"deg_top": M.top_k(g["deg"], k, g["deg"])}, score, "T1")


# ---------------------------------------------------------------- check

def stage_check(n_graphs=3):
    for case in M.CASES:
        gen, k = M.CASES[case]
        cols = FS.chosen(case)[0]
        worst, n_sets = 0.0, 0
        for j in M.graph_jobs(case, n_graphs, FT.TEST_BASE_SEED):
            g = M.load_graph(gen, j["graph_seed"])
            heur = M.heuristic_sets(g, k)
            sets = list(heur.values()) + M.family_sets(g, k, "rand", 50, None)
            rng = np.random.default_rng(0)
            for base in (heur["deg_top"], heur["casc_t3"]):     # hill-climb-like swaps
                for _ in range(30):
                    t = np.array(base).copy()
                    t[rng.integers(k)] = rng.choice(np.setdiff1d(np.arange(len(g["deg"])), t))
                    sets.append(t)
            full = pd.DataFrame([M.set_features(g, s) for s in sets])[cols].astype(float)
            lean = pd.DataFrame([lean_features(g, s, cols) for s in sets])[cols].astype(float)
            assert full.isna().equals(lean.isna()), "NaN pattern differs"
            diff = (full.fillna(0) - lean.fillna(0)).abs().to_numpy().max()
            worst, n_sets = max(worst, diff), n_sets + len(sets)
        print(f"[{case}] {n_sets} sets x {len(cols)} features: max |full - lean| = {worst:.2e}", flush=True)
        assert worst < 1e-9


# ---------------------------------------------------------------- test (quality)

def test_path(case):
    return os.path.join(DATA_DIR, f"seeding_timing_small_test_{case}.pkl")


def test_job(job):
    gen, k = M.CASES[job["case"]]
    forest = get_worker_model()[job["case"]]
    g = M.load_graph(gen, job["graph_seed"])
    score = LeanCounter(g, forest)
    rows = []
    for method in FOREST_METHODS:
        s = np.asarray(build(method, g, k, score), int)
        assert len(set(s.tolist())) == k, method
        reps = 1 if method == "pick20:T1" else job["repeats"]
        for r in range(reps):
            rows.append({"graph": job["graph"], "method": method, "seeds": FT.set_key(s), "rep": r,
                         "match_ratio": M.match_ratio(g, s, FT.set_run_seed(g, s, r))})
    return job["index"], rows


def stage_test(n_graphs=200, repeats=3):
    for case in M.CASES:
        t0 = time.time()
        forests = {case: small_forest(case)}
        jobs = M.graph_jobs(case, n_graphs, FT.TEST_BASE_SEED)
        for j in jobs:
            j["repeats"] = repeats
        res = run_parallel(jobs, test_job, model=forests, n_procs=M.N_PROCS, label=f"{case} 11-forest test")
        df = pd.DataFrame([r for rows in res for r in rows])
        df.to_pickle(test_path(case))
        new = df.groupby(["graph", "method"]).match_ratio.mean().unstack()
        old = FT.final_table(case).loc[new.index]
        print(f"\n=== {case}: {n_graphs} test graphs ({(time.time() - t0) / 60:.1f} min); 11-forest vs 66-forest")
        for m in FOREST_METHODS:
            d = new[m] - old[m]
            print(f"  {m:14s} 66: {old[m].mean():.4f}  11: {new[m].mean():.4f}  diff {d.mean():+.4f} "
                  f"+- {1.96 * d.std() / np.sqrt(len(d)):.4f}", flush=True)


# ---------------------------------------------------------------- timing

def time_case(case, n_graphs):
    gen, k = M.CASES[case]
    big = FT.fit_forests(case, {"T1": FT.SEARCH_SETTINGS["s1"]["T1"]})[(case, "T1")]
    small = small_forest(case)
    ref = pd.read_pickle(test_path(case)).drop_duplicates(["graph", "method"]).set_index(["graph", "method"]).seeds
    jobs = M.graph_jobs(case, n_graphs, FT.TEST_BASE_SEED)
    rows = []
    for j, warm in [(jobs[0], True)] + [(j, False) for j in jobs]:
        np.random.seed(j["graph_seed"])
        G1, G2, perm = gen()
        for method in FOREST_METHODS:
            for version in ("66", "11"):
                if version == "66":
                    s, evals, prep, total = ST.run_method(method, G1, G2, perm, j["graph_seed"], k, big)
                    match = None
                else:
                    t0 = time.perf_counter()
                    g = lean_prepare(G1, G2, perm, j["graph_seed"])
                    prep = time.perf_counter() - t0
                    score = LeanCounter(g, small)
                    s = np.asarray(build(method, g, k, score), int)
                    total, evals = time.perf_counter() - t0, score.n
                    match = FT.set_key(s) == ref.loc[(j["graph"], method)]
                rows.append({"case": case, "graph": j["graph"], "method": method, "version": version,
                             "seconds": total, "prep_s": prep, "forest_evals": evals, "same_as_test": match,
                             "warmup": warm})
        print(f"[{case}] graph {j['graph']}{' (warm-up)' if warm else ''}: " + ", ".join(
            f"{r['method'].split(':')[0]}/{r['version']} {r['seconds']:.2f}s" for r in rows[-2 * len(FOREST_METHODS):]),
            flush=True)
    df = pd.DataFrame(rows)
    return df[~df.warmup].drop(columns="warmup")


def stage_time(n_graphs=20):
    for case in M.CASES:
        df = time_case(case, n_graphs)
        tag = case.replace("-", "")
        df.to_csv(os.path.join(OUT_DIR, f"timing_small_{tag}.csv"), index=False)
        g = df.groupby(["method", "version"])
        s = pd.DataFrame({"median_s": g.seconds.median(), "q25_s": g.seconds.quantile(0.25),
                          "q75_s": g.seconds.quantile(0.75), "median_prep_s": g.prep_s.median(),
                          "forest_evals_median": g.forest_evals.median(),
                          "same_as_test": g.same_as_test.apply(lambda x: x.dropna().mean() if x.notna().any() else np.nan)})
        s.round(4).to_csv(os.path.join(OUT_DIR, f"summary_small_{tag}.csv"))
        print(f"\n=== {case}: {n_graphs} graphs, 66- vs 11-feature forest")
        print(s.round(3).to_string())
        med = s.median_s.unstack()
        print("speedup (66 / 11):", (med["66"] / med["11"]).round(2).to_dict(), flush=True)


# ---------------------------------------------------------------- plot

ZOOM_METHODS = ["pick_heur:T1", "lookahead:T1", "hc_deg:T1"]
ZOOM_POS = {"hc_deg:T1": (-14, 14, "right"), "lookahead:T1": (-14, 0, "right"), "pick_heur:T1": (14, -12, "left")}


def plot(*cases):
    """Per family: overview (all methods) + zoom on the three forest searches; arrow = 66 -> 11 features."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    BLUE, GRAY, ORANGE, GREEN = "#257de0", "#9a9a9a", "#f47230", "#1baf7a"
    cases = cases or tuple(M.CASES)
    fig, axes = plt.subplots(len(cases), 2, figsize=(14, 6.2 * len(cases) + 0.8), squeeze=False,
                             gridspec_kw={"width_ratios": [1.35, 1]})

    def style(ax):
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8.5)

    for (ax, az), case in zip(axes, cases):
        tag = case.replace("-", "")
        t = pd.read_csv(os.path.join(OUT_DIR, f"summary_full_{tag}.csv"), index_col=0)
        ts = pd.read_csv(os.path.join(OUT_DIR, f"summary_small_{tag}.csv"), index_col=[0, 1])
        ts.index = ts.index.set_levels(ts.index.levels[1].astype(str), level=1)
        n_t = pd.read_csv(os.path.join(OUT_DIR, f"timing_small_{tag}.csv")).graph.nunique()
        mr = FT.final_table(case)
        mr_s = pd.read_pickle(test_path(case)).groupby(["graph", "method"]).match_ratio.mean().unstack()

        def dot(a, row, col, color):
            x, lo, hi = (max(row[c], ST.FLOOR) for c in ("median_s", "q25_s", "q75_s"))
            y, ci = col.mean(), 1.96 * col.std() / np.sqrt(col.notna().sum())
            a.errorbar(x, y, xerr=[[x - lo], [hi - x]], yerr=ci, fmt="o", ms=8, color=color, mec="white", mew=1.5,
                       elinewidth=1.4, capsize=0, zorder=3)
            return x, y

        def arrow(a, p0, p1):
            a.annotate("", p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2,
                                                          shrinkA=6, shrinkB=6), zorder=4)

        # overview
        for m in ST.METHODS:
            if m in FOREST_METHODS:
                continue
            x, y = dot(ax, t.loc[m], mr[m], ORANGE if m == "casc_t3" else GRAY)
            dx, dy, ha = ST.LABEL_POS.get((case, m), (9, 4, "left"))
            if m == "betweenness":
                dx, dy, ha = 9, 6, "left"
            ax.annotate(FT.OVERLAP_TAGS[m], (x, y), xytext=(dx, dy), ha=ha, textcoords="offset points",
                        fontsize=8.5, color=INK)
        zx, zy = [], []
        for m in FOREST_METHODS:
            p0 = dot(ax, ts.loc[(m, "66")], mr[m], BLUE)
            p1 = dot(ax, ts.loc[(m, "11")], mr_s[m], GREEN)
            if m == "pick20:T1":
                arrow(ax, p0, p1)
                ax.annotate("Forest: best of 20", p1, xytext=(-10, -14), ha="right", textcoords="offset points",
                            fontsize=8.5, color=INK)
            else:
                zx += [p0[0], p1[0]]
                zy += [p0[1], p1[1]]
        run = t.loc["matcher_run", "median_s"]
        ax.axvline(run, color=AXIS, lw=1, ls="--", zorder=0)
        ax.set_xscale("log")
        ax.set_xlim(ST.FLOOR / 2, 60)
        ax.set_xticks([1e-4, 1e-3, 1e-2, 0.1, 1, 10])
        ax.set_xticklabels(["< 0.1 ms", "1 ms", "10 ms", "0.1 s", "1 s", "10 s"])
        ax.text(run, ax.get_ylim()[0], f" one matcher run ({run:.2f} s)", rotation=90, va="bottom", ha="right",
                fontsize=8, color=MUTED)
        x0, x1 = min(zx) / 1.9, max(zx) * 1.35
        y0, y1 = min(zy) - 0.012, max(zy) + 0.012
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=MUTED, lw=1, ls=":", zorder=1))
        ax.annotate("zoom ->", (x1, y0), xytext=(2, -12), textcoords="offset points", ha="right", fontsize=8,
                    color=MUTED)
        ax.set_title(f"{case} ({M.CASES[case][1]} seeds): all methods", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Time to choose one seed set (median, bar = middle 50%; log scale)", fontsize=9, color=MUTED)
        ax.set_ylabel(f"Mean match ratio on {len(mr)} test graphs (bar = 95% CI)", fontsize=9, color=MUTED)
        style(ax)

        # zoom on the three forest searches
        for m in ZOOM_METHODS:
            p0 = dot(az, ts.loc[(m, "66")], mr[m], BLUE)
            p1 = dot(az, ts.loc[(m, "11")], mr_s[m], GREEN)
            arrow(az, p0, p1)
            sp = ts.loc[(m, "66"), "median_s"] / ts.loc[(m, "11"), "median_s"]
            dq = mr_s[m].mean() - mr[m].mean()
            az.annotate(f"{FT.OVERLAP_TAGS[m].replace('F: ', 'Forest: ')}\n{sp:.2f}x faster, {dq:+.3f} match ratio",
                        p1, xytext=ZOOM_POS[m][:2], ha=ZOOM_POS[m][2], va="center", textcoords="offset points",
                        fontsize=8.5, color=INK, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none",
                                                           alpha=0.9), zorder=5)
        casc = mr["casc_t3"].mean()
        if y0 < casc < y1:
            az.axhline(casc, color=ORANGE, lw=1, ls="--", zorder=0)
            az.annotate("greedy max cascade (0.1 s)", (x0, casc), xytext=(4, 3), textcoords="offset points",
                        fontsize=8, color=MUTED)
        az.set_xscale("log")
        az.set_xlim(x0, x1)
        az.set_ylim(y0, y1 + 0.006)
        ticks = [v for v in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20) if x0 <= v <= x1]
        az.set_xticks(ticks)
        az.set_xticklabels([f"{v} s" for v in ticks])
        az.minorticks_off()
        az.set_title("Zoom: forest searches", loc="left", fontsize=11, color=INK)
        az.set_xlabel(f"Time to choose one seed set (median over {n_t} graphs; log scale)", fontsize=9, color=MUTED)
        style(az)

    handles = [Line2D([], [], marker="o", ls="", color=c, mec="white", ms=8, label=l) for c, l in
               ((GRAY, "Heuristic"), (ORANGE, "Greedy max cascade"), (BLUE, "Forest, 66 features"),
                (GREEN, "Forest, 11 features (only those 11 computed)"))]
    top = 1 - 0.6 / fig.get_figheight()
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, top + 0.035), ncol=4, frameon=False,
               fontsize=9, labelcolor=INK)
    fig.suptitle("Seed selection: quality vs cost, 66- vs 11-feature forest (arrow = 66 -> 11 features)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, "One process, one thread; ratios between methods matter more than absolute times. "
             "Forest training not included. Forest dots: both versions timed back to back on the same graphs; "
             "heuristic dots from the earlier timing run.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, top - 0.02))
    suffix = "" if len(cases) == len(M.CASES) else "_" + "_".join(c.replace("-", "") for c in cases)
    path = os.path.join(OUT_DIR, f"seeding_time_vs_quality_small{suffix}.png")
    fig.savefig(path, dpi=150)
    print(path)


if __name__ == "__main__":
    st, *args = sys.argv[1:]
    if st == "check":
        stage_check()
    elif st == "test":
        stage_test(int(args[0]) if args else 200)
    elif st == "time":
        stage_time(int(args[0]) if args else 20)
    elif st == "plot":
        plot(*args)
