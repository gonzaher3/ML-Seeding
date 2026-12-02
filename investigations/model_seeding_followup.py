"""
Follow-ups to investigations.model_seeding (2026-11-18).

  why        where the forest / ridge hill climbs end up (mean seed degree vs cascade) against the random
             training sets; share of forest features outside the training range; no matcher runs
  hdforest   "train where you search": the same forest (RF-40 features and settings) trained on random
             high-degree subsets from the DEV library, 5-fold by DEV graph. Ranking on held-out graphs +
             hill climb from highest degree (2 matcher runs per final set)
  replicate  key methods on 100 fresh graphs per generator (base_seed = BASE_SEED + 4), 3 runs per set

Run from the project root: python -m investigations.model_seeding_followup <stage> [generator]
"""
import os
import sys

import numpy as np
import pandas as pd

from config import BASE_SEED
from Experiments import run_parallel, get_worker_model
from investigations import model_seeding as M

OUT = os.path.join(M.OUT_DIR, "followup")
REPL_BASE_SEED = BASE_SEED + 4
HD_FAMILIES = ["rand", "degp1", "degp2", "top3n", "pert_deg"]   # random sets, uniform or high-degree biased
INK, MUTED, GRID = M.INK, M.MUTED, M.GRID


def cache_cols(case):
    from FeatureEngineering.model import feature_frame
    from investigations.f_vs_match_ratio import load_cache
    cache = load_cache(case)
    c66 = list(feature_frame(cache).columns)
    return cache, [c for c in c66 if not c.startswith(M.EXTRA_PREFIX)]


# ---------------------------------------------------------------- why

def stage_why(*cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)
    cases = cases or tuple(M.CASES)
    fig, axes = plt.subplots(1, len(cases), figsize=(6.6 * len(cases), 5.4), squeeze=False)
    show = {"deg_top": ("Highest degree (start)", "#898781"), "casc_t3": ("Greedy max cascade", "#1baf7a"),
            "hc_deg:rf40": ("Hill climb, forest", "#eb6834"), "hc_deg:ridge": ("Hill climb, ridge", "#2a78d6")}
    rows = []
    for ax, case in zip(axes.flat, cases):
        cache, c40 = cache_cols(case)
        seed_cols = [c for c in c40 if c.startswith("G1_") and cache.groupby("graph_id")[c].nunique().max() > 1]
        lo, hi = cache[seed_cols].min(), cache[seed_cols].max()
        s = pd.read_pickle(M.search_path(case))
        per = s.groupby(["graph", "method"]).agg(mr=("match_ratio", "mean"), deg=("avg_seed_deg", "first"),
                                                 casc=("cascade3", "first"), seeds=("seeds", "first")).reset_index()
        samp = cache.sample(4000, random_state=0)
        ax.scatter(samp["G1_avg_seed_deg"], samp[f"{M.EXTRA_PREFIX}cascade_r2_step3"], s=4, color="#d9d8d3",
                   alpha=0.6, lw=0, label="Random sets (forest's training data)", rasterized=True)
        start = per[per.method == "deg_top"][["deg", "casc"]].mean()
        for meth, (lab, col) in show.items():
            d = per[per.method == meth]
            ax.scatter(d.deg, d.casc, s=10, color=col, alpha=0.35, lw=0)
            mx, my = d.deg.mean(), d.casc.mean()
            ax.scatter(mx, my, s=110, color=col, edgecolor="white", zorder=4, label=f"{lab}: match ratio {d.mr.mean():.3f}")
            if meth.startswith("hc_deg"):
                ax.annotate("", (mx, my), (start["deg"], start["casc"]), arrowprops=dict(arrowstyle="->", color=col, lw=1.8))
        ax.set_xlabel("Mean seed degree in G1", fontsize=9.5)
        ax.set_ylabel("Cascade after 3 steps (share of vertices)", fontsize=9.5)
        ax.set_title(f"{case} (DEV, 60 graphs): where the hill climb ends up", fontsize=10.5, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sd in ("top", "right"):
            ax.spines[sd].set_visible(False)
        # share of the forest's seed-set features outside its training range, per method's final sets
        gen, k = M.CASES[case]
        jobs = M.graph_jobs(case, 60, M.DEV_BASE_SEED)
        for j in jobs:
            g = M.load_graph(gen, j["graph_seed"])
            for meth in show:
                seeds = per[(per.graph == j["graph"]) & (per.method == meth)].seeds.iloc[0].split()
                f = pd.Series(M.set_features(g, seeds))[seed_cols].astype(float)
                rows.append({"dataset": case, "method": meth, "graph": j["graph"],
                             "share_out": float(((f < lo) | (f > hi)).mean()),
                             "features_out": ";".join(c[3:] for c in seed_cols if f[c] < lo[c] or f[c] > hi[c])})
    fig.suptitle("Starting from highest degree, the forest-guided hill climb drifts back toward the random sets it was "
                 "trained on and gains no cascade; the ridge-guided one gains cascade", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(OUT, "why_hill_climb.png"), dpi=150)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "why_out_of_range.csv"), index=False)
    print(out.groupby(["dataset", "method"]).share_out.mean().round(3).unstack().to_string())
    for (case, meth), d in out.groupby(["dataset", "method"]):
        top = pd.Series(";".join(d.features_out).split(";")).replace("", np.nan).dropna().value_counts().head(5)
        print(case, meth, "most often out of range:", dict((top / len(d)).round(2)))


# ---------------------------------------------------------------- hdforest

def hd_training_frame(lib, c40):
    d = lib[lib.family.isin(HD_FAMILIES)].copy()
    d["y"] = d.match_ratio - d.groupby("graph").match_ratio.transform("mean")
    return d


def fit_forest(d, c40):
    from FeatureEngineering.models.RandomForest import make_random_forest
    return make_random_forest().fit(d[c40], d["y"]).set_params(n_jobs=1)


def forest_scorer(g, forest, c40):
    def score(sets):
        return forest.predict(pd.DataFrame([M.set_features(g, s) for s in sets])[c40])
    return score


def hd_hill_climb_job(job):
    gen, k = M.CASES[job["case"]]
    forest, c40 = get_worker_model()[job["key"]]
    g = M.load_graph(gen, job["graph_seed"])
    heur = {"deg_top": M.top_k(g["deg"], k, g["deg"])}
    s = M.hill_climb(forest_scorer(g, forest, c40), M.rng_for(g["seed"], "hc_deg:rf40hd"), heur["deg_top"],
                     M.top_k(g["deg"], 4 * k, g["deg"]))
    f = M.set_features(g, s)
    rows = [{"graph": job["graph"], "method": "hc_deg:rf40hd", "rep": r, "seeds": " ".join(map(str, sorted(s))),
             "cascade3": f[f"{M.EXTRA_PREFIX}cascade_r2_step3"], "avg_seed_deg": f["G1_avg_seed_deg"],
             "match_ratio": M.match_ratio(g, s, M.run_seed(g["seed"], "search:hc_deg:rf40hd", r))}
            for r in range(2)]
    return job["index"], rows


def stage_hdforest(*cases):
    from sklearn.model_selection import GroupKFold
    os.makedirs(OUT, exist_ok=True)
    cases = cases or tuple(M.CASES)
    for case in cases:
        _, c40 = cache_cols(case)
        lib = pd.read_pickle(M.dev_path(case)).reset_index(drop=True)
        scores = pd.read_pickle(os.path.join(M.DATA_DIR, f"model_seeding_dev_scores_{case}.pkl")).reset_index(drop=True)
        assert (scores.seeds == lib.seeds).all()
        train_all = hd_training_frame(lib, c40)
        graphs = np.array(sorted(lib.graph.unique()))
        lib["score_hd"] = np.nan
        models, jobs = {}, []
        dev_jobs = {j["graph"]: j for j in M.graph_jobs(case, 60, M.DEV_BASE_SEED)}
        for fold, (tr, te) in enumerate(GroupKFold(5).split(graphs, groups=graphs)):
            forest = fit_forest(train_all[train_all.graph.isin(graphs[tr])], c40)
            held = lib.graph.isin(graphs[te])
            lib.loc[held, "score_hd"] = forest.predict(lib.loc[held, c40])
            models[(case, fold)] = (forest, c40)
            jobs += [{"graph": gr, "graph_seed": dev_jobs[gr]["graph_seed"], "case": case,
                      "key": (case, fold)} for gr in graphs[te]]
        for i, j in enumerate(jobs):
            j["index"] = i
        # ranking on held-out graphs: new forest vs the original RF-40 (trained on uniform random sets)
        lib["score_rf40"] = scores["score_rf40"]
        rk = []
        for p in ("R100", "degp", "top3n", "pert_deg", "heur", "grasp", "all"):
            d = lib[M.POOLS[p](lib)]
            r = {"dataset": case, "pool": p}
            for v in ("rf40", "hd"):
                r[f"rho_{v}"] = d.groupby("graph").apply(lambda x: x[f"score_{v}"].rank().corr(x.match_ratio.rank()),
                                                       include_groups=False).mean()
                r[f"pick_{v}"] = M.pick_mr(d, d[f"score_{v}"].to_numpy()).mean()
            rk.append(r)
        rk = pd.DataFrame(rk)
        rk.round(3).to_csv(os.path.join(OUT, f"hdforest_ranking_{case}.csv"), index=False)
        print(f"\n=== {case}: ranking on held-out DEV graphs (rho = within-graph rank corr; pick = match ratio of top pick)")
        print(rk.round(3).to_string(index=False))
        # hill climb with the new forest, compared with the DEV search results
        res = run_parallel(jobs, hd_hill_climb_job, model=models, n_procs=M.N_PROCS, label="dev graphs (hd forest)")
        new = pd.DataFrame([r for rows in res for r in rows])
        new.to_pickle(os.path.join(M.DATA_DIR, f"model_seeding_followup_hd_{case}.pkl"))
        old = pd.read_pickle(M.search_path(case))
        allr = pd.concat([old[old.method.isin(["casc_t3", "deg_top", "hc_deg:rf40", "hc_deg:ridge"])], new])
        m = allr.groupby(["graph", "method"]).match_ratio.mean().unstack()
        d = m.sub(m["casc_t3"], axis=0)
        summ = pd.DataFrame({"mr": m.mean(), "vs_casc": d.mean(), "ci": 1.96 * d.std(ddof=1) / np.sqrt(len(d)),
                             "cascade3": allr.groupby("method").cascade3.mean(),
                             "avg_seed_deg": allr.groupby("method").avg_seed_deg.mean()})
        summ.round(4).to_csv(os.path.join(OUT, f"hdforest_hill_climb_{case}.csv"))
        print(f"--- {case}: hill climb from highest degree on the 60 DEV graphs (2 runs per set)")
        print(summ.sort_values("mr", ascending=False).round(3).to_string())


# ---------------------------------------------------------------- replicate

REPL_METHODS = ["deg_top", "deg_spread2", "casc_t3", "hc_deg_ridge", "hc_deg_rf40", "lookahead_rf40", "hc_deg_rf40hd"]


def replicate_job(job):
    gen, k = M.CASES[job["case"]]
    models = get_worker_model()
    V = models[job["case"]]
    hd_forest, c40 = models[(job["case"], "hd")]
    g = M.load_graph(gen, job["graph_seed"])
    heur = M.heuristic_sets(g, k)
    pool = M.top_k(g["deg"], 4 * k, g["deg"])
    sets = {"deg_top": heur["deg_top"], "deg_spread2": heur["deg_spread2"], "casc_t3": heur["casc_t3"],
            "hc_deg_ridge": M.hill_climb(M.make_scorer(g, V, "ridge"), M.rng_for(g["seed"], "hc_deg:ridge"), heur["deg_top"], pool),
            "hc_deg_rf40": M.hill_climb(M.make_scorer(g, V, "rf40"), M.rng_for(g["seed"], "hc_deg:rf40"), heur["deg_top"], pool),
            "lookahead_rf40": M.lookahead_cascade(M.make_scorer(g, V, "rf40"), g, k),
            "hc_deg_rf40hd": M.hill_climb(forest_scorer(g, hd_forest, c40), M.rng_for(g["seed"], "hc_deg:rf40hd"),
                                          heur["deg_top"], pool)}
    rows = []
    rand = M.family_sets(g, k, "rand", 20, heur)
    mr = [M.match_ratio(g, s, M.run_seed(g["seed"], f"rand:{i}")) for i, s in enumerate(rand)]
    sc = M.make_scorer(g, V, "rf40")(rand)
    rows += [{"graph": job["graph"], "method": "random", "rep": 0, "match_ratio": float(np.mean(mr))},
             {"graph": job["graph"], "method": "rf40_pick20", "rep": 0, "match_ratio": mr[int(np.argmax(sc))]}]
    for name, s in sets.items():
        s = np.asarray(s, int)
        for r in range(3):
            rows.append({"graph": job["graph"], "method": name, "rep": r,
                         "match_ratio": M.match_ratio(g, s, M.run_seed(g["seed"], f"repl:{name}", r))})
    return job["index"], rows


def stage_replicate(*cases, n_graphs=100):
    os.makedirs(OUT, exist_ok=True)
    cases = cases or tuple(M.CASES)
    models = {}
    for case in cases:
        models[case] = M.Validators(case)
        _, c40 = cache_cols(case)
        lib = pd.read_pickle(M.dev_path(case))
        models[(case, "hd")] = (fit_forest(hd_training_frame(lib, c40), c40), c40)   # all 60 DEV graphs
    for case in cases:
        jobs = M.graph_jobs(case, n_graphs, REPL_BASE_SEED)
        for j in jobs:
            j["case"] = case
        res = run_parallel(jobs, replicate_job, model=models, n_procs=M.N_PROCS, label="fresh graphs")
        df = pd.DataFrame([r for rows in res for r in rows])
        df.to_pickle(os.path.join(M.DATA_DIR, f"model_seeding_replicate_{case}.pkl"))
        m = df.groupby(["graph", "method"]).match_ratio.mean().unstack()
        rows = []
        for meth in m.columns:
            for ref in ("casc_t3", "deg_top"):
                d = m[meth] - m[ref]
                rows.append({"dataset": case, "method": meth, "ref": ref, "mr": m[meth].mean(), "diff": d.mean(),
                             "ci": 1.96 * d.std(ddof=1) / np.sqrt(len(d)), "win_share": float((d > 0).mean())})
        out = pd.DataFrame(rows)
        out.round(4).to_csv(os.path.join(OUT, f"replicate_{case}.csv"), index=False)
        print(f"\n=== {case}: {len(m)} fresh graphs (BASE_SEED + 4), 3 runs per set")
        print(out[out.ref == "casc_t3"].sort_values("mr", ascending=False).round(3).to_string(index=False))


# ---------------------------------------------------------------- ranker (+ constructed sets)
# Models on the 40 RF-40 features, trained on the cached graphs: LambdaMART ranker on random sets only
# (rank_r), LambdaMART on random + the 20 constructed sets of the 2026-11-03 library (rank_rc), and the
# default forest on random + constructed (rf40_rc). Offline check on the DEV library, then three strategies
# on the 100 compare_seeding test graphs (3 runs per set).

RANKER_STRATEGIES = ["hc_deg", "lookahead", "pick_heur"]
RANKER_TEST_MODELS = ["rank_rc", "rf40_rc"]


def ranker_training(case):
    cache, c40 = cache_cols(case)
    lib = pd.read_pickle(os.path.join(M.DATA_DIR, f"spread_library_{case}.pkl")).merge(
        pd.read_pickle(os.path.join(M.DATA_DIR, f"spread_library_{case}_match.pkl")), on=["graph_id", "set_name"])
    whole = [c for c in c40 if c not in lib.columns]
    lib = lib.merge(cache.groupby("graph_id")[whole].first().reset_index(), on="graph_id")
    keep = c40 + ["graph_id", "match_ratio"]
    rc = pd.concat([cache[keep], lib[keep]], ignore_index=True)
    return cache, rc, c40


def fit_rankers(case):
    from FeatureEngineering.models.LambdaMART import LambdaMARTRanker
    cache, rc, c40 = ranker_training(case)
    out = {}
    out["rank_r"] = LambdaMARTRanker(grading="gain", group_size=20).fit(cache[c40], cache.match_ratio, groups=cache.graph_id)
    out["rank_rc"] = LambdaMARTRanker(grading="gain", group_size=40).fit(rc[c40], rc.match_ratio, groups=rc.graph_id)
    rc = rc.assign(y=rc.match_ratio - rc.groupby("graph_id").match_ratio.transform("mean"))
    out["rf40_rc"] = fit_forest(rc, c40)
    return {k: (m, c40) for k, m in out.items()}


def ranker_test_job(job):
    gen, k = M.CASES[job["case"]]
    models = get_worker_model()
    g = M.load_graph(gen, job["graph_seed"])
    heur = M.heuristic_sets(g, k)
    pool = M.top_k(g["deg"], 4 * k, g["deg"])
    rows = []
    for v in RANKER_TEST_MODELS:
        model, cols = models[(job["case"], v)]
        score = forest_scorer(g, model, cols)
        cands = list(heur.values())
        sets = {f"hc_deg:{v}": M.hill_climb(score, M.rng_for(g["seed"], f"hc_deg:{v}"), heur["deg_top"], pool),
                f"lookahead:{v}": M.lookahead_cascade(score, g, k),
                f"pick_heur:{v}": cands[int(np.argmax(score(cands)))]}
        for name, s in sets.items():
            s = np.asarray(s, int)
            for r in range(3):
                rows.append({"graph": job["graph"], "method": name, "rep": r,
                             "match_ratio": M.match_ratio(g, s, M.run_seed(g["seed"], f"test:{name}", r))})
    return job["index"], rows


def stage_ranker(*cases):
    os.makedirs(OUT, exist_ok=True)
    cases = cases or tuple(M.CASES)
    models = {}
    for case in cases:
        fitted = fit_rankers(case)
        # offline: rank the DEV library's 556 candidates per graph (no matcher runs)
        lib = pd.read_pickle(M.dev_path(case)).reset_index(drop=True)
        scores = pd.read_pickle(os.path.join(M.DATA_DIR, f"model_seeding_dev_scores_{case}.pkl")).reset_index(drop=True)
        lib["score_rf40"] = scores["score_rf40"]
        for v, (m, cols) in fitted.items():
            lib[f"score_{v}"] = m.predict(lib[cols])
        rk = []
        for p in ("R100", "top3n", "heur", "grasp", "all"):
            d = lib[M.POOLS[p](lib)]
            r = {"dataset": case, "pool": p}
            for v in ["rf40"] + list(fitted):
                r[f"rho_{v}"] = d.groupby("graph").apply(lambda x: x[f"score_{v}"].rank().corr(x.match_ratio.rank()),
                                                       include_groups=False).mean()
                r[f"pick_{v}"] = M.pick_mr(d, d[f"score_{v}"].to_numpy()).mean()
            rk.append(r)
        rk = pd.DataFrame(rk)
        rk.round(3).to_csv(os.path.join(OUT, f"ranker_dev_{case}.csv"), index=False)
        casc = lib[lib.family == "casc_t3"].match_ratio.mean()
        print(f"\n=== {case}: DEV offline check (greedy max cascade {casc:.3f})")
        print(rk.round(3).to_string(index=False))
        models.update({(case, v): mc for v, mc in fitted.items()})
    for case in cases:
        jobs = M.graph_jobs(case, 100, M.TEST_BASE_SEED)
        for j in jobs:
            j["case"] = case
        res = run_parallel(jobs, ranker_test_job, model=models, n_procs=M.N_PROCS, label="test graphs (ranker)")
        df = pd.DataFrame([r for rows in res for r in rows])
        df.to_pickle(os.path.join(M.DATA_DIR, f"model_seeding_ranker_test_{case}.pkl"))
        base = pd.concat([pd.read_pickle(os.path.join(M.DATA_DIR, f"model_seeding_test_{case}.pkl")),
                          pd.read_pickle(os.path.join(M.DATA_DIR, f"model_seeding_test_forest_{case}.pkl")), df])
        m = base.groupby(["graph", "method"]).match_ratio.mean().unstack()
        d = m.sub(m["casc_t3"], axis=0)
        summ = pd.DataFrame({"mr": m.mean(), "vs_casc": d.mean(), "ci": 1.96 * d.std(ddof=1) / np.sqrt(len(d))})
        summ.round(4).to_csv(os.path.join(OUT, f"ranker_test_{case}.csv"))
        print(f"\n=== {case}: 100 test graphs")
        print(summ.sort_values("mr", ascending=False).round(3).to_string())


RANKER_LABELS = {
    "random": "Random set (average of 20)",
    "rf40_pick20": "Forest picks best of 20 random (current)",
    "deg_top": "Highest degree",
    "casc_t3": "Greedy max cascade (3 steps)",
    "pick_heur_rf40": "Pick among 16 heuristics: forest",
    "pick_heur:rf40_rc": "Pick among 16 heuristics: forest + constructed sets",
    "pick_heur:rank_rc": "Pick among 16 heuristics: ranker + constructed sets",
    "lookahead_rf40": "Cascade lookahead: forest",
    "lookahead:rf40_rc": "Cascade lookahead: forest + constructed sets",
    "lookahead:rank_rc": "Cascade lookahead: ranker + constructed sets",
    "hc_deg_rf40": "Hill climb: forest",
    "hc_deg:rf40_rc": "Hill climb: forest + constructed sets",
    "hc_deg:rank_rc": "Hill climb: ranker + constructed sets",
}
RANKER_GROUPS = {k: ("current" if k == "rf40_pick20" else "heuristic" if k in ("random", "deg_top", "casc_t3")
                     else "model") for k in RANKER_LABELS}


def stage_ranker_plot():
    panels = []
    for case in M.CASES:
        df = pd.concat([pd.read_pickle(os.path.join(M.DATA_DIR, f"model_seeding_test_{case}.pkl")),
                        pd.read_pickle(os.path.join(M.DATA_DIR, f"model_seeding_test_forest_{case}.pkl")),
                        pd.read_pickle(os.path.join(M.DATA_DIR, f"model_seeding_ranker_test_{case}.pkl"))])
        m = df.groupby(["graph", "method"]).match_ratio.mean().unstack()
        panels.append((f"{case} ({M.CASES[case][1]} seeds), {len(m)} test graphs", m))
    M.plot_methods(panels, RANKER_LABELS, RANKER_GROUPS, os.path.join(OUT, "ranker_test_methods.png"))
    print("saved", os.path.join(OUT, "ranker_test_methods.png"))


REPL_LABELS = {
    "random": "Random set (average of 20)",
    "rf40_pick20": "Forest picks best of 20 random (current)",
    "deg_top": "Highest degree",
    "deg_spread2": "Highest degree, no two seeds adjacent",
    "casc_t3": "Greedy max cascade (3 steps)",
    "hc_deg_rf40": "Hill climb from highest degree (forest)",
    "hc_deg_rf40hd": "Hill climb, forest trained on high-degree sets",
    "lookahead_rf40": "Greedy cascade + forest lookahead",
    "hc_deg_ridge": "Hill climb from highest degree (ridge)",
}
REPL_GROUPS = {"random": "heuristic", "rf40_pick20": "current", "deg_top": "heuristic", "deg_spread2": "heuristic",
               "casc_t3": "heuristic", "hc_deg_rf40": "model", "hc_deg_rf40hd": "model", "lookahead_rf40": "model",
               "hc_deg_ridge": "model"}


def stage_plots():
    panels = []
    for case in M.CASES:
        df = pd.read_pickle(os.path.join(M.DATA_DIR, f"model_seeding_replicate_{case}.pkl"))
        m = df.groupby(["graph", "method"]).match_ratio.mean().unstack()
        panels.append((f"{case} ({M.CASES[case][1]} seeds), {len(m)} fresh graphs (BASE_SEED + 4)", m))
    M.plot_methods(panels, REPL_LABELS, REPL_GROUPS, os.path.join(OUT, "replicate_methods.png"))
    print("saved", os.path.join(OUT, "replicate_methods.png"))


if __name__ == "__main__":
    {"why": stage_why, "hdforest": stage_hdforest, "replicate": stage_replicate,
     "plots": stage_plots, "ranker": stage_ranker, "ranker_plot": stage_ranker_plot}[sys.argv[1]](*sys.argv[2:])
