"""
SGM versions of the final test: Fig 8a/8b (final methods + seed overlap) and Fig 9 (old vs new forest).
PAPER (17 seeds) and Chung-Lu (34 seeds), SGM's own seed counts (sgm_seed_sweep). Design:
outputs/labelled_outputs/final_push/DESIGN.md, Part 1.

Forests (settings pre-declared, no SGM tuning), fit on the SGM dataset (investigations.sgm_dataset, 1000 training
graphs, label = SGM match ratio minus the graph's random-set mean):
  T1    tuned forest of forest_tuning: random + hand-built sets, 66 features, leaf 50, all features per split, 300 trees
  rf40  old forest: random sets only, 40 features, make_random_forest() settings (leaf 50, sqrt, 200 trees)

Test: the 200 fresh graphs of the percolation final test (BASE_SEED + 5). Per graph: 20 random sets (1 SGM run each;
mean = "random", each forest's pick = "pick20:T1" / "rf40_pick20"), 3 heuristics, and pick_heur / lookahead / hc_deg
with each forest; 3 SGM runs per non-random set, seeded by the set.

Run from the root:  python -m investigations.sgm_final pilot | test | report
"""
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

from Experiments import run_parallel, get_worker_model
from FeatureEngineering.model import DEFAULT_RANDOM_STATE
from investigations import forest_tuning as FT
from investigations import model_seeding as M
from investigations.sgm_dataset import SEEDS, out_path as sgm_data_path
from investigations.sgm_seed_sweep import sgm_ratio

OUT_DIR = os.path.join("outputs", "labelled_outputs", "sgm_final")
WRITEUP_DIR = os.path.join("outputs", "labelled_outputs", "final_writeup", "figures")
N_GRAPHS, REPEATS, BLOCK = 200, 3, 50
SETTINGS = {
    "T1": FT.SEARCH_SETTINGS["s1"]["T1"],
    "rf40": FT.default_setting(rows="R", label="c", feats="f40", msl=50, mf="sqrt", trees=200,
                               seed=DEFAULT_RANDOM_STATE),
}
STRATS = ["pick_heur", "lookahead", "hc_deg"]
OLD_NAME = {"pick_heur": "pick_heur_rf40", "lookahead": "lookahead_rf40", "hc_deg": "hc_deg_rf40"}
METHODS = list(FT.FINAL_LABELS) + list(FT.OLD_NEW.values())


def tag(case):
    return case.replace("-", "")


def test_path(case, part=None):
    name = f"sgm_final_test_{tag(case)}" + ("" if part is None else f"_part{part:02d}") + ".pkl"
    return os.path.join(M.DATA_DIR, name)


# ---------------------------------------------------------------- forests

def training_frame(case):
    """SGM dataset rows (duplicate sets dropped), sgm_match_ratio as match_ratio, NaNs filled as in forest_tuning."""
    c66 = FT.columns(case)[0]
    df = pd.read_pickle(sgm_data_path(case))
    df = df[df.duplicate_of.isna()].rename(columns={"sgm_match_ratio": "match_ratio"}).reset_index(drop=True)
    df[c66] = df[c66].fillna(FT.FILL)
    assert not df[c66].isna().any().any()
    return df


def fit_forests(case):
    df, cols = training_frame(case), FT.columns(case)
    out = {}
    for key, s in SETTINGS.items():
        f = FT.Forest(case, s, train=df, cols=cols)
        f.model.set_params(n_jobs=1)
        out[(case, key)] = f
    print(f"[{case}] forests fit on {len(df)} rows ({(df.source == 'random').sum()} random)", flush=True)
    return out


# ---------------------------------------------------------------- test

def test_job(job):
    case = job["case"]
    gen, k = M.CASES[case][0], SEEDS[case]
    forests = get_worker_model()
    t0 = time.time()
    g = M.load_graph(gen, job["graph_seed"])
    heur, rand, R = FT.graph_context(g, k)
    score = {key: FT.forest_scorer(g, forests[(case, key)], R) for key in SETTINGS}
    sets = {m: heur[m] for m in ("casc_t3", "deg_top", "betweenness")}
    for st in STRATS:
        sets[f"{st}:T1"] = FT.build_strategy(st, g, k, heur, score["T1"], "T1")
        sets[OLD_NAME[st]] = FT.build_strategy(st, g, k, heur, score["rf40"], "rf40")
    t_build = time.time() - t0
    memo = {}

    def run(s, r):
        """SGM match ratio of set s, run r; seeded by the set, so equal sets share runs."""
        key = (FT.set_key(s), r)
        if key not in memo:
            memo[key] = sgm_ratio(g["G1"], g["G2"], g["perm"], np.asarray(s, int), FT.set_run_seed(g, s, r))
        return memo[key]

    base = {"graph": job["graph"]}
    mr = [run(s, 0) for s in rand]
    rows = [{**base, "method": "random", "rep": 0, "seeds": None, "match_ratio": float(np.mean(mr))}]
    for name, key in (("pick20:T1", "T1"), ("rf40_pick20", "rf40")):
        i = int(np.argmax(score[key](rand)))
        rows.append({**base, "method": name, "rep": 0, "seeds": FT.set_key(rand[i]), "match_ratio": mr[i]})
    for name, s in sets.items():
        s = np.asarray(s, int)
        assert len(set(s.tolist())) == k, name
        for r in range(REPEATS):
            rows.append({**base, "method": name, "rep": r, "seeds": FT.set_key(s), "match_ratio": run(s, r)})
    t = {"build": t_build, "total": time.time() - t0, "sgm_runs": len(memo)}
    return job["index"], {"rows": rows, "rand": {"graph": job["graph"], "rand": [FT.set_key(s) for s in rand]},
                          "time": t}


def run_graphs(case, graphs, models, label):
    jobs = [j for j in M.graph_jobs(case, N_GRAPHS, FT.TEST_BASE_SEED) if j["graph"] in set(graphs)]
    for i, j in enumerate(jobs):
        j["index"] = i
    res = run_parallel(jobs, test_job, model=models, n_procs=M.N_PROCS, label=label)
    rows = pd.DataFrame([r for o in res for r in o["rows"]])
    rand = pd.DataFrame([o["rand"] for o in res])
    return {"rows": rows, "rand": rand}, pd.DataFrame([o["time"] for o in res])


def stage_pilot(*cases, n_graphs=3):
    for case in cases or SEEDS:
        t0 = time.time()
        out, T = run_graphs(case, range(n_graphs), fit_forests(case), f"{case} SGM pilot")
        m = out["rows"].groupby(["graph", "method"]).match_ratio.mean().unstack()
        print(f"\n[{case}] {SEEDS[case]} seeds, {n_graphs} graphs, wall {time.time() - t0:.0f} s")
        print(f"  per graph (s): build {T['build'].mean():.0f}, total {T['total'].mean():.0f}, "
              f"{T['sgm_runs'].mean():.0f} distinct SGM runs -> {N_GRAPHS} graphs on {M.N_PROCS} procs ~ "
              f"{N_GRAPHS * T['total'].mean() / M.N_PROCS / 60:.0f} min")
        print(m.mean().reindex(METHODS).round(3).to_string())


def stage_test(*cases):
    for case in cases or SEEDS:
        t0 = time.time()
        models = None
        for b in range(N_GRAPHS // BLOCK):
            if os.path.exists(test_path(case, b)):
                continue
            models = models or fit_forests(case)
            out, _ = run_graphs(case, range(b * BLOCK, (b + 1) * BLOCK), models,
                                f"{case} SGM test block {b + 1}/{N_GRAPHS // BLOCK}")
            pd.to_pickle(out, test_path(case, b))
        parts = [pd.read_pickle(test_path(case, b)) for b in range(N_GRAPHS // BLOCK)]
        out = {key: pd.concat([p[key] for p in parts], ignore_index=True) for key in ("rows", "rand")}
        pd.to_pickle(out, test_path(case))
        m = out["rows"].groupby(["graph", "method"]).match_ratio.mean().unstack()
        print(f"\n[{case}] {m.shape[0]} graphs saved to {test_path(case)} ({(time.time() - t0) / 60:.0f} min)")
        print(m.mean().reindex(METHODS).round(3).to_string(), flush=True)


# ---------------------------------------------------------------- report

def final_table(case):
    rows = pd.read_pickle(test_path(case))["rows"]
    return rows.groupby(["graph", "method"]).match_ratio.mean().unstack()


def overlap(case):
    out = pd.read_pickle(test_path(case))
    seeds = out["rows"].drop_duplicates(["graph", "method"]).pivot(index="graph", columns="method", values="seeds")
    return FT.overlap_table(seeds, out["rand"].set_index("graph")["rand"], SEEDS[case])


def summary(case, m, ref="casc_t3"):
    rows = []
    for meth in METHODS:
        col, d = m[meth], m[meth] - m[ref]
        rows.append({"dataset": case, "seeds": SEEDS[case], "method": meth,
                     "label": FT.FINAL_LABELS.get(meth, meth), "mr": col.mean(),
                     "mr_ci": 1.96 * col.std(ddof=1) / np.sqrt(len(col)), "vs_casc": d.mean(),
                     "vs_casc_ci": 1.96 * d.std(ddof=1) / np.sqrt(len(d)),
                     "win_share": float((d > 1e-12).mean()), "loss_share": float((d < -1e-12).mean())})
    return pd.DataFrame(rows)


def stage_report():
    os.makedirs(OUT_DIR, exist_ok=True)
    panels, summ = [], []
    for case in SEEDS:
        m, ov = final_table(case), overlap(case)
        t = tag(case)
        ov.round(4).to_csv(os.path.join(OUT_DIR, f"seed_overlap_{t}_SGM.csv"))
        FT.plot_methods_overlap(case, m, ov, os.path.join(OUT_DIR, f"final_methods_overlap_{t}_SGM.png"),
                                k=SEEDS[case], matcher="SGM")
        panels.append((f"{case} ({SEEDS[case]} seeds), SGM, {len(m)} fresh test graphs", m))
        summ.append(summary(case, m))
        print(f"\n=== {case} ({SEEDS[case]} seeds), SGM, {len(m)} graphs ===")
        print(summ[-1].drop(columns=["dataset", "seeds", "label"]).round(3).to_string(index=False))
        print((ov * 100).round(0).to_string())
    pd.concat(summ).round(4).to_csv(os.path.join(OUT_DIR, "test_summary_SGM.csv"), index=False)
    FT.plot_old_new(panels, os.path.join(OUT_DIR, "old_vs_new_forest_SGM.png"),
                    title="Same seeding techniques, old forest vs new forest, SGM matching "
                          "(200 fresh test graphs per generator)")
    print("\n" + pd.read_csv(os.path.join(OUT_DIR, "old_vs_new_forest_SGM.csv")).round(3).to_string(index=False))
    for src, dst in (("final_methods_overlap_PAPER_SGM.png", "fig11a_final_methods_overlap_PAPER_SGM.png"),
                     ("final_methods_overlap_ChungLu_SGM.png", "fig11b_final_methods_overlap_ChungLu_SGM.png"),
                     ("old_vs_new_forest_SGM.png", "fig12_old_vs_new_forest_SGM.png")):
        shutil.copyfile(os.path.join(OUT_DIR, src), os.path.join(WRITEUP_DIR, dst))
    print("report written to", OUT_DIR)


if __name__ == "__main__":
    stage, *cases = sys.argv[1:]
    {"pilot": stage_pilot, "test": stage_test, "report": lambda *c: stage_report()}[stage](*cases)
