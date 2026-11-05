"""Quick look at matcher luck: rerun cached seed sets (20 graphs x 20 sets per generator) twice with new RNG seeds."""
import numpy as np
import pandas as pd
from single_feature_pickers import load
from spread_compute import GENS
from spread_match import match
from Experiments import run_parallel
from ExpandWhenStuck import graph_match_percolation
from FeatureEngineering.data import build_grouped_jobs
from utils.SeedingMethods import random_seeds

N_GRAPHS = 20


def worker(job):
    np.random.seed(job["seed"])
    G1, G2, perm = job["graph_gen_func"]()
    out = []
    for i, s in enumerate(job["sets"]):
        s1 = [int(v) for v in s.split()]
        runs = []
        for r in (1, 2):
            np.random.seed((job["seed"] + 104729 * r + 31 * i) % 2 ** 32)
            runs.append(match(G1, G2, perm, s1))
        out.append(runs)
    return job["index"], out


if __name__ == "__main__":
    for name, (gen, k) in GENS.items():
        df = load(gen.__name__)
        jobs = build_grouped_jobs([gen], [random_seeds], [k], [graph_match_percolation], 1000, 20)[:N_GRAPHS]
        for j in jobs:
            j["sets"] = list(df[df.graph_id == j["graph_id"]]["seeds"]) if "graph_id" in j else None
        if jobs[0]["sets"] is None:
            for gid, j in enumerate(jobs):
                j["sets"] = list(df[df.graph_id == gid]["seeds"])
        res = run_parallel(jobs, worker)
        rows = []
        for gid, r in enumerate(res):
            stored = df[df.graph_id == gid]["match_ratio"].to_numpy()
            r = np.array(r)
            rows.append(pd.DataFrame({"graph_id": gid, "stored": stored, "run1": r[:, 0], "run2": r[:, 1]}))
        d = pd.concat(rows)
        a = d[["stored", "run1", "run2"]].to_numpy()
        # luck variance per set = variance of its 3 runs; total = between-set variance within graph
        luck_var = a.var(axis=1, ddof=1).mean()
        d["set_mean"] = a.mean(axis=1)
        within = d.groupby("graph_id")["stored"].var(ddof=1).mean()
        diffs = np.abs(np.r_[a[:, 0] - a[:, 1], a[:, 0] - a[:, 2], a[:, 1] - a[:, 2]])
        print(f"[{name}] {len(d)} seed sets x 3 runs (stored + 2 new), {N_GRAPHS} graphs")
        print(f"  identical across all 3 runs: {np.mean(np.ptp(a, axis=1) == 0):.0%}")
        print(f"  |run - run| median {np.median(diffs):.3f}, 90th pct {np.quantile(diffs, .9):.3f}, max {diffs.max():.3f}")
        print(f"  luck SD per set {np.sqrt(luck_var):.3f} vs between-set SD within graph {np.sqrt(within):.3f}")
        print(f"  luck share of within-graph variance: {luck_var / within:.0%}")
        print(f"  corr(stored, run1) within graph (centered): "
              f"{np.corrcoef(*(d.groupby('graph_id')[c].transform(lambda x: x - x.mean()) for c in ['stored', 'run1']))[0, 1]:.2f}")
        d.to_csv(f"luck_pilot_{name}.csv", index=False)
