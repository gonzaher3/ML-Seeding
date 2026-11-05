"""
Match ratio of every constructed seed set (spread_library_<name>.pkl), one matcher run each.
Sanity check on every 50th graph: replay the cached random draws and compare match_ratio.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = r"C:\Users\chito\Desktop\Projects\ML-Seeding"
sys.path.insert(0, ROOT)
from Experiments import run_parallel
from ExpandWhenStuck import graph_match_percolation
from FeatureEngineering.data import build_grouped_jobs
from utils.SeedingMethods import random_seeds

OUT = Path(__file__).parent
EXT = Path(ROOT) / "data" / "extended"


def match(G1, G2, perm, s1):
    s1 = np.asarray(s1, dtype=int)
    return float(np.mean(graph_match_percolation(G1, G2, np.column_stack((s1, perm[s1]))) == perm))


def worker(job):
    np.random.seed(job["seed"])
    G1, G2, perm = job["graph_gen_func"]()
    check = []
    if job["index"] % 50 == 0:  # replay the cached RNG stream for the first 2 random sets
        for cached_seeds, cached_mr in job["replay"]:
            s1, _ = random_seeds(G1, G2, job["seed_count"], perm)
            check.append((sorted(s1.tolist()) == sorted(cached_seeds), match(G1, G2, perm, s1) == cached_mr))
    rows, done = [], {}
    for i, (name, seeds) in enumerate(job["sets"]):
        if seeds not in done:
            np.random.seed((job["seed"] + 7919 * (i + 1)) % 2 ** 32)
            done[seeds] = match(G1, G2, perm, [int(s) for s in seeds.split()])
        rows.append({"graph_id": job["index"], "set_name": name, "match_ratio": done[seeds]})
    return job["index"], (rows, check, len(done))


if __name__ == "__main__":
    from single_feature_pickers import load
    from spread_compute import GENS
    for name, (gen, k) in GENS.items():
        df = load(gen.__name__)
        lib = pd.read_pickle(EXT / f"spread_library_{name}.pkl")
        jobs = build_grouped_jobs([gen], [random_seeds], [k], [graph_match_percolation], 1000, 20)
        for job in jobs:
            g = lib[lib.graph_id == job["index"]]
            job["sets"] = list(zip(g["set_name"], g["seeds"]))
            c = df[df.graph_id == job["index"]].head(2)
            job["replay"] = [(sorted(map(int, s.split())), m) for s, m in zip(c["seeds"], c["match_ratio"])]
        res = run_parallel(jobs, worker, label="graphs")
        checks = [c for _, ch, _ in res for c in ch]
        print(f"[{name}] replay check: seeds equal {sum(a for a, _ in checks)}/{len(checks)}, "
              f"match_ratio equal {sum(b for _, b in checks)}/{len(checks)}; "
              f"matcher runs {sum(n for _, _, n in res)} (after removing duplicate sets)")
        out = pd.DataFrame([r for rows, _, _ in res for r in rows])
        out.to_pickle(EXT / f"spread_library_{name}_match.pkl")
        out.to_pickle(OUT / f"spread_library_{name}_match.pkl")
