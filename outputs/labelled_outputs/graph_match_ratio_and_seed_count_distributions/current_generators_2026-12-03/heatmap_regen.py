"""Regenerate the match-ratio vs seed-count heatmap with the current generators (fresh graph + random seed set
per trial, 300 trials per seed count), drawn by utils.Plotting.plot_match_ratio_by_seed_count."""
import sys

import numpy as np
import pandas as pd

from config import BASE_SEED
from Experiments import run_parallel
from ExpandWhenStuck import graph_match_percolation
from utils.Graphs import gen_PAPER_graphs, gen_chung_lu_graphs

GENS = {"PAPER": gen_PAPER_graphs, "Chung-Lu": gen_chung_lu_graphs}
COUNTS = [3, 5, 7, 9, 11, 13, 15, 18, 22, 30, 40, 50, 65, 80, 100]
TRIALS = 300


def job_fn(job):
    np.random.seed(job["seed"])
    G1, G2, perm = GENS[job["case"]]()
    seeds = np.random.choice(len(perm), job["k"], replace=False)
    perm_hat = graph_match_percolation(G1, G2, np.column_stack((seeds, perm[seeds])))
    return job["index"], {"num_seeds": job["k"], "match_ratio": float(np.mean(perm_hat == perm))}


def main(case):
    from utils.Plotting import plot_match_ratio_by_seed_count
    states = np.random.SeedSequence(BASE_SEED + 7).generate_state(len(COUNTS) * TRIALS)
    jobs = [{"index": i, "case": case, "k": k, "seed": int(states[i])}
            for i, k in enumerate(k for k in COUNTS for _ in range(TRIALS))]
    df = pd.DataFrame(run_parallel(jobs, job_fn, n_procs=14, label=f"{case} heatmap"))
    df.to_csv(rf"C:/Users/chito/AppData/Local/Temp/claude/0d3bbf9189e54aa2/be6691c2-e7d1-4d5c-8d87-6ad6d4e2fe58/scratchpad/heatmap_{case}.csv", index=False)
    print(df.groupby("num_seeds").match_ratio.agg(["mean", "std"]).round(3).to_string())
    plot_match_ratio_by_seed_count(df, COUNTS, graph_label=GENS[case].__name__)


if __name__ == "__main__":
    main(sys.argv[1])
