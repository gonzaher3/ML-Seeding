"""
Follow-up to percolation_dynamics: why is ER round-1 precision bimodal?

Re-runs the same ER (9 seeds) traced trials and records the starting score
landscape (correct vs wrong candidate pairs) and how precision evolves over
the first matches.

Run from the project root:
    python -m investigations.er_bimodality
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import *
from ExpandWhenStuck import graph_match_percolation
from Experiments import run_parallel
from FeatureEngineering.data import build_grouped_jobs
from utils.Graphs import gen_ER_graphs
from utils.SeedingMethods import random_seeds
from utils.Plotting import _get_run_dir, _save_and_close
from utils.TracedPercolation import traced_percolation
from investigations.percolation_dynamics import (
    N_GRAPHS, K_SEED_SETS, TOP_COLOR, BOTTOM_COLOR,
)

N_SEEDS = 9
N_EARLY = 60  # matches tracked per run
CHECKPOINTS = [1, 3, 5, 10, 20, 40]


def starting_landscape(G1, G2, seeds_G1, seeds_G2, optimal_perm):
    """Round-1 scores straight from the seeds, split into correct / wrong pairs."""
    n = len(G1)
    M = G1[:, seeds_G1] @ G2[:, seeds_G2].T
    free = np.ones((n, n), dtype=bool)
    free[seeds_G1, :] = False
    free[:, seeds_G2] = False
    correct = np.zeros((n, n), dtype=bool)
    correct[np.arange(n), optimal_perm] = True

    top = M[free].max()
    deg_diff = np.abs(G1.sum(1)[:, None] - G2.sum(1)[None, :])
    at_top = free & (M == top)
    best_tie = at_top & (deg_diff == deg_diff[at_top].min())
    return {
        "start_correct_ge2": int((free & correct & (M >= 2)).sum()),
        "start_wrong_ge2": int((free & ~correct & (M >= 2)).sum()),
        "start_max_score": int(top),
        "start_n_at_max": int(at_top.sum()),
        "start_correct_at_max": int((at_top & correct).sum()),
        # chance the first pick is correct (uniform among degree-tie winners)
        "first_pick_p_correct": (best_tie & correct).sum() / best_tie.sum(),
    }


def run_bimodality_trial(job):
    """Same RNG sequence as percolation_dynamics, so the runs are identical."""
    np.random.seed(job["seed"])
    G1, G2_shuffled, optimal_perm = job["graph_gen_func"]()

    runs = []
    for seed_set in range(job["k_seed_sets"]):
        seeds_G1, seeds_G2 = random_seeds(G1, G2_shuffled, job["seed_count"], optimal_perm)
        partial_match = np.column_stack((seeds_G1, seeds_G2))
        landscape = starting_landscape(G1, G2_shuffled, seeds_G1, seeds_G2, optimal_perm)
        perm, matches, _ = traced_percolation(G1, G2_shuffled, partial_match)

        correct = np.array([optimal_perm[a] == b for _, _, a, b in matches[:N_EARLY]])
        wrong_idx = np.flatnonzero(~correct)
        run = {
            "graph_id": job["index"],
            "seed_set": seed_set,
            "match_ratio": np.mean(perm == optimal_perm),
            "first_wrong_match": int(wrong_idx[0]) + 1 if len(wrong_idx) else N_EARLY + 1,
            "early_correct": correct.astype(int).tolist(),
            "early_scores": [s for _, s, _, _ in matches[:N_EARLY]],
            **landscape,
        }
        runs.append(run)

    return job["index"], runs


def report(runs):
    """Prints the starting landscape and how early the outcome is decided."""
    success = runs["match_ratio"] >= 0.5
    print(f"\n{len(runs)} ER runs, {success.mean():.1%} with match_ratio >= 0.5")
    print("\nstarting candidates with score >= 2 (mean):")
    print(f"  correct {runs['start_correct_ge2'].mean():.1f}   wrong {runs['start_wrong_ge2'].mean():.1f}")
    print(f"  max starting score: {runs['start_max_score'].value_counts().sort_index().to_dict()}")

    early = np.array([r[:N_EARLY] for r in runs["early_correct"] if len(r) >= N_EARLY])
    print(f"\nP(success) given how many of the first k matches were correct ({len(early)} runs with >= {N_EARLY} matches):")
    mr = runs.loc[runs["early_correct"].str.len() >= N_EARLY, "match_ratio"].to_numpy()
    for k in [1, 3, 5, 10]:
        n_correct = early[:, :k].sum(1)
        row = {c: f"{(mr[n_correct == c] >= 0.5).mean():.2f} (n={(n_correct == c).sum()})" for c in range(k + 1)}
        print(f"  k={k:<3}" + "  ".join(f"{c}/{k}: {v}" for c, v in row.items()))

    print("\nP(success) by chance the first pick is correct:")
    bins = pd.cut(runs["first_pick_p_correct"], [-0.01, 0.0, 0.25, 0.5, 0.99, 1.0])
    print(runs.groupby(bins, observed=True)["match_ratio"].agg(
        n="count", p_success=lambda m: (m >= 0.5).mean()).round(2).to_string())

    print("\nscore of the first matches (mean), success vs failure:")
    scores = np.array([s[:10] for s in runs["early_scores"] if len(s) >= 10])
    mr10 = runs.loc[runs["early_scores"].str.len() >= 10, "match_ratio"].to_numpy()
    print("  success", scores[mr10 >= 0.5].mean(0).round(2))
    print("  failure", scores[mr10 < 0.5].mean(0).round(2))


def plot(runs):
    """Fork of precision trajectories, and success rate by early correctness."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(f"gen_ER_graphs ({N_SEEDS} seeds): where the bimodality comes from")
    success = runs["match_ratio"] >= 0.5

    # 1. Running precision over the first matches, 150 sampled runs
    ax = axes[0]
    rng = np.random.default_rng(0)
    for i in rng.choice(len(runs), 150, replace=False):
        c = np.array(runs["early_correct"].iloc[i])
        k = np.arange(1, len(c) + 1)
        ax.plot(k, np.cumsum(c) / k, lw=1, alpha=0.35,
                color=TOP_COLOR if success.iloc[i] else BOTTOM_COLOR)
    ax.plot([], [], color=TOP_COLOR, label="final match ratio >= 0.5")
    ax.plot([], [], color=BOTTOM_COLOR, label="final match ratio < 0.5")
    ax.set_xlabel("match number (in the order the matcher made them)")
    ax.set_ylabel("fraction of matches so far that are correct")
    ax.set_title("Each line is one run: the fork happens early")
    ax.legend(loc="lower left", framealpha=0.95)

    # 2. Success rate by number correct among the first 10 matches
    ax = axes[1]
    has10 = runs["early_correct"].str.len() >= 10
    n_correct = runs.loc[has10, "early_correct"].apply(lambda c: sum(c[:10]))
    rate = success[has10].groupby(n_correct).agg(["mean", "count"])
    ax.bar(rate.index, rate["mean"], color=TOP_COLOR, width=0.7)
    for x, (m, cnt) in rate.iterrows():
        ax.text(x, m + 0.02, f"n={int(cnt)}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_xticks(range(11))
    ax.set_xlabel("correct matches among the first 10")
    ax.set_ylabel("share of runs ending with match ratio >= 0.5")
    ax.set_title("The first 10 matches nearly decide the run")

    # 3. Starting landscape: correct vs wrong candidates at score >= 2
    ax = axes[2]
    bins = np.arange(0, max(runs["start_wrong_ge2"].max(), runs["start_correct_ge2"].max()) + 5, 4)
    ax.hist(runs["start_wrong_ge2"], bins=bins, color=BOTTOM_COLOR, alpha=0.7, label="wrong pairs")
    ax.hist(runs["start_correct_ge2"], bins=bins, color=TOP_COLOR, alpha=0.7, label="correct pairs")
    ax.set_xlabel("pairs with score >= 2 before any matching")
    ax.set_ylabel("runs")
    ax.set_title("At the start, wrong candidates outnumber correct ones")
    ax.legend()

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    _save_and_close("er_bimodality")


if __name__ == "__main__":
    jobs = build_grouped_jobs(
        [gen_ER_graphs], [random_seeds], [N_SEEDS], [graph_match_percolation],
        N_GRAPHS, K_SEED_SETS,
    )
    results = run_parallel(jobs, run_bimodality_trial, label="graphs")
    runs = pd.DataFrame([r for job_runs in results for r in job_runs])
    runs.to_pickle(_get_run_dir() / "er_bimodality_runs.pkl")

    report(runs)
    plot(runs)
