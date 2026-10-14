"""
One-off investigation: when does a percolation seed set succeed?

Runs a traced copy of ExpandWhenStuck.graph_match_percolation on random seed
sets and records, per run, how many rounds it took and how much it matched in
round 1 (straight from the seeds, before any ExpandWhenStuck expansion).
Diagnostics only -- they use the true permutation, so they are not features.

Run from the project root:
    python -m investigations.percolation_dynamics
"""
import matplotlib
matplotlib.use("Agg")  # file-only backend; Tk crashes alongside the worker pool
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as st

from config import *
from ExpandWhenStuck import graph_match_percolation
from Experiments import run_parallel
from FeatureEngineering.data import build_grouped_jobs
from utils.Graphs import gen_ER_graphs, ERGraphs, IERGraphs, gen_PAPER_graphs
from utils.SeedingMethods import random_seeds
from utils.Plotting import _get_run_dir, _save_and_close, _sanitize

# (generator, seed count): seed counts whose mean match_ratio is closest to 0.5
CASES = [
    (gen_ER_graphs, 9),
    (ERGraphs(p=0.01), 50),  # sparse ER, mean degree ~4
    *[(IERGraphs(beta_b=b), k) for b, k in [(10, 8), (20, 10), (30, 13), (40, 14), (60, 22), (100, 50)]],
    (gen_PAPER_graphs, 12),
]
N_GRAPHS = 100
K_SEED_SETS = 20

TOP_COLOR = "#2a78d6"
BOTTOM_COLOR = "#eb6834"


def traced_percolation(A, B, seeds, r=2, ExpandWhenStuck=True):
    """
    graph_match_percolation with a trace. Same logic and RNG calls, so it
    returns the same perm. Also returns one (round, score, a, b) per match
    and the number of propagating pairs at the start of each round.
    """
    A = np.asarray(A)
    B = np.asarray(B)
    n = A.shape[0]
    seeds = np.asarray(seeds, dtype=int)

    Z = seeds.copy()
    M = np.zeros((n, n), dtype=np.int16)
    neighbors_A = [np.flatnonzero(A[i]) for i in range(n)]
    neighbors_B = [np.flatnonzero(B[i]) for i in range(n)]
    deg_A = np.sum(A, axis=1)
    deg_B = np.sum(B, axis=1)

    for a, b in seeds:
        M[a, :] = -n*n
        M[:, b] = -n*n

    current_seeds = seeds.copy()
    matches = []
    round_sizes = []
    round_idx = 0

    while len(current_seeds) > 0:
        round_idx += 1
        round_sizes.append(len(current_seeds))

        # Mark neighbors of this round's propagating pairs
        for a_seed, b_seed in current_seeds:
            A_adj = neighbors_A[a_seed]
            B_adj = neighbors_B[b_seed]
            if len(A_adj) == 0 or len(B_adj) == 0:
                continue
            M[np.ix_(A_adj, B_adj)] += 1

        # Greedy percolation
        while np.max(M) >= r:
            max_score = np.max(M)
            candidates = np.argwhere(M == max_score)

            if len(candidates) > 1:
                degree_diff = np.abs(deg_A[candidates[:, 0]] - deg_B[candidates[:, 1]])
                best = np.where(degree_diff == np.min(degree_diff))[0]
                chosen = candidates[np.random.choice(best)]
            else:
                chosen = candidates[0]

            a_match, b_match = chosen
            matches.append((round_idx, int(max_score), a_match, b_match))

            A_adj = neighbors_A[a_match]
            B_adj = neighbors_B[b_match]
            if len(A_adj) > 0 and len(B_adj) > 0:
                M[np.ix_(A_adj, B_adj)] += 1

            M[a_match, :] = -n*n
            M[:, b_match] = -n*n
            Z = np.vstack((Z, [a_match, b_match]))

        if not ExpandWhenStuck:
            break

        # ExpandWhenStuck: score-1 pairs propagate next round (not matched)
        old_seeds = current_seeds.copy()
        current_seeds = np.argwhere((M > 0) & (M < r))
        if len(current_seeds) == len(old_seeds) and np.array_equal(current_seeds, old_seeds):
            break

    order = np.argsort(Z[:, 0])
    Z = Z[order]
    perm = np.full(n, -1, dtype=int)
    perm[Z[:, 0]] = Z[:, 1]

    return perm, matches, round_sizes


def summarize_run(perm, matches, round_sizes, optimal_perm):
    """Per-run row and per-round rows from one traced run."""
    n = len(optimal_perm)
    rounds = np.array([m[0] for m in matches], dtype=int)
    correct = np.array([optimal_perm[m[2]] == m[3] for m in matches], dtype=bool)

    in_r1 = rounds == 1
    run = {
        "match_ratio": np.mean(perm == optimal_perm),
        "n_rounds": len(round_sizes),
        "last_match_round": int(rounds.max()) if len(rounds) else 0,
        "n_matches": len(matches),
        "round1_matches": int(in_r1.sum()),
        "round1_frac_of_graph": in_r1.sum() / n,
        "round1_share": in_r1.mean() if len(matches) else np.nan,
        "round1_precision": correct[in_r1].mean() if in_r1.any() else np.nan,
        "later_precision": correct[~in_r1].mean() if (~in_r1).any() else np.nan,
    }

    per_round = []
    for k, size in enumerate(round_sizes, start=1):
        in_k = rounds == k
        per_round.append({
            "round": k,
            "propagating_pairs": size,
            "matches": int(in_k.sum()),
            "correct": int(correct[in_k].sum()),
        })

    return run, per_round


def run_traced_graph_trial(job):
    """One graph pair, K random seed sets, one traced run each."""
    np.random.seed(job["seed"])
    G1, G2_shuffled, optimal_perm = job["graph_gen_func"]()

    runs, rounds = [], []
    for seed_set in range(job["k_seed_sets"]):
        seeds_G1, seeds_G2 = random_seeds(G1, G2_shuffled, job["seed_count"], optimal_perm)
        partial_match = np.column_stack((seeds_G1, seeds_G2))

        # Check the trace matches the real matcher from the same RNG state
        state = np.random.get_state()
        perm, matches, round_sizes = traced_percolation(G1, G2_shuffled, partial_match)
        end_state = np.random.get_state()
        np.random.set_state(state)
        assert np.array_equal(perm, graph_match_percolation(G1, G2_shuffled, partial_match))
        np.random.set_state(end_state)

        run, per_round = summarize_run(perm, matches, round_sizes, optimal_perm)
        run.update(graph_id=job["index"], seed_set=seed_set)
        runs.append(run)
        for row in per_round:
            row.update(graph_id=job["index"], seed_set=seed_set)
            rounds.append(row)

    return job["index"], (runs, rounds)


def collect(graph_gen_func, n_seeds):
    """Runs N_GRAPHS x K_SEED_SETS traced trials; returns (runs_df, rounds_df)."""
    jobs = build_grouped_jobs(
        [graph_gen_func], [random_seeds], [n_seeds], [graph_match_percolation],
        N_GRAPHS, K_SEED_SETS,
    )
    results = run_parallel(jobs, run_traced_graph_trial, label="graphs")
    runs = pd.DataFrame([r for job_runs, _ in results for r in job_runs])
    rounds = pd.DataFrame([r for _, job_rounds in results for r in job_rounds])
    return runs, rounds


def add_tercile(runs):
    """Labels each run top / middle / bottom third by match_ratio."""
    ranks = runs["match_ratio"].rank(method="first", pct=True)
    runs["tercile"] = np.where(ranks > 2/3, "top", np.where(ranks <= 1/3, "bottom", "middle"))
    return runs


def within_graph_spearman(runs, col):
    """Mean over graphs of Spearman(col, match_ratio) across that graph's seed sets."""
    rhos = []
    for _, g in runs.groupby("graph_id"):
        if g[col].nunique() > 1 and g["match_ratio"].nunique() > 1:
            rhos.append(st.spearmanr(g[col], g["match_ratio"]).statistic)
    return np.mean(rhos) if rhos else np.nan


def report(runs, label):
    """Prints correlations and top-vs-bottom-third comparisons; returns a summary row."""
    print(f"\n=== {label}: {len(runs)} runs, mean match_ratio {runs['match_ratio'].mean():.3f} ===")
    print(f"{'measure':<22}{'spearman':>10}{'within-graph':>14}{'bottom third':>14}{'top third':>11}")
    for col in ["round1_frac_of_graph", "round1_share", "n_rounds", "last_match_round",
                "round1_precision", "later_precision"]:
        rho = st.spearmanr(runs[col], runs["match_ratio"], nan_policy="omit").statistic
        bottom = runs.loc[runs["tercile"] == "bottom", col].median()
        top = runs.loc[runs["tercile"] == "top", col].median()
        print(f"{col:<22}{rho:>10.2f}{within_graph_spearman(runs, col):>14.2f}{bottom:>14.2f}{top:>11.2f}")

    print("\nmatch_ratio by number of rounds:")
    print(runs.groupby("n_rounds")["match_ratio"].agg(["count", "mean", "median"]).round(3).to_string())

    spearman = lambda col: st.spearmanr(runs[col], runs["match_ratio"], nan_policy="omit").statistic
    return {
        "graph": label,
        "mean_match_ratio": runs["match_ratio"].mean(),
        "sd_match_ratio": runs["match_ratio"].std(),
        "share_extreme": ((runs["match_ratio"] <= 0.1) | (runs["match_ratio"] >= 0.9)).mean(),
        "median_round1_frac": runs["round1_frac_of_graph"].median(),
        "rho_round1_cov": spearman("round1_frac_of_graph"),
        "rho_round1_cov_within": within_graph_spearman(runs, "round1_frac_of_graph"),
        "median_rounds": runs["n_rounds"].median(),
        "rho_rounds": spearman("n_rounds"),
        "rho_rounds_within": within_graph_spearman(runs, "n_rounds"),
    }


def plot_case(runs, rounds, label):
    """Three panels: round-1 coverage, rounds taken, precision by round."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(f"{label}: when does a random seed set succeed?")

    # 1. Match ratio vs share of the graph matched in round 1
    ax = axes[0]
    ax.scatter(runs["round1_frac_of_graph"], runs["match_ratio"], s=10, alpha=0.35, color=TOP_COLOR)
    rho = st.spearmanr(runs["round1_frac_of_graph"], runs["match_ratio"]).statistic
    ax.set_xlabel("fraction of graph matched in round 1\n(full cascade from the seeds, before any ExpandWhenStuck)")
    ax.set_ylabel("final match ratio")
    ax.set_title(f"Round-1 coverage (Spearman {rho:.2f})")

    # 2. Match ratio by number of rounds
    ax = axes[1]
    counts = sorted(runs["n_rounds"].unique())
    ax.boxplot([runs.loc[runs["n_rounds"] == k, "match_ratio"] for k in counts],
               positions=range(len(counts)), widths=0.6, showfliers=False)
    for i, k in enumerate(counts):
        y = runs.loc[runs["n_rounds"] == k, "match_ratio"]
        ax.scatter(np.full(len(y), i) + np.random.uniform(-0.2, 0.2, len(y)), y,
                   s=6, alpha=0.25, color=TOP_COLOR)
    ax.set_xticks(range(len(counts)), [f"{k}\n(n={(runs['n_rounds'] == k).sum()})" for k in counts])
    rho = st.spearmanr(runs["n_rounds"], runs["match_ratio"]).statistic
    ax.set_xlabel("rounds until the matcher stopped")
    ax.set_ylabel("final match ratio")
    ax.set_title(f"Rounds taken (Spearman {rho:.2f})")

    # 3. Precision of each round's matches, top vs bottom third of runs
    ax = axes[2]
    merged = rounds.merge(runs[["graph_id", "seed_set", "tercile"]], on=["graph_id", "seed_set"])
    for tercile, color in [("top", TOP_COLOR), ("bottom", BOTTOM_COLOR)]:
        agg = merged[merged["tercile"] == tercile].groupby("round")[["matches", "correct"]].sum()
        agg = agg[agg["matches"] >= 20]
        ax.plot(agg.index, agg["correct"] / agg["matches"], marker="o", lw=2, color=color,
                label=f"{tercile} third of runs")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("round")
    ax.set_ylabel("fraction of that round's matches that are correct")
    ax.set_title("Precision by round (rounds with >= 20 matches)")
    ax.legend()

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    _save_and_close(f"percolation_dynamics_{_sanitize(label)}")


def mean_degree(graph_gen_func, n_samples=10):
    """Average G1 mean degree over a few samples, without touching the global RNG."""
    state = np.random.get_state()
    np.random.seed(0)
    deg = np.mean([graph_gen_func()[0].sum(1).mean() for _ in range(n_samples)])
    np.random.set_state(state)
    return deg


if __name__ == "__main__":
    summary = []
    for graph_gen_func, n_seeds in CASES:
        label = f"{graph_gen_func.__name__} ({n_seeds} seeds, mean deg {mean_degree(graph_gen_func):.1f})"
        runs, rounds = collect(graph_gen_func, n_seeds)
        runs = add_tercile(runs)

        stem = _sanitize(graph_gen_func.__name__)
        runs.to_csv(_get_run_dir() / f"percolation_runs_{stem}.csv", index=False)
        rounds.to_csv(_get_run_dir() / f"percolation_rounds_{stem}.csv", index=False)

        summary.append(report(runs, label))
        plot_case(runs, rounds, label)

    summary = pd.DataFrame(summary)
    summary.to_csv(_get_run_dir() / "percolation_summary.csv", index=False)
    print("\n=== summary across graphs ===")
    print(summary.round(2).to_string(index=False))
