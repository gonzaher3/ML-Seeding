"""
One-off check of ExpandWhenStuck.py against Kazemi, Hassani & Grossglauser,
"Growing a Graph Matching from a Handful of Seeds" (VLDB 2015), Algorithm 3,
and of what the outer (expand-when-stuck) loop adds.

Runs three matchers on the same graphs and seed sets:
  none  - round 1 only: graph_match_percolation(..., ExpandWhenStuck=False)
  repo  - graph_match_percolation as coded (line-for-line copy, traced)
  paper - Algorithm 3 as written (paper_expand_when_stuck)
and checks paper_expand_when_stuck against a dict-based reference version.

Run from the project root:
    python -m investigations.expand_when_stuck_check
"""
import heapq
import random
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import *
from ExpandWhenStuck import graph_match_percolation
from Experiments import run_parallel
from FeatureEngineering.data import build_grouped_jobs
from utils.SeedingMethods import random_seeds
from utils.Plotting import _get_run_dir, _save_and_close
from investigations.percolation_dynamics import CASES, mean_degree

N_GRAPHS = 50
K_SEED_SETS = 10
N_REFERENCE_CHECKS = 3  # graphs per case compared with the dict-based reference
VARIANTS = ["none", "repo", "paper"]
LABELS = {"none": "round 1 only (no outer loop)", "repo": "repo ExpandWhenStuck", "paper": "paper's Algorithm 3"}
COLORS = {"none": "#2a78d6", "repo": "#eb6834", "paper": "#1baf7a"}
_BIG = 10**9


def paper_expand_when_stuck(A, B, seeds, r=2, expand=True, deterministic=False):
    """
    Algorithm 3 in the repo's numpy style. Each pair spreads marks at most once
    (used set Z, lines 5 and 9-10); when stuck, only unused, unmatched
    neighbouring pairs of matched pairs spread (line 11).
    Ties: highest score, then smallest degree gap, then random (same RNG calls
    as the repo) or, if deterministic, the smallest (a, b).
    Returns (perm, matches, n_rounds); matches = (round, score, a, b) per non-seed match.
    """
    A = np.asarray(A)
    B = np.asarray(B)
    n = A.shape[0]
    seeds = np.asarray(seeds, dtype=int)

    neighbors_A = [np.flatnonzero(A[i]) for i in range(n)]
    neighbors_B = [np.flatnonzero(B[i]) for i in range(n)]
    deg_A = np.sum(A, axis=1)
    deg_B = np.sum(B, axis=1)

    M = np.zeros((n, n), dtype=np.int64)   # marks; matched rows / cols set to -_BIG
    used = np.zeros((n, n), dtype=bool)    # Z
    near = np.zeros((n, n), dtype=bool)    # neighbouring pair of some matched pair
    free_A = np.ones(n, dtype=bool)
    free_B = np.ones(n, dtype=bool)

    def spread(a, b):
        used[a, b] = True
        M[np.ix_(neighbors_A[a], neighbors_B[b])] += 1

    def add_match(a, b):
        free_A[a] = free_B[b] = False
        M[a, :] = -_BIG
        M[:, b] = -_BIG
        near[np.ix_(neighbors_A[a], neighbors_B[b])] = True

    # Line 1: seeds are matched and form the first candidate set A
    for a, b in seeds:
        add_match(a, b)
    candidates_A = seeds
    matches = []
    n_rounds = 0

    while len(candidates_A) > 0:
        n_rounds += 1

        # Lines 4-5: every unused pair in A spreads once
        for a, b in candidates_A:
            if not used[a, b]:
                spread(a, b)

        # Lines 6-10: match the best pair; it spreads only if still unused
        while np.max(M) >= r:
            max_score = np.max(M)
            candidates = np.argwhere(M == max_score)
            if len(candidates) > 1:
                degree_diff = np.abs(deg_A[candidates[:, 0]] - deg_B[candidates[:, 1]])
                best = np.where(degree_diff == np.min(degree_diff))[0]
                chosen = candidates[best[0] if deterministic else np.random.choice(best)]
            else:
                chosen = candidates[0]
            a, b = chosen
            matches.append((n_rounds, int(max_score), a, b))
            add_match(a, b)
            if not used[a, b]:
                spread(a, b)

        if not expand:
            break

        # Line 11: unused, unmatched neighbouring pairs of matched pairs
        candidates_A = np.argwhere(near & ~used & free_A[:, None] & free_B[None, :])

    perm = np.full(n, -1, dtype=int)
    perm[seeds[:, 0]] = seeds[:, 1]
    for _, _, a, b in matches:
        perm[a] = b
    return perm, matches, n_rounds


def reference_expand_when_stuck(G1, G2, seeds, r=2, rng=None):
    """Dict-based Algorithm 3 reference (pasted by the user), unchanged. G1, G2: node -> set of neighbours."""
    rng = rng or random.Random(0)
    deg1 = {u: len(G1[u]) for u in G1}
    deg2 = {v: len(G2[v]) for v in G2}

    score = defaultdict(int)
    used = set()
    m1, m2 = {}, {}
    heap = []

    def spread(i, j):
        for a in G1[i]:
            if a in m1:
                continue
            for b in G2[j]:
                if b in m2:
                    continue
                s = score[(a, b)] + 1
                score[(a, b)] = s
                if s >= r:
                    heapq.heappush(heap, (-s, abs(deg1[a] - deg2[b]), rng.random(), a, b))

    for i, j in seeds:
        m1[i] = j
        m2[j] = i
    A = list(seeds)

    while A:
        for pair in A:
            if pair not in used:
                used.add(pair)
                spread(*pair)

        while heap:
            neg_s, _, _, a, b = heapq.heappop(heap)
            if a in m1 or b in m2:
                continue
            if -neg_s != score[(a, b)]:
                continue
            m1[a] = b
            m2[b] = a
            if (a, b) not in used:
                used.add((a, b))
                spread(a, b)

        A = set()
        for i, j in m1.items():
            for a in G1[i]:
                if a in m1:
                    continue
                for b in G2[j]:
                    if b not in m2 and (a, b) not in used:
                        A.add((a, b))
        A = list(A)

    return m1


class _ZeroRNG:
    """random() is always 0, so the reference breaks ties by smallest (a, b)."""

    def random(self):
        return 0.0


def repo_support_trace(A, B, seeds, r=2):
    """
    graph_match_percolation (ExpandWhenStuck=True) copied line for line, plus a
    count of how many times each pair has spread marks.
    Returns (perm, matches, n_rounds); matches = (round, score, distinct supporters, a, b).
    """
    A = np.asarray(A)
    B = np.asarray(B)
    n = A.shape[0]
    seeds = np.asarray(seeds, dtype=int)

    Z = seeds.copy()
    M = np.zeros((n, n), dtype=np.int16)
    mask = np.array(-n * n).astype(np.int16)  # same wrapped value the repo stores
    neighbors_A = [np.flatnonzero(A[i]) for i in range(n)]
    neighbors_B = [np.flatnonzero(B[i]) for i in range(n)]
    deg_A = np.sum(A, axis=1)
    deg_B = np.sum(B, axis=1)
    spread_count = np.zeros((n, n), dtype=np.int32)

    for a, b in seeds:
        M[a, :] = mask
        M[:, b] = mask

    current_seeds = seeds.copy()
    matches = []
    n_rounds = 0

    while len(current_seeds) > 0:
        n_rounds += 1
        for a_seed, b_seed in current_seeds:
            A_adj = neighbors_A[a_seed]
            B_adj = neighbors_B[b_seed]
            if len(A_adj) == 0 or len(B_adj) == 0:
                continue
            M[np.ix_(A_adj, B_adj)] += 1
            spread_count[a_seed, b_seed] += 1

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

            # Score = spread events from neighbouring pairs; distinct = how many pairs
            support = spread_count[np.ix_(neighbors_A[a_match], neighbors_B[b_match])]
            assert support.sum() == max_score
            matches.append((n_rounds, int(max_score), int((support > 0).sum()), a_match, b_match))

            A_adj = neighbors_A[a_match]
            B_adj = neighbors_B[b_match]
            if len(A_adj) > 0 and len(B_adj) > 0:
                M[np.ix_(A_adj, B_adj)] += 1
                spread_count[a_match, b_match] += 1

            M[a_match, :] = mask
            M[:, b_match] = mask
            Z = np.vstack((Z, [a_match, b_match]))

        old_seeds = current_seeds.copy()
        current_seeds = np.argwhere((M > 0) & (M < r))
        if len(current_seeds) == len(old_seeds) and np.array_equal(current_seeds, old_seeds):
            break

    order = np.argsort(Z[:, 0])
    Z = Z[order]
    perm = np.full(n, -1, dtype=int)
    perm[Z[:, 0]] = Z[:, 1]
    return perm, matches, n_rounds


def to_adjacency_dict(G):
    """Dense adjacency matrix -> {node: set of neighbours}."""
    return {i: set(np.flatnonzero(G[i]).tolist()) for i in range(len(G))}


def summarize(variant, perm, matches, n_rounds, optimal_perm, n_seeds):
    """One row of outcome counts for one matcher on one seed set."""
    expansion = [m for m in matches if m[0] >= 2]
    row = {
        "variant": variant,
        "match_ratio": np.mean(perm == optimal_perm),
        "n_matched": int((perm != -1).sum()) - n_seeds,
        "n_correct": int((perm == optimal_perm).sum()) - n_seeds,
        "n_rounds": n_rounds,
        "n_expansion": len(expansion),
        "n_expansion_correct": sum(optimal_perm[m[-2]] == m[-1] for m in expansion),
    }
    if variant == "repo":
        under = [m for m in matches if m[2] < 2]
        row["n_under"] = len(under)
        row["n_under_correct"] = sum(optimal_perm[m[-2]] == m[-1] for m in under)
    return row


def run_check_trial(job):
    """One graph pair, K seed sets; each seed set runs all three matchers from the same RNG state."""
    np.random.seed(job["seed"])
    G1, G2_shuffled, optimal_perm = job["graph_gen_func"]()
    n_seeds = job["seed_count"]

    rows, checks = [], []
    for seed_set in range(job["k_seed_sets"]):
        seeds_G1, seeds_G2 = random_seeds(G1, G2_shuffled, n_seeds, optimal_perm)
        seeds = np.column_stack((seeds_G1, seeds_G2))
        state = np.random.get_state()

        perm_repo, matches_repo, rounds_repo = repo_support_trace(G1, G2_shuffled, seeds)
        end_state = np.random.get_state()

        np.random.set_state(state)
        perm_none = graph_match_percolation(G1, G2_shuffled, seeds, ExpandWhenStuck=False)

        np.random.set_state(state)
        perm_paper, matches_paper, rounds_paper = paper_expand_when_stuck(G1, G2_shuffled, seeds)

        check = {
            # Round 1 is the same algorithm in both, so the same matches in the same order
            "round1_identical": [m[-2:] for m in matches_repo if m[0] == 1]
            == [m[-2:] for m in matches_paper if m[0] == 1],
        }
        if seed_set < 2:
            np.random.set_state(state)
            check["repo_copy_ok"] = np.array_equal(perm_repo, graph_match_percolation(G1, G2_shuffled, seeds))
            np.random.set_state(state)
            check["paper_round1_ok"] = np.array_equal(
                perm_none, paper_expand_when_stuck(G1, G2_shuffled, seeds, expand=False)[0])
        if seed_set == 0 and job["index"] < N_REFERENCE_CHECKS:
            perm_det = paper_expand_when_stuck(G1, G2_shuffled, seeds, deterministic=True)[0]
            m1 = reference_expand_when_stuck(
                to_adjacency_dict(G1), to_adjacency_dict(G2_shuffled),
                [(int(a), int(b)) for a, b in seeds], rng=_ZeroRNG())
            perm_ref = np.full(len(optimal_perm), -1, dtype=int)
            for a, b in m1.items():
                perm_ref[a] = b
            check["matches_reference"] = np.array_equal(perm_det, perm_ref)
        checks.append(check)

        for row in [
            summarize("none", perm_none, [], 1, optimal_perm, n_seeds),
            summarize("repo", perm_repo, matches_repo, rounds_repo, optimal_perm, n_seeds),
            summarize("paper", perm_paper, matches_paper, rounds_paper, optimal_perm, n_seeds),
        ]:
            row.update(graph_id=job["index"], seed_set=seed_set)
            rows.append(row)

        # Continue the RNG as the real pipeline would (after one repo run)
        np.random.set_state(end_state)

    return job["index"], (rows, checks)


def short_name(func):
    """Readable graph name for tables and plots."""
    name = func.__name__
    if name == "gen_ER_graphs":
        return "ER"
    if name.startswith("gen_ER_graphs_p"):
        return f"sparse ER (p={func.p:g})"
    if name.startswith("gen_IER_graphs"):
        return f"IER b{func.beta_b:g}"
    if name == "gen_PAPER_graphs":
        return "PAPER"
    return name


def summarize_case(runs, label, deg):
    """Per-graph-type summary across all runs."""
    by = {v: runs[runs["variant"] == v].set_index(["graph_id", "seed_set"]) for v in VARIANTS}
    out = {"label": label, "mean_degree": deg}
    for v in VARIANTS:
        r = by[v]
        out[f"match_ratio_{v}"] = r["match_ratio"].mean()
        out[f"precision_{v}"] = r["n_correct"].sum() / max(r["n_matched"].sum(), 1)
        out[f"rounds_{v}"] = r["n_rounds"].mean()
    for v in ["repo", "paper"]:
        r = by[v]
        out[f"expansion_matches_{v}"] = r["n_expansion"].mean()
        out[f"expansion_precision_{v}"] = (
            r["n_expansion_correct"].sum() / r["n_expansion"].sum() if r["n_expansion"].sum() else np.nan)
        out[f"gain_{v}"] = (r["match_ratio"] - by["none"]["match_ratio"]).mean()
    diff = by["paper"]["match_ratio"] - by["repo"]["match_ratio"]
    out["paper_minus_repo"] = diff.mean()
    out["paper_better_share"] = (diff > 0).mean()
    out["repo_better_share"] = (diff < 0).mean()
    out["repo_under_share"] = by["repo"]["n_under"].sum() / max(by["repo"]["n_matched"].sum(), 1)
    out["repo_under_precision"] = (
        by["repo"]["n_under_correct"].sum() / by["repo"]["n_under"].sum() if by["repo"]["n_under"].sum() else np.nan)
    return out


def plot(summary):
    """Match ratio per matcher, precision of outer-loop matches, and repo rule violations."""
    s = summary.sort_values("mean_degree").reset_index(drop=True)
    y = np.arange(len(s))
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.5), sharey=True)
    fig.suptitle("ExpandWhenStuck: what the outer loop adds, repo code vs the paper's Algorithm 3 "
                 f"({N_GRAPHS} graphs x {K_SEED_SETS} random seed sets per graph type)")

    # 1. Final match ratio per matcher
    ax = axes[0]
    for i, row in s.iterrows():
        vals = [row[f"match_ratio_{v}"] for v in VARIANTS]
        ax.plot([min(vals), max(vals)], [i, i], color="#c8c7c2", lw=2, zorder=1)
    for v in VARIANTS:
        ax.scatter(s[f"match_ratio_{v}"], y, s=70, color=COLORS[v], edgecolor="white",
                   linewidth=1.5, zorder=2, label=LABELS[v])
    ax.set_yticks(y, s["label"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("mean final match ratio\n(dense graphs: all three dots coincide)")
    ax.set_title("Final match ratio")

    # 2. Precision of matches made after round 1
    ax = axes[1]
    for v in ["repo", "paper"]:
        ax.scatter(s[f"expansion_precision_{v}"], y, s=70, color=COLORS[v], edgecolor="white",
                   linewidth=1.5, zorder=2)
    count = lambda x: f"{x:.1f}" if x < 10 else f"{x:.0f}"
    for i, row in s.iterrows():
        ax.text(1.0, i, f"  {count(row['expansion_matches_repo'])} / {count(row['expansion_matches_paper'])}",
                va="center", fontsize=8, color="#52514e")
    ax.set_xlim(0, 1.18)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel("fraction of matches made after round 1 that are correct\n"
                  "(right: mean number of such matches per run, repo / paper)")
    ax.set_title("Precision of the outer loop's matches")

    # 3. Repo matches whose score >= 2 comes from fewer than 2 distinct pairs
    ax = axes[2]
    ax.barh(y, s["repo_under_share"], color=COLORS["repo"], height=0.6)
    for i, row in s.iterrows():
        note = f"  {row['repo_under_share']:.0%}"
        if not np.isnan(row["repo_under_precision"]):
            note += f" ({row['repo_under_precision']:.0%} of them correct)"
        ax.text(row["repo_under_share"], i, note, va="center", fontsize=8, color="#52514e")
    ax.set_xlim(0, max(0.5, s["repo_under_share"].max() * 1.6))
    ax.set_xlabel("share of the repo's matches backed by fewer than 2 distinct pairs")
    ax.set_title("Repo matches that break the r = 2 rule")

    for ax in axes:
        ax.grid(alpha=0.3, axis="x")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.95), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save_and_close("expand_when_stuck_check")


if __name__ == "__main__":
    summary, all_checks = [], []
    for graph_gen_func, n_seeds in CASES:
        deg = mean_degree(graph_gen_func)
        label = f"{short_name(graph_gen_func)} (deg {deg:.1f}, {n_seeds} seeds)"
        print(f"\n=== {label} ===")
        jobs = build_grouped_jobs([graph_gen_func], [random_seeds], [n_seeds],
                                  [graph_match_percolation], N_GRAPHS, K_SEED_SETS)
        results = run_parallel(jobs, run_check_trial, label="graphs")
        runs = pd.DataFrame([r for rows, _ in results for r in rows])
        checks = pd.DataFrame([c for _, cs in results for c in cs])
        runs.to_csv(_get_run_dir() / f"ews_check_runs_{graph_gen_func.__name__}.csv", index=False)

        for col in checks.columns:
            ok = checks[col].dropna().astype(bool)
            print(f"  check {col}: {ok.sum()}/{len(ok)} passed")
            all_checks.append({"graph": label, "check": col, "passed": int(ok.sum()), "total": len(ok)})

        row = summarize_case(runs, label, deg)
        summary.append(row)
        print(f"  mean match ratio  none {row['match_ratio_none']:.3f}  repo {row['match_ratio_repo']:.3f}"
              f"  paper {row['match_ratio_paper']:.3f}")

    summary = pd.DataFrame(summary)
    summary.to_csv(_get_run_dir() / "ews_check_summary.csv", index=False)
    pd.DataFrame(all_checks).to_csv(_get_run_dir() / "ews_check_checks.csv", index=False)

    pd.set_option("display.width", 250)
    print("\n=== summary ===")
    cols = ["label", "match_ratio_none", "match_ratio_repo", "match_ratio_paper",
            "precision_repo", "precision_paper", "expansion_precision_repo", "expansion_precision_paper",
            "rounds_repo", "rounds_paper", "paper_better_share", "repo_better_share",
            "repo_under_share", "repo_under_precision"]
    print(summary[cols].round(3).to_string(index=False))
    plot(summary)
