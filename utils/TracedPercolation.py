"""
Traced copy of ExpandWhenStuck.graph_match_percolation: same logic and RNG
calls (so the same perm from the same RNG state), plus a per-match trace.
Used for round-1 labels in traced datasets and by investigations.
"""
import numpy as np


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


def round1_stats(matches, optimal_perm):
    """Fraction of all vertices matched in round 1 (right or wrong) and matched correctly."""
    n = len(optimal_perm)
    r1 = [(a, b) for rnd, _, a, b in matches if rnd == 1]
    correct = sum(optimal_perm[a] == b for a, b in r1)
    return {"round1_coverage": len(r1) / n, "round1_correct": correct / n}
