"""
Extra seed-set features (G1 and the G1 seeds only), stored in traced datasets
as "extra_*" columns alongside the v6 base features.

Witness = a seed neighbour of a non-seed vertex; k_v = number of seeds
adjacent to non-seed v. Cascades are bootstrap percolation on G1 from the
seeds: a vertex activates once it has >= threshold active neighbours.

EXTRA_FEATURE_VERSION is part of the traced-dataset cache fingerprint; bump
it whenever these features change.
  1 : initial set
"""
import networkx as nx
import numpy as np
from scipy.sparse.csgraph import shortest_path


EXTRA_FEATURE_VERSION = "1"
EXTRA_PREFIX = "extra_"


def compute_graph_context(G1):
    """Per-graph arrays the extra features reuse (G1 dense adjacency)."""
    A = (np.asarray(G1) > 0).astype(np.int32)
    D = shortest_path(A, unweighted=True, directed=False)
    with np.errstate(divide="ignore"):
        inv_d = np.where(np.isfinite(D) & (D > 0), 1.0 / D, 0.0)
    G_nx = nx.from_numpy_array(A)
    return {
        "A": A,
        "D": D,
        "deg": A.sum(1),
        "harmonic": inv_d.sum(1),
        "lcc": max(nx.connected_components(G_nx), key=len),
    }


def _cascade(A, seeds, threshold):
    """Active fraction after each step (synchronous), until nothing changes."""
    active = np.zeros(A.shape[0], bool)
    active[seeds] = True
    fracs = []
    while True:
        new = (~active) & (A @ active >= threshold)
        if not new.any():
            return fracs, active.mean()
        active |= new
        fracs.append(active.mean())


def compute_extra_seed_features(ctx, seeds):
    """Dict of extra features (unprefixed names) for one G1 seed set."""
    A, D, deg = ctx["A"], ctx["D"], ctx["deg"]
    seeds = np.asarray(seeds, dtype=int)
    n = A.shape[0]
    non_seed = np.ones(n, bool)
    non_seed[seeds] = False
    ns_idx = np.flatnonzero(non_seed)

    k = A[:, seeds].sum(1)
    k_ns = k[non_seed]
    sum_k, covered = k_ns.sum(), (k_ns >= 1).sum()

    # Distances non-seed -> seed
    Dn = D[non_seed][:, seeds]
    nearest = Dn.min(1)
    sig = np.where(Dn > 3, 4, Dn).astype(np.int8)
    _, inv, counts = np.unique(sig, axis=0, return_inverse=True, return_counts=True)

    # Common non-seed neighbours of each seed pair
    C = A[seeds][:, non_seed]
    common = (C @ C.T)[np.triu_indices(len(seeds), 1)]
    seed_deg = deg[seeds]

    # Adamic-Adar over seed pairs: shared non-seed neighbour w counts 1 / log(deg w)
    w_weight = 1.0 / np.log(np.maximum(deg[non_seed], 2))
    aa = ((C * w_weight) @ C.T)[np.triu_indices(len(seeds), 1)]

    fr2, final2 = _cascade(A, seeds, 2)
    fr3, final3 = _cascade(A, seeds, 3)
    at = lambda fr, final, i: fr[i] if i < len(fr) else final

    # Likely early matches: W2 / W3 = non-seeds with >= 2 / >= 3 seed neighbours
    W2 = ns_idx[k_ns >= 2]
    W3 = ns_idx[k_ns >= 3]
    A_W3_W2 = A[np.ix_(W3, W2)]
    matched = np.zeros(n, bool)
    matched[seeds] = True
    matched[W2] = True
    next_ge3 = int(((~matched) & (A @ matched >= 3)).sum())

    return {
        # Strong start (witness counts)
        "strong2": int((k_ns >= 2).sum()),
        "strong3": int((k_ns >= 3).sum()),
        "max_seed_nbrs": int(k_ns.max()),
        "witness_overlap": float((sum_k - covered) / sum_k) if sum_k else 0.0,
        "witness_pair_mass": float((k_ns * (k_ns - 1) / 2).mean()),
        "adamic_adar": float(aa.mean()) if len(aa) else 0.0,
        # Cascades
        "cascade_r2_step2": at(fr2, final2, 1),
        "cascade_r2_step3": at(fr2, final2, 2),
        "cascade_r2_final": final2,
        "cascade_r2_steps": len(fr2),
        "cascade_r3_step2": at(fr3, final3, 1),
        "cascade_r3_final": final3,
        "cascade_r3_steps": len(fr3),
        # Reach / coverage
        "seed_harmonic_mean": float(ctx["harmonic"][seeds].mean()),
        "seed_nonseed_deg_mean": float(C.sum(1).mean()),
        "three_hop_seed_count": float((Dn <= 3).sum(1).mean()),
        "nearest_seed_dist_reachable": float(nearest[np.isfinite(nearest)].mean()),
        "signature_unique_r3": float((counts[inv.ravel()] == 1).mean()),
        # Crowding
        "crowding_pairs": float((common ** 2).sum() / common.sum()) if common.sum() else 0.0,
        "crowding_deg": float((seed_deg ** 2).sum() / seed_deg.sum()) if seed_deg.sum() else 0.0,
        # Links among likely early matches
        "W2_edges": int(A[np.ix_(W2, W2)].sum() // 2),
        "W3_W2_edges": int(A_W3_W2.sum() - A[np.ix_(W3, W3)].sum() // 2),
        "next_ge3": next_ge3,
        # Wasted seeds
        "seeds_deg_le1": int((seed_deg <= 1).sum()),
        "seeds_outside_lcc": int(sum(s not in ctx["lcc"] for s in seeds)),
        "seed_seed_edges": int(A[np.ix_(seeds, seeds)].sum() // 2),
    }
