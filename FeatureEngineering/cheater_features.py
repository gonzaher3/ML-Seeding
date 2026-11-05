"""
"Cheater" seed-set features that use S2 and / or the true permutation.
Diagnostics only (an upper bound on what G1-only features could do); never
model inputs for seed selection. Columns are prefixed CHEAT_PREFIX, and
model.feature_frame drops them unless allow_cheat=True.

Tiers (nothing comes from a matcher run):
  cheat_s2_ / cheat_s2x_ : the base / extra seed features in G2 with S2
  cheat_h_ / cheat_hx_   : the same features on the shared-edge graph
                           H = G1 AND aligned G2, with S1
  cheat_m_               : starting scores (u, v) = #seed pairs (s, s') with
                           u ~ s in G1 and v ~ s' in G2; correct = (u, perm[u])

CHEAT_FEATURE_VERSION is part of the add-on file name; bump it when these change.
  1 : initial set
"""
import networkx as nx
import numpy as np

from FeatureEngineering.data import compute_single_graph_seed_features
from FeatureEngineering.extra_features import compute_extra_seed_features, compute_graph_context

CHEAT_FEATURE_VERSION = "1"
CHEAT_PREFIX = "cheat_"


def _graph_bundle(A):
    """networkx graph, clustering and extra-feature context of adjacency A."""
    G = nx.from_numpy_array(A)
    return {"nx": G, "clustering": nx.clustering(G), "ctx": compute_graph_context(A)}


def compute_cheater_context(G1, G2_shuffled, optimal_perm):
    """Per-graph pieces reused by every seed set of that graph."""
    A1 = (np.asarray(G1) > 0).astype(np.int32)
    A2 = (np.asarray(G2_shuffled) > 0).astype(np.int32)
    perm = np.asarray(optimal_perm)
    H = A1 & A2[np.ix_(perm, perm)]  # edges present in both graphs, G1 labels
    return {"A1": A1, "A2": A2, "H_adj": H, "perm": perm, "G2": _graph_bundle(A2), "H": _graph_bundle(H)}


def _seed_features(bundle, seeds, base_prefix, extra_prefix):
    out = {f"{base_prefix}{k}": v
           for k, v in compute_single_graph_seed_features(bundle["nx"], seeds, bundle["clustering"]).items()}
    out.update({f"{extra_prefix}{k}": v for k, v in compute_extra_seed_features(bundle["ctx"], seeds).items()})
    return out


def _starting_score_features(ctx, seeds_G1):
    """Stats of the matcher's starting scores over non-seed pairs."""
    A1, A2, perm = ctx["A1"], ctx["A2"], ctx["perm"]
    seeds_G2 = perm[seeds_G1]
    M = A1[:, seeds_G1] @ A2[:, seeds_G2].T  # (G1 vertex, G2 vertex) scores
    n = len(perm)
    keep1 = np.ones(n, bool)
    keep1[seeds_G1] = False
    keep2 = np.ones(n, bool)
    keep2[seeds_G2] = False
    rows = np.flatnonzero(keep1)
    correct = M[rows, perm[rows]]
    is_correct = np.zeros((n, n), bool)
    is_correct[rows, perm[rows]] = True
    wrong = M[np.ix_(keep1, keep2)][~is_correct[np.ix_(keep1, keep2)]]

    max_correct = int(correct.max())
    c2, c3 = int((correct >= 2).sum()), int((correct >= 3).sum())
    w2, w3 = int((wrong >= 2).sum()), int((wrong >= 3).sum())
    seed_edges = A1[seeds_G1].sum()
    surviving = ctx["H_adj"][seeds_G1].sum()
    return {
        "correct_ge2": c2,
        "correct_ge3": c3,
        "wrong_ge2": w2,
        "wrong_ge3": w3,
        "precision_ge2": c2 / (c2 + w2) if c2 + w2 else 0.0,
        "precision_ge3": c3 / (c3 + w3) if c3 + w3 else 0.0,
        "max_correct_score": max_correct,
        "wrong_ge_max_correct": int((wrong >= max(max_correct, 1)).sum()),
        "seed_edge_survival": float(surviving / seed_edges) if seed_edges else 0.0,  # share of G1 seed edges also in G2
    }


def compute_cheater_features(ctx, seeds_G1):
    """All cheat_* features for one seed set (S1 = seeds_G1, S2 = perm[S1])."""
    seeds_G1 = np.asarray(seeds_G1, dtype=int)
    seeds_G2 = ctx["perm"][seeds_G1]
    p = CHEAT_PREFIX
    out = _seed_features(ctx["G2"], seeds_G2, f"{p}s2_", f"{p}s2x_")
    out.update(_seed_features(ctx["H"], seeds_G1, f"{p}h_", f"{p}hx_"))
    out.update({f"{p}m_{k}": v for k, v in _starting_score_features(ctx, seeds_G1).items()})
    return out
