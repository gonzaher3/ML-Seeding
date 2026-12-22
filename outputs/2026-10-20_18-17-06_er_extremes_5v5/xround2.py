"""
Round 2: targeted G1-only features for "is there a clean strong start?", exact under the ER noise model.
Correct-pair scores of different vertices use different G2 edges, so they are independent:
  P(some correct pair starts >= k) = 1 - prod_t P(Bin(c_t, q1) < k).
Wrong pairs (t, w) are treated as independent (approximation).
"""
import numpy as np
import pandas as pd
from scipy import stats as st

from xtreme import OUT, Q1, Q0, cache_jobs, regen_graph

MAXC = 10  # c_t <= 9 seeds


def lt_table(k):
    """T[a, c] = P(Bin(a, q1) + Bin(c - a, q0) < k): wrong pair sharing a of t's c seeds."""
    T = np.ones((MAXC, MAXC))
    for c in range(MAXC):
        for a in range(c + 1):
            T[a, c] = sum(st.binom.pmf(x, a, Q1) * st.binom.pmf(y, c - a, Q0)
                          for x in range(k) for y in range(k - x))
    return T


LT = {k: lt_table(k) for k in (3, 4)}


def round2_features(A, S):
    n = len(A)
    U = np.setdiff1d(np.arange(n), S)
    C = A[np.ix_(U, S)].astype(int)
    c = C.sum(1)
    shared = C @ C.T
    off = ~np.eye(len(U), dtype=bool)
    cc = np.broadcast_to(c[:, None], shared.shape)
    f = {}
    for k in (2, 3, 4):
        f[f"r2.p_some_correct_ge{k}"] = 1 - np.prod(st.binom.cdf(k - 1, c, Q1))
        if k in LT:
            p_lt = LT[k][shared, cc][off]
            p_none = np.exp(np.log(np.clip(p_lt, 1e-300, 1)).sum())
            f[f"r2.p_no_wrong_ge{k}"] = p_none
            f[f"r2.p_clean_start{k}"] = f[f"r2.p_some_correct_ge{k}"] * p_none
            f[f"r2.expected_wrong_ge{k}"] = (1 - p_lt).sum()
    top = np.argmax(c)
    f["r2.p_top_vertex_correct_ge3"] = 1 - st.binom.cdf(2, c[top], Q1)
    f["r2.expected_correct_ge3_minus_wrong_ge3"] = (1 - st.binom.cdf(2, c, Q1)).sum() - f["r2.expected_wrong_ge3"]
    return f


if __name__ == "__main__":
    runs = pd.read_pickle(OUT / "replay.pkl")
    feats = pd.read_pickle(OUT / "features.pkl")
    seeds = {j["index"]: j["seed"] for j in cache_jobs()}
    rows = []
    for g in sorted(feats.graph_id.unique()):
        G1, _, _ = regen_graph(seeds[g])
        A = np.asarray(G1, dtype=float)
        for r in runs[runs.graph_id == g].itertuples():
            rows.append({"graph_id": g, "seed_set": r.seed_set, **round2_features(A, r.seeds_G1)})
    out = pd.DataFrame(rows)
    out.to_pickle(OUT / "round2.pkl")
    print(out.describe().T.round(4))
