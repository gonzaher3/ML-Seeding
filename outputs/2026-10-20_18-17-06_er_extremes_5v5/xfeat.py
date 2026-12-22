"""
Feature catalogue for the ER extremes deep dive (scratch).

Column names are "<family>.<name>". FAMILY_TIER gives each family's tier:
  A = allowed (G1 + S1, or whole-graph G1 / G2 stats)
  A-sim = allowed if the noise model (p, rho) is known: simulates G2 from G1
  B = diagnostic only (uses S2 or the true permutation)
  C = how the actual matcher run unfolded (outcome-adjacent)
  placebo = pure noise, to calibrate how often 5 vs 5 separates by chance
"""
import numpy as np
import networkx as nx
from scipy import stats as st
from scipy.sparse.csgraph import shortest_path
from scipy.special import comb, logsumexp

FAMILY_TIER = {
    "repo": "A", "g1": "A", "g2": "A", "gdiff": "A",
    "deg": "A", "nbr": "A", "witness": "A", "wclust": "A", "pairs": "A", "clust": "A",
    "cent": "A", "group": "A", "cover": "A", "spec": "A", "diff": "A", "boot": "A",
    "comm": "A", "sig": "A", "tie": "A",
    "expect": "A-sim", "thin": "A-sim", "simland": "A-sim", "earlysim": "A-sim", "selfsim": "A-sim", "r2": "A-sim",
    "s2": "B", "signal": "B", "land": "B", "iboot": "B", "realized": "B",
    "run": "C", "luck": "C",
    "placebo": "placebo",
}


# ---------------------------------------------------------------- helpers

def bootstrap_sizes(adj, seeds, r):
    """Bootstrap percolation from seeds (activate vertices with >= r active neighbours).
    Returns cumulative active counts per generation; index 0 = the seeds."""
    active = np.zeros(adj.shape[0], dtype=adj.dtype)
    active[seeds] = 1
    sizes = [int(active.sum())]
    while True:
        new = (adj @ active >= r) & (active == 0)
        if not new.any():
            return sizes
        active[new] = 1
        sizes.append(int(active.sum()))


def bp_summary(sizes, n):
    """gen1 = newly active in generation 1; gen2 = active after 2 generations."""
    return {
        "gen1": sizes[1] - sizes[0] if len(sizes) > 1 else 0,
        "gen2": sizes[min(2, len(sizes) - 1)],
        "final": sizes[-1],
        "gens": len(sizes) - 1,
        "full": float(sizes[-1] >= 0.9 * n),
    }


def landscape(Af, Bf, S, T, opt, deg1, deg2):
    """Starting score landscape (scores straight from the seeds) split into correct / wrong pairs."""
    n = len(Af)
    rows = np.setdiff1d(np.arange(n), S)
    cols = np.setdiff1d(np.arange(n), T)
    Mf = (Af[np.ix_(rows, S)] @ Bf[np.ix_(cols, T)].T)
    col_pos = np.full(n, -1)
    col_pos[cols] = np.arange(len(cols))
    cr = col_pos[opt[rows]]
    ar = np.arange(len(rows))
    corr = Mf[ar, cr]
    wrong = Mf.copy()
    wrong[ar, cr] = -1

    top = Mf.max()
    at_top = Mf == top
    dd = np.abs(deg1[rows][:, None] - deg2[cols][None, :])
    best = at_top & (dd == dd[at_top].min())
    max_c, max_w = corr.max(), wrong.max()
    return {
        "correct_ge2": (corr >= 2).sum(), "correct_ge3": (corr >= 3).sum(),
        "wrong_ge2": (wrong >= 2).sum(), "wrong_ge3": (wrong >= 3).sum(),
        "max_score": top, "n_at_max": at_top.sum(), "correct_at_max": (corr == top).sum(),
        "first_pick_p_correct": best[ar, cr].sum() / best.sum(),
        "max_correct": max_c, "max_wrong": max_w, "margin": max_c - max_w,
        "margin_pos": float(max_c > max_w),
        "n_wrong_ge_max_correct": (wrong >= max_c).sum(),
    }


def agg(prefix, x):
    """mean / min / max of a vector."""
    return {f"{prefix}_mean": np.mean(x), f"{prefix}_min": np.min(x), f"{prefix}_max": np.max(x)}


# ---------------------------------------------------------------- whole graph

def whole_graph_feats(Af, G, D, comms):
    n = len(Af)
    deg = Af.sum(1)
    m = deg.sum() / 2
    eig = np.linalg.eigvalsh(Af)
    leig = np.linalg.eigvalsh(np.diag(deg) - Af)
    A2 = Af @ Af
    tri = np.einsum("ij,ji->", A2, Af) / 6
    c4 = (np.einsum("ij,ji->", A2, A2) - 2 * (deg * (deg - 1)).sum() - 2 * m) / 8
    core = nx.core_number(G)
    corev = np.array([core[i] for i in range(n)])
    hist = np.bincount(deg.astype(int))
    p = hist[hist > 0] / n
    srt = np.sort(deg)
    finite = np.isfinite(D)
    return {
        "edges": m, "deg_mean": deg.mean(), "deg_std": deg.std(), "deg_min": deg.min(),
        "deg_max": deg.max(), "deg_skew": st.skew(deg), "deg_entropy": -(p * np.log2(p)).sum(),
        "deg_gini": (2 * np.arange(1, n + 1) - n - 1) @ srt / (n * srt.sum()),
        "n_deg_le_15": (deg <= 15).sum(),
        "triangles": tri, "squares": c4,
        "transitivity": 3 * tri / ((deg * (deg - 1)).sum() / 2),
        "avg_clustering": nx.average_clustering(G),
        "assortativity": nx.degree_assortativity_coefficient(G),
        "diameter": D[finite].max(), "radius": np.where(finite, D, 0).max(1).min(),
        "avg_path_len": D[np.triu_indices(n, 1)][finite[np.triu_indices(n, 1)]].mean(),
        "lambda1": eig[-1], "lambda2": eig[-2], "lambda_min": eig[0],
        "spectral_gap": eig[-1] - eig[-2], "energy": np.abs(eig).sum(), "log_estrada": logsumexp(eig),
        "alg_connectivity": leig[1], "lap_max": leig[-1],
        "degeneracy": corev.max(), "max_core_size": (corev == corev.max()).sum(),
        "modularity": nx.community.modularity(G, comms), "n_communities": len(comms),
        "n_components": nx.number_connected_components(G),
    }


# ---------------------------------------------------------------- per-graph context

def graph_context(A, B, opt, rng_seed, q1, q0, n_sims=30, n_thin=30):
    """Everything computed once per graph pair."""
    n = len(A)
    Af = np.asarray(A, dtype=float)
    Bf = np.asarray(B, dtype=float)
    deg1, deg2 = Af.sum(1), Bf.sum(1)
    G1 = nx.from_numpy_array(Af)
    G2 = nx.from_numpy_array(Bf)
    D1 = shortest_path(Af, unweighted=True, directed=False)
    D2 = shortest_path(Bf, unweighted=True, directed=False)
    A2 = Af @ Af
    A3 = A2 @ Af
    diam = int(D1[np.isfinite(D1)].max())
    Apow = [np.eye(n), Af]
    for _ in range(2, diam + 1):
        Apow.append(Apow[-1] @ Af)

    # Spectra
    vals, vecs = np.linalg.eigh(Af)
    Utop, lam = vecs[:, ::-1], vals[::-1]
    dinv = 1 / np.sqrt(np.maximum(deg1, 1))
    Lnorm = np.eye(n) - dinv[:, None] * Af * dinv[None, :]
    lvals, lvecs = np.linalg.eigh(Lnorm)

    # Node centralities of G1
    comms1 = nx.community.louvain_communities(G1, seed=0)
    comms2 = nx.community.louvain_communities(G2, seed=0)
    comm_label = np.zeros(n, dtype=int)
    for i, c in enumerate(comms1):
        comm_label[list(c)] = i
    Dz = np.where(np.isfinite(D1), D1, n)
    with np.errstate(divide="ignore"):
        inv = np.where(D1 > 0, 1 / D1, 0)
    katz = np.linalg.solve(np.eye(n) - 0.9 / lam[0] * Af, np.ones(n))
    core = nx.core_number(G1)
    bc = nx.betweenness_centrality(G1)
    pr = nx.pagerank(G1)
    sq = nx.square_clustering(G1)
    cl = nx.clustering(G1)
    cent = {
        "betweenness": np.array([bc[i] for i in range(n)]),
        "closeness": (n - 1) / Dz.sum(1),
        "harmonic": inv.sum(1),
        "eigenvector": np.abs(Utop[:, 0]),
        "pagerank": np.array([pr[i] for i in range(n)]),
        "katz": katz / np.linalg.norm(katz),
        "core": np.array([core[i] for i in range(n)], dtype=float),
        "eccentricity": Dz.max(1),
        "subgraph_log": logsumexp(lam[None, :], b=Utop**2, axis=1),
        "two_hop": ((Af + A2) > 0).sum(1) - 1.0,
        "square_clust": np.array([sq[i] for i in range(n)]),
        "clustering": np.array([cl[i] for i in range(n)]),
        "avg_nbr_deg": (Af @ deg1) / np.maximum(deg1, 1),
        "triangles": (A2 * Af).sum(1) / 2,
    }
    cent_pct = {k: st.rankdata(v) / n for k, v in cent.items()}

    # Diffusion operators
    Pw = Af / np.maximum(deg1, 1)[:, None]
    PPR = 0.15 * np.linalg.inv(np.eye(n) - 0.85 * Pw)  # row s = personalized PageRank from s
    HEAT = (lvecs * np.exp(-2.0 * lvals)) @ lvecs.T
    with np.errstate(divide="ignore"):
        w_aa = np.where(deg1 > 1, 1 / np.log(deg1), 0)
    AA = (Af * w_aa[None, :]) @ Af
    RA = (Af / np.maximum(deg1, 1)[None, :]) @ Af

    # Random draws: thinned G1 (keeps each edge w.p. q1, i.e. a stand-in for the
    # shared-edge graph) and simulated G2 | G1 under the ER noise model
    rng = np.random.default_rng(rng_seed)
    iu = np.triu_indices(n, 1)
    thins, sims = [], []
    for _ in range(n_thin):
        Tm = np.zeros((n, n), dtype=np.float32)
        Tm[iu] = (Af[iu] == 1) & (rng.random(len(iu[0])) < q1)
        thins.append(Tm + Tm.T)
    for _ in range(n_sims):
        u = rng.random(len(iu[0]))
        Sm = np.zeros((n, n), dtype=np.float32)
        Sm[iu] = np.where(Af[iu] == 1, u < q1, u < q0)
        sims.append(Sm + Sm.T)

    # Diagnostic: G2 in G1's labels, and the shared-edge (intersection) graph
    B_al = Bf[np.ix_(opt, opt)]
    Inter = Af * B_al

    # Effective resistance (Laplacian pseudoinverse) and log communicability (exp(A))
    Lplus = np.linalg.pinv(np.diag(deg1) - Af)
    dl = np.diag(Lplus)
    RES = dl[:, None] + dl[None, :] - 2 * Lplus
    LOGCOMM = np.log(np.maximum((Utop * np.exp(lam - lam[0])) @ Utop.T, 1e-300)) + lam[0]

    g1 = whole_graph_feats(Af, G1, D1, comms1)
    g2 = whole_graph_feats(Bf, G2, D2, comms2)
    for g, M_, dg in ((g1, Af, deg1), (g2, Bf, deg2)):
        M2 = M_ @ M_
        jac = M2 / np.maximum(dg[:, None] + dg[None, :] - M2, 1)
        np.fill_diagonal(jac, 0)
        g["max_pair_jaccard"] = jac.max()
        g["n_pairs_jaccard_ge_0.2"] = (jac >= 0.2).sum() / 2
        g["kirchhoff"] = n * np.trace(np.linalg.pinv(np.diag(dg) - M_))
    graph_level = {f"g1.{k}": v for k, v in g1.items()}
    graph_level.update({f"g2.{k}": v for k, v in g2.items()})
    graph_level.update({f"gdiff.{k}": abs(g1[k] - g2[k]) for k in g1})
    graph_level.update({
        "gdiff.sorted_degree_L1": np.abs(np.sort(deg1) - np.sort(deg2)).sum(),
        "gdiff.spectrum_L2": np.linalg.norm(np.sort(vals) - np.sort(np.linalg.eigvalsh(Bf))),
        "gdiff.edge_ratio": deg2.sum() / deg1.sum(),
    })
    up1, up2 = Af[iu], B_al[iu]
    degI = Inter.sum(1)
    graph_level.update({
        "realized.edge_overlap": (up1 * up2).sum() / up1.sum(),
        "realized.corr": np.corrcoef(up1, up2)[0, 1],
        "realized.inter_mean_deg": degI.mean(),
        "realized.inter_min_deg": degI.min(),
        "realized.inter_n_deg_lt2": (degI < 2).sum(),
    })

    return dict(
        n=n, Af=Af, Bf=Bf, opt=opt, deg1=deg1, deg2=deg2, G1=G1, G2=G2, D1=D1, D2=D2, Dz=Dz,
        A2=A2, A3=A3, Apow=Apow, Utop=Utop, lam=lam, lvals=lvals, lvecs=lvecs,
        comm_label=comm_label, n_comms=len(comms1), cent=cent, cent_pct=cent_pct,
        Pw=Pw, PPR=PPR, HEAT=HEAT, AA=AA, RA=RA, thins=thins, sims=sims, Inter=Inter,
        RES=RES, LOGCOMM=LOGCOMM, Lap=np.diag(deg1) - Af,
        clust2=nx.clustering(G2), graph_level=graph_level, q1=q1, q0=q0,
    )


# ---------------------------------------------------------------- per seed set

def seed_set_features(ctx, S, T):
    """All per-seed-set features (tiers A, A-sim, B) for G1 seeds S and their G2 partners T."""
    n, Af, deg1, deg2 = ctx["n"], ctx["Af"], ctx["deg1"], ctx["deg2"]
    S = np.asarray(S)
    T = np.asarray(T)
    k = len(S)
    U = np.setdiff1d(np.arange(n), S)
    f = {}

    # deg: seed degrees in G1 (mean / min / max / std are in repo.*)
    d = deg1[S]
    ds = np.sort(d)
    z = (d - deg1.mean()) / deg1.std()
    pct = st.rankdata(deg1)[S] / n
    f.update({
        "deg.median": np.median(d), "deg.range": d.max() - d.min(),
        "deg.geo_mean": st.gmean(d), "deg.harm_mean": st.hmean(d), "deg.cv": d.std() / d.mean(),
        "deg.skew": st.skew(d), "deg.sum_sq": (d**2).sum(), "deg.z_mean": z.mean(),
        "deg.pct_mean": pct.mean(), "deg.pct_min": pct.min(), "deg.pct_max": pct.max(),
        "deg.n_z_ge1": (z >= 1).sum(), "deg.n_z_le_m1": (z <= -1).sum(),
    })
    for i, v in enumerate(ds, start=1):
        f[f"deg.sorted_{i}"] = v

    # nbr: neighbourhood size / neighbour degree (means are in repo.*)
    two = ctx["cent"]["two_hop"][S]
    nd = ctx["cent"]["avg_nbr_deg"][S]
    f.update({"nbr.two_hop_ball_mean": two.mean(), "nbr.two_hop_ball_min": two.min(),
              "nbr.two_hop_ball_max": two.max(), "nbr.nbr_deg_min": nd.min(), "nbr.nbr_deg_max": nd.max(),
              "nbr.nbr_deg_sum_mean": (Af[S] @ deg1).mean()})

    # witness: c_t = number of seeds adjacent to non-seed t
    C = Af[np.ix_(U, S)]
    c = C.sum(1)
    cs = np.sort(c)[::-1]
    hist = np.bincount(c.astype(int), minlength=6)
    ph = hist[hist > 0] / hist.sum()
    f.update({
        "witness.n_c0": hist[0], "witness.n_c1": hist[1], "witness.n_c2": hist[2],
        "witness.n_c3": hist[3], "witness.n_c4plus": hist[4:].sum(),
        "witness.n_ge2": (c >= 2).sum(), "witness.n_ge3": (c >= 3).sum(), "witness.n_ge4": (c >= 4).sum(),
        "witness.max": c.max(), "witness.sum": c.sum(), "witness.sum_sq": (c**2).sum(),
        "witness.pairs": comb(c, 2).sum(), "witness.triples": comb(c, 3).sum(),
        "witness.top10_sum": cs[:10].sum(), "witness.top20_sum": cs[:20].sum(),
        "witness.hist_entropy": -(ph * np.log2(ph)).sum(),
        "witness.union": (c >= 1).sum(), "witness.redundancy": c.sum() - (c >= 1).sum(),
        "witness.frac_ge2_of_covered": (c >= 2).sum() / max((c >= 1).sum(), 1),
        "witness.mean_c_covered": c[c >= 1].mean(),
        "witness.n_at_max": (c == c.max()).sum(),
    })
    # seed participation: how many likely first candidates (c >= 2) each seed touches
    part = C[c >= 2].sum(0)
    f.update({"witness.seed_part_min": part.min(), "witness.seed_part_max": part.max(),
              "witness.seeds_unused": (part == 0).sum()})

    # nbr: density, volume, conductance of the 1-ball around the seeds
    N1 = U[c >= 1]
    ball = np.concatenate([S, N1])
    vol = deg1[ball].sum()
    inside = Af[np.ix_(ball, ball)].sum()
    f.update({
        "nbr.union_density": Af[np.ix_(N1, N1)].sum() / max(len(N1) * (len(N1) - 1), 1),
        "nbr.union_volume": deg1[N1].sum(),
        "nbr.ball1_conductance": (vol - inside) / min(vol, deg1.sum() - vol),
    })

    # expect: impostors = other vertices sharing >= 2 of a likely first candidate's seeds
    shared = C @ C.T
    np.fill_diagonal(shared, 0)
    w2 = c >= 2
    imp = (shared[w2] >= 2).sum(1) if w2.any() else np.array([0])
    top = np.argmax(c)
    f.update({"expect.W2_impostors_mean": imp.mean(), "expect.W2_clean_frac": (imp == 0).mean(),
              "expect.top_candidate_impostor_shared": shared[top].max(),
              "expect.top_candidate_margin": c[top] - shared[top].max()})

    # wclust: structure among the likely first candidates W2 = {c >= 2}, W3 = {c >= 3}
    W2 = U[c >= 2]
    W1 = U[c == 1]
    W3 = U[c >= 3]
    sub2 = Af[np.ix_(W2, W2)]
    e2 = sub2.sum() / 2
    if len(W2) > 0:
        g2s = nx.from_numpy_array(sub2)
        comps = [len(x) for x in nx.connected_components(g2s)]
    else:
        comps = [0]
    to_w2 = Af[np.ix_(U, W2)].sum(1)
    not_w2 = c < 2
    f.update({
        "wclust.W2_edges": e2, "wclust.W2_density": e2 / max(comb(len(W2), 2), 1),
        "wclust.W2_largest_comp": max(comps), "wclust.W2_n_comp": len(comps) if len(W2) else 0,
        "wclust.W2_mean_internal_deg": sub2.sum(1).mean() if len(W2) else 0,
        "wclust.W2_isolated": (sub2.sum(1) == 0).sum() if len(W2) else 0,
        "wclust.W3_edges": Af[np.ix_(W3, W3)].sum() / 2,
        "wclust.W3_W2_edges": Af[np.ix_(W3, W2)].sum(),
        "wclust.W2_to_W1_edges": Af[np.ix_(W2, W1)].sum(),
        "wclust.next_ge2": ((c + to_w2 >= 2) & not_w2).sum(),
        "wclust.next_ge3": ((c + to_w2 >= 3) & (c < 3)).sum(),
        "wclust.W2_deg_mean": deg1[W2].mean() if len(W2) else 0,
    })

    # pairs: structure between seeds
    sub = Af[np.ix_(S, S)]
    iu = np.triu_indices(k, 1)
    Dss = ctx["Dz"][np.ix_(S, S)][iu]
    cn = ctx["A2"][np.ix_(S, S)][iu]
    dd_ = np.sqrt(np.outer(d, d))[iu]
    nb = [set(np.flatnonzero(Af[s])) - set(S) for s in S]
    jac = np.array([len(nb[i] & nb[j]) / max(len(nb[i] | nb[j]), 1) for i, j in zip(*iu)])
    cn_full = ctx["A2"][np.ix_(S, S)].copy()
    np.fill_diagonal(cn_full, 0)
    gs = nx.from_numpy_array(sub)
    f.update({
        "pairs.seed_edges": sub.sum() / 2, "pairs.seeds_with_seed_nbr": (sub.sum(1) > 0).sum(),
        "pairs.seed_components": nx.number_connected_components(gs),
        "pairs.seed_triangles": np.trace(sub @ sub @ sub) / 6,
        "pairs.dist_median": np.median(Dss), "pairs.dist_harm": np.mean(1 / Dss),
        "pairs.n_d1": (Dss == 1).sum(), "pairs.n_d2": (Dss == 2).sum(), "pairs.n_d3": (Dss == 3).sum(),
        "pairs.n_d4plus": (Dss >= 4).sum(),
        "pairs.cn_mean": cn.mean(), "pairs.cn_max": cn.max(), "pairs.cn_min": cn.min(), "pairs.cn_std": cn.std(),
        "pairs.n_cn0": (cn == 0).sum(), "pairs.n_cn_ge2": (cn >= 2).sum(), "pairs.n_cn_ge3": (cn >= 3).sum(),
        "pairs.jac_max": jac.max(), "pairs.jac_min": jac.min(),
        "pairs.cosine_mean": (cn / dd_).mean(), "pairs.cosine_max": (cn / dd_).max(),
        "pairs.adamic_adar": ctx["AA"][np.ix_(S, S)][iu].sum(),
        "pairs.resource_alloc": ctx["RA"][np.ix_(S, S)][iu].sum(),
        "pairs.seeds_no_cn": (cn_full.sum(1) == 0).sum(),
        "pairs.seed_edge_triangles": (sub * ctx["A2"][np.ix_(S, S)]).sum() / 2,
        "pairs.eff_res_mean": ctx["RES"][np.ix_(S, S)][iu].mean(),
        "pairs.eff_res_min": ctx["RES"][np.ix_(S, S)][iu].min(),
        "pairs.log_comm_mean": ctx["LOGCOMM"][np.ix_(S, S)][iu].mean(),
        "pairs.log_comm_max": ctx["LOGCOMM"][np.ix_(S, S)][iu].max(),
    })
    # co-neighbour graph on the seeds (edge = share >= 1 non-seed neighbour)
    shared_nbrs = C.T @ C
    np.fill_diagonal(shared_nbrs, 0)
    co = [len(x) for x in nx.connected_components(nx.from_numpy_array((shared_nbrs >= 1).astype(int)))]
    co2 = [len(x) for x in nx.connected_components(nx.from_numpy_array((shared_nbrs >= 2).astype(int)))]
    f.update({"pairs.coneighbor_components": len(co), "pairs.coneighbor_largest": max(co),
              "pairs.coneighbor2_components": len(co2), "pairs.coneighbor2_largest": max(co2)})

    # clust: clustering / triangles around the seeds (mean / std are in repo.*)
    cl = ctx["cent"]["clustering"][S]
    nbr_all = np.flatnonzero((Af[S].sum(0) > 0))
    nbr_all = np.setdiff1d(nbr_all, S)
    f.update({
        "clust.min": cl.min(), "clust.max": cl.max(), "clust.median": np.median(cl),
        "clust.tri_mean": ctx["cent"]["triangles"][S].mean(),
        "clust.tri_sum": ctx["cent"]["triangles"][S].sum(),
        "clust.square_mean": ctx["cent"]["square_clust"][S].mean(),
        "clust.nbr_clust_mean": ctx["cent"]["clustering"][nbr_all].mean(),
    })

    # cent: node centralities of the seeds
    for name in ["betweenness", "closeness", "harmonic", "eigenvector", "pagerank", "katz",
                 "core", "eccentricity", "subgraph_log", "square_clust", "triangles"]:
        f.update({f"cent.{k}": v for k, v in agg(name, ctx["cent"][name][S]).items()})
        f[f"cent.{name}_pct_mean"] = ctx["cent_pct"][name][S].mean()

    # group: centrality of the seed set as one unit
    dS = ctx["Dz"][np.ix_(U, S)].min(1)
    f.update({
        "group.closeness": (n - k) / dS.sum(), "group.harmonic": np.mean(1 / dS),
        **dict(zip(["group.betweenness", "group.pairs_all_paths_hit"], group_betweenness(ctx, S, U))),
    })

    # cover: distance-to-nearest-seed profile (max / mean / std are in repo.*)
    within2 = (ctx["Dz"][np.ix_(U, S)] <= 2).sum(1)
    f.update({"cover.n_d1": (dS == 1).sum(), "cover.n_d2": (dS == 2).sum(), "cover.n_d3": (dS == 3).sum(),
              "cover.n_d4plus": (dS >= 4).sum(), "cover.ball2_frac": (dS <= 2).mean(),
              "cover.n_within2_of_ge3": (within2 >= 3).sum(), "cover.n_within2_of_ge5": (within2 >= 5).sum(),
              "cover.within2_min": within2.min()})

    # spec: spectral position of the seeds
    Ut, lv = ctx["Utop"], ctx["lvecs"]
    for kk in (1, 2, 5, 9, 20, 50):
        f[f"spec.lev_adj_top{kk}"] = (Ut[S, :kk]**2).sum() / (kk * k / n)
    for kk in (2, 5, 9, 20):
        f[f"spec.lev_lap_low{kk}"] = (lv[S, 1:kk + 1]**2).sum() / (kk * k / n)
    sv = np.linalg.svd(Ut[S, :k], compute_uv=False)
    sl = np.linalg.svd(lv[S, 1:k + 1], compute_uv=False)
    fied = lv[S, 1]
    emb = lv[S, 1:6]
    ed = np.linalg.norm(emb[:, None] - emb[None], axis=-1)[iu]
    f.update({
        "spec.logvol_adj_top9": np.log(sv).sum(), "spec.smin_adj_top9": sv.min(),
        "spec.logvol_lap_low9": np.log(sl).sum(), "spec.smin_lap_low9": sl.min(),
        "spec.fiedler_range": fied.max() - fied.min(), "spec.fiedler_abs_mean": np.abs(fied).mean(),
        "spec.fiedler_balance": abs((fied > 0).sum() - (fied <= 0).sum()),
        "spec.embed5_dist_mean": ed.mean(), "spec.embed5_dist_min": ed.min(),
    })

    # diff: random-walk / diffusion coverage from the seeds
    ppr = ctx["PPR"][S].mean(0)
    pu = ppr[U]
    pn = pu / pu.sum()
    heat = ctx["HEAT"][np.ix_(U, S)].sum(1)
    hit = np.linalg.solve(np.eye(len(U)) - ctx["Pw"][np.ix_(U, U)], np.ones(len(U)))
    res_S = np.diag(np.linalg.inv(ctx["Lap"][np.ix_(U, U)]))  # effective resistance to the shorted seed set
    f.update({"diff.res_to_S_mean": res_S.mean(), "diff.res_to_S_max": res_S.max()})
    w2 = ctx["A2"][np.ix_(U, S)].sum(1)
    w3 = ctx["A3"][np.ix_(U, S)].sum(1)
    srt = np.sort(pu)
    f.update({
        "diff.ppr_nonseed_mass": pu.sum(), "diff.ppr_entropy": -(pn * np.log(pn)).sum() / np.log(len(U)),
        "diff.ppr_min_x_n": pu.min() * n,
        "diff.ppr_gini": (2 * np.arange(1, len(U) + 1) - len(U) - 1) @ srt / (len(U) * srt.sum()),
        "diff.ppr_frac_above_uniform": (pn > 1 / len(U)).mean(),
        "diff.heat_min": heat.min(), "diff.heat_cv": heat.std() / heat.mean(), "diff.heat_sum": heat.sum(),
        "diff.hit_mean": hit.mean(), "diff.hit_max": hit.max(), "diff.hit_std": hit.std(),
        "diff.walk2_cv": w2.std() / w2.mean(), "diff.walk2_min": w2.min(), "diff.walk2_n0": (w2 == 0).sum(),
        "diff.walk3_cv": w3.std() / w3.mean(), "diff.walk3_min": w3.min(), "diff.walk3_sum": w3.sum(),
        "diff.walk2_seed_seed": ctx["A2"][np.ix_(S, S)].sum() - ctx["A2"][S, S].sum(),
        "diff.walk3_seed_seed": ctx["A3"][np.ix_(S, S)].sum() - ctx["A3"][S, S].sum(),
    })

    # boot: bootstrap percolation in G1 itself (threshold r)
    Af32 = Af.astype(np.float32)
    for r in (2, 3, 4):
        for key, v in bp_summary(bootstrap_sizes(Af32, S, r), n).items():
            f[f"boot.r{r}_{key}"] = v

    # comm: Louvain communities of G1 hit by the seeds
    labs = ctx["comm_label"][S]
    cnt = np.bincount(labs)
    cnt = cnt[cnt > 0]
    pc = cnt / cnt.sum()
    f.update({"comm.n_hit": len(cnt), "comm.frac_hit": len(cnt) / ctx["n_comms"],
              "comm.max_in_one": cnt.max(), "comm.entropy": -(pc * np.log2(pc)).sum()})

    # sig: seed signatures (which seeds each non-seed touches)
    codes = C.astype(np.int64) @ (1 << np.arange(k))
    vals, inv, counts = np.unique(codes, return_inverse=True, return_counts=True)
    grp = counts[inv]
    popc = np.array([bin(v).count("1") for v in vals])
    act = C[c >= 2]
    if len(act) >= 2:
        H = (act[:, None, :] != act[None, :, :]).sum(-1)[np.triu_indices(len(act), 1)]
    else:
        H = np.array([0])
    f.update({
        "sig.n_distinct_covered": (vals != 0).sum(),
        "sig.n_unique_covered": ((c >= 1) & (grp == 1)).sum(),
        "sig.n_unique_ge2": ((c >= 2) & (grp == 1)).sum(),
        "sig.largest_group": counts[vals != 0].max(),
        "sig.collisions": comb(counts[vals != 0], 2).sum(),
        "sig.collisions_ge2": comb(counts[popc >= 2], 2).sum(),
        "sig.min_hamming_active": H.min(), "sig.mean_hamming_active": H.mean(),
    })

    # tie: how well the degree tie-break can tell likely candidates apart (G1 side)
    dW2 = deg1[W2] if len(W2) else np.array([0.0])
    uq, uc = np.unique(dW2, return_counts=True)
    shift = np.abs((1 - ctx["q1"] + ctx["q0"]) * dW2 - ctx["q0"] * (n - 1))
    f.update({
        "tie.W2_deg_distinct": len(uq), "tie.W2_deg_unique_frac": (uc == 1).sum() / len(dW2),
        "tie.W2_deg_std": dW2.std(), "tie.W2_expected_deg_shift": shift.mean(),
        "tie.covered_deg_distinct": len(np.unique(deg1[U[c >= 1]])),
    })

    # expect: expected starting landscape under the noise model, from G1 alone
    f.update(expected_landscape(C, c, ctx["q1"], ctx["q0"]))

    # thin: bootstrap percolation on thinned G1 (each edge kept w.p. q1 ~ the shared-edge graph)
    for r in (2, 3):
        res = [bp_summary(bootstrap_sizes(Tm, S, r), n) for Tm in ctx["thins"]]
        for key in ("gen1", "final", "gens", "full"):
            f[f"thin.r{r}_{key}_mean"] = np.mean([x[key] for x in res])

    # simland: starting landscape on simulated G2 | G1 (identity alignment)
    eye = np.arange(n)
    res = [landscape(Af, Sm, S, S, eye, deg1, Sm.sum(1)) for Sm in ctx["sims"]]
    for key in res[0]:
        f[f"simland.{key}"] = np.mean([x[key] for x in res])

    # B tier ------------------------------------------------------------
    Bf, opt, Inter = ctx["Bf"], ctx["opt"], ctx["Inter"]
    d2 = deg2[T]
    D2ss = np.where(np.isfinite(ctx["D2"]), ctx["D2"], n)[np.ix_(T, T)][iu]
    U2 = np.setdiff1d(np.arange(n), T)
    c2 = Bf[np.ix_(U2, T)].sum(1)
    f.update({
        "s2.deg_mean": d2.mean(), "s2.deg_min": d2.min(), "s2.deg_max": d2.max(), "s2.deg_std": d2.std(),
        "s2.clust_mean": np.mean([ctx["clust2"][t] for t in T]), "s2.dist_mean": D2ss.mean(),
        "s2.deg_shift_mean": np.abs(d - d2).mean(), "s2.union": (c2 >= 1).sum(), "s2.witness_n_ge2": (c2 >= 2).sum(),
    })
    o = Inter[S].sum(1)
    f.update({
        "signal.preserved_mean": o.mean(), "signal.preserved_min": o.min(), "signal.preserved_max": o.max(),
        "signal.preserved_sum": o.sum(), "signal.noise_sum": (d2 - o).sum(), "signal.lost_sum": (d - o).sum(),
        "signal.snr": o.sum() / d2.sum(), "signal.preserved_frac": o.sum() / d.sum(),
    })
    f.update({f"land.{key}": v for key, v in landscape(Af, Bf, S, T, opt, deg1, deg2).items()})
    I32 = Inter.astype(np.float32)
    for r in (2, 3):
        for key, v in bp_summary(bootstrap_sizes(I32, S, r), n).items():
            f[f"iboot.r{r}_{key}"] = v

    return f


def group_betweenness(ctx, S, U):
    """Mean over non-seed pairs of the share of their shortest paths that pass through S,
    and the share of pairs whose every shortest path passes through S."""
    n = ctx["n"]
    Ap = ctx["Af"].copy()
    Ap[S, :] = 0
    Ap[:, S] = 0
    iu = np.triu_indices(len(U), 1)
    dist = ctx["Dz"][np.ix_(U, U)][iu]
    total = np.ones(len(dist))
    avoid = np.zeros(len(dist))
    Pk = np.eye(n)
    for k in range(1, len(ctx["Apow"])):
        Pk = Pk @ Ap
        sel = dist == k
        if sel.any():
            total[sel] = ctx["Apow"][k][np.ix_(U, U)][iu][sel]
            avoid[sel] = Pk[np.ix_(U, U)][iu][sel]
    through = 1 - avoid / total
    return through.mean(), (avoid == 0).mean()


def expected_landscape(C, c, q1, q0):
    """
    Expected number of correct / wrong pairs with starting score >= 2, 3, from G1 alone.
    Correct pair of t: Bin(c_t, q1). Wrong pair (t, w): Bin(shared_tw, q1) + Bin(c_t - shared_tw, q0).
    """
    shared = C @ C.T
    pc0 = (1 - q1)**c
    pc1 = c * q1 * (1 - q1)**(c - 1)
    pc2 = comb(c, 2) * q1**2 * (1 - q1)**(c - 2)
    a = shared
    b = c[:, None] - shared
    fa0, fb0 = (1 - q1)**a, (1 - q0)**b
    pa1, pb1 = a * q1 * (1 - q1)**(a - 1), b * q0 * (1 - q0)**(b - 1)
    pa2, pb2 = comb(a, 2) * q1**2 * (1 - q1)**(a - 2), comb(b, 2) * q0**2 * (1 - q0)**(b - 2)
    P0 = fa0 * fb0
    P1 = pa1 * fb0 + fa0 * pb1
    P2 = pa2 * fb0 + pa1 * pb1 + fa0 * pb2
    off = ~np.eye(len(c), dtype=bool)
    ec2, ec3 = (1 - pc0 - pc1).sum(), (1 - pc0 - pc1 - pc2).sum()
    ew2, ew3 = (1 - P0 - P1)[off].sum(), (1 - P0 - P1 - P2)[off].sum()
    return {
        "expect.correct_ge2": ec2, "expect.correct_ge3": ec3,
        "expect.wrong_ge2": ew2, "expect.wrong_ge3": ew3,
        "expect.ratio_ge2": ec2 / ew2, "expect.ratio_ge3": ec3 / ew3,
        "expect.n_pairs_shared2": (shared[off] >= 2).sum(), "expect.n_pairs_shared3": (shared[off] >= 3).sum(),
        "expect.max_shared": shared[off].max(),
    }
