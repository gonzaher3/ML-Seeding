from graspologic.simulations import sbm_corr, sample_edges, er_corr
import numpy as np
from graspologic.simulations import sample_edges_corr
from config import *

def gen_ER_graphs(n=N_ER_NODES, p=EDGE_PROBABILITY, rho=ER_RHO, directed=False, loops=False):
    """
    Generates a pair of correlated Erdős-Rényi graphs (G1, G2).
    """
    # 1. Create the base probability matrix for an Erdős-Rényi graph.
    # Every possible edge shares the exact same probability 'p'.
    #P = np.full((n, n), p)
    
    # 2. Sample two correlated child graphs from the base probability matrix
    G1, G2 = er_corr(n, p, rho, directed=directed, loops=loops)
    
    # 3. Create a random permutation to shuffle Graph 2
    shuffle_perm = np.random.permutation(n)
    
    # Apply the permutation to both rows and columns of G2
    G2_shuffled = G2[shuffle_perm, :][:, shuffle_perm]

    # Compute unshuffling
    optimal_permutation = np.argsort(shuffle_perm)
    
    return G1, G2_shuffled, optimal_permutation


class ERGraphs:
    """
    gen_ER_graphs with p and rho fixed (e.g. a sparse ER), picklable for the
    worker pool. Named e.g. "gen_ER_graphs_p0.01_rho0.6"; see IERGraphs.
    """

    base_name = "gen_ER_graphs"

    def __init__(self, p=EDGE_PROBABILITY, rho=ER_RHO):
        self.p = p
        self.rho = rho
        self.__name__ = f"gen_ER_graphs_p{p:g}_rho{rho:g}"
        self.graph_params = {"EDGE_PROBABILITY": p, "ER_RHO": rho}

    def __call__(self):
        return gen_ER_graphs(p=self.p, rho=self.rho)

def gen_IER_graphs(n=N_IER_NODES, rho=IER_RHO, beta_a=IER_BETA_A, beta_b=IER_BETA_B, directed=False, loops=False):
    """
    Generates a pair of correlated inhomogeneous Erdős-Rényi graphs (G1, G2).
    Each edge probability P_ij ~ Beta(beta_a, beta_b) i.i.d. (independent of
    node identity -- no hub structure, since the draw is per-edge rather than
    per-node), then G1/G2 are sampled as rho-correlated Bernoulli(P_ij) pairs.
    """
    # 1. Sample a symmetric matrix of i.i.d. Beta(beta_a, beta_b) edge probabilities.
    P = np.random.beta(beta_a, beta_b, size=(n, n))
    P = np.triu(P, k=1)
    P = P + P.T
    if not loops:
        np.fill_diagonal(P, 0)

    # 2. Graph correlation in matrix form (same rho for every edge)
    corr_mat = np.full((n, n), rho)

    # 3. Sample two correlated child graphs from the probability matrix
    G1, G2 = sample_edges_corr(P, corr_mat, directed=directed, loops=loops)

    # 4. Shuffle G2 to simulate an actual graph matching problem
    shuffle_perm = np.random.permutation(n)
    G2_shuffled = G2[shuffle_perm][:, shuffle_perm]

    # Compute unshuffling
    optimal_permutation = np.argsort(shuffle_perm)

    return G1, G2_shuffled, optimal_permutation


class IERGraphs:
    """
    gen_IER_graphs with its Beta parameters fixed, for sweeping beta without
    editing config.py. A callable class (not a lambda / closure) so it pickles
    into the worker pool with its parameters -- workers re-import config.py,
    so a runtime change to config.IER_BETA_B would never reach them.

    Named e.g. "gen_IER_graphs_a1_b40" (results/caches are keyed by
    __name__); base_name + graph_params let FeatureEngineering.dataset_cache
    fingerprint the actual beta values.
    """

    base_name = "gen_IER_graphs"

    def __init__(self, beta_a=IER_BETA_A, beta_b=IER_BETA_B):
        self.beta_a = beta_a
        self.beta_b = beta_b
        self.__name__ = f"gen_IER_graphs_a{beta_a:g}_b{beta_b:g}"
        self.graph_params = {"IER_BETA_A": beta_a, "IER_BETA_B": beta_b}

    def __call__(self):
        return gen_IER_graphs(beta_a=self.beta_a, beta_b=self.beta_b)

def gen_SBM_graphs(directed=False, loops=False, n_per_block=N_PER_BLOCK, n_blocks=N_BLOCKS, rho=SBM_RHO, block_probs=BLOCK_PROBS):
    """
    Generates a pair of correlated SBM graphs and shuffles the second graph.
    """
    
    n = [n_per_block] * n_blocks
    
    # Generate correlated SBMs (G1 and G2 are natively perfectly aligned)
    G1, G2 = sbm_corr(n, block_probs, rho, directed=directed, loops=loops)
    
    # Shuffle G2 to simulate an unknown permutation
    total_nodes = sum(n)
    shuffle_perm = np.random.permutation(total_nodes)
    
    # To recover the alignment, we track the inverse of our shuffle (the unshuffle)
    unshuffle_perm = np.argsort(shuffle_perm)
    G2_shuffled = G2[shuffle_perm][:, shuffle_perm]
    
    # The optimal permutation maps node i in G1 to unshuffle_perm[i] in G2_shuffled
    optimal_permutation = unshuffle_perm
    
    return G1, G2_shuffled, optimal_permutation

def gen_chung_lu_graphs(n=N_CL_NODES, pareto_shape=CL_PARETO_SHAPE, p=CL_EDGE_PROBABILITY, rho=CL_RHO, directed=False, loops=False):
    """
    Generates a pair of correlated Chung-Lu graphs (G1, G2) plus an optional
    Erdős-Rényi term: P_ij = min(1, w_i * w_j / sum(w) + p).
    Weights w_i = Pareto(pareto_shape) + 2, so the degree density falls off as
    d^-(pareto_shape + 1). p = 0 gives plain Chung-Lu.
    """
    # 1. Expected degrees (weights); +2 sets the minimum expected degree
    weights = np.random.pareto(pareto_shape, size=n) + 2

    # 2. Chung-Lu edge probabilities plus the ER term, clipped to valid probabilities
    P = np.outer(weights, weights) / np.sum(weights) + p
    np.clip(P, 0, 1, out=P)

    # 3. Graph correlation in matrix form
    corr_mat = np.full((n, n), rho)

    # 4. Sample two correlated child graphs from the probability matrix
    G1, G2 = sample_edges_corr(P, corr_mat, directed=directed, loops=loops)

    # 5. Shuffle G2 to simulate an actual graph matching problem
    shuffle_perm = np.random.permutation(n)
    G2_shuffled = G2[shuffle_perm][:, shuffle_perm]

    # Compute unshuffling
    optimal_permutation = np.argsort(shuffle_perm)

    return G1, G2_shuffled, optimal_permutation

def gen_PAPER_graphs(n=N_PAPER_NODES, alpha=PAPER_ALPHA, beta=PAPER_BETA, p=PAPER_EDGE_PROBABILITY, rho=PAPER_RHO):
    """
    Generates a pair of correlated PAPER graphs (preferential attachment plus
    Erdős-Rényi): G1 and G2 share one preferential-attachment tree, and each
    adds its own rho-correlated ER(p) edges on top.
    Each new vertex attaches to one earlier vertex with weight alpha + beta * degree.
    """
    # 1. Grow the shared preferential-attachment tree
    tree = np.zeros((n, n), dtype=int)
    degrees = np.zeros(n, dtype=int)
    for vertex in range(1, n):
        weights = alpha + beta * degrees[:vertex]
        if weights.sum() > 0:
            parent = np.random.choice(vertex, p=weights / weights.sum())
        else:
            parent = 0  # vertex 1 with alpha = 0: the only choice is vertex 0
        tree[vertex, parent] = tree[parent, vertex] = 1
        degrees[vertex] = 1
        degrees[parent] += 1

    # 2. Sample two correlated ER noise graphs
    ER1, ER2 = er_corr(n, p, rho, directed=False, loops=False)

    # 3. Union each noise graph with the shared tree
    G1 = np.maximum(tree, ER1)
    G2 = np.maximum(tree, ER2)

    # 4. Shuffle G2 to simulate an actual graph matching problem
    shuffle_perm = np.random.permutation(n)
    G2_shuffled = G2[shuffle_perm][:, shuffle_perm]

    # Compute unshuffling
    optimal_permutation = np.argsort(shuffle_perm)

    return G1, G2_shuffled, optimal_permutation
