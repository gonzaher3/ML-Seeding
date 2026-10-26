import numpy as np
import networkx as nx
import pandas as pd
from Experiments import build_jobs, run_parallel
from ExpandWhenStuck import graph_match_percolation
from utils.TracedPercolation import traced_percolation, round1_stats
from FeatureEngineering.extra_features import (
    EXTRA_PREFIX, compute_graph_context, compute_extra_seed_features,
)


# Part of the dataset cache fingerprint. Bump whenever the features change.
#   1 : original (seed features in G1 and G2)
#   2 : seed features from G1 only
#   3 : num_seeds dropped
#   4 : + distance-to-nearest-seed features
#   5 : + seed_coverage_entropy
#   6 : + seed-signature features
FEATURE_SCHEMA_VERSION = "6"


def build_grouped_jobs(graph_gen_funcs, seeding_funcs, seed_nums, algorithms, n_graphs, k_seed_sets):
    """Like build_jobs, but each job is one graph pair reused for k_seed_sets seed sets."""
    jobs = build_jobs(
        graph_gen_funcs,
        seeding_funcs,
        seed_nums,
        algorithms,
        n_graphs,
    )

    for job in jobs:
        job["k_seed_sets"] = k_seed_sets

    return jobs


def generate_grouped_feature_dataset(graph_gen_funcs, seeding_funcs, seed_nums, algorithms, n_graphs, k_seed_sets):
    """
    Builds the grouped dataset in parallel: k_seed_sets rows per graph,
    tagged by graph_id, each with features + match_ratio.
    """
    jobs = build_grouped_jobs(
        graph_gen_funcs,
        seeding_funcs,
        seed_nums,
        algorithms,
        n_graphs,
        k_seed_sets,
    )

    rows_per_job = run_parallel(
        jobs,
        run_grouped_feature_trial_wrapper,
        label="graphs",
    )

    flat_rows = [row for job_rows in rows_per_job for row in job_rows]

    return pd.DataFrame(flat_rows)


def run_grouped_feature_trial(graph_gen_func, seeding_func, n_seeds, algorithm, k_seed_sets):
    """
    Generates one graph pair, then for each of k_seed_sets random seed sets
    runs the matcher and computes features. Returns a list of feature dicts.
    """
    G1, G2_shuffled, optimal_perm = graph_gen_func()

    G1_nx = nx.from_numpy_array(G1)
    G2_nx = nx.from_numpy_array(G2_shuffled)

    # Whole-graph features don't depend on the seed set; compute once per graph.
    whole_graph_features, G1_clustering = compute_whole_graph_features(G1_nx, G2_nx)

    rows = []

    for _ in range(k_seed_sets):

        seeds_G1, seeds_G2 = seeding_func(
            G1,
            G2_shuffled,
            n_seeds,
            optimal_perm
        )

        partial_match = np.column_stack(
            (seeds_G1, seeds_G2)
        )

        predicted_perm = algorithm(
            G1,
            G2_shuffled,
            partial_match
        )

        score = np.mean(
            predicted_perm == optimal_perm
        )

        features = dict(whole_graph_features)
        for key, value in compute_single_graph_seed_features(G1_nx, seeds_G1, G1_clustering).items():
            features[f"G1_{key}"] = value
        features["match_ratio"] = score

        rows.append(features)

    return rows


def run_grouped_feature_trial_wrapper(job):
    """Seeds the RNG, runs the job, and tags its rows with graph_id = job index."""
    np.random.seed(job["seed"])

    rows = run_grouped_feature_trial(
        job["graph_gen_func"],
        job["seeding_func"],
        job["seed_count"],
        job["algorithm"],
        job["k_seed_sets"],
    )

    for row in rows:
        row["graph_id"] = job["index"]

    return job["index"], rows


def generate_grouped_traced_dataset(graph_gen_funcs, seeding_funcs, seed_nums, algorithms, n_graphs, k_seed_sets):
    """
    Like generate_grouped_feature_dataset (same jobs, graphs, seed sets and
    match_ratio), but runs the traced matcher and adds round1_coverage,
    round1_correct, the G1 seeds and the extra_* features.
    """
    jobs = build_grouped_jobs(
        graph_gen_funcs,
        seeding_funcs,
        seed_nums,
        algorithms,
        n_graphs,
        k_seed_sets,
    )

    rows_per_job = run_parallel(
        jobs,
        run_grouped_traced_trial_wrapper,
        label="graphs",
    )

    flat_rows = [row for job_rows in rows_per_job for row in job_rows]

    return pd.DataFrame(flat_rows)


def run_grouped_traced_trial(graph_gen_func, seeding_func, n_seeds, algorithm, k_seed_sets):
    """
    run_grouped_feature_trial with the traced matcher (same RNG calls, so the
    same rows), plus round-1 labels, seeds and extra features.
    """
    if algorithm is not graph_match_percolation:
        raise ValueError("Traced datasets only support graph_match_percolation")

    G1, G2_shuffled, optimal_perm = graph_gen_func()

    G1_nx = nx.from_numpy_array(G1)
    G2_nx = nx.from_numpy_array(G2_shuffled)

    whole_graph_features, G1_clustering = compute_whole_graph_features(G1_nx, G2_nx)
    ctx = compute_graph_context(G1)

    rows = []

    for _ in range(k_seed_sets):

        seeds_G1, seeds_G2 = seeding_func(
            G1,
            G2_shuffled,
            n_seeds,
            optimal_perm
        )

        partial_match = np.column_stack(
            (seeds_G1, seeds_G2)
        )

        predicted_perm, matches, _ = traced_percolation(
            G1,
            G2_shuffled,
            partial_match
        )

        features = dict(whole_graph_features)
        for key, value in compute_single_graph_seed_features(G1_nx, seeds_G1, G1_clustering).items():
            features[f"G1_{key}"] = value
        for key, value in compute_extra_seed_features(ctx, seeds_G1).items():
            features[f"{EXTRA_PREFIX}{key}"] = value
        features["match_ratio"] = np.mean(predicted_perm == optimal_perm)
        features.update(round1_stats(matches, optimal_perm))
        features["seeds"] = " ".join(str(int(s)) for s in seeds_G1)

        rows.append(features)

    return rows


def run_grouped_traced_trial_wrapper(job):
    """Seeds the RNG, runs the traced job, and tags its rows with graph_id = job index."""
    np.random.seed(job["seed"])

    rows = run_grouped_traced_trial(
        job["graph_gen_func"],
        job["seeding_func"],
        job["seed_count"],
        job["algorithm"],
        job["k_seed_sets"],
    )

    for row in rows:
        row["graph_id"] = job["index"]

    return job["index"], rows


def compute_whole_graph_features(G1, G2):
    """
    Whole-graph features of G1, G2 and their absolute differences.
    Returns (features, G1_clustering); the clustering dict is reused for seed features.
    """

    features = {}

    G1_clustering = nx.clustering(G1)

    graph_features_G1 = compute_graph_features(G1, clustering=G1_clustering)
    graph_features_G2 = compute_graph_features(G2)

    for key in graph_features_G1:

        value_G1 = graph_features_G1[key]
        value_G2 = graph_features_G2[key]

        features[f"G1_{key}"] = value_G1
        features[f"G2_{key}"] = value_G2
        features[f"{key}_difference"] = abs(value_G1 - value_G2)

    return features, G1_clustering


def compute_seed_features(G1, G2, seeds_G1):
    """
    All features for one seed set: whole-graph features of G1 and G2 plus
    seed-set features computed in G1 only (nothing depends on the seeds' G2 matches).
    """

    whole_graph_features, G1_clustering = compute_whole_graph_features(G1, G2)

    features = dict(whole_graph_features)

    for key, value in compute_single_graph_seed_features(G1, seeds_G1, G1_clustering).items():
        features[f"G1_{key}"] = value

    return features

def compute_graph_features(G, clustering=None):
    """Structural stats of a whole graph. Pass a precomputed nx.clustering(G) to skip recomputing it."""

    degrees = np.array([
        degree
        for _, degree in G.degree()
    ])

    if clustering is None:
        clustering = nx.clustering(G)

    avg_clustering = (
        float(np.mean(list(clustering.values())))
        if clustering else 0.0
    )

    return {
        "avg_deg": degrees.mean(),
        "max_deg": degrees.max(),
        "min_deg": degrees.min(),
        "deg_std": degrees.std(),

        "density": nx.density(G),

        "avg_clustering": avg_clustering,

        "num_connected_components":
            nx.number_connected_components(G),
    }


def compute_single_graph_seed_features(G, seeds, clustering):
    """All seed-set features within one graph. clustering = precomputed nx.clustering(G)."""

    n = G.number_of_nodes()
    dist_to_nearest_seed = compute_seed_coverage_dists(G, seeds)

    features = {}

    features.update(compute_degree_features(G, seeds))
    features.update(compute_neighbor_features(G, seeds))
    features.update(compute_clustering_features(seeds, clustering))
    features.update(compute_distance_features(G, seeds))
    features.update(compute_exposure_features(n, dist_to_nearest_seed))
    features.update(compute_seed_coverage_features(seeds, n, dist_to_nearest_seed))
    features.update(compute_seed_entropy_features(G, seeds, n))
    features.update(compute_seed_signature_features(G, seeds, n))

    return features


def compute_degree_features(G, seeds):
    """Degree stats of the seeds."""

    degrees = np.array([
        G.degree(node)
        for node in seeds
    ])

    return {
        "avg_seed_deg": degrees.mean(),
        "max_seed_deg": degrees.max(),
        "min_seed_deg": degrees.min(),
        "seed_deg_std": degrees.std(),
    }

def compute_neighbor_features(G, seeds):
    """Mean neighbor degree and mean two-hop neighborhood size of the seeds."""

    seed_set = set(seeds)

    neighbor_degrees = []
    two_hop_sizes = []

    for seed in seeds:

        neighbors = list(G.neighbors(seed))

        if neighbors:
            neighbor_degrees.append(
                np.mean([
                    G.degree(node)
                    for node in neighbors
                ])
            )

        two_hop = set()

        for neighbor in neighbors:
            two_hop.update(G.neighbors(neighbor))

        two_hop -= seed_set

        two_hop_sizes.append(len(two_hop))

    return {
        "avg_seed_neighbor_deg": (
            np.mean(neighbor_degrees)
            if neighbor_degrees else 0
        ),

        "avg_seed_two_hop_size": (
            np.mean(two_hop_sizes)
            if two_hop_sizes else 0
        ),
    }


def compute_clustering_features(seeds, clustering):
    """Mean / std local clustering coefficient of the seeds."""

    values = np.array([
        clustering[node]
        for node in seeds
    ])

    return {
        "avg_seed_clustering": values.mean(),
        "seed_clustering_std": values.std(),
    }


def compute_distance_features(G, seeds):
    """Pairwise shortest-path distance stats between seeds."""

    distances = []

    seeds = list(seeds)

    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):

            try:
                distance = nx.shortest_path_length(
                    G,
                    seeds[i],
                    seeds[j]
                )

                distances.append(distance)

            except nx.NetworkXNoPath:
                continue

    if len(distances) == 0:
        return {
            "avg_seed_pairwise_dist": 0,
            "max_seed_pairwise_dist": 0,
            "min_seed_pairwise_dist": 0,
        }

    distances = np.array(distances)

    return {
        "avg_seed_pairwise_dist": distances.mean(),
        "max_seed_pairwise_dist": distances.max(),
        "min_seed_pairwise_dist": distances.min(),
    }

def compute_exposure_features(n, dist_to_nearest_seed):
    """Fraction of vertices at distance exactly 1 from the seed set."""

    exposed = sum(
        1
        for d in dist_to_nearest_seed.values()
        if d == 1
    )

    return {
        "seed_exposure": exposed / n
    }


def compute_seed_coverage_dists(G, seeds):
    """Distance from every vertex to its nearest seed (one multi-source BFS)."""

    return nx.multi_source_dijkstra_path_length(G, set(seeds))


def compute_seed_coverage_features(seeds, n, dist_to_nearest_seed):
    """
    Max / mean / std distance from non-seed vertices to their nearest seed.
    Unreachable vertices count as distance n.
    """

    seed_set = set(seeds)

    distances = np.array([
        dist_to_nearest_seed.get(node, n)
        for node in range(n)
        if node not in seed_set
    ])

    return {
        "max_dist_to_seeds": distances.max(),
        "avg_dist_to_seeds": distances.mean(),
        "std_dist_to_seeds": distances.std(),
    }


def compute_seed_entropy_features(G, seeds, n):
    """
    Sum over non-seed vertices of the binary entropy (bits) of
    p_t = (# seeds adjacent to t) / (# seeds). High = diverse seed
    neighborhoods, low = redundant ones.
    """

    seeds = list(seeds)
    s = len(seeds)
    seed_set = set(seeds)

    counts = np.zeros(n)

    for seed in seeds:
        for neighbor in G.neighbors(seed):
            counts[neighbor] += 1

    non_seed_mask = np.ones(n, dtype=bool)
    non_seed_mask[seeds] = False
    p = counts[non_seed_mask] / s

    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    entropy = np.nan_to_num(entropy, nan=0.0)

    return {
        "seed_coverage_entropy": float(entropy.sum()),
    }


def compute_seed_signature_features(G, seeds, n):
    """
    Features on each non-seed vertex's signature (the set of seeds it is adjacent to):
      avg_seed_pair_jaccard         -- mean Jaccard overlap of seed-pair neighborhoods
      seed_signature_entropy        -- entropy (bits) of signature-group sizes
      seed_signature_entropy_active -- same, only vertices touching >= 2 seeds
    """

    seeds = list(seeds)
    s = len(seeds)
    seed_set = set(seeds)

    neighborhoods = [
        set(G.neighbors(seed)) - seed_set
        for seed in seeds
    ]

    jaccards = []

    for i in range(s):
        for j in range(i + 1, s):
            union = neighborhoods[i] | neighborhoods[j]
            jaccards.append(
                len(neighborhoods[i] & neighborhoods[j]) / len(union)
                if union else 0.0
            )

    # Non-seed x seed 0/1 matrix; row t is t's signature.
    signatures = np.zeros((n, s), dtype=np.uint8)

    for j, neighborhood in enumerate(neighborhoods):
        signatures[list(neighborhood), j] = 1

    non_seed_mask = np.ones(n, dtype=bool)
    non_seed_mask[seeds] = False
    signatures = signatures[non_seed_mask]

    active = signatures[signatures.sum(axis=1) >= 2]

    return {
        "avg_seed_pair_jaccard": float(np.mean(jaccards)) if jaccards else 0.0,
        "seed_signature_entropy": signature_entropy(signatures),
        "seed_signature_entropy_active": signature_entropy(active),
    }


def signature_entropy(signatures):
    """Shannon entropy (bits) of the distinct rows of a 0/1 matrix; 0 if empty."""

    if len(signatures) == 0:
        return 0.0

    _, counts = np.unique(signatures, axis=0, return_counts=True)
    p = counts / counts.sum()

    return float((p * np.log2(1 / p)).sum())