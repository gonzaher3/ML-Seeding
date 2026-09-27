import numpy as np
import networkx as nx
import pandas as pd
from Experiments import build_jobs, run_parallel


# Bump whenever compute_seed_features changes which columns it emits or how they
# are computed. It is part of the training-data cache fingerprint
# (FeatureEngineering/dataset_cache.py), so bumping it forces regeneration
# rather than silently mixing rows built by different feature functions.
#   1 : original (seed-set features computed inside both G1 and G2)
#   2 : seed-set features computed from G1 only (no G2-seed leakage)
#   3 : num_seeds dropped (was leaking seed-count signal into match_ratio
#       prediction independent of seed quality)
#   4 : added seed-coverage distance features (max/avg/std shortest-path
#       distance from every non-seed vertex to its nearest seed, via one
#       multi-source BFS -- the continuous generalization of seed_exposure's
#       fixed 1-hop cutoff; see compute_seed_coverage_features)
#   5 : added seed_coverage_entropy (sum of per-non-seed-vertex binary
#       entropy of "fraction of seeds touching this vertex" -- a redundancy/
#       diversity measure of the seed set's neighborhoods, under an
#       independent-per-vertex approximation; see compute_seed_entropy_features)
#   6 : added seed-signature features (avg_seed_pair_jaccard,
#       seed_signature_entropy, seed_signature_entropy_active) -- these see
#       WHICH seeds touch each non-seed vertex, not just how many; see
#       compute_seed_signature_features. seed_coverage_entropy is unchanged.
FEATURE_SCHEMA_VERSION = "6"


def generate_feature_dataset(graph_gen_funcs, seeding_funcs, seed_nums, algorithms, n_trials):
    """
    Generates a dataframe of seed set features and matching outcomes,
    one row per trial (rows ordered by job index for reproducibility).
    """
    jobs = build_jobs(
        graph_gen_funcs,
        seeding_funcs,
        seed_nums,
        algorithms,
        n_trials,
    )

    rows = run_parallel(
        jobs,
        run_feature_trial_wrapper,
        label="feature rows",
    )

    return pd.DataFrame(rows)

def run_feature_trial(graph_gen_func, seeding_func, n_seeds, algorithm):
    """
    Runs one trial and returns features + match ratio.
    """
    # Generate graphs
    G1, G2_shuffled, optimal_perm = graph_gen_func()

    # Generate seeds
    seeds_G1, seeds_G2 = seeding_func(
        G1,
        G2_shuffled,
        n_seeds,
        optimal_perm
    )

    partial_match = np.column_stack(
        (seeds_G1, seeds_G2)
    )

    # Run matcher
    predicted_perm = algorithm(
        G1,
        G2_shuffled,
        partial_match
    )

    score = np.mean(
        predicted_perm == optimal_perm
    )

    G1_nx = nx.from_numpy_array(G1)
    G2_nx = nx.from_numpy_array(G2_shuffled)
    #extract features
    features = compute_seed_features(
        G1_nx,
        G2_nx,
        seeds_G1
    )
    features["match_ratio"] = score

    return features

def run_feature_trial_wrapper(job):
    """Seeds this trial deterministically, runs it, tags the result with its index."""
    np.random.seed(job["seed"])
    return job["index"], run_feature_trial(
        job["graph_gen_func"],
        job["seeding_func"],
        job["seed_count"],
        job["algorithm"],
    )

def build_grouped_jobs(graph_gen_funcs, seeding_funcs, seed_nums, algorithms, n_graphs, k_seed_sets):
    """
    Like build_jobs, but each job represents one graph pair that will be
    reused across k_seed_sets different seed-set draws (see
    run_grouped_feature_trial) instead of one trial per job.
    """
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
    Generates a dataframe where groups of k_seed_sets rows share the same
    graph (tagged by "graph_id"), varying only the seed set -- for evaluating
    whether a model can rank seed sets against each other on a fixed graph,
    rather than only predicting match_ratio across different graphs.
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
    Generates ONE graph pair, then draws k_seed_sets different seed sets on
    it (seeding_func must be randomized -- a deterministic seeder would
    return the same seed set every time), running the matcher and extracting
    features for each. Returns a list of k_seed_sets feature dicts.
    """
    G1, G2_shuffled, optimal_perm = graph_gen_func()

    G1_nx = nx.from_numpy_array(G1)
    G2_nx = nx.from_numpy_array(G2_shuffled)

    # Whole-graph features (and G1's clustering dict) don't depend on the
    # seed set -- computed once here instead of once per k_seed_sets draw
    # (see compute_whole_graph_features / compute_seed_features).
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
    """
    Seeds this job deterministically, runs it, tags every resulting row with
    this job's index as "graph_id" (all k_seed_sets rows share one graph).
    """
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


def compute_whole_graph_features(G1, G2):
    """
    Whole-graph structural features of G1, G2, and their differences -- the
    part of compute_seed_features that does not depend on the seed set, split
    out so code that evaluates several seed sets on the SAME graph pair (e.g.
    run_grouped_feature_trial) can compute it once instead of once per seed
    set.

    Returns
    -------
    features : dict
        The G1_*/G2_*/*_difference whole-graph columns.
    G1_clustering : dict
        nx.clustering(G1), also returned so compute_single_graph_seed_features
        can reuse it for the seed-specific clustering stats instead of
        recomputing each seed's coefficient from scratch.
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
    Computes features describing a candidate seed set.

    In the real seed-selection problem we observe both whole graphs (G1, G2) and
    choose which G1 vertices to use as seeds; the corresponding G2 vertices are
    only revealed after that choice is made. So features are restricted to what
    is knowable at selection time:

      - whole-graph structural features of G1 and G2, plus their differences
        (both graphs are fully observable);
      - seed-set features computed inside G1 only.

    Nothing here depends on the location of the seeds within G2.

    For evaluating multiple seed sets on the same graph pair, call
    compute_whole_graph_features once and compute_single_graph_seed_features
    per seed set instead (see run_grouped_feature_trial) to avoid recomputing
    the whole-graph stats redundantly.
    """

    whole_graph_features, G1_clustering = compute_whole_graph_features(G1, G2)

    features = dict(whole_graph_features)

    # Seed-set features: only the chosen G1 vertices are known at selection time.
    for key, value in compute_single_graph_seed_features(G1, seeds_G1, G1_clustering).items():
        features[f"G1_{key}"] = value

    return features

def compute_graph_features(G, clustering=None):
    """
    Computes structural features of the entire graph.

    clustering: optional pre-computed nx.clustering(G) dict. nx.average_clustering
    computes every node's local coefficient internally and discards all but the
    mean, so when a caller already has that dict (e.g. compute_whole_graph_features,
    sharing it with the seed-specific clustering stats for G1) it can be passed in
    here to avoid computing it twice. Computed fresh if omitted.
    """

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
    """
    Computes structural properties of a seed set inside one graph.

    clustering: pre-computed nx.clustering(G) dict, see compute_graph_features.
    """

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
    """
    Degree statistics of seed nodes.
    """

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
    """
    Features describing seed neighborhoods.
    """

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
    """
    Local clustering coefficient statistics of the seed nodes, from a
    pre-computed nx.clustering(G) dict (see compute_graph_features -- shared
    with the whole-graph avg_clustering stat so each seed's coefficient
    isn't computed twice).
    """

    values = np.array([
        clustering[node]
        for node in seeds
    ])

    return {
        "avg_seed_clustering": values.mean(),
        "seed_clustering_std": values.std(),
    }


def compute_distance_features(G, seeds):
    """
    Pairwise shortest path statistics between seeds.
    """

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
    """
    Measures how much of the graph is immediately exposed by the seed set:
    the fraction of all vertices at distance exactly 1 from their nearest
    seed. Seeds themselves are always at distance 0 (see
    compute_seed_coverage_dists), so they're naturally excluded here without
    an explicit check.

    dist_to_nearest_seed is the shared multi-source-BFS result (see
    compute_seed_coverage_dists / compute_single_graph_seed_features) --
    reused here instead of re-walking a separate neighbor union, since this
    is exactly that same distance-1 count.
    """

    exposed = sum(
        1
        for d in dist_to_nearest_seed.values()
        if d == 1
    )

    return {
        "seed_exposure": exposed / n
    }


def compute_seed_coverage_dists(G, seeds):
    """
    Shortest-path distance from every vertex to its nearest seed: one
    multi-source BFS from the whole seed set, shared by
    compute_exposure_features and compute_seed_coverage_features (see
    compute_single_graph_seed_features) so it's computed once per trial
    instead of twice.
    """

    return nx.multi_source_dijkstra_path_length(G, set(seeds))


def compute_seed_coverage_features(seeds, n, dist_to_nearest_seed):
    """
    Summarizes dist_to_nearest_seed (see compute_seed_coverage_dists) over
    all non-seed vertices -- the continuous generalization of
    seed_exposure's fixed 1-hop cutoff.

    max_dist_to_seeds is the seed set's covering radius: how far the single
    worst-covered vertex sits from any seed. avg_dist_to_seeds is the
    typical vertex's coverage depth. std_dist_to_seeds captures how uneven
    that coverage is (one distant pocket vs. uniformly mediocre reach).

    Vertices unreachable from every seed (a disconnected component) are
    treated as maximally far, matching the "treat disconnected as maximally
    far" convention used by seed_dispersion / average_distance_to_hubs in
    utils/SeedQuality.py.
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
    Entropy (in bits) of the seed set's coverage pattern across non-seed
    vertices -- a redundancy/diversity measure of the seeds' neighborhoods,
    distinct from seed_exposure (which only asks "touched by >=1 seed",
    treating "touched by 1 of 8" and "touched by all 8" identically).

    For each non-seed vertex t, p_t = (number of seeds adjacent to t) / len(seeds),
    and this sums the per-vertex binary entropy
    H(p_t) = -p_t*log2(p_t) - (1-p_t)*log2(1-p_t) over all non-seed vertices.

    Limitation: p_t only counts HOW MANY seeds touch t, never WHICH ones, so
    "every vertex touches seeds {A,B}" and "every vertex touches a different
    pair" score identically. compute_seed_signature_features covers that
    (entropy over which-seed signatures, with non-seed vertices as samples).

    This is the entropy of the maximum-entropy (independent-coordinates)
    distribution consistent with the observed per-vertex rates -- an upper
    bound on the seed set's true joint coverage entropy, since any real
    correlation between nearby vertices' coverage (which a real graph will
    have) can only reduce the true joint entropy below this sum.

    High values: seeds disagree about most vertices (~50/50 splits) --
    diverse, non-overlapping neighborhoods. Low values: most vertices are
    unanimous (touched by all seeds or none) -- overlapping, redundant seeds.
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
    Features built on each non-seed vertex's signature: the set of seeds it
    is adjacent to. Unlike seed_coverage_entropy, these see WHICH seeds touch
    a vertex, not just how many. Two vertices with the same signature look
    identical from the seeds' point of view, so the matcher can't tell them
    apart in its first round.

    avg_seed_pair_jaccard: mean over seed pairs of the Jaccard overlap of
    their (non-seed) neighborhoods. High = redundant seeds covering the same
    vertices. A pair with an empty union counts as 0.

    seed_signature_entropy: Shannon entropy (bits) of the signature-group
    sizes over all non-seed vertices -- how much a vertex's signature narrows
    down which vertex it is. All identical -> 0; all distinct -> log2(n - s).

    seed_signature_entropy_active: the same, restricted to vertices touching
    >= 2 seeds (the percolation matcher's r=2 commit threshold), so the large
    "no seed" / "one seed" groups -- which the matcher can't act on in round
    one -- don't dominate. 0 if no vertex qualifies.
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
    """
    Shannon entropy (bits) of the distribution of distinct rows in a 0/1
    signature matrix. 0 for an empty matrix.
    """

    if len(signatures) == 0:
        return 0.0

    _, counts = np.unique(signatures, axis=0, return_counts=True)
    p = counts / counts.sum()

    return float((p * np.log2(1 / p)).sum())