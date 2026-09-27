import numpy as np
import pandas as pd
from itertools import combinations
import matplotlib.pyplot as plt
from Experiments import run_experiments, set_shared_model
from graspologic.match import graph_match
from ExpandWhenStuck import graph_match_percolation
from config import *
from utils.Plotting import *
from utils.SeedingMethods import *
from utils.Graphs import *
from FeatureEngineering.data import *
from FeatureEngineering.dataset_cache import (
    build_training_dataset,
    load_training_dataset,
    build_grouped_training_dataset,
    load_grouped_training_dataset,
)
from FeatureEngineering.model import train_model, cross_validate_model, make_classification_labels
from FeatureEngineering.ranking_eval import (
    evaluate_pretrained,
    evaluate_ranking,
    cross_validate_ranking,
)
from FeatureEngineering.models.RandomForest import make_random_forest, make_random_forest_classifier
from FeatureEngineering.models.HistGradientBoosting import make_hist_gradient_boosting
from FeatureEngineering.models.Ridge import make_ridge
from FeatureEngineering.models.KNN import make_knn, knn_k_sweep
from utils.SeedQuality import *
def graspologic_algorithm(G1, G2, partial_match):

    _, perm_inds, _, _ = graph_match(
        G1,
        G2,
        partial_match=partial_match
    )

    return perm_inds

def match_ratio(predicted_permutation, optimal_permutation):
    """
    Computes the fraction of vertices correctly matched.
    """
    return np.mean(predicted_permutation == optimal_permutation)

# Plots results of 2+ seeding methods on the same algorithm and graph generation function over 25 trials of varying seed numbers
def compare_seeding(graph_gen_func, seeding_funcs_list, algorithm, seed_nums_list=SEED_COUNTS, n_trials=TRIALS_PER_SEED_NUMBER, model=None):
    results = run_experiments(
        graph_gen_funcs=[graph_gen_func],
        seeding_funcs=seeding_funcs_list,
        seed_nums=seed_nums_list,
        algorithms=[algorithm],
        n_trials=n_trials,
        model=model,
    )

    results = format_for_plotting(results, "seeding_func")
    return results


def compare_algorithms(graph_gen_func, seeding_func, algorithms, seed_nums_list, n_trials=TRIALS_PER_SEED_NUMBER, model=None):
    results = run_experiments(
        graph_gen_funcs=[graph_gen_func],
        seeding_funcs=[seeding_func],
        seed_nums=seed_nums_list,
        algorithms=algorithms,
        n_trials=n_trials,
        model=model,
    )

    results = format_for_plotting(results, "algorithm")
    return results


def compare_seeding_sequential(graph_gen_func, seeding_funcs_list, algorithm, seed_nums_list, n_trials=TRIALS_PER_SEED_NUMBER, model=None):
    """
    Runs graph matching trials, extracts confidence intervals
    """
    set_shared_model(model)

    # Initialize a dictionary to hold all results
    results = {func.__name__: {s: [] for s in seed_nums_list} for func in seeding_funcs_list}
    
    for s in seed_nums_list:
        print(f"Running trials for {s} seeds...")
        
        for _ in range(n_trials):
            # 1. Generate Graphs
            G1, G2_shuffled, optimal_perm = graph_gen_func()
            
            for seeding_func in seeding_funcs_list:
                # 2. Grab Seeds
                seeds_G1, seeds_G2 = seeding_func(G1, G2_shuffled, s, optimal_perm)
                partial_match = np.column_stack((seeds_G1, seeds_G2))
                
                # 3. Fit Graph Match Model
                perm_inds = algorithm(G1, G2_shuffled, partial_match)                
                # 4. Compute and Store Score
                score = match_ratio(perm_inds, optimal_perm)
                results[seeding_func.__name__][s].append(score)
    return results

def compare_algorithms_sequential(graph_gen_func, seeding_func, algorithms, seed_nums_list, n_trials=TRIALS_PER_SEED_NUMBER, model=None):
    """
    Compares graph matching algorithms
    using identical random initial seeds.
    """
    set_shared_model(model)

    results = {
        alg.__name__: {s: [] for s in seed_nums_list}
        for alg in algorithms
    }

    for s in seed_nums_list:

        print(f"Running trials for {s} seeds...")

        for trial in range(n_trials):
            # Generate graphs
            G1, G2_shuffled, optimal_perm = graph_gen_func()

            # Generate same seeds for both algorithms
            seeds_G1, seeds_G2 = seeding_func(G1, G2_shuffled, s, optimal_perm)
            partial_match = np.column_stack((seeds_G1, seeds_G2))

            for alg in algorithms:
                perm_inds = alg(G1, G2_shuffled, partial_match)
                score = match_ratio(perm_inds, optimal_perm)

                results[alg.__name__][s].append(score)
            
    return results

def seed_quality_experiment(metric, n_trials=200, n_seeds=10, graph_generator=gen_ER_graphs
):
    """
    Runs repeated graph matching experiments using random seeds and
    plots neighborhood coverage versus final match ratio.

    Parameters
    ----------
    n_trials : int
        Number of trials to run.

    n_seeds : int
        Number of random seeds to use in each trial.

    graph_generator : function
        Function that returns (G1, G2, optimal_permutation).

    Returns
    -------
    coverage_values : list
        Neighborhood coverage for each trial.

    accuracy_values : list
        Match ratio for each trial.
    """

    coverage_values = []
    accuracy_values = []

    for trial in range(n_trials):

        # Generate graphs
        G1, G2, optimal_permutation = graph_generator()

        # Generate random seeds
        seeds_G1, seeds_G2 = random_seeds(
            G1,
            G2,
            n_seeds,
            optimal_permutation
        )

        # Compute neighborhood coverage
        coverage = metric(G1, G2, seeds_G1, seeds_G2, optimal_permutation)

        # Run graph matching
        predicted_perm = graph_match_percolation(
            G1,
            G2,
            np.column_stack((seeds_G1, seeds_G2))
        )

        # Compute match ratio
        accuracy = np.mean(predicted_perm == optimal_permutation)

        coverage_values.append(coverage)
        accuracy_values.append(accuracy)

        print(f"Trial {trial + 1}/{n_trials} complete")

    # Compute correlation
    correlation = np.corrcoef(coverage_values, accuracy_values)[0, 1]
    print(f"\nPearson correlation: {correlation:.4f}")

    # Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(coverage_values, accuracy_values)

    plt.xlabel("Number of non-seed vertices with at least r seed neighbors.")
    plt.ylabel("Match Ratio")
    plt.title(
        f"Step 1 Nodes ({n_trials} Trials, {n_seeds} Random Seeds)"
    )
    plt.grid(True)

    plt.show()

    return coverage_values, accuracy_values


def analyze_seed_count_distributions(df, seed_nums_list=SEED_COUNTS, seed_col="num_seeds", score_col="match_ratio", bins=10, graph_label=None):
    """
    Reports how match_ratio is distributed within each seed count of a cached
    training dataset -- useful for picking a single seed count to train on
    instead of sweeping SEED_COUNTS (which means num_seeds can no longer be
    used as a feature).

    Prints n / mean / variance / std per seed count, then plots one
    match-ratio histogram per seed count (utils.Plotting.plot_match_ratio_by_seed_count)
    plus a single combined heatmap across all seed counts
    (utils.Plotting.plot_match_ratio_heatmap_by_seed_count) for spotting
    where the distribution turns bimodal without scanning every histogram.

    graph_label : str, optional
        Name of the graph generator these rows came from (e.g. a
        graph_gen_func.__name__), printed in the header and passed through
        to the plot title/filename so it's clear which generator is being
        analyzed. Omit to leave unlabeled.

    If seed_col is not a column in df (num_seeds dropped once the dataset
    was fixed to a single seed count), there is nothing to group by --
    reports and plots the whole score_col as one distribution instead.
    """
    header_suffix = f" ({graph_label})" if graph_label else ""

    if seed_col not in df.columns:
        scores = df[score_col]
        print(f"\n{header_suffix.strip()}")
        print(f"{'n':>6}  {'mean':>8}  {'var':>10}  {'std':>8}")
        print(
            f"{len(scores):>6}  {scores.mean():>8.4f}  "
            f"{scores.var():>10.6f}  {scores.std():>8.4f}"
        )
        plot_match_ratio_by_seed_count(
            df, seed_nums_list, seed_col=seed_col, score_col=score_col, bins=bins,
            graph_label=graph_label,
        )
        return

    print(f"\n{'seeds':>6}  {'n':>6}  {'mean':>8}  {'var':>10}  {'std':>8}{header_suffix}")

    for s in seed_nums_list:

        scores = df.loc[df[seed_col] == s, score_col]

        if scores.empty:
            print(f"{s:>6}  no cached rows")
            continue

        print(
            f"{s:>6}  {len(scores):>6}  {scores.mean():>8.4f}  "
            f"{scores.var():>10.6f}  {scores.std():>8.4f}"
        )

    plot_match_ratio_by_seed_count(
        df, seed_nums_list, seed_col=seed_col, score_col=score_col, bins=bins,
        graph_label=graph_label,
    )
    plot_match_ratio_heatmap_by_seed_count(
        df, seed_nums_list, seed_col=seed_col, score_col=score_col, bins=bins,
        graph_label=graph_label,
    )


def run_grouped_ranking_experiment(single_row_model, estimator=None, label_column=None):
    """
    The graph-grouped ranking experiment: M distinct graphs x K random seed
    sets each (FeatureEngineering.data.generate_grouped_feature_dataset),
    evaluated by whether a model picks the best-performing seed set on a
    given graph -- not by regression R^2 across independent trials.

    Runs two comparisons, both reported with the same metrics/baselines:
      1. `single_row_model` (already trained on the independent-trial n=9
         dataset, no retraining here) applied to every graph in this new
         dataset -- none of which it has seen before.
      2. A model trained fresh on part of THIS dataset, split by graph_id
         (GroupShuffleSplit/GroupKFold -- never by row, see
         FeatureEngineering/ranking_eval.py's module docstring).

    label_column: pass "match_success" (or whatever label column TASK ==
    "classification" was trained with below) to rank via predict_proba and
    fit fresh models on the success/fail label instead of match_ratio -- see
    FeatureEngineering/ranking_eval.py's evaluate_ranking docstring.
    """
    GRAPH_GEN_FUNCS = [gen_ER_graphs]
    SEEDING_FUNCS = [random_seeds]
    ALGORITHMS = [graph_match_percolation]
    TRAINING_SEED_NUMS = [9]
    N_GRAPHS = 1000
    K_SEED_SETS = 20

    # df = build_grouped_training_dataset(
    #     graph_gen_funcs=GRAPH_GEN_FUNCS,
    #     seeding_funcs=SEEDING_FUNCS,
    #     seed_nums=TRAINING_SEED_NUMS,
    #     algorithms=ALGORITHMS,
    #     n_graphs=N_GRAPHS,
    #     k_seed_sets=K_SEED_SETS,
    #     overwrite=False,
    # )

    df = load_grouped_training_dataset(
        graph_gen_funcs=GRAPH_GEN_FUNCS,
        seeding_funcs=SEEDING_FUNCS,
        seed_nums=TRAINING_SEED_NUMS,
        algorithms=ALGORITHMS,
        n_graphs=N_GRAPHS,
        k_seed_sets=K_SEED_SETS,
    )

    print(
        "\n1. Already-trained single-row model, zero retraining "
        f"(n={len(df)} rows, {df['graph_id'].nunique()} unseen graphs):"
    )
    pretrained_metrics = evaluate_pretrained(single_row_model, df, label_column=label_column)
    print(
        f"   top1_accuracy = {pretrained_metrics['top1_accuracy']:.3f}"
        f"  (chance = {pretrained_metrics['chance_top1']:.3f})"
    )
    print(
        f"   mean_regret   = {pretrained_metrics['mean_regret']:.4f}"
        f"  (random pick = {pretrained_metrics['mean_random_regret']:.4f})"
    )

    print("\n2. Freshly trained model, graph-level 5-fold CV:")
    cv_metrics = cross_validate_ranking(df, estimator, label_column=label_column, n_splits=5)
    print(
        f"   top1_accuracy = {cv_metrics['top1_accuracy_mean']:.3f} "
        f"+/- {cv_metrics['top1_accuracy_std']:.3f}"
        f"  (chance = {cv_metrics['chance_top1']:.3f})"
    )
    print(
        f"   mean_regret   = {cv_metrics['mean_regret_mean']:.4f} "
        f"+/- {cv_metrics['mean_regret_std']:.3f}"
        f"  (random pick = {cv_metrics['mean_random_regret']:.4f})"
    )

    print("\n3. Freshly trained model, single graph-level holdout split:")
    _, holdout_metrics, importance = evaluate_ranking(df, estimator, label_column=label_column)
    print(
        f"   top1_accuracy = {holdout_metrics['top1_accuracy']:.3f}"
        f"  (chance = {holdout_metrics['chance_top1']:.3f})"
    )
    print(
        f"   mean_regret   = {holdout_metrics['mean_regret']:.4f}"
        f"  (random pick = {holdout_metrics['mean_random_regret']:.4f})"
    )
    print(importance.head(10))


if __name__ == "__main__":

    # ------------------------------------------------------------------
    # Training-data parameters. To extend the model across graph types later,
    # add generators to GRAPH_GEN_FUNCS -- each is cached in its own file, so
    # the ones already generated are not recomputed.
    # ------------------------------------------------------------------
    GRAPH_GEN_FUNCS = [gen_ER_graphs]
    SEEDING_FUNCS = [random_seeds]
    ALGORITHMS = [graph_match_percolation]
    N_TRIALS_PER_ROW = 8000

    # Trained/evaluated at a single seed count instead of sweeping SEED_COUNTS,
    # so num_seeds can be dropped as a feature (see analyze_seed_count_distributions
    # below / FEATURE_SCHEMA_VERSION=3 in FeatureEngineering/data.py). 9 is the
    # percolation matcher's critical transition point for gen_ER_graphs (8 is the
    # equivalent for gen_IER_graphs -- see RUN_SEED_COUNT_SWEEP below / outputs/
    # labelled_outputs/graph_match_ratio_and_seed_count_distributions/IER/).
    # match_ratio is most bimodal there.
    TRAINING_SEED_NUMS = [9]

    # 1. First run (and after any change to the parameters above or to the ER
    #    constants in config.py): generate one feature dataset per generator,
    #    cache it to data/feature_cache/, and return it. Reuses any cache file
    #    whose parameters already match; overwrite=True forces regeneration.
    # df = build_training_dataset(
    #     graph_gen_funcs=GRAPH_GEN_FUNCS,
    #     seeding_funcs=SEEDING_FUNCS,
    #     seed_nums=TRAINING_SEED_NUMS,
    #     algorithms=ALGORITHMS,
    #     n_trials=N_TRIALS_PER_ROW,
    #     overwrite=False,
    # )

    # 1b. Every run after the cache exists: load the cached rows instead of
    #     regenerating them. Raises if no cache file matches these parameters.
    # df = load_training_dataset(
    #     graph_gen_funcs=GRAPH_GEN_FUNCS,
    #     seeding_funcs=SEEDING_FUNCS,
    #     seed_nums=TRAINING_SEED_NUMS,
    #     algorithms=ALGORITHMS,
    #     n_trials=N_TRIALS_PER_ROW,
    # )

    # Grouped dataset: 1000 distinct graphs x 20 random seed sets each (20000
    # rows, has a graph_id column). Same parameters as the one hardcoded in
    # run_grouped_ranking_experiment. Training/CV below split by graph_id
    # (GROUP_COLUMN) so no graph appears in both train and test.
    df = load_grouped_training_dataset(
        graph_gen_funcs=GRAPH_GEN_FUNCS,
        seeding_funcs=SEEDING_FUNCS,
        seed_nums=TRAINING_SEED_NUMS,
        algorithms=ALGORITHMS,
        n_graphs=1000,
        k_seed_sets=20,
    )
    GROUP_COLUMN = "graph_id"

    # Optional analysis: which k is best for a KNN match-ratio predictor?
    # Sweeps neighbour counts, plots CV R^2 / RMSE vs k, then stops.
    RUN_KNN_K_SWEEP = False
    if RUN_KNN_K_SWEEP:
        knn_k_sweep(df, k_values=range(1, 51))
        raise SystemExit

    # Optional analysis: how is match_ratio distributed within the cached
    # dataset? Prints n/mean/variance/std and plots a histogram, scoped to
    # TRAINING_SEED_NUMS since df now only contains that one seed count.
    RUN_SEED_COUNT_ANALYSIS = False
    if RUN_SEED_COUNT_ANALYSIS:
        analyze_seed_count_distributions(
            df, seed_nums_list=TRAINING_SEED_NUMS,
            graph_label=GRAPH_GEN_FUNCS[0].__name__,
        )
        raise SystemExit

    # Optional analysis: how is match_ratio distributed across seed counts for
    # a generator, before committing to a single TRAINING_SEED_NUMS? Runs a
    # live sweep via Experiments.run_experiments (match_ratio only, no feature
    # extraction / dataset cache involved) instead of load_training_dataset --
    # num_seeds was dropped from the cached feature schema in v3 (see
    # FEATURE_SCHEMA_VERSION in FeatureEngineering/data.py), so there is
    # nothing to group by in a cached dataset anymore. Swap SWEEP_GRAPH_GEN
    # for another generator to sweep a different graph type. Results for
    # ER (critical ~9), SBM (critical ~18-22), IER (critical 8),
    # gen_correlated_powerlaw_graphs, and gen_PAPER_graphs (the latter two:
    # no bimodal transition found from 3 to 100 seeds, unlike the other
    # three -- match_ratio just climbs smoothly and plateaus) are saved
    # under outputs/labelled_outputs/graph_match_ratio_and_seed_count_distributions/.
    RUN_SEED_COUNT_SWEEP = False
    if RUN_SEED_COUNT_SWEEP:
        SWEEP_GRAPH_GEN = gen_IER_graphs
        SWEEP_SEED_COUNTS = [3, 5, 7, 9, 11, 13, 15, 18, 22, 30, 40, 50, 65, 80, 100]
        SWEEP_TRIALS = 300

        # Sanity check for the generator actually being swept here (not
        # GRAPH_GEN_FUNCS[0], which may be a different generator entirely).
        _sweep_G1, _sweep_G2, _ = SWEEP_GRAPH_GEN()
        plot_degree_rank(
            [_sweep_G1, _sweep_G2],
            ["G1", "G2"],
            title=f"{SWEEP_GRAPH_GEN.__name__} degree distribution",
        )

        grouped = run_experiments(
            graph_gen_funcs=[SWEEP_GRAPH_GEN],
            seeding_funcs=[random_seeds],
            seed_nums=SWEEP_SEED_COUNTS,
            algorithms=[graph_match_percolation],
            n_trials=SWEEP_TRIALS,
        )
        sweep_df = pd.DataFrame([
            {"num_seeds": group["seed_count"], "match_ratio": score}
            for group in grouped
            for score in group["scores"]
        ])
        analyze_seed_count_distributions(
            sweep_df, seed_nums_list=SWEEP_SEED_COUNTS,
            graph_label=SWEEP_GRAPH_GEN.__name__,
        )
        raise SystemExit

    # Default sanity check for the main training/model flow below: what does
    # a graph from this generator actually look like structurally --
    # homogeneous or hub-heavy? One fresh example pair, not tied to any
    # cached row (raw graphs are never persisted, only their extracted
    # features are). Only runs here (not above the toggles) so it always
    # reflects whichever generator's data is actually about to be used.
    _example_G1, _example_G2, _ = GRAPH_GEN_FUNCS[0]()
    plot_degree_rank(
        [_example_G1, _example_G2],
        ["G1", "G2"],
        title=f"{GRAPH_GEN_FUNCS[0].__name__} degree distribution",
    )

    # Toggle: train a match_ratio regressor, or reframe as binary success/fail
    # classification (match_ratio is heavily bimodal near the percolation
    # critical seed count -- see SUCCESS_THRESHOLD / FAIL_THRESHOLD in
    # config.py). Flip this one line to switch; everything below adapts.
    TASK = "classification"  # "regression" or "classification"

    if TASK == "classification":
        ESTIMATOR = make_random_forest_classifier()
        train_df = make_classification_labels(df)
        TARGET_COLUMN = "match_success"
        print(
            f"Classification labels: {len(train_df)}/{len(df)} rows kept "
            f"({(train_df['match_success'] == 1).sum()} success / "
            f"{(train_df['match_success'] == 0).sum()} fail)"
        )
    else:
        # Model under evaluation. Swap in another make_* builder -- or any sklearn
        # regressor / Pipeline -- to compare; the cached dataset is unchanged.
        # ESTIMATOR = make_ridge()
        # ESTIMATOR = make_hist_gradient_boosting()
        ESTIMATOR = make_random_forest()
        # ESTIMATOR = make_knn(n_neighbors=15)
        train_df = df
        TARGET_COLUMN = "match_ratio"

    # 2. Cross-validate before spending time on the comparison sweep. One 80/20
    #    holdout R^2 is too noisy on this data to trust; k-fold shows whether the
    #    model explains real variance in match_ratio and how stable that is.
    cv = cross_validate_model(
        train_df, ESTIMATOR, target_column=TARGET_COLUMN, n_splits=5, group_column=GROUP_COLUMN
    )
    if TASK == "classification":
        print(
            f"5-fold CV accuracy = {cv['test_accuracy_mean']:.3f} +/- {cv['test_accuracy_std']:.3f}"
            f"   folds={np.round(cv['test_accuracy_folds'], 3).tolist()}"
        )
        print(
            f"5-fold CV F1 = {cv['test_f1_mean']:.3f}   ROC-AUC = {cv['test_roc_auc_mean']:.3f}"
            f"   (mean train accuracy {cv['train_accuracy_mean']:.3f})"
        )
    else:
        print(
            f"5-fold CV R^2  = {cv['test_r2_mean']:.3f} +/- {cv['test_r2_std']:.3f}"
            f"   folds={np.round(cv['test_r2_folds'], 3).tolist()}"
        )
        print(
            f"5-fold CV RMSE = {cv['test_rmse_mean']:.3f}"
            f"   (mean train R^2 {cv['train_r2_mean']:.3f},"
            f" overfit gap {cv['train_r2_mean'] - cv['test_r2_mean']:.3f})"
        )

    # 3. Fit the model that will guide seeding (train_model keeps its own 80/20
    #    split; the single holdout metric below is just one such split -- trust
    #    the k-fold numbers above) and show what it leans on.
    model, metrics, importance, _ = train_model(
        train_df, ESTIMATOR, target_column=TARGET_COLUMN, group_column=GROUP_COLUMN
    )
    if TASK == "classification":
        print(
            f"\nHoldout accuracy = {metrics['accuracy']:.4f}   F1 = {metrics['f1']:.4f}"
            f"   precision = {metrics['precision']:.4f}   recall = {metrics['recall']:.4f}"
            + (f"   ROC-AUC = {metrics['roc_auc']:.4f}" if "roc_auc" in metrics else "")
        )
    else:
        print(
            f"\nHoldout R^2 = {metrics['r2']:.4f}   RMSE = {metrics['rmse']:.4f}"
            f"   MAE = {metrics['mae']:.4f}"
        )
    print(importance.head(10))

    # Second experiment, coexisting with the one above: instead of scoring
    # regression accuracy across independent trials, generate M distinct
    # graphs x K random seed sets each and score whether the model ranks the
    # best seed set correctly ON a graph. Uses `model` (trained just above)
    # as-is -- see run_grouped_ranking_experiment's docstring.
    # NOTE: run_grouped_ranking_experiment has its own hardcoded
    # GRAPH_GEN_FUNCS=[gen_ER_graphs] / TRAINING_SEED_NUMS=[9] (currently
    # 1000 graphs x 20 seed sets, feature schema v5) -- matches the
    # GRAPH_GEN_FUNCS/TRAINING_SEED_NUMS above, so `single_row_model` was
    # trained on the same graph type/seed count this evaluates against.
    EXPERIMENT = "grouped_ranking"  # "single_row" (above) or "grouped_ranking" (below)
    if EXPERIMENT == "grouped_ranking":
        label_column = "match_success" if TASK == "classification" else None
        run_grouped_ranking_experiment(model, ESTIMATOR, label_column=label_column)
        raise SystemExit

    # res = compare_seeding(
    #     gen_ER_graphs,
    #     [random_seeds, rf_random_seeds],
    #     graph_match_percolation,
    #     model=model,
    # )
    # plot_results(res)