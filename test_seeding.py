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
from FeatureEngineering.dataset_cache import build_training_dataset, load_training_dataset
from FeatureEngineering.model import train_model, cross_validate_model, make_random_forest, make_knn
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


def knn_k_sweep(
    df,
    k_values=range(1, 51),
    weights=("uniform", "distance"),
    n_splits=5,
    show=True,
):
    """
    Cross-validate a KNN match-ratio regressor across neighbour counts and plot
    predictive accuracy vs. k.

    Every k is scored on the same folds (cross_validate_model fixes the KFold
    random_state), so differences along the curve reflect k, not fold luck. KNN
    is standardised inside make_knn's pipeline and refit per fold -> no leakage.
    Distance-weighted KNN has train R^2 ~ 1 by construction, so only the
    cross-validated (test) score is meaningful; that is what is plotted.

    Parameters
    ----------
    df : pandas.DataFrame
        Cached feature dataset (feature columns + 'match_ratio').
    k_values : iterable of int
        Neighbour counts to evaluate.
    weights : iterable of {"uniform", "distance"}
        One curve per weighting scheme.
    n_splits : int
        Folds per k. Raise to 10 (or switch to RepeatedKFold) if the curve looks
        jagged.
    show : bool
        Draw the matplotlib figure.

    Returns
    -------
    pandas.DataFrame
        One row per (weights, k): r2_mean, r2_std, rmse_mean.
    """
    k_values = list(k_values)
    weights = list(weights)

    rows = []
    for w in weights:
        print(f"KNN k-sweep (weights={w!r}), {len(k_values)} values of k...", flush=True)
        for k in k_values:
            cv = cross_validate_model(
                df,
                make_knn(n_neighbors=k, weights=w),
                n_splits=n_splits,
                return_train_score=False,
            )
            rows.append({
                "weights": w,
                "k": k,
                "r2_mean": cv["test_r2_mean"],
                "r2_std": cv["test_r2_std"],
                "rmse_mean": cv["test_rmse_mean"],
            })

    res = pd.DataFrame(rows)

    for w in weights:
        sub = res[res["weights"] == w]
        best = sub.loc[sub["r2_mean"].idxmax()]
        within_1se = sub[
            (sub["r2_mean"] >= best["r2_mean"] - best["r2_std"])
            & (sub["k"] >= best["k"])
        ]
        print(
            f"  weights={w:<8} best k = {int(best['k'])} "
            f"(CV R^2 {best['r2_mean']:.3f} +/- {best['r2_std']:.3f}, "
            f"RMSE {best['rmse_mean']:.3f});  "
            f"largest k within 1 SE = {int(within_1se['k'].max())}"
        )

    if show:
        _plot_knn_k_sweep(res, weights, n_splits)

    return res


def _plot_knn_k_sweep(res, weights, n_splits):
    fig, (ax_r2, ax_rmse) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

    for w in weights:
        sub = res[res["weights"] == w].sort_values("k")

        line, = ax_r2.plot(
            sub["k"], sub["r2_mean"], marker="o", ms=3, label=f"weights={w}"
        )
        colour = line.get_color()
        ax_r2.fill_between(
            sub["k"],
            sub["r2_mean"] - sub["r2_std"],
            sub["r2_mean"] + sub["r2_std"],
            color=colour, alpha=0.15,
        )

        best = sub.loc[sub["r2_mean"].idxmax()]
        ax_r2.axvline(best["k"], color=colour, ls="--", lw=1, alpha=0.7)
        ax_r2.annotate(
            f"k={int(best['k'])}",
            xy=(best["k"], best["r2_mean"]),
            xytext=(4, 6), textcoords="offset points",
            color=colour, fontsize=9,
        )

        ax_rmse.plot(
            sub["k"], sub["rmse_mean"], marker="o", ms=3, color=colour,
            label=f"weights={w}",
        )

    ax_r2.set_ylabel(f"Mean {n_splits}-fold CV $R^2$")
    ax_r2.set_title("KNN neighbour count vs. match-ratio predictive accuracy")
    ax_r2.grid(True, alpha=0.3)
    ax_r2.legend()

    ax_rmse.set_xlabel("k (number of neighbours)")
    ax_rmse.set_ylabel(f"Mean {n_splits}-fold CV RMSE")
    ax_rmse.grid(True, alpha=0.3)
    ax_rmse.legend()

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    
    # ------------------------------------------------------------------
    # Training-data parameters. To extend the model across graph types later,
    # add generators to GRAPH_GEN_FUNCS -- each is cached in its own file, so
    # the ones already generated are not recomputed.
    # ------------------------------------------------------------------
    GRAPH_GEN_FUNCS = [gen_ER_graphs]
    SEEDING_FUNCS = [random_seeds]
    ALGORITHMS = [graph_match_percolation]
    N_TRIALS_PER_ROW = 1000

    # 1. First run (and after any change to the parameters above or to the ER
    #    constants in config.py): generate one feature dataset per generator,
    #    cache it to data/feature_cache/, and return it. Reuses any cache file
    #    whose parameters already match; overwrite=True forces regeneration.
    # df = build_training_dataset(
    #     graph_gen_funcs=GRAPH_GEN_FUNCS,
    #     seeding_funcs=SEEDING_FUNCS,
    #     seed_nums=SEED_COUNTS,
    #     algorithms=ALGORITHMS,
    #     n_trials=N_TRIALS_PER_ROW,
    #     overwrite=False,
    # )

    # 1b. Every run after the cache exists: load the cached rows instead of
    #     regenerating them. Raises if no cache file matches these parameters.
    df = load_training_dataset(
        graph_gen_funcs=GRAPH_GEN_FUNCS,
        seeding_funcs=SEEDING_FUNCS,
        seed_nums=SEED_COUNTS,
        algorithms=ALGORITHMS,
        n_trials=N_TRIALS_PER_ROW,
    )

    # Optional analysis: which k is best for a KNN match-ratio predictor?
    # Sweeps neighbour counts, plots CV R^2 / RMSE vs k, then stops.
    RUN_KNN_K_SWEEP = True
    if RUN_KNN_K_SWEEP:
        knn_k_sweep(df, k_values=range(1, 51))
        raise SystemExit

    # Model under evaluation. Swap in make_knn(...) -- or any sklearn regressor
    # / Pipeline -- to compare; the cached dataset is unchanged.
    ESTIMATOR = make_random_forest()
    # ESTIMATOR = make_knn(n_neighbors=15)

    # 2. Cross-validate before spending time on the comparison sweep. One 80/20
    #    holdout R^2 is too noisy on this data to trust; k-fold shows whether the
    #    model explains real variance in match_ratio and how stable that is.
    cv = cross_validate_model(df, ESTIMATOR, n_splits=5)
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
    #    split; the single holdout R^2 below is just one such split -- trust the
    #    k-fold numbers above) and show what it leans on.
    model, metrics, importance, _ = train_model(df, ESTIMATOR)
    print(
        f"\nHoldout R^2 = {metrics['r2']:.4f}   RMSE = {metrics['rmse']:.4f}"
        f"   MAE = {metrics['mae']:.4f}"
    )
    print(importance.head(10))
    res = compare_seeding(
        gen_ER_graphs,
        [random_seeds, rf_random_seeds],
        graph_match_percolation,
        model=model,
    )
    plot_results(res)