import numpy as np
import pandas as pd
from Experiments import run_experiments
from ExpandWhenStuck import graph_match_percolation
from config import *
from utils.Plotting import *
from utils.SeedingMethods import *
from utils.Graphs import *
from FeatureEngineering.data import *
from FeatureEngineering.dataset_cache import build_grouped_training_dataset
from FeatureEngineering.model import train_model, cross_validate_model, make_target
from FeatureEngineering.ranking_eval import cross_validate_ranking
from FeatureEngineering.models.RandomForest import make_random_forest, make_random_forest_classifier
from FeatureEngineering.models.HistGradientBoosting import make_hist_gradient_boosting
from FeatureEngineering.models.Ridge import make_ridge
from FeatureEngineering.models.KNN import make_knn, knn_k_sweep


# Runs each seeding method on one generator + algorithm across seed counts; returns plot-ready results.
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


def analyze_seed_count_distributions(df, seed_nums_list=SEED_COUNTS, seed_col="num_seeds", score_col="match_ratio", bins=10, graph_label=None):
    """
    Prints n / mean / var / std of match_ratio per seed count and plots a
    histogram per seed count plus a combined heatmap. If df has no seed_col,
    treats all rows as one distribution. graph_label labels output and plots.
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


def run_grouped_ranking_experiment(df, estimator=None, label_column=None, target_column="match_ratio", score_column=None):
    """
    Graph-level 5-fold CV of how well `estimator` picks the best seed set on
    each held-out graph. Prints top1 accuracy and regret vs chance / random pick.

    label_column="match_success" trains a classifier on success/fail labels;
    None trains on target_column. Scoring uses score_column if given (e.g.
    match_ratio for round-1 labels), else target_column (top1 / regret are the
    same for match_ratio and match_ratio_centered).
    """
    print(f"\nGrouped ranking, graph-level 5-fold CV ({df['graph_id'].nunique()} graphs):")
    cv_metrics = cross_validate_ranking(
        df, estimator, target_column=target_column, label_column=label_column, n_splits=5,
        score_column=score_column,
    )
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
    return cv_metrics


if __name__ == "__main__":

    # Training-data parameters. Each generator gets its own cache file.
    # GRAPH_GEN_FUNCS = [gen_ER_graphs]
    # GRAPH_GEN_FUNCS = [gen_chung_lu_graphs]
    # GRAPH_GEN_FUNCS = [IERGraphs(beta_b=100)]
    GRAPH_GEN_FUNCS = [gen_PAPER_graphs]
    SEEDING_FUNCS = [random_seeds]
    ALGORITHMS = [graph_match_percolation]
    N_GRAPHS = 1000
    K_SEED_SETS = 20
    # TRACED=True: traced dataset (same rows + round1_coverage / round1_correct /
    # seeds / extra_* features), separate cache file. Needed for the round1 labels.
    TRACED = False

    # Single seed count: the swept count with mean match_ratio closest to 0.5.
    # ER: 9, Chung-Lu: 22, PAPER: 12, IER beta_b 10:8, 20:10, 30:13, 40:14, 60:22, 100:50.
    # TRAINING_SEED_NUMS = [9]    # gen_ER_graphs
    # TRAINING_SEED_NUMS = [22]   # gen_chung_lu_graphs
    # TRAINING_SEED_NUMS = [50]   # IERGraphs(beta_b=100)
    TRAINING_SEED_NUMS = [12]     # gen_PAPER_graphs

    # 1. Load the grouped dataset (N_GRAPHS x K_SEED_SETS rows, with graph_id)
    #    from cache, or generate and cache it. overwrite=True forces regeneration.
    df = build_grouped_training_dataset(
        graph_gen_funcs=GRAPH_GEN_FUNCS,
        seeding_funcs=SEEDING_FUNCS,
        seed_nums=TRAINING_SEED_NUMS,
        algorithms=ALGORITHMS,
        n_graphs=N_GRAPHS,
        k_seed_sets=K_SEED_SETS,
        overwrite=False,
        traced=TRACED,
    )
    GROUP_COLUMN = "graph_id"

    # Optional: plot between- vs within-graph match_ratio variance for each
    # cached dataset below (label, generator, seed count), then stop.
    RUN_VARIANCE_PLOTS = False
    if RUN_VARIANCE_PLOTS:
        from FeatureEngineering.dataset_cache import load_grouped_training_dataset
        VARIANCE_DATASETS = [
            ("IER beta_b=10", IERGraphs(beta_b=10), 8),
            ("ER", gen_ER_graphs, 9),
            ("IER beta_b=20", IERGraphs(beta_b=20), 10),
            ("IER beta_b=30", IERGraphs(beta_b=30), 13),
            ("IER beta_b=40", IERGraphs(beta_b=40), 14),
            ("IER beta_b=60", IERGraphs(beta_b=60), 22),
            ("Chung-Lu", gen_chung_lu_graphs, 22),
            ("IER beta_b=100", IERGraphs(beta_b=100), 50),
        ]
        loaded = {
            label: load_grouped_training_dataset(
                [gen], SEEDING_FUNCS, [n_seeds], ALGORITHMS, N_GRAPHS, K_SEED_SETS
            )
            for label, gen, n_seeds in VARIANCE_DATASETS
        }
        for label, data in loaded.items():
            plot_graphs_as_columns(data, label)
        plot_variance_shares(list(loaded.items()))
        raise SystemExit

    # Optional: plot KNN CV R^2 / RMSE vs k, then stop.
    RUN_KNN_K_SWEEP = False
    if RUN_KNN_K_SWEEP:
        knn_k_sweep(df, k_values=range(1, 51))
        raise SystemExit

    # Optional: print stats and plot the match_ratio distribution of df, then stop.
    RUN_SEED_COUNT_ANALYSIS = False
    if RUN_SEED_COUNT_ANALYSIS:
        analyze_seed_count_distributions(
            df, seed_nums_list=TRAINING_SEED_NUMS,
            graph_label=GRAPH_GEN_FUNCS[0].__name__,
        )
        raise SystemExit

    # Optional: live sweep of match_ratio across seed counts for one generator
    # (no features, no cache), then stop. Used to pick TRAINING_SEED_NUMS;
    # past results are in outputs/labelled_outputs/.
    RUN_SEED_COUNT_SWEEP = False
    if RUN_SEED_COUNT_SWEEP:
        SWEEP_GRAPH_GEN = gen_IER_graphs
        SWEEP_SEED_COUNTS = [3, 5, 7, 9, 11, 13, 15, 18, 22, 30, 40, 50, 65, 80, 100]
        SWEEP_TRIALS = 300

        # Degree plot of one pair from the swept generator.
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

    # Degree plot of one fresh pair from the training generator.
    _example_G1, _example_G2, _ = GRAPH_GEN_FUNCS[0]()
    plot_degree_rank(
        [_example_G1, _example_G2],
        ["G1", "G2"],
        title=f"{GRAPH_GEN_FUNCS[0].__name__} degree distribution",
    )

    # TASK = model type: "regression" or "classification".
    # LABEL = y (see FeatureEngineering.model.make_target): "match_ratio",
    # "centered" (match_ratio - graph mean), or "success_fail" (classification only).
    # Use match_ratio for Chung-Lu (too few successes for success_fail).
    # "round1" / "round1_centered" (needs TRACED=True): train on round-1 coverage;
    # ranking is still scored on match_ratio.
    TASK = "regression"
    LABEL = "centered"

    if TASK == "classification":
        ESTIMATOR = make_random_forest_classifier()
    else:
        # Model under evaluation; swap in another make_* builder.
        # ESTIMATOR = make_ridge()
        # ESTIMATOR = make_hist_gradient_boosting()
        ESTIMATOR = make_random_forest()
        # ESTIMATOR = make_knn(n_neighbors=15)

    train_df, TARGET_COLUMN = make_target(df, LABEL, group_column=GROUP_COLUMN)
    if LABEL == "success_fail":
        print(
            f"Classification labels: {len(train_df)}/{len(df)} rows kept "
            f"({(train_df['match_success'] == 1).sum()} success / "
            f"{(train_df['match_success'] == 0).sum()} fail)"
        )

    # 2. Graph-level 5-fold CV of prediction accuracy.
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

    # 3. Fit the model on an 80/20 graph-level split; print holdout metrics and
    #    top feature importances. `model` is used by step 5.
    model, metrics, importance, _ = train_model(
        train_df, ESTIMATOR, target_column=TARGET_COLUMN, group_column=GROUP_COLUMN
    )
    if TASK == "classification":
        print(
            f"\nHoldout accuracy = {metrics['accuracy']:.4f}   F1 = {metrics['f1']:.4f}"
            f"   precision = {metrics['precision']:.4f}   recall = {metrics['recall']:.4f}"
            + (f"   ROC-AUC = {metrics['roc_auc']:.4f}" if "roc_auc" in metrics else "")
        )
        print("Holdout confusion matrix:")
        print(pd.DataFrame(
            metrics["confusion_matrix"],
            index=["actual fail", "actual success"],
            columns=["pred fail", "pred success"],
        ))
    else:
        print(
            f"\nHoldout R^2 = {metrics['r2']:.4f}   RMSE = {metrics['rmse']:.4f}"
            f"   MAE = {metrics['mae']:.4f}"
        )
    print(importance.head(10))

    # 4. Ranking eval: does the model pick the best seed set on each held-out graph?
    RUN_RANKING_EVAL = True
    if RUN_RANKING_EVAL:
        # success_fail labels only the training folds; test folds keep every
        # seed set and are scored on match_ratio. Other labels use train_df as is;
        # round1 labels are scored on match_ratio too.
        if LABEL == "success_fail":
            rank_df, rank_target, label_column = df, "match_ratio", "match_success"
        else:
            rank_df, rank_target, label_column = train_df, TARGET_COLUMN, None
        score_column = "match_ratio" if LABEL.startswith("round1") else None
        cv_rank = run_grouped_ranking_experiment(
            rank_df, ESTIMATOR, label_column=label_column, target_column=rank_target,
            score_column=score_column,
        )

        # Out-of-fold predicted vs true score (all rows + within-graph).
        plot_label = f"{GRAPH_GEN_FUNCS[0].__name__} ({TASK}, {LABEL})"
        plot_predicted_vs_true(
            rank_df[rank_target], cv_rank["oof_predictions"], groups=rank_df[GROUP_COLUMN],
            label=plot_label, true_label=f"True {rank_target}",
            pred_label="Predicted P(success)" if TASK == "classification" else f"Predicted {rank_target}",
        )

        # True vs predicted seed sets on the 3 worst and 3 best graphs
        # (only for raw match_ratio; centered graph means are all 0).
        if rank_target == "match_ratio":
            extremes = plot_extreme_graphs_pred_vs_true(
                df, cv_rank["oof_predictions"], label=plot_label, n_each=3,
            )
            print(extremes.round(4).to_string(index=False))

    # 5. Live trials: random_seeds vs model-guided rf_random_seeds, plotted.
    #    Note: runs on gen_ER_graphs over SEED_COUNTS, not the training setup.
    RUN_SEEDING_COMPARISON = False
    if RUN_SEEDING_COMPARISON:
        res = compare_seeding(
            gen_ER_graphs,
            [random_seeds, rf_random_seeds],
            graph_match_percolation,
            model=model,
        )
        plot_results(res)
