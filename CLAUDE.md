# CLAUDE.md

## Purpose

A research codebase (UMD Math REU) on **seed selection for seeded graph matching**.

Given two correlated, noisy copies of a graph (G1, G2) and a few known vertex
correspondences ("seeds"), the **percolation matcher** (`ExpandWhenStuck.py`)
recovers the rest of the correspondence. Which seeds you pick strongly affects
how much it recovers.

**Goal: find a machine-learning model that learns something useful for
selecting seeds for percolation graph matching.** A model maps *features of a
candidate seed set* (computed from G1 / whole-graph structure only) to its
*expected match ratio*, and is judged mainly on whether it can **rank** seed
sets on the same graph, i.e. pick a better-than-random seed set.

The percolation matcher is the only algorithm studied. graspologic is a
dependency only for its graph *generators* (`er_corr`, `sbm_corr`,
`sample_edges_corr`), not for matching.

## Pipeline (what `python test_seeding.py` runs)

`__main__` in `test_seeding.py` is the driver. Settings at its top:
`GRAPH_GEN_FUNCS` (currently `[gen_PAPER_graphs]`), `TRAINING_SEED_NUMS`
(currently `[12]`), `N_GRAPHS = 1000`, `K_SEED_SETS = 20`, `TASK`, `LABEL`, `ESTIMATOR`.

1. **Grouped dataset**: `FeatureEngineering/dataset_cache.py ::
   build_grouped_training_dataset`. N_GRAPHS graph pairs x K_SEED_SETS
   `random_seeds` draws each; one row per (graph, seed set) = features +
   `match_ratio` + `graph_id`. Loaded from `data/feature_cache/` if a
   fingerprint-matching `.pkl` exists, else generated (20000 matcher runs,
   slow) and cached.
   - Generation: `FeatureEngineering/data.py :: generate_grouped_feature_dataset`
     -> `run_grouped_feature_trial` (one graph, K seed sets; whole-graph
     features computed once via `compute_whole_graph_features`, seed-set
     features via `compute_single_graph_seed_features`).
2. **Optional analyses** behind `RUN_*` flags (all `False` except
   `RUN_SEEDING_COMPARISON`, currently `True`; each does its thing then
   `raise SystemExit`): variance decomposition plots
   (between- vs within-graph), KNN k-sweep, seed-count distribution analysis,
   live seed-count sweep, and the **seeding comparison**
   (`RUN_SEEDING_COMPARISON`): for each generator in `COMPARISON_DATASETS`,
   fit the default RF (centered label) on all its cached graphs, then
   `compare_seeding` tests it on `COMPARISON_N_GRAPHS` fresh graphs
   (`base_seed = BASE_SEED + 1`, so not the training graphs). Paired: per
   graph, max(`COMPARISON_K_VALUES`) random S1 sets (`random` = their mean;
   `model_K` / `best_K` = model's pick / true best among the first K) plus
   `highest_degree_seeds` and `betweenness_seeds`, all on the same graph pair.
   Prints paired differences, saves `seeding_comparison.csv` +
   `plot_seeding_comparison` to the run's output folder. Cost ~0.3 s per
   matcher run, i.e. (max K + 2) runs per test graph. Currently PAPER + Chung-Lu,
   100 graphs, single K = 20 (~20 min), plotted by `plot_seeding_methods` (one row per
   method); `plot_seeding_comparison` (match ratio vs K) is kept for multi-K runs.
   Results in `outputs/labelled_outputs/seeding_comparison/`.
3. **Degree-rank sanity plot** of one fresh graph pair (always runs).
4. **TASK** picks the model type (`"regression"` / `"classification"`);
   **LABEL** picks y via `model.make_target`: `"match_ratio"`, `"centered"`
   (match_ratio minus its graph's mean -- learns only within-graph differences),
   or `"success_fail"` (>= 0.9 / <= 0.1, middle dropped; classification only;
   empty on IER beta_b=100), or `"round1"` / `"round1_centered"` (round-1
   coverage; needs `TRACED = True`; ranking still scored on match_ratio via
   `score_column`). New labels = new branches in `make_target`.
5. **`cross_validate_model`**: 5-fold GroupKFold by `graph_id`, prints R^2/RMSE
   (or accuracy/F1/AUC).
6. **`train_model`**: one 80/20 graph-level split; prints holdout metrics and top
   feature importances. Returns `(model, metrics, importance, predictions)`;
   the fitted `model` is not used further.
7. **`run_grouped_ranking_experiment`** -> `ranking_eval.cross_validate_ranking`
   (`RUN_RANKING_EVAL = True`): graph-level 5-fold CV; per held-out graph, does
   the model's top pick among its K seed sets match the true best? Reports
   top1 accuracy (vs chance 1/K) and regret (vs random pick). **This is the
   headline metric.**

## Files

| File | Role |
|---|---|
| `test_seeding.py` | Driver (`__main__` above) + `compare_seeding` / `run_seeding_comparison_trial` (worker) / `print_seeding_comparison`, `analyze_seed_count_distributions`, `run_grouped_ranking_experiment`. The old unpaired `compare_seeding` (`rf_random_seeds` vs random over `SEED_COUNTS`) is in git history before the paired rewrite. |
| `ExpandWhenStuck.py` | `graph_match_percolation(G1, G2, partial_match) -> perm` -- the matcher. **Do not modify unless asked.** Round 1 matches Algorithm 3 of Kazemi et al. (VLDB 2015) exactly; the expand-when-stuck rounds deviate: no used-pair set Z (pairs re-spread marks), candidates = all score-1 pairs, different stop rule (checked in `investigations/expand_when_stuck_check.py`). Also stores the `-n*n` mask in int16, which wraps (fine for n = 400 / 600; breaks for e.g. n = 256 or 362). |
| `utils/Graphs.py` | Correlated pair generators, each `() -> (G1, G2_shuffled, optimal_permutation)`: `gen_ER_graphs` / `ERGraphs(p, rho)` (callable class, e.g. sparse ER p=0.01), `gen_IER_graphs` / `IERGraphs(beta_a, beta_b)` (callable class for beta sweeps), `gen_chung_lu_graphs` (Chung-Lu + ER term `p`; `p=0` = plain Chung-Lu), `gen_SBM_graphs`, `gen_PAPER_graphs` (shared preferential-attachment tree, weight `alpha + beta*degree`, plus rho-correlated ER(p) noise; `PAPER_*` config, tuned to p=0.005, rho=0.6, mean degree ~4; sweep in `investigations/paper_tuning.py`). |
| `utils/SeedingMethods.py` | Seed selectors `(G1, G2, n_seeds, optimal_permutation) -> (seeds_G1, seeds_G2)`. Heuristic baselines (`random_seeds`, `highest_degree_seeds`, `betweenness_seeds`, ...) and ML-driven ones (`rf_random_seeds`, `rf_greedy_seeds`, `RFHillClimber`). Most are not currently called -- **kept deliberately as future comparison baselines; do not delete or edit.** |
| `Experiments.py` | `build_jobs` (deterministic per-job seeds from `base_seed`, default `BASE_SEED`; job i gets the same seed for any job count, so jobs with the same generator rebuild the cached training graphs unless given another `base_seed`), `run_parallel` (the shared `Pool(N_PROCS)` driver; broadcasts `model` to workers once), `run_experiments` (live trials -> scores grouped by name), `set_shared_model` / `get_worker_model`. |
| `FeatureEngineering/data.py` | Feature extraction (`compute_seed_features`, `compute_whole_graph_features`, `compute_single_graph_seed_features` + helpers) and grouped dataset generation. `FEATURE_SCHEMA_VERSION` (currently 6) is part of the cache fingerprint -- bump it whenever features change. `generate_grouped_traced_dataset`: same jobs / rows via the traced matcher, plus `round1_coverage`, `round1_correct`, `seeds` (G1 seed vertices) and `extra_*` features. |
| `FeatureEngineering/extra_features.py` | `extra_*` seed-set features (G1 + S1 only), stored only in traced datasets: strong-start / witness counts, Adamic-Adar, threshold-2 and -3 G1 cascades, reach (harmonic, 3-hop, signature uniqueness), crowding, links among likely early matches (W2 / W3, next_ge3), wasted seeds. `EXTRA_FEATURE_VERSION` (currently 1) is in the traced fingerprint -- bump it when they change. |
| `FeatureEngineering/dataset_cache.py` | `build_grouped_training_dataset` / `load_grouped_training_dataset`; one `<generator>__<fingerprint>.pkl` + `.meta.json` per generator in `data/feature_cache/`. `traced=True` selects the traced dataset (own fingerprint; untraced fingerprints unchanged). |
| `FeatureEngineering/model.py` | Estimator-agnostic `train_model`, `cross_validate_model`, `compute_feature_importance`, `make_classification_labels`, `predict_seed_score` (used by the ML seeders). `estimator=None` -> default RandomForest. `NON_FEATURE_COLUMNS` / `feature_frame`: labels, ids and bookkeeping never used as features. |
| `FeatureEngineering/ranking_eval.py` | `cross_validate_ranking` + `_rank_metrics` (top1 accuracy, regret). Always splits by `graph_id`. `score_column` trains on one column and scores picks on another. Models with `needs_groups = True` (rankers) get `fit(X, y, groups=graph_id)`; not supported with `label_column`. |
| `utils/TracedPercolation.py` | `traced_percolation` (copy of the matcher with identical logic and RNG calls, plus a per-match trace) and `round1_stats`. Used by traced datasets and investigations. |
| `FeatureEngineering/models/` | One module per model, each exposing a `make_*` builder: `RandomForest` (`make_random_forest` -- regularised default; `make_random_forest_classifier`), `HistGradientBoosting`, `Ridge` (scaled), `KNN` (scaled; plus `knn_k_sweep`), `LightGBMRegressor` (`make_lgbm_regressor`), `LambdaMART` (`make_lambdamart` / `LambdaMARTRanker`: LightGBM lambdarank on within-graph grades; `grading="gain"` needs the raw match_ratio label, `"rank"` = within-graph rank; needs groups, so only `cross_validate_ranking` can run it, not `train_model` / `cross_validate_model`). Add new models as sibling modules; wrappers must list every setting in `__init__` (sklearn `clone` drops `**kwargs`). |
| `utils/Plotting.py` | All plots. `_save_and_close` saves PNGs to `outputs/<timestamp>/` when `config.SAVE_PLOTS` is True. |
| `config.py` | Constants: graph sizes (400 nodes for ER/IER/Chung-Lu, 3x200 SBM), edge probs, `rho`s, IER Beta params, Chung-Lu `CL_*` params, PAPER `PAPER_*` params (400 nodes), `SEED_COUNTS = [3,6,9,12,16,20,25,30]`, `TRIALS_PER_SEED_NUMBER = 25`, `N_PROCS`, `BASE_SEED = 1234`, `SUCCESS_THRESHOLD` / `FAIL_THRESHOLD`. |
| `investigations/` | One-off analyses, run as `python -m investigations.<name>` from the root: `percolation_dynamics` (traced matcher from `utils/TracedPercolation.py`; round-1 coverage / rounds / precision-by-round plots per generator), `er_bimodality` (why ER outcomes are all-or-nothing), `paper_tuning` (PAPER p / rho sweep), `expand_when_stuck_check` (repo matcher vs a verified paper-faithful Algorithm 3 vs round 1 only), `rf_hyperparam_sweep` (RF ranking accuracy, tree structure and hyperparameter sweep on all v6 caches; results in `outputs/labelled_outputs/rf_hyperparam_sweep/`), `round1_label` (round-1 coverage vs match_ratio as the training label, base vs extra features, on the traced datasets), `lambdamart` (LambdaMART vs LightGBM regressor vs RF ranking comparison with pre-declared headline config and pooled paired test; results in `outputs/labelled_outputs/lambdamart/`), `graph_mean_prediction` (per-graph average prediction vs average match_ratio hexbins, 40 / 66 features), `paper_cheater` (honest vs `cheat_*` features on PAPER; builds the add-on in `data/extended/`; results in `outputs/labelled_outputs/paper_cheater/`), `f_vs_match_ratio` (f1 = cascade step 3 vs ridge A on the 44 seed-set features with graph fixed effects, against true match ratio on 5 fresh graphs x 3000 random sets for PAPER / Chung-Lu; modes `test` / `compute` / `plot`; raw rows in `data/extended/`; results + supporting checks in `outputs/labelled_outputs/f_vs_match_ratio/`), `shap_f_vs_match_ratio` (same rows, f = signed mean |TreeSHAP| weights of the RF on the 44 centered features; needs `shap`; ~15 min; results in `outputs/labelled_outputs/shap_f_vs_match_ratio/`), `model_seeding` (models trained on random sets used as validators to pick / build seed sets, PAPER + Chung-Lu; DEV graphs `BASE_SEED + 3` for screening 12 validators x 10 candidate pools and 7 search methods, then 8 pre-declared finalists on the 100 `compare_seeding` test graphs; winner: hill climb from highest degree guided by the ridge score, +0.014 / +0.012 over greedy max cascade; stages `dev` / `screen` / `search` / `test` / `test_forest` (forest-only versions) / `report`, several hours in total; results in `outputs/labelled_outputs/model_seeding/`, data in `data/extended/model_seeding_*`), `model_seeding_followup` (why the forest hill climb fails, forest trained on high-degree random sets, replication on 100 fresh graphs `BASE_SEED + 4`: ridge win replicates on PAPER +0.023, not on Chung-Lu +0.001; results in `outputs/labelled_outputs/model_seeding/followup/`), `forest_tuning` (forest settings for forest-guided seed selection, PAPER + Chung-Lu: forests trained on the 20 random + 20 constructed sets per training graph; 85 settings screened offline on the DEV library, 5 forests x 4 strategies live on DEV, finalists fixed by a rule in the code, then 200 fresh graphs per generator `BASE_SEED + 5`; winner T1 = constructed sets + 66 features + `max_features=1.0`; its hill climb from highest degree beats greedy max cascade +0.016 PAPER / +0.008 Chung-Lu and ties the ridge hill climb; results in `outputs/labelled_outputs/forest_tuning/`, data in `data/extended/forest_tuning_*`; later stages: `extra` / `final` (old vs new forest on the same test graphs, compact `final_methods.png`), `overlap_sets` / `overlap` (seed-overlap heatmaps next to the test plot), `sweep` / `sweep_plot` (seed-count line plots, original `plot_results` style)), `sgm_seed_sweep` (graspologic SGM seed count where its mean match ratio is 0.5: PAPER 17, Chung-Lu 34; results in `outputs/labelled_outputs/sgm_seed_sweep/`). Not a module: seed-set feature spread + 20 constructed extreme seed sets per graph (scripts and results in `outputs/labelled_outputs/seed_set_feature_spread/`, ribbons with the constructed sets added in its `combined/`, sets in `data/extended/spread_library_*.pkl`). Diagnostics only, not features. |
| `outputs/labelled_outputs/` | Curated past results (seed-count distributions per generator, IER beta sweep, etc.). Unlabelled `outputs/<timestamp>/` dirs are per-run dumps. |
| `SeedGNN/` | Third-party clone (gitignored), not project code. |

## Features

**Notation:** G1, G2 = the two graphs; S1, S2 = the seed sets in each (S2 = the
true partners of S1). The research question is whether a model can pick better
S1 **without knowing S2**: it may use G1, G2 and S1, never S2 or the true permutation.

Computed in `compute_seed_features` -- **from G1 only for anything
seed-related**, since at selection time only the G1 seed vertices are chosen
(their G2 matches are revealed afterward). Whole-graph stats of G1 and G2 and
their `|G1 - G2|` differences are allowed (both graphs are observed). Seed-set
features: degree stats, neighbor / two-hop stats, clustering, pairwise seed
distances, exposure, distance-to-nearest-seed coverage, coverage entropy,
seed-signature entropy / Jaccard. `num_seeds` is *not* a feature (dropped in
schema v3; datasets use a single seed count). Never add features that use
`optimal_permutation` or seed positions in G2 -- that is leakage.
Traced datasets also carry `extra_*` features (see `extra_features.py`) and
the labels `round1_coverage` / `round1_correct`, which use S2 and the true
permutation: they are labels only, listed in `model.NON_FEATURE_COLUMNS`.
Exception, diagnostics only: `cheat_*` columns (`FeatureEngineering/cheater_features.py`)
deliberately use S2 / the true permutation, to measure what G1-only features miss.
`feature_frame` drops them unless `allow_cheat=True`; never use them for seed selection.

Default RandomForest is regularised (`min_samples_leaf=50`, `max_features="sqrt"`):
sklearn defaults overfit (train R^2 ~0.91 vs CV ~0.24 on PAPER); ranking regret
improved PAPER 0.126 -> 0.118, ER 0.383 -> 0.371. Old results used
`min_samples_leaf=1, max_features=1.0`.

Training seed count per generator = the swept seed count whose mean
match_ratio is closest to 0.5 (keep this rule consistent): ER 9, Chung-Lu 22
(mean 0.511; sweep in labelled_outputs/.../ChungLu/), IER beta_b 10:8, 20:10,
30:13, 40:14, 60:22, 100:50, sparse ER (p=0.01) 50, PAPER (p=0.005, rho=0.6) 12. Old PAPER results used 9 seeds for a different
reason (seed choice explained the most within-graph variance there).

**Old "PAPER" results = Chung-Lu, not the current `gen_PAPER_graphs`.** Results labelled PAPER (incl. the RF
numbers above and `outputs/labelled_outputs/.../PAPER/`) came from
`gen_PAPER_graphs`, replaced by `gen_chung_lu_graphs` in Oct 2026. The old
version had a bug: it rescaled *all* weights whenever max(w)^2 > sum(w) (a
self-pair, never sampled), shrinking ~7% of graphs' degrees for no reason; it
now just clips P_ij at 1. Same RNG draws otherwise, so the other ~93% of graphs
are identical.

## Running

**Use the `ML-Seeding` conda env, not bare `python`.** Bare `python` on PATH is
a standalone 3.13 with pandas 3.x, which violates `requirements.txt`
(`pandas>=2.0,<3.0`) and writes cache pickles the real env (pandas 2.3.3)
cannot read. The env has `lightgbm` 4.7.0 (`requirements.txt`: `>=4.6,<5`;
older 4.x predates scikit-learn 1.6's API). From Bash:

```bash
"/c/Users/chito/anaconda3/envs/ML-Seeding/python.exe" test_seeding.py
```

Edit the settings / `RUN_*` flags in `__main__` first. Caches exist for the
grouped datasets of ER and IER beta_b in {10, 20, 30, 40, 60, 100}
Chung-Lu at 22 seeds (regenerated after the fix), and the new PAPER
(`gen_PAPER_graphs`) at 12 seeds (mean match_ratio 0.520)
(1000 x 20 at the seed counts above); a cache miss means ~20000 matcher runs.
Traced caches (1000 x 20, same rows as the v6 caches): all 9 generators
(ER, IER b10 / b20 / b60 / Chung-Lu added 2026-10-27). Graphs are not stored but
regenerate exactly: `np.random.seed(job["seed"])` then `graph_gen_func()`, with jobs from
`build_grouped_jobs`; S1 is the traced `seeds` column (space-separated). Add-on columns
computed this way live in `data/extended/` (e.g. the PAPER cheater add-on).

## Conventions & gotchas

- Graphs are **dense numpy adjacency matrices**; feature code converts to
  networkx via `nx.from_numpy_array`.
- Seeding funcs / algorithms / generators are passed as **function objects**
  and keyed by `__name__`. Callable classes (`IERGraphs`, `RFHillClimber`) set
  `__name__` explicitly. `IERGraphs` also sets `base_name` + `graph_params` so
  the cache fingerprints its beta values.
- Everything heavy goes through `Experiments.run_parallel`; worker functions
  must be top-level and picklable. ML seeders read the model via
  `get_rf_model()` / `get_worker_model()`, set by the Pool initializer from
  `run_parallel(model=...)`. Models are trained fresh each run and never saved
  to disk -- only feature datasets are cached.
- Reproducibility: `build_jobs` derives a per-job seed from `BASE_SEED`; each
  worker calls `np.random.seed(job["seed"])`. Results don't depend on
  `N_PROCS`, but changing graph counts / seed counts / job order reshuffles
  which seed a trial gets.
- Cache fingerprints come from `grouped_dataset_metadata` (generator + its
  config constants, seeding/algorithm names, seed counts, n_graphs,
  k_seed_sets, BASE_SEED, FEATURE_SCHEMA_VERSION; traced datasets add
  `traced` + EXTRA_FEATURE_VERSION). Changing what goes into it orphans
  existing caches -- avoid unless intended.
- Model inputs = every column not in `model.NON_FEATURE_COLUMNS` (via
  `feature_frame`). Add any new label / bookkeeping column there, or it
  silently becomes a feature.
- `match_ratio = mean(perm == optimal_permutation)`; unmatched vertices
  (`perm[i] == -1`) count as wrong.
- Any train/test split must be **by `graph_id`** (GroupKFold /
  GroupShuffleSplit): rows of one graph share its whole-graph features, so a
  row-level split leaks.

## Rules for working on this project

- Do not modify the percolation algorithm unless explicitly asked.
- Do not modify `utils/SeedingMethods.py` -- its methods are future baselines.
- Do not silently change experimental methodology or evaluation criteria.
- Preserve reproducibility and the ability to reproduce previous results.
- Avoid data leakage between training and test graphs.
- Before implementing a substantial new experiment, explain the proposed
  design and assumptions first.
- Prefer small, isolated changes over broad refactors.
- Do not delete experiment code or results without explicit permission.
- When debugging, diagnose the root cause before making unrelated changes.
