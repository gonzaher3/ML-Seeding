# CLAUDE.md

## What this project is

A research codebase (UMD Math REU) on **seed selection for seeded graph matching**.

Given two correlated, noisy versions of the same graph and a small set of known
vertex correspondences ("seeds"), a matching algorithm tries to recover the rest
of the correspondence. The question this project studies: **which seeds should we
pick so the matcher recovers the most of the graph?**

**The focus is using Machine Learning to predict successful seed sets.** A Random
Forest regressor is trained to map *features of a seed set* → *expected match
ratio*, and that predictor is then used to select or greedily grow seed sets that
are predicted to match well. The hand-crafted seeding heuristics and the
seed-quality metrics exist mainly as baselines / feature inspiration for the ML
approach.

## Core pipeline

Every experiment is a loop over trials, each trial:

1. **Generate a correlated graph pair** — `utils/Graphs.py`
   `gen_ER_graphs`, `gen_SBM_graphs`, `gen_correlated_powerlaw_graphs`,
   `gen_PAPER_graphs`. Each returns `(G1, G2_shuffled, optimal_permutation)`.
   `G2` is a correlated copy of `G1` permuted by a random shuffle;
   `optimal_permutation[i]` is the true match in `G2` for vertex `i` in `G1`.
   Graphs are ~600 nodes; parameters in `config.py`.

2. **Pick seeds** — `utils/SeedingMethods.py`
   Signature: `seeding_func(G1, G2, n_seeds, optimal_permutation) -> (seeds_G1, seeds_G2)`.
   Seeds are always *correct* pairs (`seeds_G2 = optimal_permutation[seeds_G1]`);
   the strategy only chooses *which* `G1` vertices to use.

3. **Run a matching algorithm** — `algorithm(G1, G2, partial_match) -> perm`
   - `graph_match_percolation` (`ExpandWhenStuck.py`) — custom percolation matcher
     (mark candidate pairs by matched-neighbor support, greedily commit pairs with
     support >= `r=2`, propagate, relax threshold when stuck). Primary algorithm.
   - `graspologic_algorithm` (`test_seeding.py`) — wraps `graspologic.match.graph_match`
     (Frank-Wolfe / FAQ solver).

4. **Score** — `match_ratio = mean(predicted_perm == optimal_permutation)`.

## The ML approach (the point of the project)

- **Feature extraction** — `FeatureEngineering/data.py :: compute_seed_features`
  Describes a candidate seed set with, computed **inside `G1` only**, degree
  stats, neighbor / two-hop stats, clustering, pairwise seed distances, and
  graph exposure; plus whole-graph structural stats of `G1` and `G2` and their
  `G1`-vs-`G2` differences. `num_seeds` is added as a feature. Nothing depends
  on where the seeds land in `G2` — at selection time only the `G1` seed
  vertices are known (the `G2` matches are revealed afterward).

- **Dataset generation** — `FeatureEngineering/data.py :: generate_feature_dataset`
  Runs many trials in parallel; one row per trial = feature vector + `match_ratio`
  target.

- **Model** — `FeatureEngineering/model.py` is the estimator-agnostic engine:
  `train_model(df, estimator=None)` and `cross_validate_model(df, estimator=None)`
  take any sklearn regressor / Pipeline; `estimator=None` falls back to a default
  RandomForest. `train_model` reports R^2 / MSE / RMSE / MAE + a feature-importance
  Series (native for trees, permutation importance otherwise). `predict_seed_score(
  model, G1_nx, G2_nx, seeds_G1)` recomputes features for a candidate seed set and
  returns predicted match ratio — works with whatever estimator was trained.
  Concrete models live under `FeatureEngineering/models/` — one module each,
  exposing a `make_*` builder (`RandomForest.make_random_forest`,
  `HistGradientBoosting.make_hist_gradient_boosting`, `Ridge.make_ridge` and
  `KNN.make_knn` — both scaled) plus any model-specific analysis
  (`KNN.knn_k_sweep` sweeps neighbour count vs CV R^2 / RMSE). Add a new model as
  a sibling module.

- **ML-driven seeders** — `utils/SeedingMethods.py`
  - `rf_random_seeds` — sample N random seed sets, keep the one the RF scores best.
  - `rf_greedy_seeds` — build the seed set one vertex at a time, each step adding
    the candidate the RF predicts is best.
  - `RFHillClimber` — start from `highest_degree_seeds`, repeatedly swap one seed
    if the RF predicts an improvement.
  `rf_random_seeds` / `rf_greedy_seeds` read the model via `get_rf_model()`, which
  returns whatever model was broadcast to this process (see "Parallelism").
  `RFHillClimber` carries its own. **Nothing is loaded from or written to disk.**

- **No persisted model artifacts.** The model is trained fresh each run in
  `test_seeding.py` (from the cached feature dataset), kept in memory, and passed
  to `compare_seeding(model=...)`.

## Baselines & analysis

- **Heuristic seeders** — `utils/SeedingMethods.py`: `random_seeds`,
  `highest_degree_seeds`, `betweenness_seeds`, `triangle_degree_ratio_seeds`,
  `neighbor_degree_seeds`, `jaccard_cluster_seeds`, `spectral_unique_seeds`,
  `blocked_random_seeds`, `blocked_highest_degree_seeds` (SBM-aware).
- **Seed-quality metrics** — `utils/SeedQuality.py`: neighborhood coverage,
  multi-seed exposure, initial mark potential, seed dispersion, second-hop
  coverage, internal edges, distance-to-hubs. Used to test whether a single
  hand-crafted metric predicts match success (`seed_quality_experiment`).

## Key files

| File | Role |
|---|---|
| `test_seeding.py` | Top-level driver. `__main__` = build/load the cached grouped dataset (`N_GRAPHS` x `K_SEED_SETS`, `build_grouped_training_dataset`) -> `cross_validate_model` -> `train_model` -> `run_grouped_ranking_experiment` (graph-level 5-fold ranking CV, `RUN_RANKING_EVAL`) -> optional `compare_seeding([random_seeds, rf_random_seeds], model=model)` + plot (`RUN_SEEDING_COMPARISON`). `TASK` picks regression vs classification; `ESTIMATOR` picks the model type. Also defines `compare_seeding`, `compare_algorithms`, `*_sequential` variants (all take `model=`), `seed_quality_experiment`. |
| `FeatureEngineering/ranking_eval.py` | Within-graph ranking metrics (top1 accuracy, regret vs random pick): `cross_validate_ranking` (used by `__main__`), plus `evaluate_ranking` / `evaluate_pretrained`. Always splits by `graph_id`. |
| `Experiments.py` | `build_jobs` (cartesian product of graph gen x seeding x seed count x algorithm x trials; stamps each job with an `index` and a deterministic `seed`) + `run_parallel` (the one shared `Pool(N_PROCS)` driver; tasks return `(index, result)`; a `Pool` initializer broadcasts the model to every worker once) + `run_experiments` (groups scores by name). `set_shared_model` / `get_worker_model` hold one model per process. |
| `config.py` | All constants: graph sizes, edge probs, correlations `rho`, `TRIALS_PER_SEED_NUMBER = 25`, `SEED_COUNTS = [3..15]`, `N_PROCS = min(8, os.cpu_count())`, `BASE_SEED = 1234`. |
| `utils/Graphs.py` | Correlated graph-pair generators. |
| `utils/SeedingMethods.py` | Heuristic + ML seed selectors. |
| `ExpandWhenStuck.py` | `graph_match_percolation` matcher. |
| `FeatureEngineering/data.py` | Feature extraction + dataset generation. |
| `FeatureEngineering/dataset_cache.py` | Disk cache for the training dataset (`build_training_dataset`, `load_training_dataset`); one fingerprinted `.pkl` per graph generator under `data/feature_cache/`. |
| `FeatureEngineering/model.py` | Estimator-agnostic training / cross-validation (`train_model`, `cross_validate_model`, `compute_feature_importance`) + `predict_seed_score`. |
| `FeatureEngineering/models/` | One module per concrete model — `RandomForest.py` (`make_random_forest`), `HistGradientBoosting.py` (`make_hist_gradient_boosting`), `Ridge.py` (`make_ridge`), `KNN.py` (`make_knn`, `knn_k_sweep`). |
| `utils/SeedQuality.py` | Seed-quality metrics. |
| `utils/Plotting.py` | `plot_results` (mean +/- 95% CI vs seed count), `format_for_plotting`, histograms. |

## Running

```bash
pip install -r requirements.txt        # needs numpy, scikit-learn, networkx, graspologic, pandas, matplotlib, scipy, joblib
python test_seeding.py                 # edit the __main__ block first to select an experiment
```

Runs trials across `Pool(N_PROCS)`. The model is trained in-memory in
`__main__` and broadcast to the workers; only the feature dataset is cached
(`data/feature_cache/`), never the model. Heavy run: on a cache miss (e.g.
after a `FEATURE_SCHEMA_VERSION` bump) the grouped dataset is regenerated --
1000 graphs x 20 seed sets = 20000 percolation-matcher runs.

**Use the `ML-Seeding` conda environment, not the bare `python` on PATH.** This
machine has multiple Pythons; the bare `python`/`python.exe` on PATH resolves to
a standalone Python 3.13 with pandas 3.0.x, which violates this repo's pin
(`pandas>=2.0,<3.0`, `requirements.txt`) and writes cache pickles the project's
actual environment (conda env `ML-Seeding`, pandas 2.3.3, at
`C:\Users\chito\anaconda3\envs\ML-Seeding`) cannot read back
(`NotImplementedError` unpickling the DataFrame's column index -- pandas 3.0
changed the default string dtype). Always invoke scripts that touch
`data/feature_cache/` with that env's interpreter explicitly, e.g.
`"/c/Users/chito/anaconda3/envs/ML-Seeding/python.exe" test_seeding.py` from
Bash, or activate the env first.

## Conventions & gotchas

- Seeding funcs and algorithms are passed as **function objects**; results are
  keyed by `func.__name__`. Callable classes (e.g. `RFHillClimber`) set
  `__name__` explicitly so plotting/grouping works.
- Graphs are passed around as **dense numpy adjacency matrices**; feature code and
  some seeders convert to `networkx` via `nx.from_numpy_array`.
- Multiprocessing is used everywhere heavy — keep worker functions top-level and
  picklable. Everything runs through `Experiments.run_parallel`. The RF model is
  passed as `run_parallel(model=...)` and handed to each worker once by the
  `Pool` initializer (`Experiments.WORKER_MODEL`); seeding methods read it with
  `get_worker_model()`. For the non-parallel `*_sequential` paths, `model=` is
  applied via `set_shared_model()` in the main process.
- Reproducible sweeps: `build_jobs` derives an independent per-job seed from
  `config.BASE_SEED`, and each worker calls `np.random.seed(job["seed"])` before
  the trial. A sweep gives identical results regardless of `N_PROCS` or pool
  scheduling. Changing `n_trials` / seed counts / job order reshuffles which seed
  a given trial gets.
- `match_ratio` counts vertices the matcher left unmatched (`perm[i] == -1`) as
  wrong, so it is a strict recovery fraction.

## Rules for working on this project

- The primary research question is seed selection for the percolation
  graph-matching algorithm.
- Do not modify the percolation algorithm itself unless explicitly asked.
- Do not silently change experimental methodology or evaluation criteria.
- Preserve reproducibility when adding experiments.
- Before implementing a substantial new experiment, explain the proposed
  experimental design and assumptions.
- Avoid data leakage between training and test graphs.
- When modifying an existing experiment, preserve the ability to reproduce
  previous results unless explicitly asked otherwise.
- Prefer small, isolated changes over broad refactors.
- Do not delete existing experiment code or results without explicit
  permission.
- When debugging, diagnose the root cause before making unrelated changes.
