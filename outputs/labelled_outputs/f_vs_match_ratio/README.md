# f(features) vs true match ratio, 3000 random seed sets per graph

**Question.** On a single graph, how well does a score f built from the seed-set
features line up with the true match ratio, across thousands of random seed sets?

**Setup** (`python -m investigations.f_vs_match_ratio compute` then `plot`, 2026-11-03)
- PAPER (12 seeds) and Chung-Lu (22 seeds): 5 fresh graphs each, no filter
  (`base_seed = BASE_SEED + 2`, so neither the cached training graphs nor
  `compare_seeding`'s).
- 3000 `random_seeds` draws per graph, one matcher run each (own RNG seed per set).
- f1 = `extra_cascade_r2_step3`: share of vertices reached after 3 steps of a
  2-neighbour cascade from the seeds in G1. No fitting.
- A = ridge weighted sum of the 44 seed-set features. Weights fit once on the
  1000-graph traced cache (features and match ratio centered within graph, features
  scaled by their training SD, RidgeCV, alpha 31.6 PAPER / 10 Chung-Lu). On a fresh graph
  A = predicted match ratio minus the graph's mean. Weights: `<gen>/ridge_weights.csv`.
- Raw rows (seeds, 44 features, match ratio, f1, A): `data/extended/f_vs_match_ratio_<gen>.pkl`.
- Matcher luck is NOT shown here (one run per set). A pilot on cached graphs put it at
  22% (PAPER) / 29% (Chung-Lu) of within-graph variance; planned as a later extension.

**Files**
- `<gen>/graph_<i>.png`: f1 (left) and A (right) vs true match ratio, 3000 dots.
  Dashed = top-1% cut-off of the score, dotted = graph mean.
- `summary_spearman.png`, `summary.csv`: per-graph Spearman and top-1% mean for both.

**Results**

| | Spearman f1 | Spearman A | top 1% mean f1 | top 1% mean A | graph mean | best of 3000 |
|---|---|---|---|---|---|---|
| PAPER (5-graph mean) | 0.25 | 0.32 | 0.621 | 0.621 | 0.552 | 0.745 |
| Chung-Lu (5-graph mean) | 0.19 | 0.32 | 0.569 | 0.578 | 0.528 | 0.682 |

- A ranks the whole list better than f1 on 7 of 10 graphs (all 5 Chung-Lu, 2 of 5
  PAPER); on PAPER graphs 1, 2, 4 f1 is slightly ahead (by 0.01-0.03).
- At the very top the two pick about equally well: the 30 highest-scoring sets average
  ~0.07 (PAPER) / ~0.04-0.05 (Chung-Lu) above the graph mean, still far from the best set.
- The clouds are wide: Spearman ~0.3 means score explains roughly a tenth of the
  ordering. Consistent with the cache comparison (A Spearman 0.348 / 0.303, f1 0.248 / 0.203).
- Only 5 graphs per generator: an illustration, not evidence. The 1000-graph cache
  comparison is the evidence.
- A is calibrated on the fresh graphs: regressing (match ratio - graph mean) on A gives
  slope 1.04 / 0.98, R^2 0.115 / 0.114. A's SD (0.022) = Spearman-ish correlation x true SD (0.066),
  i.e. ridge shrinks toward 0 because it explains little.

## Supporting checks (code in `code/`, run from the scratchpad; they import
`single_feature_pickers.py` from `../seed_set_feature_spread/code/`)

**Choice of f** (`compare_f.py`, `compare_f.csv`): 1000 cached graphs x 20 sets, 5-fold GroupKFold.

| | PAPER gain | PAPER Spearman | Chung-Lu gain | Chung-Lu Spearman |
|---|---|---|---|---|
| f1 alone | 0.386 | 0.248 | 0.285 | 0.203 |
| A ridge | 0.418 | 0.348 | 0.344 | 0.303 |
| B equal +-1 weights | 0.225 | 0.224 | 0.260 | 0.237 |
| C correlation weights | 0.265 | 0.235 | 0.305 | 0.255 |
| (RF, 66 features) | 0.419 | | 0.341 | |

**Within-graph centering** (`centering_check.py`): ours 0.418 / 0.344 gain; target-only centering
0.417 / 0.345; no centering with 44 seed-set features 0.401 / 0.313 (Spearman -0.026 / -0.020, ~3 SE);
no centering with all 66 features 0.425 / 0.346. Centering is not required, but graph difficulty must be
accounted for somehow; centering does it with the 44 features and gives A its "vs graph mean" meaning.

**Matcher luck pilot** (`luck_pilot.py`): 20 cached graphs x 20 sets rerun twice. Luck SD 0.034 / 0.030
vs between-set SD 0.072 / 0.056 -> 22% / 29% of within-graph variance; run-vs-run correlation 0.79 / 0.74.
Planned extension: rerun ~100 of the 3000 sets per graph and show the luck band on these plots.
