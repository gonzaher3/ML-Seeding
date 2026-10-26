# RandomForest ranking accuracy and hyperparameter sweep (2026-10-20)

Script: `python -m investigations.rf_hyperparam_sweep`. Data: the 9 cached
feature datasets on schema v6 (1000 graphs x 20 random seed sets each, seed
count = the training count from CLAUDE.md). 5-fold cross-validation split by
graph. No new matcher runs.

**Gain captured** = 1 - (model regret / random-pick regret): the fraction of the
gap between picking a random seed set and picking the best of the 20 that the
model's pick closes (0 = no better than random, 1 = always the best).

## 1. Baseline (default RF: min_samples_leaf=50, max_features="sqrt")

| Graph (seeds) | Mean degree | Gain captured | Within-graph Spearman | Top-1 (chance 0.05) | Test R^2 raw label | Test R^2 centered label |
|---|---|---|---|---|---|---|
| IER b10 (8)   | ~36 | 0.16 | 0.09 | 0.06 | 0.01 | 0.01 |
| ER (9)        | ~24 | 0.30 | 0.22 | 0.08 | 0.05 | 0.04 |
| IER b20 (10)  | ~19 | 0.35 | 0.22 | 0.11 | 0.05 | 0.04 |
| IER b30 (13)  | ~13 | 0.19 | 0.14 | 0.07 | 0.02 | 0.02 |
| IER b40 (14)  | ~10 | 0.16 | 0.13 | 0.08 | 0.02 | 0.02 |
| IER b60 (22)  | ~6.5| 0.36 | 0.28 | 0.08 | 0.13 | 0.09 |
| IER b100 (50) | ~4  | 0.33 | 0.31 | 0.12 | 0.25 | 0.10 |
| PAPER (12)    | ~4  | 0.32 | 0.28 | 0.14 | 0.17 | 0.08 |
| Chung-Lu (22) | -   | 0.31 | 0.28 | 0.12 | 0.27 | 0.08 |

(Gain / Spearman / top-1 shown for the centered label; the raw label gives
nearly the same ranking, as expected, since ranking only uses within-graph order.)

- The model always beats random but closes only 16-36% of the gap. Weakest: IER b10, b30, b40.
- Raw-label R^2 is inflated by predicting each graph's mean (graph difficulty),
  which doesn't help pick seeds within a graph. For seed selection, use the
  centered R^2: at most ~0.10.
- Low R^2 and decent gain can coexist (ER, b20): on all-or-nothing graphs a
  small shift in success odds is enough to pick a better set.

## 2. Tree structure (default RF, 200 trees, fit on all 20,000 rows, centered label)

- ~193 leaves per tree and median 61 rows per leaf on **every** dataset. This
  is set by min_samples_leaf=50 (≈12,600 distinct bootstrap rows / ~65), not by the data.
- 0% pure leaves (impossible with >= 50 rows of a continuous label).
- Leaves barely narrow the label: within-leaf SD vs overall SD = ER 0.40 vs
  0.42, IER b10 0.41 vs 0.43, IER b100 0.038 vs 0.042.
- Depth 15-19 mean, 21-32 max, so trees are lopsided (long chains).

## 3. Hyperparameter sweep (centered label)

Mean over the 9 datasets:

| min_samples_leaf / max_features | Gain captured | Test R^2 (mean) | Train R^2 | Pure leaves | Mean depth |
|---|---|---|---|---|---|
| 1 / 1.0 (fully overfit) | 0.237 | 0.044 | 0.87 | 100% | 41 |
| 1 / sqrt                | 0.245 | 0.048 | 0.87 | 100% | 41 |
| 10 / 1.0                | 0.251 | 0.050 | 0.48 | 0%   | 26 |
| 10 / sqrt               | 0.260 | 0.053 | 0.38 | 0%   | 26 |
| 50 / 1.0                | 0.271 | 0.055 | 0.17 | 0%   | 16 |
| **50 / sqrt (current)** | 0.276 | 0.053 | 0.13 | 0%   | 16 |
| 200 / 1.0               | 0.277 | 0.053 | 0.08 | 0%   | 9  |
| 200 / sqrt              | 0.278 | 0.050 | 0.07 | 0%   | 9  |

Test R^2 per dataset:

| Graph | 1/1.0 | 1/sqrt | 10/1.0 | 10/sqrt | 50/1.0 | 50/sqrt | 200/1.0 | 200/sqrt |
|---|---|---|---|---|---|---|---|---|
| ER       | 0.024 | 0.031 | 0.030 | 0.036 | 0.038 | 0.039 | 0.040 | 0.039 |
| IER b10  | -0.003 | -0.001 | 0.002 | 0.005 | 0.007 | 0.008 | 0.008 | 0.008 |
| IER b20  | 0.033 | 0.037 | 0.039 | 0.043 | 0.043 | 0.044 | 0.045 | 0.043 |
| IER b30  | 0.002 | 0.007 | 0.006 | 0.012 | 0.013 | 0.015 | 0.016 | 0.017 |
| IER b40  | 0.005 | 0.007 | 0.011 | 0.013 | 0.015 | 0.016 | 0.016 | 0.016 |
| IER b60  | 0.081 | 0.085 | 0.088 | 0.090 | 0.091 | 0.091 | 0.090 | 0.085 |
| IER b100 | 0.097 | 0.102 | 0.103 | 0.104 | 0.107 | 0.101 | 0.102 | 0.092 |
| PAPER    | 0.086 | 0.083 | 0.091 | 0.089 | 0.092 | 0.084 | 0.083 | 0.071 |
| Chung-Lu | 0.073 | 0.079 | 0.081 | 0.085 | 0.085 | 0.083 | 0.081 | 0.076 |

Gain captured per dataset:

| Graph | 1/1.0 | 1/sqrt | 10/1.0 | 10/sqrt | 50/1.0 | 50/sqrt | 200/1.0 | 200/sqrt |
|---|---|---|---|---|---|---|---|---|
| ER       | 0.261 | 0.257 | 0.295 | 0.285 | 0.298 | 0.301 | 0.296 | 0.326 |
| IER b10  | 0.158 | 0.090 | 0.101 | 0.150 | 0.139 | 0.163 | 0.194 | 0.184 |
| IER b20  | 0.300 | 0.319 | 0.340 | 0.352 | 0.350 | 0.346 | 0.381 | 0.354 |
| IER b30  | 0.084 | 0.146 | 0.107 | 0.145 | 0.176 | 0.187 | 0.167 | 0.173 |
| IER b40  | 0.135 | 0.131 | 0.150 | 0.118 | 0.171 | 0.155 | 0.174 | 0.163 |
| IER b60  | 0.279 | 0.320 | 0.329 | 0.329 | 0.328 | 0.360 | 0.338 | 0.353 |
| IER b100 | 0.299 | 0.297 | 0.325 | 0.322 | 0.330 | 0.330 | 0.341 | 0.317 |
| PAPER    | 0.321 | 0.327 | 0.317 | 0.318 | 0.330 | 0.324 | 0.311 | 0.309 |
| Chung-Lu | 0.294 | 0.318 | 0.296 | 0.318 | 0.316 | 0.313 | 0.292 | 0.321 |

- Train R^2 swings 0.07 -> 0.87 while test R^2 barely moves: the extra fit is memorised noise.
- Fully overfit trees (pure leaves) are worst on average (0.237) and hurt most on
  weak datasets (IER b30 0.19 -> 0.08); on PAPER / Chung-Lu they barely matter
  (averaging 200 trees washes out the noise).
- Train R^2 is 0.87, not 1.0, despite pure leaves: each tree sees only ~63% of
  rows (bootstrap), so every training row is new to ~1/3 of the trees.
- Best per-dataset setting beats the current one by at most 0.035 (IER b20),
  within fold-to-fold noise (gain SD across folds ~0.04) and inflated by
  picking the best of 8. **Hyperparameters are not the bottleneck; the features are.**
