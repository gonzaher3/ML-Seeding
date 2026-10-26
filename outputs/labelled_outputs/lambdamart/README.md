# LambdaMART vs regression for ranking seed sets (2026-10-26)

Script: `python -m investigations.lambdamart`. Data: the 9 v6 caches
(40 features) plus the 4 traced caches (66 features; same graphs as 4 of the 9,
so reported separately). Each has 1000 graphs x 20 random seed sets. 5-fold
GroupKFold by graph (same folds as `cross_validate_ranking`). No matcher runs.
Plan and review: fixed before running; the comparisons, headline config and
decision rule below were declared in advance.

**Gain captured** = 1 − Σ regret / Σ random-pick regret over all graphs.
**Paired Δgain** (A − B) = −mean per-graph Δregret / mean random-pick regret.

## Models (headline config: num_leaves 7, min_child_samples 100, 500 trees, lr 0.05, truncation 20)

| Name | What it is |
|---|---|
| RF | current default RF, centered label |
| LGBM regressor | LightGBM regression, centered label |
| rank control | LightGBM regression on within-graph rank (0–19) |
| LambdaMART-gain | lambdarank, grade = match_ratio (NDCG gain = match_ratio) |
| LambdaMART-rank | lambdarank, grade = within-graph rank, linear gain |

## 1. Decision: does the ranking loss help? **No.**

Primary test (pre-declared): LambdaMART-gain − LGBM regressor, pooled over
the 9 graph types: **Δgain = −0.000 ± 0.013 (2 SE)**. The rule was "helps if
Δ > 2 SE", so it does not help. Plot: `pooled_effect.png`.

| Comparison (9 types, 40 features) | Pooled Δgain | 2 SE |
|---|---|---|
| ranking loss: LambdaMART-gain − LGBM reg | −0.000 | 0.013 |
| top focus: truncation 3 − 20 | +0.003 | 0.013 |
| total: LambdaMART-gain − RF | −0.015 | 0.014 |
| boosting: LGBM reg − RF | −0.015 | 0.014 |
| rank loss: LambdaMART-rank − rank control | +0.006 | 0.013 |

66 features (4 types, descriptive): ranking loss −0.010 ± 0.018, truncation 3 − 20 +0.019 ± 0.017,
total vs RF −0.025 ± 0.019.

**Training randomness is as large as the SE.** Refitting the primary pair with
random_state 1 and 2 instead of 42 gives pooled Δ = −0.018 and −0.014 (vs −0.000).
The SE covers only which graphs were sampled; a seed change alone moves the pooled
result by up to 0.018 (~2.7 SE) and single datasets by up to 0.07 (IER b60: −0.012 / −0.058 / +0.012).
So no difference in this table below ~0.02 should be read as real.
The two models pick a different seed set on ~35% of graphs.

## 2. Gain captured per dataset, headline config (`gain_by_dataset.png`)

| Graph | RF | LGBM reg | rank control | LambdaMART-rank | LambdaMART-gain | trunc 3 (gain) |
|---|---|---|---|---|---|---|
| IER b10 | 0.163 | 0.119 | 0.118 | 0.134 | 0.133 | 0.169 |
| ER | 0.301 | 0.293 | 0.298 | 0.313 | 0.302 | 0.309 |
| IER b20 | 0.346 | 0.359 | 0.348 | 0.356 | 0.357 | 0.339 |
| IER b30 | 0.186 | 0.140 | 0.127 | 0.151 | 0.143 | 0.153 |
| IER b40 | 0.156 | 0.130 | 0.121 | 0.137 | 0.130 | 0.125 |
| IER b60 | 0.360 | 0.330 | 0.299 | 0.309 | 0.318 | 0.320 |
| IER b100 | 0.330 | 0.323 | 0.334 | 0.331 | 0.319 | 0.327 |
| PAPER | 0.324 | 0.327 | 0.332 | 0.318 | 0.330 | 0.320 |
| Chung-Lu | 0.313 | 0.323 | 0.330 | 0.313 | 0.309 | 0.307 |
| *66 features* | | | | | | |
| IER b30 | 0.167 | 0.135 | 0.144 | 0.146 | 0.128 | 0.170 |
| IER b40 | 0.174 | 0.155 | 0.172 | 0.148 | 0.153 | 0.164 |
| IER b100 | 0.363 | 0.334 | 0.338 | 0.332 | 0.328 | 0.342 |
| PAPER | 0.413 | 0.433 | 0.433 | 0.411 | 0.409 | 0.418 |

RF numbers reproduce `rf_hyperparam_sweep/ranking_baseline.csv` and
`outputs/2026-10-21_00-51-47/round1_label_results.csv` exactly (e.g. IER b30 0.1860, PAPER 66-feature 0.413).
Within-graph Spearman barely moves either: every model is within ~0.02 of the RF on every dataset
(`results_grid.csv`, column `wg_spearman`).
Top-1 footnote: the best set is tied in 33% of IER b10 and 15% of ER graphs
(`tied_best.csv`); argmax credits only the first, which affects top-1 but not regret.

## 3. Grid sweep (descriptive; best-of-N is inflated) (`grid_sweep.png`)

Mean gain over the 9 datasets (40 features):

| Model | min_child 20, 150 trees | 20, 500 | 100, 150 | 100, 500 (headline) |
|---|---|---|---|---|
| LGBM regressor | 0.278 | 0.269 | 0.284 | 0.260 |
| LambdaMART-gain, trunc 20 | 0.271 | 0.257 | 0.272 | 0.260 |
| LambdaMART-gain, trunc 3 | 0.268 | 0.263 | 0.275 | 0.263 |
| LambdaMART-rank, trunc 20 | 0.273 | 0.264 | 0.274 | 0.263 |
| LambdaMART-rank, trunc 3 | 0.274 | 0.263 | 0.267 | 0.265 |

RF (default) = 0.275; best of 8 RF configs in `rf_sweep.csv` = 0.278.

- **150 trees beat 500 in every row**: the pre-declared headline (500 trees)
  was a slightly overfit choice, which explains most of the "boosting − RF = −0.015" gap.
  At 150 trees the boosted models tie the RF (0.27–0.28).
- Every model family, tuned or not, lands in the same 0.26–0.28 band. Same conclusion as the RF sweep:
  the model and loss are not the bottleneck; the features are.

## Takeaway

Changing the loss from regression to ranking does not change which seed sets get picked
for the better. This is plausible in hindsight: the centered label already removes
between-graph differences, so both losses learn the same within-graph signal from the
same features, and that signal is weak (within-graph Spearman ≤ 0.31).
