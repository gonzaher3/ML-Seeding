# Forest tuning for forest-guided seed selection (2026-12-01 / 02)

**Question.** Which random forest settings make forest-guided seed selection beat our other strategies
(greedy max cascade above all) on PAPER (12 seeds) and Chung-Lu (22 seeds)? The forest stays the model;
the training data is the user's choice: the 66 features, and the 20 random sets **plus the 20 hand-built
(constructed) sets** of every training graph.

Code: `investigations/forest_tuning.py` (stages `screen`, `search`, `test`, `tws`, `report`).

## Design (three separate sets of graphs, as in `../model_seeding/`)

| Graphs | Used for |
|---|---|
| 1000 training graphs per generator (`BASE_SEED`, the traced caches) | fitting every forest. Rows: 20 random sets + the 20 constructed sets of 2026-11-03 (`data/extended/spread_library_*`), duplicate sets per graph removed (PAPER 34,806 rows, Chung-Lu 33,710). Labels = the existing matcher runs, no new runs. |
| 60 DEV graphs (`BASE_SEED + 3`) | all choices: offline screen on the 556 candidates per graph of the DEV library (one matcher run each), then live strategies |
| 200 fresh test graphs (`BASE_SEED + 5`, never used before) | final comparison, touched once, finalists picked by a rule written in the code before the DEV search results were seen |

Settings varied: training rows (random only / + all constructed / + only the constructed sets better than random on
average), label (centered on the graph's random-set mean / within-graph rank / raw match ratio), features (40 / 66 /
44 seed-set only / 66 with seed-set features relative to the graph's 20 random sets), leaf size (5 / 20 / 50 / 150),
features tried per split (sqrt = 8 / 1/3 / all), monotone constraints, number of trees, forest seed. 85 settings per
generator in the screen.

Strategies that use the forest (all from `../model_seeding/`, unchanged): forest picks among the 16 heuristic sets;
greedy cascade + forest lookahead (at each step the forest chooses among the 4 best cascade candidates by scoring their
greedy completions); hill climb from highest degree (40 single swaps with the top-4k-degree vertices per round, keep
the best if the forest score rises, stop after 4 rounds without improvement); hill climb from greedy max cascade.

Matcher luck: each seed set's matcher runs are seeded by the set itself, so two methods that return the same set get
the same result (exact ties instead of luck noise).

## Step 1. Offline screen (`screen_levers.png`, `screen_<gen>.csv`)

Rank correlation, inside each DEV candidate pool, between the forest's score and the true match ratio (mean over the
60 graphs). Four cumulative steps from the old forest to the tuned one:

| Pool (what a strategy compares) | PAPER old -> tuned | Chung-Lu old -> tuned |
|---|---|---|
| 16 heuristic sets | 0.63 -> 0.71 | 0.01 -> 0.50 |
| 60 tweaks of greedy max cascade | 0.02 -> 0.30 | -0.03 -> 0.10 |
| 140 randomized greedy cascades | 0.03 -> 0.15 | 0.02 -> 0.07 |
| 60 tweaks of highest degree | 0.14 -> 0.32 | 0.01 -> 0.10 |
| 60 random subsets of the top-3k degree | 0.17 -> 0.36 | 0.05 -> 0.11 |
| 100 random sets | 0.30 -> 0.40 | 0.29 -> 0.31 |

What mattered, in order:
1. **Training on the constructed sets as well as the random ones**: the biggest gain near the good sets (tweaks of greedy
   max cascade 0.12 -> 0.28 PAPER, 0.02 -> 0.10 Chung-Lu, on top of 66 features).
2. **66 features instead of 40** (the cascade / witness `extra_*` features).
3. **All features at every split** (`max_features=1.0` instead of sqrt): +0.03 on average, largest on the near-cascade
   pools (randomized greedy cascades PAPER 0.10 -> 0.15). Robust: forest seeds move the scores by <= 0.005.
- No effect: label (centered / rank / raw), only the better constructed sets, leaf size 20-150, 1000 vs 300 trees.
- Hurt: monotone constraints (-0.02), leaf size 5.

## Step 2. DEV search (`dev_search_heatmap.png`, `search_s1_<gen>.csv`)

5 forests (old; 66 features + constructed sets with default trees = "plain"; three tuned: T1 = plain + all features per
split, T2 = T1 with features relative to the graph's random sets, T3 = raw label, leaf 20, 1/3 of features) x 4
strategies, 60 DEV graphs, 2 matcher runs per set. Difference to greedy max cascade:

- Training with the constructed sets turns every strategy from worse into equal or better. Old forest: -0.043 to +0.003;
  new forests: -0.008 to +0.017.
- PAPER: hill climb from highest degree +0.015 to +0.017 (T1, plain), lookahead +0.015 (T1). Chung-Lu: all ties
  (-0.008 to +0.006).
- Finalist rule (fixed beforehand): best tuned forest = highest mean over the 4 strategies and both generators:
  T1 +0.0066, T3 +0.0030, T2 +0.0024 -> **T1**, all 4 strategies; plus "plain" with its best DEV strategy (lookahead).

## Step 3. Final test on 200 fresh graphs (`test_methods.png`, `test_summary.csv`)

Finalists (by the rule): T1 with all 4 strategies, plain forest + lookahead, and the derived arbiter (T1 picks one
set among greedy max cascade and its 4 outputs). Baselines in the same run, on the same graphs. 3 matcher runs per set
(averaged); random sets 1 run each. Mean match ratio; paired difference to greedy max cascade (95% CI):

| Method | PAPER | vs greedy cascade | Chung-Lu | vs greedy cascade |
|---|---|---|---|---|
| **Hill climb from highest degree (tuned forest T1)** | **0.677** | **+0.016 ± 0.008** | 0.602 | +0.008 ± 0.006 |
| Greedy cascade + tuned forest lookahead | 0.669 | +0.007 ± 0.007 | 0.605 | +0.011 ± 0.005 |
| Hill climb from greedy max cascade (tuned forest) | 0.666 | +0.005 ± 0.006 | 0.605 | +0.011 ± 0.005 |
| Tuned forest picks among cascade + its 4 outputs | 0.670 | +0.008 ± 0.007 | 0.604 | +0.010 ± 0.005 |
| Tuned forest picks among 16 heuristic sets | 0.661 | +0.000 ± 0.007 | 0.603 | +0.009 ± 0.005 |
| Greedy cascade + forest lookahead (default trees) | 0.670 | +0.008 ± 0.008 | 0.599 | +0.005 ± 0.006 |
| Hill climb from highest degree (ridge, reference) | 0.677 | +0.016 ± 0.008 | 0.602 | +0.008 ± 0.006 |
| Greedy cascade + old forest lookahead | 0.655 | -0.006 ± 0.009 | 0.603 | +0.009 ± 0.006 |
| **Greedy max cascade (the bar)** | 0.661 | | 0.594 | |
| Highest degree, no two seeds adjacent | 0.648 | -0.013 ± 0.008 | 0.600 | +0.006 ± 0.006 |
| Highest degree | 0.585 | -0.076 ± 0.009 | 0.570 | -0.024 ± 0.006 |
| Highest betweenness | 0.575 | -0.086 ± 0.009 | 0.560 | -0.034 ± 0.006 |
| Old forest picks best of 20 random (current use) | 0.564 | -0.097 ± 0.011 | 0.541 | -0.053 ± 0.008 |
| Random set (average of 20) | 0.516 | -0.145 ± 0.007 | 0.513 | -0.081 ± 0.005 |

Pooled over both generators (400 graphs, vs greedy max cascade): tuned-forest hill climb from highest degree
+0.012 ± 0.005, ridge hill climb +0.012 ± 0.005, tuned lookahead +0.009 ± 0.005, old forest lookahead +0.001 ± 0.005.

Other paired differences (PAPER / Chung-Lu):
- tuned-forest hill climb minus ridge hill climb: +0.000 ± 0.007 / -0.000 ± 0.005 (a tie; different sets, sharing
  5.9 of 12 seeds on PAPER), minus highest degree +0.092 / +0.032, minus the current use +0.113 / +0.061.
- tuned lookahead minus old forest lookahead: +0.014 ± 0.008 / +0.001 ± 0.005; minus default-trees lookahead
  -0.001 ± 0.006 / +0.006 ± 0.005.
- The arbiter mostly picks the lookahead or hill-climb-from-cascade output, not the hill climb from highest degree,
  so it is no better than the single best strategy: the forest cannot tell which of its own good sets is best.

## Step 4. Would more training sets near the good sets help? (`train_where_you_search_dev.csv`)

Offline, no matcher runs. T1 retrained with the training graphs **plus** the DEV library of 48 other DEV graphs
(26,700 extra sets, mostly near greedy cascade or near highest degree), scored on the 12 held-out DEV graphs
(5-fold over the 60 DEV graphs). Rank correlation inside each pool, T1 -> T1 + extra sets:

| Pool | PAPER | Chung-Lu |
|---|---|---|
| 140 randomized greedy cascades | 0.154 -> 0.171 | 0.075 -> 0.079 |
| 60 tweaks of greedy max cascade | 0.297 -> 0.315 | 0.101 -> 0.091 |
| 60 tweaks of highest degree | 0.317 -> 0.334 | 0.097 -> 0.126 |
| 60 random subsets of the top-3k degree | 0.357 -> 0.384 | 0.108 -> 0.171 |
| 16 heuristic sets | 0.709 -> 0.708 | 0.497 -> 0.491 |

Small gains, mostly among high-degree sets; among near-cascade sets almost none, and the pick from the cascade
neighbourhood does not improve. More training sets of this kind are not a big lever: near the top, the features
(and matcher luck) limit what the forest can tell apart.

## Conclusions

1. **Best forest strategy: hill climb from highest degree, guided by the tuned forest (T1).** It beats greedy max
   cascade on both generators (PAPER +0.016 ± 0.008, Chung-Lu +0.008 ± 0.006; pooled +0.012 ± 0.005) and ties the
   ridge hill climb exactly. The forest no longer trails the ridge.
2. **The training data made the difference, not the tree settings.** Trained on random sets only, the same forest hill
   climb lost to greedy max cascade by 0.03-0.04 (earlier tests; DEV -0.036 / -0.025 here). Adding the 20 constructed
   sets per training graph turns it into a win: the forest now knows what highest-degree and max-cascade sets score, so
   the climb no longer drifts back toward random-looking sets. The 66 features and `max_features=1.0` improve the
   ranking further (screen), but in live use they add little (tuned minus default-trees lookahead: -0.001 PAPER,
   +0.006 Chung-Lu).
3. **The tuned forest beats the forest's current use by a lot** (+0.113 PAPER, +0.061 Chung-Lu over "pick the best of
   20 random sets") and beats highest degree and betweenness clearly on both generators.
4. **Limits:** among sets that are already good, the forest is still nearly blind (rank correlation <= 0.17 among
   randomized greedy cascades, even with 27k extra near-top training sets), so it cannot pick the best of its own
   outputs. On Chung-Lu several methods (including the old forest lookahead +0.009 and "highest degree, no two seeds
   adjacent" +0.006) beat greedy max cascade by similar amounts on these 200 graphs, while on the previous fresh graphs
   (`BASE_SEED + 4`) they tied it: read Chung-Lu as "the tuned forest's strategies are among the best", not a
   standalone win.

## Caveats

- Effects are small in absolute terms: +0.016 match ratio = about 6 more correct vertices out of 400.
- 6 forest rows per generator on the test (5 finalists + the derived arbiter). A Bonferroni correction for 6
  comparisons needs about 2.6 SE: the hill climb passes easily on PAPER (4.2 SE) and pooled (4.9 SE), only just on
  Chung-Lu (2.6 SE); the Chung-Lu lookahead / hill climb from cascade pass (3.8 / 4.6 SE).
- The constructed sets give the forest one cascade-type set per training graph; it still barely separates sets that
  are all good (rank correlation <= 0.15 among randomized greedy cascades).
- One seed count per generator (PAPER 12, Chung-Lu 22), K = 20 random sets for the current method.

## Files

| File | What |
|---|---|
| `test_methods.png`, `test_summary.csv` | Headline: all methods on the 200 fresh graphs per generator (diffs vs greedy max cascade, highest degree, ridge hill climb, current use, old forest lookahead) |
| `screen_levers.png` / `.csv` | What made the forest better (rank correlation per DEV pool, 4 cumulative steps) |
| `screen_<gen>.csv` | All 85 screened settings per generator (rank correlation and pick-vs-cascade per pool) |
| `dev_search_heatmap.png` / `.csv`, `search_s1_<gen>.csv` | DEV search: 5 forests x 4 strategies (+ arbiter) |
| `finalists.json` | Finalists as chosen by the pre-declared rule |
| `train_where_you_search_dev.csv` | Step 4 diagnostic |
| `data/extended/forest_tuning_*.pkl` (gitignored) | training frames, DEV search and test runs (seeds, features, scores, match ratios) |

Reproduce (repo root, ML-Seeding env; set `OMP_NUM_THREADS=1`, `MODEL_SEEDING_PROCS=14`):
`python -m investigations.forest_tuning screen a | screen b_mono | screen b | screen c`, then `search s1`, `test`,
`tws`, `report`. Timings on this machine (16 logical cores): screen ~35 min in total, DEV search 17 / 25 min,
test 25 / 34 min (PAPER / Chung-Lu); tws ~10 min.

## Step 5. Old techniques, old vs new forest (`final_methods.png`, `old_vs_new_forest.png`)

Added after the test, on the same 200 test graphs. Nothing here was used to choose anything. Stage `extra` runs the
missing combinations: the old forest (RF-40) picks among the heuristic sets and hill climbs from highest degree; the
new forest (T1) picks the best of the 20 random sets. Stage `final` draws the compact headline figure: 4 heuristics plus
the 4 old forest techniques with T1. It also draws the old-vs-new figure.

Paired gain of T1 over RF-40 on the same technique (PAPER / Chung-Lu):
- pick best of 20 random: +0.011 ± 0.009 / +0.001 ± 0.006
- pick among 16 heuristics: +0.011 ± 0.008 / +0.031 ± 0.006
- lookahead: +0.014 ± 0.008 / +0.001 ± 0.005
- hill climb from highest degree: +0.051 ± 0.009 / +0.027 ± 0.006

Data: `data/extended/forest_tuning_test_extra_<gen>.pkl`; numbers in `old_vs_new_forest.csv`.
