# Model-guided seed selection (2026-11-12)

**Question.** The current way of using the model (score 20 random seed sets, keep the best) loses to
simple heuristics such as highest degree (`outputs/labelled_outputs/seeding_comparison/`). Can the
same kind of model, used as a *validator* (a score for any candidate seed set), pick or build seed
sets that match or beat the best heuristics on our generator settings?
PAPER (12 seeds) and Chung-Lu (22 seeds).

Code: `investigations/model_seeding.py` (stages `dev`, `screen`, `search`, `test`, `report`).

## Design

**Models stay as they are.** Every validator is trained only on the cached random seed sets
(1000 graphs x 20 sets, centered label), exactly like the comparison model. Nothing is retrained
on constructed sets.

| Validator | What it is |
|---|---|
| RF-40 | default RF on the 40 base features (= the model in `compare_seeding`) |
| RF-66 | default RF on the 66 traced features (adds the `extra_*` cascade / witness features) |
| Ridge | linear score on the 44 seed-set features (ridge "A" from the f vs match ratio work) |
| SHAP-f | linear score with the signed mean-|SHAP| weights of an RF (this week's SHAP work) |
| RF-66 + linear tail | RF-66 inside the training range, plus the ridge term for the part of a feature beyond it |
| Cascade alone | `extra_cascade_r2_step3`, no model (reference) |
| Vote: A + B | sum of the two validators' percentile ranks within the candidate pool |

**Three separate sets of graphs**, so that trying many ideas cannot overfit the final comparison:

1. *Training*: the cached graphs (`BASE_SEED`). Only used to fit validators.
2. *DEV*: 60 fresh graphs per generator (`BASE_SEED + 3`). All screening and method choices.
3. *TEST*: the same 100 graphs per generator as `compare_seeding` (`BASE_SEED + 1`). Touched once,
   for 8 finalists fixed in the code (`FINALISTS`) before the first test graph was generated.

**The bar.** Besides highest degree and betweenness, the comparison includes **greedy max cascade**
(`casc_t3`): add, one at a time, the vertex that most grows the 2-neighbour cascade in G1 after 3 steps
(from the 2026-11-03 feature-spread work). It is G1-only, uses no model, and is the strongest known
heuristic here (cached graphs: PAPER 0.660, Chung-Lu 0.600 vs highest degree 0.591 / 0.579).

Matcher luck (random tie-breaks, SD ~0.03 per run) is in every number: 1 run per DEV candidate,
2 runs per DEV search set, 3 runs per TEST set (averaged).

## Step 1. Can the model rank constructed sets? (cached graphs, out-of-fold, no new matcher runs)

Pool = the 20 constructed sets of the 2026-11-03 library (+ the 20 random sets). Mean match ratio of
the set each validator picks, 5-fold by graph:

| | always greedy max cascade | RF-40 picks | RF-66 picks | Ridge / SHAP-f pick | best constructed (oracle) |
|---|---|---|---|---|---|
| PAPER | **0.660** | 0.561 | 0.632 | 0.660 / 0.659 | 0.688 |
| Chung-Lu | **0.600** | 0.567 | 0.589 | 0.600 / 0.595 | 0.620 |

Trees trained on random sets misjudge constructed sets: those lie outside the training range, where a
random forest is flat. Linear scores extrapolate, but are dominated by the cascade feature and simply
pick the max-cascade set. Neither beats it.

## Step 2. DEV screen: the model picks one set from a pool (`dev_screen_heatmap.png`)

Per DEV graph, 556 candidate sets, each with features and one matcher run:
100 random, 120 degree-weighted (p ~ degree, degree^2), 60 random subsets of the top-3k degree vertices,
16 heuristic sets (highest degree, betweenness, closeness, PageRank, harmonic, k-core, highest degree with
no two seeds adjacent / within distance 2, greedy max strong2, greedy max cascade after 2 / 3 / 4 / 5 steps
and to the end, robust cascade on G1 with 40% / 20% of edges deleted), 140 randomized greedy-cascade sets
(pick uniformly among the 3 or 6 best each step; 3-step and 2- / 4-step horizons), 60 tweaks of max cascade
and 60 tweaks of highest degree (1-3 seeds swapped with top-degree vertices). 12 validator rules x 10 pools.

- **Random-like pools lose, whatever the validator and however big the pool.** Picking from 20 random sets
  (the current method) is 0.09 / 0.07 below greedy max cascade (PAPER / Chung-Lu); 100 random sets or
  degree-weighted pools only close part of that.
- **Pools of cascade-like sets reach greedy max cascade**, and the best votes edge past it on PAPER:
  RF-66 + SHAP-f vote among the 207-set cascade neighbourhood +0.021 (PAPER), +0.002 (Chung-Lu).
- Why the gains stay small (`dev_within_pool.csv`): among the randomized greedy-cascade sets the real
  quality spread is tiny (SD after removing matcher luck ~0.035 PAPER, ~0.013 Chung-Lu) and every validator
  is nearly blind there (within-pool rank correlation 0.02-0.16). The same validators rank random sets
  (0.30-0.40) and mixed heuristic sets (0.4-0.7) reasonably well.

## Step 3. DEV search: the model builds the set (`dev_search_heatmap.png`)

7 search methods x 4 validators, one set per graph, 2 matcher runs each:
hill climbing on the validator score (from max cascade or highest degree; swaps with top-degree or any
vertex), greedy cascade where the validator chooses among the 4 best next vertices by scoring each one's
greedy completion (lookahead), rollout greedy (validator scores random completions), cross-entropy search,
and vertex values (regress validator scores of random sets on vertex membership, take the top vertices).

- **Optimising an RF directly hurts** (-0.01 to -0.06): the search drifts to low-degree, low-cascade sets
  that the RF over-rates, because it never saw sets like them.
- **Optimising the linear scores (ridge, SHAP-f) near the cascade solution helps a little**: lookahead with
  ridge +0.020 (PAPER) / +0.005 (Chung-Lu); hill climb from highest degree with ridge +0.017 / +0.006.
- Searches that start far from good sets (cross-entropy, vertex values, rollout) end below greedy max cascade.

## Step 4. TEST: 8 finalists on the 100 compare_seeding graphs (`test_methods.png`, `test_summary.csv`)

Finalists (fixed before the test): the best DEV pick method over both generators (RF-66 + SHAP-f vote
among the cascade neighbourhood), the most consistent one (RF-66 + ridge vote among the 16 heuristic sets),
the two best DEV search methods (ridge lookahead, ridge hill climb from highest degree), and as heuristics
greedy max cascade after 3 steps (the bar) and after 5 steps (best heuristic variant on DEV), highest degree,
betweenness. Plus the current method: RF-40 picks the best of 20 random sets (random = their mean).
3 matcher runs per set (averaged); random sets 1 run each.

Mean match ratio; paired difference to greedy max cascade over the 100 graphs (95% CI):

| Method | PAPER | vs greedy cascade | Chung-Lu | vs greedy cascade |
|---|---|---|---|---|
| **Hill climb from highest degree (ridge)** | **0.663** | **+0.014 ± 0.013** | **0.608** | **+0.012 ± 0.007** |
| RF-66 + SHAP-f vote among 207 cascade-like sets | 0.662 | +0.013 ± 0.012 | 0.596 | +0.000 ± 0.007 |
| Greedy cascade + ridge lookahead | 0.658 | +0.009 ± 0.010 | 0.593 | -0.003 ± 0.007 |
| RF-66 + ridge vote among 16 heuristic sets | 0.646 | -0.002 ± 0.008 | 0.592 | -0.004 ± 0.007 |
| Greedy max cascade, 3 steps (the bar) | 0.649 | | 0.596 | |
| Greedy max cascade, 5 steps | 0.652 | +0.004 ± 0.012 | 0.586 | -0.010 ± 0.008 |
| Highest degree | 0.576 | -0.072 ± 0.012 | 0.568 | -0.027 ± 0.008 |
| Betweenness | 0.568 | -0.080 ± 0.012 | 0.561 | -0.034 ± 0.007 |
| RF picks best of 20 random (current) | 0.543 | -0.106 ± 0.014 | 0.529 | -0.067 ± 0.012 |
| Random set (mean of 20) | 0.508 | -0.141 ± 0.010 | 0.506 | -0.090 ± 0.007 |

The hill climb beats greedy max cascade on 58% (PAPER) / 68% (Chung-Lu) of the test graphs, highest degree
by +0.086 ± 0.011 / +0.039 ± 0.007, and the current use of the model by about +0.12 / +0.08.

## Step 5. Same strategies with the forest only (`test_methods_forest.png`, `test_summary_forest.csv`)

Run after the ridge test (stage `test_forest`), on the same 100 test graphs, with RF-40 (the
`compare_seeding` model) as the only validator; heuristic / random / current rows reused from step 4.
The "pick among 207 cascade-like sets" strategy was dropped from this graphic (its PAPER rows, 0.637,
are in `data/extended/model_seeding_test_forest_PAPER.pkl`).

| Method (forest) | PAPER | vs greedy cascade | Chung-Lu | vs greedy cascade |
|---|---|---|---|---|
| Greedy cascade + forest lookahead | 0.638 | -0.011 ± 0.012 | 0.595 | -0.000 ± 0.007 |
| Forest picks among 16 heuristic sets | 0.649 | +0.001 ± 0.012 | 0.563 | -0.032 ± 0.008 |
| Hill climb from highest degree (forest) | 0.607 | -0.041 ± 0.013 | 0.570 | -0.026 ± 0.009 |

With the forest, no strategy beats greedy max cascade; the lookahead ties it on both generators. All
three beat the forest's current use (best of 20 random) by +0.03 to +0.11. The hill climb, the winner
with ridge, is the strategy hurt most by switching to the forest (-0.056 PAPER, -0.038 Chung-Lu).

## Conclusions

> **Update 2026-11-18 (`followup/README.md`):** on 100 fresh graphs the ridge hill climb replicated on
> PAPER (+0.023 ± 0.011) but **not on Chung-Lu (+0.001 ± 0.009)**. Read point 1 as: a real gain on PAPER,
> a tie on Chung-Lu.

1. **One model-guided method beats the best heuristic on both generators: hill climbing from highest
   degree, guided by the ridge score.** Start from the k highest-degree vertices; each round try 40 random
   single swaps (one seed out, one of the 4k highest-degree non-seeds in) and keep the best if it raises
   the ridge score; stop after 4 rounds without improvement (at most 25 rounds, ~1000 scored sets, a few
   seconds per graph). +0.014 (PAPER) and +0.012 (Chung-Lu) over greedy max cascade; on Chung-Lu the CI
   clearly excludes 0, on PAPER only just. It keeps about half of the highest-degree vertices (5.6 of 12,
   13.2 of 22) and shares few with greedy max cascade (2.5 of 12, 6 of 22): a less redundant high-degree
   set rather than a cascade set.
2. **Picking from random sets cannot compete**, with any validator and any pool size: the good sets are
   not in the pool. That is why the current method loses to highest degree.
3. **An RF trained on random sets is a poor judge of sets unlike its training data.** It misranks
   constructed sets, and optimising it directly finds bad sets (-0.01 to -0.06). Linear scores of the same
   features extrapolate more sensibly, especially in small steps from a good starting set.
4. **Among sets that are already good, the model can barely tell them apart** (within-pool rank
   correlation <= 0.16; real differences there are small next to matcher luck). Selection-only methods
   therefore gain little over greedy max cascade; the gain comes from search moving to a different kind
   of good set.

## Caveats

- The gains are small: +0.012 to +0.014 match ratio is about 5 more correctly matched vertices out of 400.
- Many methods were tried on DEV. The test set was touched once, for 8 finalists, so test numbers are
  honest estimates; but with 4 model-guided finalists the PAPER result (CI lower bound +0.001) would not
  survive a multiple-comparison correction. Chung-Lu (lower bound +0.005) is clearer. DEV gains shrank on
  TEST (+0.017-0.021 -> +0.009-0.014 on PAPER), as expected for the best of many.
- The winning validator is the linear ridge score, not the RF. The RF helps only inside the vote among
  cascade-like sets on PAPER (+0.013), not on Chung-Lu.
- Ridge weights are not causal (e.g. Chung-Lu gives a positive weight to seeds outside the largest
  component, an artefact of correlated features). The hill climb only swaps among top-degree vertices,
  which keeps it away from such sets.
- One seed count per generator (PAPER 12, Chung-Lu 22), two generators, default validator settings.

## Files

| File | What |
|---|---|
| `test_methods.png`, `test_summary.csv` | Headline: finalists on the 100 test graphs (diffs vs greedy max cascade and vs highest degree, share of graphs won) |
| `dev_screen_heatmap.png`, `dev_screen_table_<gen>.csv` | DEV: validator x candidate pool, pick minus greedy max cascade |
| `dev_search_heatmap.png`, `dev_search_table_<gen>.csv` | DEV: search method x validator |
| `dev_within_pool.csv` | DEV: luck-corrected quality spread per pool and within-pool rank correlation per validator |
| `screen_<gen>.csv` | DEV screen raw table (incl. oracle / pool mean; votes ranked over all 556 candidates) |
| `data/extended/model_seeding_*.pkl` (gitignored) | DEV library (candidates, features, match ratio), validator scores, search sets, test runs |

Reproduce (repo root, ML-Seeding env): `python -m investigations.model_seeding dev | screen | search | test | report`
(optionally a generator name after the stage, e.g. `test Chung-Lu`). Timings on this machine (8 cores):
dev ~30 min per generator, search ~1-1.5 h, test ~40 min per generator. Setting `OMP_NUM_THREADS=1`
(and MKL / OpenBLAS) avoids thread oversubscription in the worker pool; `MODEL_SEEDING_PROCS` sets the pool size.
Stage 1 (cached graphs) was a scratch script; its numbers are in the table above.
