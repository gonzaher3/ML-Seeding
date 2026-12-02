# Paired seeding comparison: PAPER + Chung-Lu, K = 20 (2026-11-10)

**Question.** On fresh graphs, does the RF's pick of 20 random seed sets beat random seeds and
simple heuristics? Only the seeding method varies: one seed count and one K per generator.

**Setup** (`RUN_SEEDING_COMPARISON = True` in `test_seeding.py`; run dir `outputs/2026-11-10_16-16-25/`)
- 100 fresh test graphs per generator (`base_seed = BASE_SEED + 1`, not the training graphs).
- Seed count = training count: PAPER 12, Chung-Lu 22. K = 20 = sets per graph in training.
- Default RF (centered label, 40 base features = 21 whole-graph + 19 seed-set, untraced cache), fit on
  all 1000 cached graphs x 20 sets.
- Per graph, all on the same graph pair: 20 random seed sets (random = their mean; RF pick /
  best = RF's top pick / true best of the 20), `highest_degree_seeds`, `betweenness_seeds`.

**Mean match ratio (100 graphs)**

| | random | RF pick of 20 | highest degree | betweenness | best of 20 |
|---|---|---|---|---|---|
| PAPER | 0.509 | 0.554 | 0.583 | 0.565 | 0.631 |
| Chung-Lu | 0.505 | 0.532 | 0.572 | 0.565 | 0.602 |

**Paired differences, RF pick of 20 minus ... (95% CI)**

| | random | highest degree | betweenness |
|---|---|---|---|
| PAPER | +0.045 +/- 0.013 | -0.029 +/- 0.016 | -0.011 +/- 0.016 |
| Chung-Lu | +0.027 +/- 0.009 | -0.040 +/- 0.013 | -0.033 +/- 0.012 |

- RF pick's rank among the 20 sets (1 = best, ties share the better rank; rerun
  `outputs/2026-11-10_16-16-25/`, match ratios identical): PAPER mean 6.6 (random pick 10.4),
  median 5, best set on 15% of graphs; Chung-Lu mean 7.7 (10.4), median 6, best on 8%.
- RF pick beats random on both.
- Highest degree beats the RF pick on both; betweenness ties it on PAPER, beats it on Chung-Lu.
- Best of 20 is 0.07-0.08 above the RF pick: room for a better picker.
- Heuristic numbers differ slightly from the K = 5/10/25 run (e.g. PAPER highest degree
  0.574 -> 0.583) although their seed sets are identical: the matcher's random tie-breaks
  draw from the RNG after the random sets, so fewer random sets = different tie-breaks
  (matcher luck, ~0.03 SD per run).

Files: `seeding_comparison.csv` (one row per test graph), `seeding_methods.png`.
`k5_10_25/`: earlier run the same day with K = 5, 10, 25 (run dir `outputs/2026-11-10_10-24-59/`,
plot = `plot_seeding_comparison`, match ratio vs K).
