# SGM versions of the final test (2026-12-21 / 22)

**Question.** Does the percolation result (a forest trained on random + hand-built seed sets, used to guide a hill
climb, beats greedy max cascade) also hold for graspologic SGM? These are the SGM twins of write-up Fig 8a/8b
(final methods + seed overlap) and Fig 9 (old vs new forest). Design: `../final_push/DESIGN.md`, Part 1.

Code: `investigations/sgm_final.py` (stages `pilot`, `test`, `report`).

## Design

- **Matcher:** graspologic `graph_match` with its defaults (`sgm_seed_sweep.sgm_ratio`).
- **Seed counts:** SGM's own, by the project rule (random-set mean closest to 0.5): PAPER 17, Chung-Lu 34
  (percolation: 12 / 22). Absolute match ratios are therefore not comparable between the two matchers; compare
  each method to greedy max cascade instead.
- **Forests** (settings fixed in advance, no SGM tuning), fit on the 1000 SGM training graphs of
  `investigations.sgm_dataset`. Label = SGM match ratio minus the graph's random-set mean.
  - New forest (T1): the tuned percolation forest's settings (random + hand-built sets, 66 features, leaf 50, all
    features per split, 300 trees). PAPER 34,931 rows, Chung-Lu 35,926.
  - Old forest (RF-40): `make_random_forest()` settings (leaf 50, sqrt, 200 trees), 40 features, 20,000 random rows.
- **Test graphs:** the same 200 fresh graphs per generator as the percolation final test (`BASE_SEED + 5`).
- **Per graph:** 20 random sets (1 SGM run each; their mean = "random"; each forest's pick among them = "best of 20"),
  highest betweenness, highest degree, greedy max cascade, and each forest's pick among the 16 heuristic sets,
  greedy cascade + forest lookahead, and hill climb from highest degree. 3 SGM runs per non-random set, seeded by the
  set, so two methods that return the same set get the same result.
- Strategies, candidate pools and search settings are the ones from `../forest_tuning/`, unchanged.

Sanity check against the training graphs: random 0.480 / 0.514 (training 0.490 / 0.512), greedy max cascade
0.727 / 0.664 (training 0.739 / 0.666).

## Results (`test_summary_SGM.csv`, `final_methods_overlap_<gen>_SGM.png`)

Mean match ratio; difference to greedy max cascade, paired over the 200 graphs, ± 95% CI; share of graphs won / lost.

| Method | PAPER, 17 seeds | | Chung-Lu, 34 seeds | |
|---|---|---|---|---|
| | mean | vs cascade (win / loss) | mean | vs cascade (win / loss) |
| Random set (average of 20) | 0.480 | -0.247 ± 0.013 | 0.514 | -0.150 ± 0.007 |
| Highest betweenness | 0.601 | -0.126 ± 0.019 | 0.562 | -0.102 ± 0.008 |
| Highest degree | 0.602 | -0.125 ± 0.017 | 0.585 | -0.078 ± 0.007 |
| **Greedy max cascade (the bar)** | **0.727** | | **0.664** | |
| Forest picks best of 20 random | 0.583 | -0.144 ± 0.026 | 0.587 | -0.077 ± 0.013 |
| Forest picks among 16 heuristic sets | 0.731 | +0.004 ± 0.015 (40% / 34%) | 0.668 | +0.004 ± 0.005 (43% / 28%) |
| Greedy cascade + forest lookahead | 0.746 | **+0.018 ± 0.015** (54% / 45%) | 0.671 | **+0.008 ± 0.006** (57% / 43%) |
| Hill climb from highest degree (forest) | 0.743 | **+0.016 ± 0.014** (52% / 48%) | 0.676 | **+0.012 ± 0.007** (59% / 41%) |

Percolation, same graphs (from `../forest_tuning/test_summary.csv`), for comparison: hill climb +0.016 ± 0.008
(PAPER) / +0.008 ± 0.006 (Chung-Lu); lookahead +0.007 ± 0.007 / +0.011 ± 0.006; picks among heuristic sets
+0.000 ± 0.007 / +0.009 ± 0.005.

What this says:
1. **The same picture holds for SGM.** Greedy max cascade is again the best heuristic by far. The forest-guided
   lookahead and hill climb beat it on both generators, by about the same amount as under percolation (+0.01 to
   +0.02). Picking among the heuristic sets ties it.
2. **Picking the best of 20 random sets is far from good enough** for SGM too (-0.14 / -0.08): good sets are not
   among the random ones.
3. On PAPER the hill climb wins only 52% of graphs but gains +0.016 on average: under SGM, its wins are larger than
   its losses.

Seed overlap (right panels): same pattern as percolation. The hill climb keeps about half of the highest-degree
seeds; the forest's pick among the heuristic sets is greedy max cascade about half the time (51% / 57% overlap).

## Old vs new forest (`old_vs_new_forest_SGM.png` + csv)

Paired gain of the new forest over the old one, same strategy, same graphs:

| Strategy | PAPER | Chung-Lu |
|---|---|---|
| Hill climb from highest degree | +0.049 ± 0.017 | +0.075 ± 0.008 |
| Greedy cascade + forest lookahead | +0.016 ± 0.016 | +0.005 ± 0.006 |
| Picks among 16 heuristic sets | +0.057 ± 0.020 | +0.081 ± 0.009 |
| Picks best of 20 random | +0.004 ± 0.022 | +0.006 ± 0.011 |

As under percolation, the old forest (trained on random sets only) fails where it has to compare sets unlike random
ones (hill climb, picking among heuristic sets). Training on hand-built sets fixes this. Percolation gains, for
comparison: hill climb +0.051 / +0.027, picks among heuristic sets +0.011 / +0.032. So the SGM gains are about the
same for the PAPER hill climb and larger everywhere else.

## Caveats

- SGM reuses the percolation-tuned forest settings; nothing was tuned for SGM. SGM uses graspologic defaults.
- Different seed counts from percolation (17 / 34 vs 12 / 22), so compare differences to the bar, not absolute levels.
- Random sets get 1 SGM run each, the other methods the mean of 3.
- Runtime: 141 min (PAPER) + 128 min (Chung-Lu) on 12 processes. The first PAPER blocks shared the CPU with another job.

Data: `data/extended/sgm_final_test_{PAPER,ChungLu}.pkl` (`rows`: one row per graph x method x run, with the seeds;
`rand`: the 20 random sets per graph). Write-up copies: `final_writeup/figures/fig11a_..._SGM.png`,
`fig11b_..._SGM.png`, `fig12_old_vs_new_forest_SGM.png`.
