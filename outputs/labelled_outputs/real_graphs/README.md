# Seed selection on real graph pairs (2026-12-21 / 22)

**Question.** Do the project's seed selection methods work on real graphs? Percolation matching only. The forests are
**transferred unchanged**: the tuned forests (T1 of `../forest_tuning/`) trained on PAPER and Chung-Lu graphs; nothing
is fit on the real pairs. Design: `../final_push/DESIGN.md`, Part 2.

Code: `investigations/real_graphs.py` (stages `fetch`, `describe`, `check`, `sweep`, `test`, `report`).

## Data (`pairs.csv`)

The three pairs of Fishkind et al., "Seeded graph matching" (Pattern Recognition 87, 2019), from the Phantom Alignment
Strength project's `data-5-6.mat` (downloaded by `fetch` into `data/real/`, not in git; source, hash and citations in
`data/real/SOURCE.txt`). Symmetrized, binarized, no self-loops. Vertices with no edges in either graph are dropped
(no method can match them). G2 is shuffled with a fixed permutation per pair.

| Pair (G1 vs G2) | Vertices (file -> used) | Edges G1 / G2 | Edge correlation | Mean / max degree G1 |
|---|---|---|---|---|
| C. elegans, chemical vs gap-junction synapses | 279 -> 253 | 1695 / 514 | 0.18 | 13.4 / 82 |
| Enron emails, week 130 vs 131 | 184 -> 145 | 377 / 363 | 0.89 | 5.2 / 79 |
| Wikipedia, English vs French | 1382 -> 1323 | 18516 / 14973 | 0.47 | 28.0 / 372 |

**Matcher size fix:** `ExpandWhenStuck.py` stores its `-n*n` mask in int16, which wraps (+1527 for n = 253, +19143 for
n = 1323; a positive mask breaks the matcher). The matcher is not modified. Instead, both graphs are padded with
isolated dummy vertices to the smallest size whose mask is <= -30000, and only the real vertices are scored (no real
vertex was ever matched to a dummy). Padded vs unpadded runs were identical on 30 / 30 seed sets (PAPER n = 400, Enron).

## Seed count per pair (`seed_sweep.png`, `sweep_<pair>.csv`, `sweep_choice.json`)

Project rule: the count where random seed sets average closest to 0.5 (100 random sets per coarse count, 300 per fine
count). Confirmed by the user before the test.

| Pair | Seeds | Random-set mean | Seeds alone (k / n) |
|---|---|---|---|
| Enron | 3 | 0.49 | 0.02 |
| Wikipedia | 270 | 0.498 | 0.20 |
| C. elegans | 63 (fallback) | 0.28 | 0.25 |

C. elegans never reaches 0.5. The fallback rule (largest spread across random sets) is flat from 25 seeds up and
picks the largest count tried (n / 4). Percolation finds at most ~7 vertices beyond the seeds, so C. elegans is a
negative control.

## Protocol (`test`)

- Reference: 500 random sets, 1 matcher run each.
- Heuristics: highest betweenness, highest degree, greedy max cascade (the bar), 20 runs each.
- For each transfer forest (PAPER, Chung-Lu): picks best of 20 random sets and hill climb from highest degree (each
  repeated 20 times with different method seeds, 5 runs per repeat); picks among the 16 heuristic sets and greedy
  cascade + lookahead (deterministic, 20 runs).
- **Lookahead not run on Wikipedia** (about 2.6 h per run at 270 seeds, over the plan's 2 h limit; user's choice).
- Runs are seeded by the seed set, so a set gets the same run r whichever method returns it. Each distinct set is
  scored on all its runs (pooled over methods); a method's mean weights its sets by how often its repeats return
  them. CI = matcher luck + method randomness, counting a repeated set's luck once.
- One graph pair each: the CIs say nothing about variation across graphs.

## Results (`real_graphs_summary.csv`, `real_graphs_methods.png`, `real_graphs_methods_<pair>.png`)

Mean match ratio (± 95% CI) and the share of the 500 random sets it beats.

| Method | Enron (3 seeds) | Wikipedia (270) | C. elegans (63) |
|---|---|---|---|
| Random set (average) | 0.504 | 0.498 | **0.276** |
| Highest betweenness | **0.650 ± 0.021** (78%) | 0.498 (54%) | 0.264 (9%) |
| Highest degree | 0.458 ± 0.094 (33%) | 0.525 (93%) | 0.260 (3%) |
| Greedy max cascade | 0.321 ± 0.040 (19%) | **0.539 ± 0.002** (99.6%) | 0.265 (17%) |
| Best of 20 random, PAPER forest | 0.624 ± 0.018 (69%) | 0.494 (41%) | 0.275 (47%) |
| Among 16 heuristic sets, PAPER forest | 0.608 ± 0.063 (66%) | 0.488 (27%) | 0.266 (17%) |
| Cascade + lookahead, PAPER forest | 0.613 ± 0.045 (66%) | not run | 0.265 (17%) |
| Hill climb from highest degree, PAPER forest | 0.617 ± 0.048 (68%) | 0.525 (= highest degree) | 0.260 (= highest degree) |
| Best of 20 random, Chung-Lu forest | 0.505 ± 0.051 (41%) | 0.502 (64%) | 0.274 (47%) |
| Among 16 heuristic sets, Chung-Lu forest | 0.650 (= betweenness) | 0.488 (27%) | 0.260 (3%) |
| Cascade + lookahead, Chung-Lu forest | 0.321 (= greedy max cascade) | not run | 0.265 (17%) |
| Hill climb from highest degree, Chung-Lu forest | 0.608 ± 0.041 (66%) | 0.525 (= highest degree) | 0.260 (= highest degree) |

What this says:
1. **No single heuristic wins everywhere.** Greedy max cascade, the bar on the synthetic graphs, is the best method on
   Wikipedia but fails on Enron (worse than 81% of random sets). There, highest betweenness is best. On C. elegans
   nothing beats random sets.
2. **The PAPER forest transfers partly to Enron.** Picking the best of 20 random sets it gets 0.624 vs 0.504 for an
   average random set (+0.12), and all four PAPER-forest methods land at 0.61-0.62. That is far above greedy max
   cascade, but not above highest betweenness. The Chung-Lu forest cannot rank random Enron sets (0.505).
3. **On Wikipedia and C. elegans the transfer fails.** Both forests rank random sets at chance level, and the hill
   climb never leaves the highest-degree set (no swap raises the forest's score). These graphs are far from the
   training range (1323 vertices and 270 seeds; or 63 seeds with edge correlation 0.18, vs 400 vertices and 12 / 22
   seeds in training), and a forest cannot extrapolate.
4. **Enron's 3-seed outcomes are dominated by luck.** The same set can average 0.69 over 5 runs and 0.61 over 20.
   The good Enron sets have three fairly high-degree seeds that are not neighbours of each other; greedy max cascade
   puts the hub (79 of 145 vertices) and two adjacent seeds together.

## Notes and caveats

- One pair per dataset, so these are case studies, not averages.
- Seed counts differ wildly (3 to 270), all chosen by the same pre-declared rule.
- Two CI corrections were made before writing this up, both in the summary only (no new runs): repeats that return the
  same set count its luck once, and every set is scored on all its runs. The second lowered the Enron PAPER hill climb
  from 0.671 (its set's first 5 runs) to 0.617.
- Test runtime: Enron and C. elegans about 5 min each, Wikipedia 37 min (12 processes). Wikipedia sweep 102 min.

Data: `data/extended/real_graphs_test_<pair>.pkl` (one row per method x repeat x run, with the seeds),
`data/extended/real_graphs_heur_<pair>_k<k>.pkl` (the 16 heuristic sets). Write-up copies in `final_writeup/figures/`:
`fig13_real_graphs.png` (all three), `fig13_real_graphs_<pair>.png`, `fig13a_real_graph_seed_sweep.png`.
