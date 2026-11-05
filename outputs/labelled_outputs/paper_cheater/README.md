# Honest vs cheater on PAPER: how much do G1-only features miss? (2026-10-28)

Script: `python -m investigations.paper_cheater`. Figure: `paper_cheater.png`.
Numbers: `paper_cheater_results.csv`.

**Question.** The honest model only sees G1 and S1 (in real use S2 is unknown). A "cheater"
also sees S2 and the true matching. The difference between them is how much the G1-only rule
costs us. The cheater is a diagnostic upper bound, never for seed selection; `feature_frame`
drops `cheat_*` columns unless `allow_cheat=True`.

**Data.** PAPER traced cache (1000 graphs x 20 random seed sets, 12 seeds). No new dataset and no
matcher runs: each graph was regenerated from its job seed, S1 read from the cache, S2 = true
partners. The honest features recomputed from the regenerated graphs equal the cache for all
20,000 rows. Cheat columns are in `data/extended/gen_PAPER_graphs__bccaeae9e656__cheat_v1.pkl`
(gitignored, rebuilt by the script).

| Model | Features |
|---|---|
| Honest | the 66 G1-only features (40 base + 26 extra) |
| Cheater | honest + 99 `cheat_*`: the seed features computed in G2 around S2; the same features on the shared-edge graph (edges in both G1 and G2); the matcher's starting scores (correct vs wrong pairs touched by >= 2 / >= 3 seed pairs) |

Both: default RF, centered match_ratio label, 5-fold GroupKFold by graph, RF random_state 42 / 1 / 2.

## Results

| | Honest | Cheater |
|---|---|---|
| Gain captured (mean ± SD over 3 RF seeds) | 0.419 ± 0.006 | 0.647 ± 0.003 |
| Within-graph Spearman | 0.364 | 0.519 |
| Top-1 (chance 0.05) | 0.187 | 0.306 |

Honest with random_state 42 = 0.4127, the known PAPER number (reproduced exactly).
Gain SE over graphs ≈ 0.013–0.016.

## The figure (`paper_cheater.png`; numbers in `paper_cheater_pick_rank.csv`)

For each graph, take each model's top pick and look up its **true rank** among the graph's 20 seed
sets (1 = best by true match ratio; a pick that ties for best counts as 1). The curve shows the % of
the 1000 graphs where the pick lands in the true top k. Raw match ratios only, no centering. Lines =
mean of 3 RF seeds (the min-max band is too thin to see). Grey dashed = picking at random.

| Pick lands in the true... | Random | Honest | Cheater |
|---|---|---|---|
| best 1 | 5% | 19% | 31% |
| best 3 | 15% | 41% | 60% |
| best 5 | 26% | 56% | 75% |
| best 10 | 51% | 79% | 91% |

- Both models are far above random: the honest model already finds a top-3 set on 41% of graphs
  (random: 15%).
- The cheater is ahead at every k, most of all for k = 2-6 (about +17 to +20 points).
- The curves meet at k = 20, as they must.

## What it means

- About **0.23 of gain** depends on information G1 + S1 don't directly contain. That is the most
  any G1-only improvement could recover on PAPER.
- **Even the cheater stops at 0.65.** The rest is decided during the matching run itself.
- In an earlier version with feature subsets: most of the cheater's advantage comes from knowing
  the matching (the shared-edge graph), not from S2 alone (S2 alone: +0.05). The strongest
  single signal was the threshold-2 cascade from the seeds on the shared-edge graph, the same
  mechanism as our best honest feature, but on the edges that survive into G2.
