# Graph-level average: model prediction vs true match ratio (2026-10-27)

Script: `python -m investigations.graph_mean_prediction 40` (or `66`). Requested by the
professor ("average prediction vs average match ratio").

**One point = one graph.** x = the RF's average out-of-fold prediction over the graph's
20 seed sets; y = the graph's average true match_ratio over the same 20 sets. 1000 graphs
per panel, one panel per generator, hexagons coloured by number of graphs (log scale).
Dashed line y = x = average predicted exactly.

- Model: default RF trained on the **raw** match_ratio, 5-fold GroupKFold by graph (every
  prediction is for a held-out graph). A centered-label model or a ranker (LambdaMART)
  can't be used: their per-graph averages are ~0 / meaningless by construction.
- **This measures graph difficulty, not seed choice.** A perfect score here would not help
  pick a better seed set on a given graph.

Files: `graph_mean_prediction_{40,66}.png`, `graph_mean_stats_{40,66}.csv` (per panel),
`graph_means_{40,66}.csv` (per graph). 66 features = the traced caches, which exist for all 9
generators since 2026-10-27 (the 5 new ones reproduce the v6 caches row for row).

## Results, 40 features

| Graph (seeds) | corr | graph-level R² | SD of true graph means | SD of predicted means | slope |
|---|---|---|---|---|---|
| IER b10 (8) | 0.06 | −0.00 | 0.110 | 0.015 | 0.47 |
| ER (9) | 0.29 | 0.08 | 0.112 | 0.035 | 0.92 |
| IER b20 (10) | 0.26 | 0.07 | 0.118 | 0.033 | 0.92 |
| IER b30 (13) | 0.18 | 0.03 | 0.141 | 0.031 | 0.80 |
| IER b40 (14) | 0.24 | 0.06 | 0.123 | 0.031 | 0.95 |
| IER b60 (22) | 0.50 | 0.25 | 0.098 | 0.049 | 1.00 |
| IER b100 (50) | 0.60 | 0.36 | 0.048 | 0.029 | 1.01 |
| PAPER (12) | 0.60 | 0.36 | 0.055 | 0.032 | 1.04 |
| Chung-Lu (22) | 0.70 | 0.48 | 0.056 | 0.036 | 1.08 |

(graph-level R² = 1 − Σ(y − x)² / Σ(y − ȳ)²; slope = least-squares slope of y on x.)

- **Dense graphs (IER b10, ER, b20, b30, b40): vertical stripes.** The model predicts nearly
  the same average for every graph (SD 0.015–0.035) while true averages range ~0.2–0.85.
  Graph-level R² 0.00–0.08.
- **Sparse graphs (IER b60, b100, PAPER, Chung-Lu): clouds along the diagonal.** R² 0.25–0.48,
  slope ≈ 1: when the model says a graph is 0.05 harder, it is ~0.05 harder on average. The
  model explains a third to a half of the graph-to-graph differences.

## Why dense graphs look hopeless (partly by construction)

On dense graphs each seed set succeeds (~0.9) or fails (~0.1), so a graph's average is mostly
the share of its 20 random seed sets that happened to succeed. Noise from drawing only 20
seed sets ≈ within-graph SD / √20 (within-graph SD from
`rf_hyperparam_sweep/ranking_baseline.csv`):

| Graph | SD of graph means | noise from 20 seed sets | share of variance that is noise | rough max graph R² |
|---|---|---|---|---|
| IER b10 | 0.110 | 0.098 | ~79% | ~0.2 |
| ER | 0.112 | 0.096 | ~73% | ~0.3 |
| IER b30 | 0.141 | 0.081 | ~33% | ~0.7 |
| IER b40 | 0.123 | 0.061 | ~24% | ~0.75 |
| IER b60 | 0.098 | 0.041 | ~17% | ~0.8 |
| IER b100 | 0.048 | 0.010 | ~4% | ~0.95 |
| PAPER | 0.055 | 0.016 | ~8% | ~0.9 |
| Chung-Lu | 0.056 | 0.013 | ~5% | ~0.95 |

So on ER / IER b10 even a perfect model could reach a graph-level R² of only ~0.2–0.3. On
IER b30 / b40 there is real difficulty variation (~0.7 reachable) that the features miss
(0.03–0.06). On sparse graphs nearly all the spread is real and the model gets a third to half of it.

## 40 vs 66 features: no difference (expected by construction)

| Graph | graph-level R², 40 | graph-level R², 66 |
|---|---|---|
| IER b10 | −0.00 | −0.00 |
| ER | 0.08 | 0.08 |
| IER b20 | 0.07 | 0.07 |
| IER b30 | 0.03 | 0.03 |
| IER b40 | 0.06 | 0.06 |
| IER b60 | 0.25 | 0.26 |
| IER b100 | 0.36 | 0.37 |
| PAPER | 0.36 | 0.37 |
| Chung-Lu | 0.48 | 0.49 |

Every change is ≤ 0.01. This follows by construction: the 26 extra features describe the
seed set (G1 + S1), so they mostly vary *within* a graph. Graph difficulty comes from the
whole-graph features (density, G1 vs G2 differences), and both feature sets have the same ones.
The two plots look the same.
