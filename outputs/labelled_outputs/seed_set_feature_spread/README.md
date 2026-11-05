# Seed-set feature spread (2026-11-03)

**Question:** every training graph has 20 random seed sets. Do those 20 sets differ enough in
their features, or do they all look alike? And how much of each feature's possible range do they cover?

**Data:** traced caches, all 1000 graphs x 20 random seed sets. PAPER (12 seeds) and Chung-Lu (22 seeds).
Graphs regenerated from the job seeds. Check: all 40,000 cached seed sets recompute to exactly the cached
feature values. No matcher runs (feature values only).

## Files

| File | What |
|---|---|
| `paper_degree_40_graphs.png` | First prototype: PAPER, mean seed degree, 40 random graphs, one dot per seed set. Shows the reasoning; superseded by the 1000-graph ribbons. |
| `summary_coverage.png` | **Headline.** Per feature: median share of the range covered by a graph's 20 random sets. Black = exact range (a), violet = estimated range (b). |
| `PAPER/`, `ChungLu/` | Ribbon figures, <= 3 panels each. `a_exact_*` = exact extremes, `b_estimate_*` = estimated extremes; never mixed. |
| `coverage_summary.csv` | One row per generator x feature: median / 10th / 90th pct coverage, how often random sets reach the top / bottom line, which constructed set usually gives each line. |
| `data/extended/spread_library_<PAPER / Chung-Lu>.pkl` (gitignored, repo root) | The constructed seed sets: one row per graph x set name, with `seeds` (space-separated G1 vertices) and all seed-set features. `spread_plot.py` reads it from its own folder; copy it there to rerun. |
| `code/` | Scripts (copied from the scratchpad). `spread_compute.py` builds the constructed sets, `spread_plot.py` draws everything. Run from the repo root with the ML-Seeding env. |

**Reading a ribbon:** x = all 1000 graphs, sorted by the median of their 20 sets (separately per panel).
Light-blue band = min to max of the 20 random sets, blue line = their median. Solid line = highest value,
dashed = lowest. Black / grey lines = exact (a); violet lines = estimated (b), the true extreme may be
further out. **Coverage** of a graph = (max - min of its 20 sets) / (top line - bottom line).

## How the top / bottom lines are found

Feature set: the 45 seed-set features; per generator one is constant within every graph and skipped
(PAPER: seeds outside the largest component, always 0; Chung-Lu: max distance to nearest seed, always 400
because an isolated vertex is never reachable), so 44 each. The 22 whole-graph features are identical for
all sets on a graph and not plotted.

**(a) Exact (10 features):** the feature is a function of per-vertex values, so sorting gives the true extremes:
mean / max / min seed degree, SD of seed degrees, mean neighbour degree of seeds, mean harmonic centrality,
mean / SD of seed clustering, seeds with degree <= 1, seeds outside the largest component.
Check: no random or constructed set ever lies outside an exact line (0 violations on both generators).

**(b) Estimated (35 features):** for **each graph separately**, the top line is the highest value among the
20 constructed sets below *and* the 20 random sets; the bottom line the lowest.

### Constructed seed sets (built on each graph's G1; k = 12 PAPER, 22 Chung-Lu)

| Name | How it is built |
|---|---|
| `deg_top` / `deg_bottom` | k highest- / lowest-degree vertices |
| `degstd_max` | j lowest + (k-j) highest degree, j chosen to maximise the SD of seed degrees (exact) |
| `degstd_min` | k consecutive vertices in degree order with the smallest SD (exact) |
| `nbrdeg_top` / `nbrdeg_bottom` | highest / lowest mean-neighbour-degree vertices; isolated vertices added if that pushes the mean further (the feature skips isolated seeds) |
| `clust_top` / `clust_bottom` | k highest / lowest local-clustering vertices |
| `cluststd_max` / `cluststd_min` | as `degstd_*`, on clustering |
| `harm_top` / `harm_bottom` | k highest / lowest harmonic-centrality vertices |
| `outlcc_max` / `outlcc_min` | vertices outside / inside the largest component first |
| `cascade_max` | greedy: add the vertex that most grows the 2-neighbour cascade after 3 steps (ties: higher degree, then index) |
| `cascade_min` | greedy: add the vertex that least grows it (ties: lower degree, then index) |
| `spread_max` | greedy from every start vertex in the largest component: add the vertex with the largest total distance to the chosen seeds; keep the start with the largest mean seed-to-seed distance |
| `spread_min` | same, adding the nearest vertex; keep the smallest mean seed-to-seed distance |
| `strong2_max` / `strong2_min` | greedy: add the vertex that most / least increases the number of non-seeds with >= 2 seed neighbours (ties as for the cascade) |

Ties in sorting go to degree, then vertex index. Tie-breaks and all sets are deterministic.

## Results

| | PAPER | Chung-Lu |
|---|---|---|
| median coverage over the 44 features | 0.25 | 0.22 |
| features with median coverage < 0.30 | 24 | 26 |
| features with median coverage >= 0.50 | 14 | 8 |

1. **For most features the 20 random sets sit in a narrow band.** Typical coverage is 15-25%, e.g.
   PAPER mean seed degree 0.21 (exact), cascade after 3 steps 0.25, strong2 0.20, mean seed-to-seed distance 0.22.
   The constructed sets reach far beyond: on PAPER the greedy cascade set reaches a cascade of
   about 0.2-0.35 after 3 steps, while random sets stay below about 0.15.
2. **The random sets do vary within a graph.** The band is never a single point, so the model has within-graph
   differences to learn from. But it only ever sees the "typical" part of the range.
3. **High coverage has simple reasons:**
   - *Max seed degree* (PAPER 0.74, Chung-Lu 0.64): one hub in the set is enough, and random sets often contain one.
   - *SD features* (PAPER clustering 0.64, degree 0.49): one outlier vertex creates a large SD.
   - *Cascade final size / number of steps* (PAPER 0.997 / 0.96): on PAPER, some random sets percolate
     almost the whole graph. In 76% of graphs the top line comes from a random set, not a constructed one.
     The greedy cascade targets the size after 3 steps, not the final size.
   - Integer counts with tiny ranges (strong3, 3-neighbour cascade, W3-W2 edges, next_ge3, min seed
     distance) give coarse coverage values such as 0, 1/3, 1/2 and 1. Read them with care.
     W3-W2 edges has zero range on 26 PAPER and 166 Chung-Lu graphs (coverage undefined there).

## Caveats

- **(b) lines are lower bounds on the true range**, so (b) coverage is an *upper bound*: the real
  coverage can only be lower.
- **Chung-Lu distance-to-seed features are dominated by a convention.** The repo counts a vertex that cannot
  reach any seed as distance n = 400. Random sets average about 30 because of this; constructed sets of
  isolated vertices reach 400. Their low coverage (mean distance 0.01, SD 0.09) reflects that convention,
  not a real lack of spread. PAPER graphs are connected, so this doesn't apply there.
- Only constructed sets that the feature can be pushed by are included; for some (b) features none of
  the 20 targets them directly (e.g. crowding, W2 edges), so their estimated range is the loosest.

## How do the constructed sets match? (`constructed_sets_match_ratio.png` / `.csv`)

One matcher run per constructed set, all 1000 graphs (S2 = true partners of S1, as for random sets;
duplicate sets on a graph run once: 14,806 runs PAPER, 13,710 Chung-Lu). Sanity check: on every 50th graph,
replaying the cached random draws reproduced the cached seed sets and match ratios exactly (40 / 40 per
generator). Match ratios stored in `data/extended/spread_library_<name>_match.pkl`.

| | PAPER | Chung-Lu |
|---|---|---|
| random set, mean | 0.520 | 0.514 |
| best of the 20 random, mean | 0.646 | 0.609 |
| RF pick of the 20 (66 features, earlier today) | 0.573 | 0.546 |
| **greedy max cascade** | **0.660** (+0.140 ± 0.002 vs random mean; beats the best of 20 on 62% of graphs) | **0.600** (+0.086 ± 0.001; 40%) |
| greedy max strong2 | 0.631 (+0.111; 43%) | 0.585 (+0.071; 28%) |
| highest degree | 0.591 (+0.071; 18%) | 0.579 (+0.065; 22%) |

- A single G1-only constructed set (greedy max cascade) beats the RF's pick among 20 random sets
  and, on PAPER, even the average best of 20 random sets.
- Several sets are identical: on PAPER "inside / outside largest component first" = highest degree (PAPER
  graphs are connected), lowest degree = lowest clustering = smallest SD of degree, min cascade = min strong2.
- The "lowest" sets on Chung-Lu are trivially bad (~0.06 to 0.09, about the seeds alone): they are mostly isolated vertices.
- "Highest neighbour degree" and "most spread out" are bad on both: seeds at the periphery (leaves next
  to hubs, far-apart vertices) give the matcher little to start from.
- One matcher run per set, so each value includes the matcher's tie-break randomness; the means over
  1000 graphs are precise (SE 0.001-0.005).
