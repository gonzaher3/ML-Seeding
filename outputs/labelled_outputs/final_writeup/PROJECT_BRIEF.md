# Project brief for the final write-up: machine-learned seed selection for percolation graph matching

This brief is for an assistant helping write the final report. It describes the whole project in the order the work
happened, every key number, and what each figure in `figures/` shows. Section 9 lists the figures in a suggested order
for the report. Numbers are match ratios (share of the 400 vertices matched correctly) unless stated otherwise.

---

## 1. The problem

**Graph matching.** We have two graphs, G1 and G2, on the same 400 vertices. G2 is a noisy, correlated copy of G1
whose vertex labels have been shuffled. The task is to recover which vertex of G2 corresponds to which vertex of G1
(the "true permutation").

**Seeded matching.** We are given a few known correspondences, called *seeds*. S1 = the seed vertices in G1, and
S2 = their true partners in G2. The matcher grows the rest of the matching out from the seeds.

**The matcher studied: percolation graph matching** (Kazemi, Yartseva & Grossglauser style, in `ExpandWhenStuck.py`).
It is the only matching algorithm in the project.
- Every matched pair (i in G1, j in G2) gives one "mark" to each pair (u, v) where u is a neighbour of i in G1 and v
  is a neighbour of j in G2.
- The unmatched pair with the most marks is matched next, as long as it has at least r = 2 marks. Each new match
  spreads its own marks. This repeats.
- When no pair has 2 marks ("stuck"), the version used here lets every pair with 1 mark spread marks and continues.
  This "expand when stuck" step differs a little from Algorithm 3 of the paper. It matches more pairs at somewhat
  lower precision; we checked this, and it is the version used throughout.
- The only randomness inside the matcher is breaking ties between equally scored pairs.
- **Match ratio** = fraction of the 400 vertices whose matched partner is correct. Unmatched vertices count as wrong.

**Research question.** *Which seeds you choose strongly changes how much the matcher recovers. Can a
machine-learning model learn to choose good seed sets?* The key constraint: at selection time we choose vertices of
G1 only, and we do not know where they land in G2. The model may use G1, the whole-graph structure of G1 and G2, and
the candidate S1. It may **never** use S2 or the true permutation; that would be leakage.

**The model.** A random forest (scikit-learn `RandomForestRegressor`) is "the model" throughout. Other model
families were tried and tied it (section 4), so the report presents the forest.

## 2. The graphs

Two graph families are the focus of the final results, each with 400 vertices. Seven more were used in early
analyses: Erdős–Rényi, and IER (inhomogeneous Erdős–Rényi, with Beta-distributed edge probabilities at several
densities).

- **PAPER**: G1 and G2 share one preferential-attachment *tree*. Each new vertex attaches to one earlier vertex with
  probability proportional to its degree, which gives hubs and a heavy-tailed degree distribution. Each graph then
  adds its own Erdős–Rényi noise edges (p = 0.005), correlated between the two graphs (rho = 0.6). Mean degree is
  about 4, so the graphs are sparse with hubs.
- **Chung-Lu**: each vertex gets a weight (Pareto, shape 2.5, plus 2). Edge probability = w_i w_j / sum(w) + 0.001.
  G1 and G2 are correlated samples (rho = 0.8). This is a heavy-tailed degree distribution without a shared skeleton.

**One seed count per family, kept fixed:** PAPER uses 12 seeds and Chung-Lu uses 22. The rule: the seed count whose
average match ratio over random seed sets is closest to 0.5. That puts the matcher in the regime where the choice of
seeds matters most. Figure 1 shows how the outcome changes with the number of seeds. Only the *choice* of seeds
varies in all later experiments, never the count.

## 3. The data and the features

**Training data (cached).** For each family: 1000 random graph pairs, and for each pair 20 seed sets drawn uniformly
at random. Each set gets one matcher run, so there are 20,000 rows per family. Each row has the seed set's features
and its match ratio. Every split between training and testing is done **by graph**, never by row, because rows of
the same graph share its whole-graph features.

**Features (66 in the final model), all computed without S2:**
- *Whole-graph features* of G1 and G2 and their differences: size, density, degree statistics, clustering, etc.
  They tell the model how hard the graph is, but they cannot rank seed sets *within* one graph.
- *Seed-set features* (G1 + S1 only):
  - degree statistics of the seeds (mean, min, max, spread);
  - neighbours and two-hop neighbourhood sizes;
  - clustering;
  - distances between seeds;
  - "exposure" (share of vertices next to a seed);
  - distance from each vertex to its nearest seed;
  - coverage entropy;
  - seed-signature entropy and overlap.
- *26 "extra" seed-set features* (also G1 + S1 only), modelled on how the matcher works:
  - how many non-seed vertices touch 2 or 3 seeds ("strong" vertices; the likely early matches);
  - "witness" counts and Adamic-Adar overlap between seed neighbourhoods;
  - **cascades in G1**: start from the seeds, and repeatedly add every vertex adjacent to at least 2 (or 3) active
    vertices. The size after 3 steps ("cascade after 3 steps") imitates how far the matcher would spread on G1 alone.
    This turned out to be the single most useful feature family;
  - reach and crowding measures.
- The first 40 features were the original set ("RF-40"). The 26 extra features were added later (66 total).

**Label.** The model is trained on a *centered* match ratio: a set's match ratio minus the average of the 20 random
sets on the same graph. So it learns only "is this set better or worse than usual *on this graph*". This is all a
seed selector needs.

## 4. Phase 1: can the model rank seed sets at all? (offline)

Test: hold out whole graphs. For each held-out graph, the model scores its 20 random seed sets. Does the model's top
pick match the true best? "Gain captured" = how much of the gap between a random pick and the best of the 20 the
model's pick closes.

- **Default forest (40 features):** closes 16–36% of the gap across 9 graph families. Ranking quality
  (within-graph Spearman correlation between score and match ratio) is 0.1–0.3.
- **Adding the 26 extra features** mainly helped PAPER (gain 0.32 → 0.42).
- **Model family doesn't matter (Figure 3).**
  - We tried LambdaMART (a learning-to-rank model with a ranking loss), LightGBM regression, a neural network (MLP)
    and ridge regression.
  - All tie the forest within noise. For example, the ranking loss changed gain captured by −0.000 ± 0.013.
  - Conclusion: **the features, not the model, are the bottleneck.**
- **How much is left on the table? The "cheater" test (Figure 2, PAPER).** We deliberately gave a forest features that
  use S2 and the true matching: illegal for real use, a diagnostic only.
  - Gain captured rose from 0.42 (honest) to 0.65 (cheater).
  - Even with cheating, the pick is the true best of 20 only 31% of the time (honest: 19%; random: 5%).
- **Limits on any model:**
  - Matcher tie-break luck alone is about 22–29% of the within-graph variation in match ratio.
  - Which seed-neighbourhood edges survive into G2 is invisible from G1.
- **Figure 4** shows what the signal looks like. On one fresh PAPER graph with 3000 random seed sets, it plots true
  match ratio against a simple score: the cascade feature alone (Spearman 0.17), and a ridge-weighted sum of features
  (Spearman 0.36). The relationship is real but noisy.

Other early findings that can be mentioned briefly:
- On dense graphs (Erdős–Rényi), runs are all-or-nothing and decided by whether the first ~10–20 matches are correct.
- On sparse graphs, the outcome depends on how far the early matching spreads.
- Predicting "round-1 coverage" instead of final match ratio was easier to learn, but did not pick better sets.

## 5. Phase 2: using the model to choose seeds (live tests on fresh graphs)

From here on, every test runs the real matcher on **fresh graphs never used in training**. Comparisons are
**paired**: every method is run on the same graph pairs, and we report the mean per-graph difference with a 95%
confidence interval.

**5a. First live test: "forest picks the best of 20 random sets" (Figure 5, 100 test graphs).**

| Method | PAPER | Chung-Lu |
|---|---|---|
| Random set | 0.509 | 0.505 |
| Forest picks best of 20 random | 0.554 | 0.532 |
| Highest degree | 0.583 | 0.572 |
| Highest betweenness | 0.565 | 0.565 |
| True best of the 20 (ceiling) | 0.631 | 0.602 |

- The forest pick clearly beats random.
- But it **loses to the simple "highest degree" heuristic** (−0.029 PAPER, −0.040 Chung-Lu).
- Reason: even the best of 20 random sets is rarely as good as a well-chosen set. The good sets are simply not in a
  random pool.

**5b. Why: random seed sets cover only a small part of the possible feature range (Figure 6).**
- Within one graph, the 20 random sets cover a median of only ~20–25% of the range each seed-set feature can take
  (e.g. mean seed degree 0.21).
- So the model never sees sets like "all the highest-degree vertices" or "maximal cascade".

**5c. Hand-built ("constructed") seed sets (Figure 7).**
- We built 20 extreme sets per training graph from G1 alone: highest / lowest degree, highest / lowest clustering,
  most / least spread out, greedy max / min cascade, etc.
- **Greedy max cascade** adds, one at a time, the vertex that most increases the 3-step cascade size. It is the
  strongest: PAPER 0.660, Chung-Lu 0.600, vs random 0.520 / 0.514. It beats the best of 20 random sets on 62% of
  PAPER graphs.
- **This became "the bar"** every model-guided method has to beat.

**5d. Model-guided seed selection with the old forest (Figure 8, 100 test graphs).** Instead of picking from random
sets, use the forest to *guide* a construction:
- *Forest picks among the 16 heuristic sets* (highest degree, betweenness, greedy cascade, …).
- *Greedy cascade + forest lookahead*: build the set like greedy max cascade. At each step, take the 4 best cascade
  candidates, complete each one greedily to a full set, and let the forest choose which candidate to add.
- *Hill climb from highest degree*: start from the highest-degree set. Each round, try 40 random single-vertex swaps
  (with vertices among the top 4k by degree), and keep the best swap if the forest's score improves. Stop after 4
  rounds without improvement.

With the old forest (RF-40, trained on random sets only), none beat greedy max cascade:
- lookahead tied it (PAPER −0.011, Chung-Lu 0.000);
- pick among heuristics PAPER +0.001, Chung-Lu −0.032;
- the hill climb *lost* (−0.041 / −0.026).

A ridge-regression score in the same hill climb did beat the cascade on PAPER. The forest was kept as the model, but
this showed the strategy itself can work.

**5e. Why the old forest's hill climb failed (Figure 9).**
- Plotted in a "mean seed degree vs cascade size" plane, the forest-guided climb drifts *back toward the random sets
  it was trained on* and gains no cascade. The ridge-guided climb moves toward the cascade sets.
- A forest cannot extrapolate. Outside its training range it scores sets as if they were the nearest random sets.
- Fix suggested by this: **train the forest on sets like the ones it will judge.**

## 6. Phase 3: tuning the forest for seed selection (final experiment)

**Design.** Three separate sets of graphs, so that nothing is chosen on the graphs it is tested on:
1. **Training graphs**: the 1000 cached graphs per family. Rows = the 20 random sets **plus the 20 hand-built sets** of
   each graph (duplicates removed: about 34,800 rows on PAPER and 33,700 on Chung-Lu).
2. **Development graphs**: 60 per family, used for all choices.
   - An offline screen of 85 forest settings: how well each forest orders 556 candidate sets per graph that already
     have matcher results.
   - Then 5 forests × 4 strategies run live.
3. **Test graphs**: 200 fresh graphs per family, never used before.
   - The finalists were picked by a rule written in the code before the development results were seen.
   - 3 matcher runs per seed set.
   - Each set's runs are seeded by the set itself, so two methods that return the same set get the same result.

**Settings varied:**
- training rows (random only / + all hand-built / + only the better hand-built sets);
- label (centered / within-graph rank / raw match ratio);
- features (40 / 66 / seed-set features only / features relative to the graph's random sets);
- leaf size (5–150);
- features tried at each split (square root = 8, one third, all);
- monotone constraints;
- number of trees;
- random seed.

**What mattered (Figure 10).** Figure 10 shows, for each development candidate pool, how well the forest orders the
sets: rank correlation with true match ratio, for four cumulative steps from the old forest to the tuned one.
1. **Training on the hand-built sets as well as the random ones** gave the biggest gain near the good sets. Ordering
   of small tweaks of the greedy-cascade set: 0.02 → 0.30 on PAPER, −0.03 → 0.10 on Chung-Lu.
2. **66 features instead of 40** (the cascade and witness features).
3. **All features considered at every split** (`max_features = 1.0` instead of the square root): +0.03 on average,
   stable across random seeds.
- No effect: label type, using only the better hand-built sets, leaf size 20–150, 1000 vs 300 trees.
- Hurt: monotone constraints, leaf size 5.
- Ordering of the 16 heuristic sets: PAPER 0.63 → 0.71; Chung-Lu 0.01 → 0.50.

**Final tuned forest ("new forest"):** 300 trees, leaf size 50, all features per split, 66 features, centered label,
trained on random + hand-built sets.

## 7. Final results (200 fresh test graphs per family)

The new forest was plugged into the same four seed-selection techniques the old forest had used. Every method was
run on the same 200 fresh graphs per family. Paired difference to greedy max cascade (± 95% CI):

| Method | PAPER | vs cascade | Chung-Lu | vs cascade |
|---|---|---|---|---|
| Random set (average of 20) | 0.516 | −0.145 | 0.513 | −0.081 |
| Highest betweenness | 0.575 | −0.086 | 0.560 | −0.034 |
| Highest degree | 0.585 | −0.076 | 0.570 | −0.024 |
| **Greedy max cascade (the bar)** | 0.661 | 0 | 0.594 | 0 |
| Forest picks best of 20 random sets | 0.576 | −0.086 ± 0.011 | 0.542 | −0.052 ± 0.008 |
| Forest picks among 16 heuristic sets | 0.661 | +0.000 ± 0.007 | 0.603 | +0.009 ± 0.005 |
| Greedy cascade + forest lookahead | 0.669 | +0.007 ± 0.007 | 0.605 | +0.011 ± 0.005 |
| **Hill climb from highest degree (forest)** | **0.677** | **+0.016 ± 0.008** | 0.602 | +0.008 ± 0.006 |

**Old vs new forest, same technique, same graphs** (paired gain of the new forest ± 95% CI; Figure 12):

| Technique | PAPER old → new | gain | Chung-Lu old → new | gain |
|---|---|---|---|---|
| Forest picks best of 20 random sets | 0.564 → 0.576 | +0.011 ± 0.009 | 0.541 → 0.542 | +0.001 ± 0.006 |
| Forest picks among 16 heuristic sets | 0.650 → 0.661 | +0.011 ± 0.008 | 0.571 → 0.603 | +0.031 ± 0.006 |
| Greedy cascade + forest lookahead | 0.655 → 0.669 | +0.014 ± 0.008 | 0.603 → 0.605 | +0.001 ± 0.005 |
| Hill climb from highest degree | 0.627 → 0.677 | +0.051 ± 0.009 | 0.575 → 0.602 | +0.027 ± 0.006 |

Reading:
- The new forest improves every technique on PAPER, and the two weakest on Chung-Lu. The biggest jump is the hill
  climb, the technique that judges sets far from random ones. It goes from clearly losing to greedy max cascade to
  beating it, which is exactly what training on the hand-built sets was meant to fix (section 5e).
- Picking from 20 random sets barely improves. The limit there is the random pool, not the model.
- Best overall: the forest hill climb from highest degree on PAPER (+0.016 over the cascade, +0.10 over the original
  "pick best of 20 random", +0.09 over highest degree). On Chung-Lu, the three construction-based forest techniques
  are all about +0.01 over the cascade.
- Protocol notes:
  - "Random" and "picks best of 20" use 1 matcher run per set; the 20 random sets were each run once. Other rows use
    3 runs per set.
  - The old forest here is RF-40: the default forest (300 trees, leaf 50, square-root features) on the original 40
    features, trained on the random sets only.

## 8. Caveats and limitations (for the discussion section)

- The gains over greedy max cascade are small in absolute terms: +0.016 = about 6 more correctly matched vertices out
  of 400.
- On Chung-Lu, several methods beat the cascade by about 0.01 on these particular test graphs. On an earlier set of
  fresh graphs, the same kind of methods only tied it. So describe Chung-Lu as "among the best", not a clear win.
- The forest still cannot tell apart sets that are *all* good. Its rank correlation among near-cascade sets is about
  0.1–0.3. Adding 27,000 more training sets from that region barely helped, so the limit is what the G1-only
  features can see, plus matcher luck, not the amount of data.
- One seed count per family (PAPER 12, Chung-Lu 22), 400-vertex graphs, one matcher. We did not test whether the
  results transfer to other seed counts or other matchers (e.g. graspologic's seeded graph matching, SGM).
- The hand-built sets are hand-designed heuristics. The forest learned from them, so part of its gain comes from that
  domain knowledge.

## 9. Figures (in `figures/`), suggested order

| File | What it shows | Point it makes |
|---|---|---|
| `fig01a_seed_count_heatmap_PAPER.png`, `fig01b_..._ChungLu.png` | Heatmap. x = number of seeds (3–100), y = match ratio bins, colour = share of 300 runs. | Outcome rises with seed count. We fix the count where the average is about 0.5 (PAPER 12, Chung-Lu 22), where seed *choice* matters. |
| `fig02_ranking_honest_vs_cheater_PAPER.png` | Line plot: % of graphs whose model pick is among the true top k of 20, vs k. Lines: honest model (G1 + S1, 66 features), cheater (+ S2 and true matching), random pick (diagonal). | The honest model ranks far better than chance (top-1 19% vs 5%), but even cheating only reaches 31%. Ranking seed sets is hard. |
| `fig03_model_family_comparison.png` | Dot + interval plot of pooled differences in gain captured between model families (LambdaMART ranking loss, LightGBM, random forest). | All differences are about 0 ± 0.015: model choice doesn't matter, features do. |
| `fig04_score_vs_true_match_ratio_PAPER.png` | Two scatter plots for one fresh PAPER graph with 3000 random seed sets. Left: true match ratio vs cascade size after 3 steps. Right: vs a ridge-weighted feature sum. | Real but noisy signal (Spearman 0.17 / 0.36). The top 1% by score average about 0.62 vs 0.53 overall. |
| `fig05_first_live_test_pick_of_20.png` | Dot + 95% CI per method, two panels (Chung-Lu, PAPER), 100 test graphs. | The forest pick of 20 random beats random but loses to highest degree. |
| `fig06_random_sets_feature_coverage.png` | Horizontal bars: for each seed-set feature, the share of its possible range covered by a graph's 20 random sets (median over 1000 graphs). | Random training sets cover only ~20–25% of most features' range; the model never sees extreme sets. |
| `fig07_hand_built_sets_match_ratio.png` | Dot + 10th–90th percentile per hand-built set type, with lines for random mean / best and worst of 20, two panels. Right column: % of graphs where the set beats the best of 20 random. | Greedy max cascade is the best simple rule (0.660 / 0.600) and becomes the bar. |
| `fig08_old_forest_strategies.png` | Dot + 95% CI per method, 100 test graphs; heuristics grey, old-forest methods blue/orange. | With the old forest, model-guided strategies at best tie greedy max cascade; its hill climb loses. |
| `fig09_why_old_forest_hill_climb_fails.png` | Scatter in the plane mean seed degree (x) vs cascade size (y). Grey cloud = random training sets; arrows from highest degree to where each hill climb ends. | The old forest pulls sets back toward its random training data (no extrapolation). Motivates training on hand-built sets. |
| `fig10_what_made_forest_better.png` | Grouped horizontal bars: rank correlation of forest score with match ratio inside each development candidate pool, for 4 cumulative steps (old → 66 features → + hand-built sets → all features per split). | Hand-built training sets and the tuning sharply improve the forest's ordering, especially near good sets. |
| `fig11_final_methods.png` | **Headline.** Dot + 95% CI per method, two panels (PAPER, Chung-Lu), 200 fresh test graphs; text = mean and paired difference to greedy max cascade. Grey = heuristics, blue = techniques guided by the new forest. | Section 7. |
| `fig12_old_vs_new_forest.png` | For each of the 4 forest techniques: hollow orange = old forest, filled blue = new forest, arrow between; number = paired gain; grey line = greedy max cascade. | How much the new forest improved each technique. |

## 10. One-paragraph summary

A random forest trained only on random seed sets can rank seed sets better than chance, but not well enough to beat
simple heuristics. The good sets are never in a random pool, and the forest cannot extrapolate beyond the random sets
it was trained on. A hand-built rule, greedy maximisation of a 3-step G1 cascade, is a strong baseline. Training the
forest on random **plus hand-built** seed sets, with all 66 features and all features considered at every split, and
using it to guide a hill climb from the highest-degree set, gives the best seed sets we found. On 200 fresh graphs it
beats greedy max cascade (PAPER +0.016 ± 0.008, Chung-Lu +0.008 ± 0.006), beats the original "forest picks best of 20
random sets" by +0.11 / +0.06, and beats highest degree by +0.09 / +0.03. The remaining limit is that G1-only features
cannot tell apart seed sets that are all good.
