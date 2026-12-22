# Final push: SGM twins of the headline figures + real-graph test (design)

## Context

The write-up (`ML Seeding Write-Up.pdf`) shows that a forest trained on random + hand-built seed sets, used to guide a hill
climb, beats greedy max cascade for **percolation** matching on PAPER and Chung-Lu. Two pieces finish the project:

1. **SGM twins of the headline figures.** The reader should be able to compare percolation and graspologic SGM. The SGM
   dataset already exists (`data/extended/sgm_dataset_{PAPER,ChungLu}.pkl`: 1000 training graphs x 20 random + up to 20
   hand-built sets, 66 features, SGM and percolation match ratios, at SGM's own seed counts PAPER 17 / Chung-Lu 34).
2. **Real graphs.** Test the seed selection methods on Enron, C. elegans and Wikipedia.

Agreed with the user (2026-12-21):
- SGM versions of **Fig 8a/8b** (final methods + seed overlap) and **Fig 9** (old vs new forest) only. The old-forest rows
  of Fig 9 also cover Fig 7. No SGM versions of Figs 1-6.
- Real data = the **Fishkind et al. "Seeded graph matching" (2019) pairs**.
- Real-graph forests = **transfer only**: the existing tuned PAPER / Chung-Lu forests, unchanged.
- Real-graph matcher = **percolation only**.

Facts checked during planning:
- Under SGM, greedy max cascade is also the best hand-built set on the training graphs (PAPER 0.739 vs random 0.490;
  Chung-Lu 0.666 vs 0.512), so it stays "the bar".
- The real pairs are one 122 KB file, `data-5-6.mat`, inside
  `https://www.cs.jhu.edu/~fparker9/phantom-alignment-strength/results/data-5-6.zip` (Phantom Alignment Strength paper's
  site; their Julia code loads the same keys and symmetrizes with `adj .| adj'`). Read in memory during planning:

  | Pair (G1 vs G2) | n | edges G1 / G2 | mean deg G1 | edge corr. | isolated in either |
  |---|---|---|---|---|---|
  | C. elegans chemical vs gap junction | 279 | 1961 / 514 | 14.1 | 0.17 | 26 |
  | Enron week 130 vs 131 | 184 | 378 / 377 | 4.1 | 0.87 | 39 |
  | Wikipedia English vs French | 1382 | 18857 / 14973 | 27.3 | 0.46 | 59 |

- Timing on the real pairs: percolation ~7.4 s per run on Wikipedia, 0.1 s on C. elegans; SGM 15-19 s on Wikipedia.
  At 50 random seeds on Wikipedia, percolation gets only 0.06 (SGM 0.58), so percolation will need many more seeds there.
  C. elegans is close to unmatchable (30 seeds: 0.12, about the seeds alone), as the literature reports.
- **Matcher size issue:** `ExpandWhenStuck.py` stores the `-n*n` mask in int16, which wraps. With numpy 1.26.4 the
  stored value is +31680 for n = 184, +1527 for n = 253 and +19143 for n = 1323. A positive mask breaks the matcher
  (masked pairs look like top candidates). It is fine for n = 145, 279, 400 and 1382. Handled by padding (below), not by
  editing the matcher.

---

## Part 1: SGM versions of Fig 8a/8b and Fig 9

New module **`investigations/sgm_final.py`**. Stages: `pilot`, `test`, `report`.

**Forests** (fit once per family, on the 1000 SGM training graphs; settings pre-declared, no re-tuning for SGM):
- *New forest (T1-SGM)*: `forest_tuning.Forest(case, SEARCH_SETTINGS["s1"]["T1"], train=df)`: random + hand-built rows
  (duplicates dropped via `duplicate_of`), label = SGM match ratio minus the graph's random-set mean, 66 features,
  leaf 50, `max_features=1.0`, 300 trees, seed 42. `df` = SGM dataset with `sgm_match_ratio` renamed to `match_ratio`,
  NaNs filled with `forest_tuning.FILL`.
- *Old forest (RF-40-SGM)*: `Forest` with `rows="R", label="c", feats="f40", msl=50, mf="sqrt", trees=200`, i.e. the
  same hyperparameters as `make_random_forest()` (the percolation Fig 9 old forest), on the 20,000 random rows.

**Test graphs:** the same 200 fresh graphs as the percolation final test (`M.graph_jobs(case, 200, BASE_SEED + 5)`), at
k = 17 (PAPER) / 34 (Chung-Lu). Per graph (`test_job`), reusing `forest_tuning.graph_context`, `build_strategy`,
`forest_scorer`, `set_run_seed`, and `sgm_seed_sweep.sgm_ratio`:
- 20 random sets, 1 SGM run each -> `random` (mean); `pick20:T1` and `rf40_pick20` = each forest's pick among the same
  20 (its 1-run result), as in the percolation protocol.
- Heuristics: `betweenness`, `deg_top`, `casc_t3`.
- New forest: `pick_heur:T1`, `lookahead:T1`, `hc_deg:T1`. Old forest: `pick_heur_rf40`, `lookahead_rf40`, `hc_deg_rf40`.
  Method names match `forest_tuning.FINAL_LABELS` / `OLD_NEW`, so the existing plot code works unchanged.
- 3 SGM runs per non-random set, seeded by the set (`set_run_seed`), so identical sets get identical runs.
- Rows store the seeds (overlap is computed from the test rows; no separate overlap stage).
- Saved in blocks of 50 graphs (`data/extended/sgm_final_test_<case>_partNN.pkl`, then joined), so a crash can resume.

**Cost:** ~47 SGM runs + method building per graph, ~150 s -> ~45 min per family on 12 processes, ~1.5 h total.
`pilot` = 3 graphs per family: timing, set sizes, and sanity (cascade and random means close to the training-set levels).

**Report** (`outputs/labelled_outputs/sgm_final/`):
- `final_methods_overlap_PAPER_SGM.png`, `..._ChungLu_SGM.png` (Fig 8a/8b twins), `seed_overlap_<tag>_SGM.csv`.
- `old_vs_new_forest_SGM.png` + CSV (Fig 9 twin).
- `test_summary_SGM.csv`: Table 1 twin (mean, paired difference to greedy max cascade ± 95% CI, win/loss shares).
- `README.md` with design, numbers and caveats. Copies for the write-up in `final_writeup/figures/`:
  `fig11a_final_methods_overlap_PAPER_SGM.png`, `fig11b_..._ChungLu_SGM.png`, `fig12_old_vs_new_forest_SGM.png`.

**Small changes to `investigations/forest_tuning.py`** (defaults keep the current output identical):
- `plot_methods_overlap(..., k=None, matcher=None)`: seed count and matcher name in the title / footnote.
- `plot_old_new(..., title=None)`.
- `overlap_matrix(case)` -> thin wrapper over a new `overlap_table(seeds, rand_sets, k)` that both modules use.

---

## Part 2: real graphs (percolation, transfer forests)

New module **`investigations/real_graphs.py`**. Stages: `fetch`, `describe`, `check`, `sweep`, `test`, `report`.

**`fetch`:** download the zip into a new empty `data/real/`, extract only `data-5-6.mat` (skip `__MACOSX/`), print and
record its SHA-256, and write `data/real/SOURCE.txt` (URL, date, hash, citations: Fishkind et al. 2019, Pattern
Recognition 87; Varshney et al. 2011; Priebe et al. 2005; Fishkind et al. "Phantom alignment strength"). Add
`data/real/` to `.gitignore`; third-party data stays out of git and the stage re-downloads it. Load with
`scipy.io.loadmat`, run with `python -I`.

**Pairs and preprocessing** (`load_pair(name)`):
- C. elegans: G1 = `A_elegans_chem`, G2 = `A_elegans_gap`. Enron: G1 = week 130, G2 = week 131 (the most correlated pair,
  the papers' main one). Wikipedia: G1 = English, G2 = French. G1 = the first graph, as in the papers.
- Symmetrize, binarize, zero the diagonal (same as the Phantom code).
- Drop vertices isolated in either graph (n = 253 / 145 / 1323). No structural method can match them, so they only
  lower every method by the same constant. [Correction 2026-12-22: Fishkind et al. did NOT do this; they used all 279 / 184 / 1382 vertices (plus padded-SGM variants on a largest component), SGM, a seed sweep, and scored non-seed vertices only. Dropping is our own choice.]
- Shuffle G2 with a fixed permutation per pair; the truth becomes `argsort(perm)`, as in the generators.
- Build the usual per-graph dict by splitting `M.load_graph` into "regenerate" + a new `M.graph_dict(G1, G2, perm, seed)`
  (`load_graph` output unchanged). For large n, `g["Af"]` may be a sparse CSR float32 matrix, since `cascade_scores`
  works unchanged with sparse @ dense; it is used only if `check` shows a speed-up and identical sets.

**Matcher padding** (`real_match_ratio`): if the int16 mask for n wraps above `-(2 * max degree + 1000)`, pad both
graphs with isolated dummy vertices to the smallest safe n'. Run the unmodified `graph_match_percolation`, assert no real
vertex is matched to a dummy, and score only the n real vertices. Dummy vertices never get marks, so the matcher's
candidates and RNG draws are unchanged and results equal an unwrapped matcher.

**`describe`:** `pairs.csv` (n before / after, edges, mean / max degree, clustering, edge correlation and shared-edge share
(descriptive only, uses the truth), padding used).

**`check`:** (1) padding equivalence: on a PAPER graph (n = 400) and on Enron (n = 145, no wrap), 30 seed sets padded vs
unpadded with the same RNG seed give identical permutations. (2) seconds per matcher run per pair. (3) on Wikipedia at a
provisional k: seconds for the 16 heuristic sets, one lookahead and one hill climb. Lookahead costs about k^2 cascade
evaluations, each n^3 dense, so it may take hours at k ~ 150. **Checkpoint:** if one Wikipedia lookahead is > 2 h, drop
lookahead rows for Wikipedia (or use the sparse cascade if verified identical) and say so.

**`sweep` (seed count per pair):** coarse grid of counts up to n/4 (e.g. C. elegans / Enron 3-60; Wikipedia 20-330),
100 random sets per count, 1 run each. Then 300 sets at the 5 integers around the 0.5 crossing, as in `sgm_seed_sweep`.
- Rule: the count whose random-set mean is closest to 0.5 (the project rule).
- Fallback, if the mean never reaches 0.5 by n/4 (likely C. elegans, maybe Wikipedia): the count with the largest SD
  across random sets, i.e. where seed choice moves the outcome most.
- Choosing k on the real pair is an evaluation choice applied equally to all methods; no model sees it.
- Outputs: `sweep_<pair>.csv` and `seed_sweep.png` (mean ± 95% CI and SD vs seed count, chosen k marked).
- **Checkpoint:** show the sweep and proposed k per pair; the user confirms before `test`.

**Forests (transfer, unchanged):** `forest_tuning.fit_forests(case, {"T1": SEARCH_SETTINGS["s1"]["T1"]})` for PAPER and
Chung-Lu: percolation labels, trained at 12 / 22 seeds on 400-vertex graphs. Nothing is fit on the real pairs.

**`test` (per pair, at its k):**
- Reference: 500 random sets, 1 run each (distribution + mean).
- Heuristics: highest degree, highest betweenness, greedy max cascade. The 16 heuristic sets are computed once per pair
  and cached.
- For each transfer forest (PAPER-T1, Chung-Lu-T1), the four Table 1 techniques: picks best of 20 random, picks among 16
  heuristic sets, cascade + lookahead, hill climb from highest degree.
- Only one graph, so the uncertainty comes from matcher luck and the methods' own randomness. Deterministic sets get 20
  runs each. Randomized methods (best of 20, hill climb) are repeated B = 20 times with different method seeds, 5 runs
  each, and summarized per repeat.
- Jobs are units of (pair, method, repeat) so the single graph still uses all 12 processes.
- Results: `data/extended/real_graphs_test_<pair>.pkl`.
- Cost: C. elegans / Enron minutes. Wikipedia ~1,000-1,500 runs x 7.4 s / 12 ≈ 15 min, plus 80 hill climbs (~20 min) and
  the lookaheads (decided at the check).

**`report`** (`outputs/labelled_outputs/real_graphs/`):
- `real_graphs_methods.png`: one panel per pair. Dot = mean, line = 95% CI; shaded band = 10th-90th percentile of the 500
  random sets; text = mean and difference to greedy max cascade. Grey = heuristics; blue = PAPER-trained forest;
  a second colour = Chung-Lu-trained forest. Styled like Fig 8.
- `real_graphs_summary.csv`: mean, CI, difference vs cascade (Welch CI), percentile among the random sets.
- `pairs.csv`, `seed_sweep.png`, `README.md`.
- Copies `fig13_real_graphs.png` and `fig13a_real_graph_seed_sweep.png` into `final_writeup/figures/`.

---

## Files

| File | Change |
|---|---|
| `investigations/sgm_final.py` | new (Part 1) |
| `investigations/real_graphs.py` | new (Part 2) |
| `investigations/forest_tuning.py` | small plot / overlap parameterisation, defaults unchanged |
| `investigations/model_seeding.py` | `graph_dict` split out of `load_graph`, output unchanged |
| `.gitignore` | add `data/real/` |
| `CLAUDE.md` | rows for the two modules, `data/real/`, the padding rule |
| `outputs/labelled_outputs/final_push/DESIGN.md` | this document, saved first |
| `outputs/labelled_outputs/final_writeup/PROJECT_BRIEF.md` | new sections for the SGM and real-graph results |

Not touched: `ExpandWhenStuck.py`, `utils/SeedingMethods.py`, existing caches and results.

## Verification

- `forest_tuning` refactor: re-run `python -m investigations.forest_tuning overlap` and `final`; the CSVs must be
  byte-identical to the committed ones (`git diff` empty on CSVs).
- `graph_dict` split: `load_graph` on 3 seeds equals the old output (arrays and feature dicts).
- SGM pilot: set sizes k, random-set SGM mean near the training value (0.49 / 0.51), cascade near 0.74 / 0.67.
- SGM full test: the random and cascade rows are consistent with the training-set levels, and the same set gets the same
  3 runs across methods.
- Real graphs: padding equivalence test passes; Enron and C. elegans heuristic sets identical with dense vs sparse
  `Af` (if sparse is used); `describe` reproduces the planning numbers above.
- Run everything with `"/c/Users/chito/anaconda3/envs/ML-Seeding/python.exe" -m investigations.<module> <stage>`. Long
  stages run in the background.

## Order of work and checkpoints

1. Save this design to `final_push/DESIGN.md`.
2. Part 1: code -> pilot -> full test (background, ~1.5 h) -> report. **Checkpoint:** SGM Table 1 / figures with the user.
3. Part 2: fetch -> describe -> check. **Checkpoint:** timings / lookahead decision. Then sweep. **Checkpoint:** seed
   counts. Then test -> report. **Checkpoint:** results.
4. Update `CLAUDE.md`, the project brief and memory. Commit only when asked.

## Caveats for the write-up

- SGM reuses the percolation-tuned forest settings (no SGM tuning); SGM is run with graspologic defaults.
- Real-graph CIs reflect matcher luck and method randomness on **one** graph pair each, not variation across graphs.
- Transfer forests were trained on 400-vertex synthetic graphs at 12 / 22 seeds. On real graphs of other size, density
  and seed count, their features are partly outside the training range, and a forest cannot extrapolate (the report's
  own finding), so weak transfer is a plausible, reportable outcome.
- C. elegans (edge correlation 0.17) may be unmatchable by percolation at any sensible seed count; it then serves as a
  negative control.
- Dropping vertices isolated in either graph uses the known alignment; it is dataset definition, applied the same way for
  every method.
