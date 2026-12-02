# Model-guided seeding: follow-ups (2026-11-18)

Code: `investigations/model_seeding_followup.py` (stages `why`, `hdforest`, `replicate`, `plots`).
Builds on `../README.md` (the model-guided seeding investigation).

## 1. Why the forest-guided hill climb fails (`why_hill_climb.png`, `why_out_of_range.csv`)

DEV search sets (60 graphs per generator), no new matcher runs. Starting from highest degree, the
forest-guided climb moves the set **back toward the random sets the forest was trained on** (mean seed
degree 17.0 -> 7.9 on PAPER) and gains no cascade (0.12 -> 0.12). The ridge-guided climb keeps more degree
(11.3) and gains cascade (0.25, close to greedy max cascade's 0.28).

Share of the forest's 19 seed-set features outside the range of its training data:

| Final set | PAPER | Chung-Lu |
|---|---|---|
| Highest degree (start) | 47% | 16% |
| Hill climb, forest | **7%** | **8%** |
| Hill climb, ridge | 22% | 16% |
| Greedy max cascade | 10% | 10% |

So the forest does not exploit blind spots far outside its data; it trusts only what it has seen, and in
its data the best sets look like "good random sets". The better sets (more cascade, more diverse seed
neighbourhoods: signature entropy above anything in the random training sets) lie outside that range.

## 2. "Train where you search" pilot (`hdforest_ranking_<gen>.csv`, `hdforest_hill_climb_<gen>.csv`)

Same forest (RF-40 features, default settings) trained instead on random sets that favour high-degree
vertices: the DEV library's uniform, degree-weighted, top-3k-degree-subset and highest-degree-tweak sets
(340 per graph, one matcher run each, label centered within graph). 5-fold by DEV graph: trained on 48 graphs,
tested on the 12 held out. These are random sets from a different distribution, not the 20 constructed
extreme sets of the 2026-11-03 experiment.

Ranking on held-out DEV graphs (within-graph rank correlation with the true match ratio), original forest
-> high-degree forest:

| Pool | PAPER | Chung-Lu |
|---|---|---|
| degree-weighted random | 0.20 -> 0.34 | 0.16 -> 0.24 |
| subsets of top-3k degree | 0.17 -> 0.28 | 0.05 -> 0.15 |
| tweaks of highest degree | 0.14 -> 0.24 | 0.02 -> 0.09 |
| 16 heuristic sets | 0.62 -> 0.42 | 0.05 -> 0.38 |
| uniform random | 0.30 -> 0.27 | 0.29 -> 0.28 |

Hill climb from highest degree on the 60 DEV graphs (difference to greedy max cascade): original forest
-0.039 / -0.021, **high-degree forest -0.003 / -0.007**, ridge +0.017 / +0.006 (PAPER / Chung-Lu).
Training where it searches closes most of the forest's gap (from 48 training graphs only), up to a tie.

## 3. Replication on 100 fresh graphs (`replicate_methods.png`, `replicate_<gen>.csv`)

New graphs (`BASE_SEED + 4`, never used before), 3 matcher runs per set, methods fixed in advance. The
high-degree forest was trained on all 60 DEV graphs. Difference to greedy max cascade (95% CI):

| Method | PAPER | Chung-Lu |
|---|---|---|
| Hill climb from highest degree (ridge) | **+0.023 ± 0.011** | +0.001 ± 0.009 |
| Greedy cascade + forest lookahead | +0.009 ± 0.011 | +0.004 ± 0.008 |
| Highest degree, no two seeds adjacent | -0.004 ± 0.011 | +0.003 ± 0.007 |
| Hill climb, forest trained on high-degree sets | -0.005 ± 0.012 | -0.007 ± 0.009 |
| Hill climb from highest degree (forest) | -0.030 ± 0.014 | -0.026 ± 0.009 |
| Highest degree | -0.065 ± 0.012 | -0.023 ± 0.009 |
| Forest picks best of 20 random (current) | -0.088 ± 0.016 | -0.055 ± 0.013 |

- **PAPER: the ridge hill climb replicates and gets stronger** (test graphs +0.014, fresh graphs +0.023).
  It is not just "de-duplicated hubs": the no-two-adjacent control only ties greedy max cascade.
- **Chung-Lu: the ridge win does not replicate** (test +0.012 ± 0.007, fresh +0.001 ± 0.009; about +0.006
  over both). On Chung-Lu several methods tie greedy max cascade and none clearly beats it.
- **Forest-only:** the lookahead ties greedy max cascade on both generators again; the forest hill climb is
  worse again (-0.026 to -0.041 in all four test / replication comparisons).

## Corrected overall picture

- Best forest-only strategy: greedy cascade + forest lookahead, a tie with greedy max cascade everywhere.
- Ridge-guided hill climb from highest degree: a real gain on PAPER (~+0.02), a tie on Chung-Lu.
- The forest is limited by what it was trained on, not by its form: trained on high-degree random sets,
  its hill climb goes from clearly worse to a tie.
