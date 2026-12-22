"""Figures + page + a copy of the results in the repo's outputs/ (run after xanalyze.py)."""
import shutil
import sys

import time
from pathlib import Path

import numpy as np
import pandas as pd

import xplots
import xpage
from xtreme import OUT

FINDINGS = (OUT / "findings.html").read_text(encoding="utf-8") if (OUT / "findings.html").exists() else ""

res = pd.read_csv(OUT / "comparison.csv")
plac = res[res.tier == "placebo"]
STRIP_LABELS = {
    "run.correct_first10": "Correct matches among the first 10 (the run)",
    "land.first_pick_p_correct": "Chance the first pick is right (needs S2)",
    "land.n_wrong_ge_max_correct": "Wrong pairs scoring >= best correct pair (needs S2)",
    "iboot.r3_final": "Shared-edge cascade, threshold 3: size (needs S2)",
    "land.correct_ge3": "Correct pairs starting at score >= 3 (needs S2)",
    "expect.correct_ge3": "G1 estimate of panel 5 (noise model)",
    "thin.r3_final_mean": "G1 stand-in for panel 4: thinned cascade (noise model)",
    "selfsim.success": "Success rate on G2s simulated from G1 (noise model)",
    "witness.n_ge3": "Vertices touching 3+ seeds in G1 (allowed)",
    "witness.pairs": "Shared neighbours over all seed pairs (allowed)",
    "repo.G1_avg_seed_pair_jaccard": "Seed-pair overlap, repo feature (allowed)",
    "boot.r3_gen2": "Cascade inside G1, threshold 3, step 2 (allowed)",
    "g1.deg_min": "Smallest degree in G1, whole graph (allowed)",
    "repo.G1_avg_seed_deg": "Average seed degree, repo feature (allowed)",
    "luck.rerun_success": "Share of re-runs that succeed (luck)",
}
STRIP_FEATURES = [
    "run.correct_first10", "land.first_pick_p_correct", "land.n_wrong_ge_max_correct", "iboot.r3_final",
    "land.correct_ge3", "expect.correct_ge3", "thin.r3_final_mean", "selfsim.success",
    "witness.n_ge3", "witness.pairs", "repo.G1_avg_seed_pair_jaccard", "boot.r3_gen2",
    "g1.deg_min", "repo.G1_avg_seed_deg", "luck.rerun_success", plac.loc[plac.sep_5v5.idxmax(), "feature"],
]
STRIP_LABELS[STRIP_FEATURES[-1]] = "A pure random number (placebo)"
ten = pd.read_pickle(OUT / "ten.pkl")
df = pd.read_pickle(OUT / "table.pkl")
ties = pd.read_pickle(OUT / "luck_ties.pkl")
runs = pd.read_pickle(OUT / "replay.pkl")
sub = df[df.graph_id < 60]

FIG = OUT / "fig"
FIG.mkdir(exist_ok=True)
for mode in ("light", "dark"):
    xplots.set_mode(mode)
    xplots.run_grid(ten, FIG / f"1_runs_{mode}.png")
    by_sep = lambda t, k: res[res.tier == t].head(k)
    seed_a = res[(res.tier.isin(["A", "A-sim"])) & ~res.graph_level]
    strongest = seed_a.reindex(seed_a.spearman_within.abs().sort_values(ascending=False).index).head(12)
    xplots.heatmap([
        ("C: the matcher run itself (splits them perfectly)", by_sep("C", 6)),
        ("B: needs S2 / the true matching (diagnostic only)", by_sep("B", 10)),
        ("A + A-sim: allowed features that split the 10 most", res[res.tier.isin(["A", "A-sim"])].head(14)),
        ("A + A-sim: allowed features strongest on all seed sets", strongest),
        ("placebo: pure noise, the 4 'luckiest'", by_sep("placebo", 4)),
    ], FIG / f"2_heatmap_{mode}.png",
        "5 best vs 5 worst ER seed sets, feature by feature")
    xplots.holdup(res, FIG / f"3_holdup_{mode}.png")
    xplots.strips(res, df, ten, STRIP_FEATURES, FIG / f"4_strips_{mode}.png", labels=STRIP_LABELS)
    xplots.luck(ties, sub, FIG / f"5_luck_{mode}.png")

CAPTIONS = {
    "1_runs": ("How the 10 runs started",
               "Each square is one match, in the order the matcher made it. The 5 best never make a mistake; "
               "the 5 worst are wrong from the very first match and never recover."),
    "2_heatmap": ("The features that split the 10 most cleanly, per tier",
                  "Cells: where each seed set sits among all seed sets (percentile). Right: the feature's Spearman "
                  "correlation with match ratio across all seed sets, the check on whether the split is real."),
    "3_holdup": ("Clean 5 vs 5 splits vs real signal",
                 "Each dot is a feature. Horizontal: how cleanly it splits the 5 best from the 5 worst. Vertical: "
                 "its correlation with match ratio on all seed sets. Grey dots are pure noise; they reach the "
                 "edges too, so only features that also sit high or low vertically mean anything."),
    "4_strips": ("Where the 10 fall in each distribution",
                 (OUT / "strips_explained.html").read_text(encoding="utf-8")),
    "5_luck": ("How much is luck?",
               "Same graphs, same seeds, fresh tie-break randomness. Left: the 145 seed sets tied at the extremes. "
               "Right: every seed set of graphs 0-59, 10 re-runs each."),
}
figures = [(f"fig-{k}", FIG / f"{k}_light.png", FIG / f"{k}_dark.png", v[0], v[1]) for k, v in CAPTIONS.items()]

gm = runs.groupby("graph_id").match_ratio.mean()
counts = {"best": 0, "worst": 0}
ten_rows = []
for _, t in ten.iterrows():
    counts[t["group"]] += 1
    ten_rows.append(dict(
        group=t["group"], label=f"{t['group']} {counts[t['group']]}", graph_id=int(t["graph_id"]),
        seed_set=int(t["seed_set"]), seeds=" ".join(map(str, sorted(t["seeds_G1"]))), match_ratio=t["match_ratio"],
        rerun=f"{round(t['luck.rerun_success'] * 100)} of 100", graph_mean=gm[t["graph_id"]]))
xpage.build(figures, FINDINGS, ten_rows, {
    "n_features": len(res), "pop_n": f"{int((df.graph_id < 500).sum()):,}",
    "n_perfect": int((ties.match_ratio == ties.match_ratio.max()).sum()),
    "n_floor": int((ties.match_ratio == ties.match_ratio.min()).sum()),
    "followup": (OUT / "followup.html").read_text(encoding="utf-8"),
})

# Copy results into the repo (light figures, csv, scripts)
dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs") / (time.strftime("%Y-%m-%d_%H-%M-%S") + "_er_extremes_5v5")
dest.mkdir(parents=True, exist_ok=True)
for p in FIG.glob("*_light.png"):
    shutil.copy(p, dest / p.name.replace("_light", ""))
shutil.copy(OUT / "comparison.csv", dest / "feature_comparison.csv")
for s in ("xtreme.py", "xfeat.py", "xanalyze.py", "xplots.py", "xpage.py", "xmake.py", "xround2.py"):
    shutil.copy(Path(__file__).parent / s, dest / s)
print("copied to", dest)
