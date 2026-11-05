"""PAPER, mean seed degree, all 1000 graphs: ribbon of the 20 cached sets vs top-12 / bottom-12 degree sets,
and the normalized position of all 20,000 sets in [bottom, top]."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from single_feature_pickers import load, OUT
from ExpandWhenStuck import graph_match_percolation
from FeatureEngineering.data import build_grouped_jobs
from utils.Graphs import gen_PAPER_graphs
from utils.SeedingMethods import random_seeds

N_SEEDS, K = 12, 20
FEAT = "G1_avg_seed_deg"
INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"

df = load("gen_PAPER_graphs")
jobs = build_grouped_jobs([gen_PAPER_graphs], [random_seeds], [N_SEEDS], [graph_match_percolation], 1000, K)
V = df[FEAT].to_numpy().reshape(-1, K)
top, bottom = np.empty(1000), np.empty(1000)
max_err = 0.0
for job in jobs:
    gid = job["index"]
    np.random.seed(job["seed"])
    G1, _, _ = job["graph_gen_func"]()
    deg = np.sort((np.asarray(G1) > 0).sum(1))
    top[gid], bottom[gid] = deg[-N_SEEDS:].mean(), deg[:N_SEEDS].mean()
    if gid % 50 == 0:  # spot check: recomputed = cached
        s = df.loc[df.graph_id == gid, "seeds"].iloc[0]
        d = (np.asarray(G1) > 0).sum(1)[np.array(s.split(), dtype=int)].mean()
        max_err = max(max_err, abs(d - V[gid, 0]))
print(f"spot check max |recomputed - cached|: {max_err:.1e}")

pos = (V - bottom[:, None]) / (top - bottom)[:, None]
cover = (V.max(1) - V.min(1)) / (top - bottom)
print(f"top-12 {top.min():.1f}-{top.max():.1f}, bottom-12 {bottom.min():.2f}-{bottom.max():.2f}")
print(f"normalized position: median {np.median(pos):.3f}, 99th pct {np.quantile(pos, .99):.3f}, max {pos.max():.3f}; "
      f"share of sets above 0.5: {(pos > 0.5).mean():.4f}")
print(f"per-graph coverage: median {np.median(cover):.3f}, 10th-90th pct {np.quantile(cover, .1):.3f}-{np.quantile(cover, .9):.3f}")
pd.DataFrame({"graph_id": np.arange(1000), "top12": top, "bottom12": bottom, "set_min": V.min(1),
              "set_median": np.median(V, 1), "set_max": V.max(1), "coverage": cover}).to_csv(
    OUT / "spread_paper_degree_all.csv", index=False)

o = np.argsort(np.median(V, 1))
x = np.arange(1000)
fig, a1 = plt.subplots(figsize=(12, 5.4))
a1.fill_between(x, V.min(1)[o], V.max(1)[o], color=BLUE, alpha=0.25, lw=0, step="mid",
                label="range of the 20 cached random sets (min to max)")
a1.plot(x, np.median(V, 1)[o], color=BLUE, lw=1.2, label="median of the 20 sets")
a1.plot(x, top[o], color=INK, lw=0.8, label="12 highest-degree vertices (highest possible)")
a1.plot(x, bottom[o], color=MUTED, lw=1.2, ls="--", label="12 lowest-degree vertices (lowest possible)")
a1.set_xlim(0, 999)
a1.set_xlabel("All 1000 PAPER graphs, sorted by the median of their 20 sets", color=INK)
a1.set_ylabel("Mean degree of the 12 seeds (in G1)", color=INK)
a1.legend(frameon=True, facecolor="white", edgecolor="none", loc="center left", bbox_to_anchor=(0.01, 0.6), fontsize=9)
for s_ in ["top", "right"]:
    a1.spines[s_].set_visible(False)
a1.grid(axis="y", color=GRID, lw=0.8)
a1.set_axisbelow(True)
a1.tick_params(colors=MUTED)
a1.set_title(f"PAPER: random seed sets cover a median {np.median(cover):.0%} of the possible range of mean seed degree "
             f"(all 1000 graphs)", loc="left", color=INK, fontsize=12)
fig.savefig(OUT / "spread_paper_degree_all.png", dpi=160, bbox_inches="tight")
