"""Prototype: PAPER, mean seed degree. 20 cached random sets per graph vs top-12 / bottom-12 degree sets."""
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

N_SEEDS, N_SHOW = 12, 40
FEAT = "G1_avg_seed_deg"
INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"

df = load("gen_PAPER_graphs")
jobs = build_grouped_jobs([gen_PAPER_graphs], [random_seeds], [N_SEEDS], [graph_match_percolation], 1000, 20)
rng = np.random.default_rng(0)
ids = np.sort(rng.choice(1000, N_SHOW, replace=False))

rows, max_err = [], 0.0
for gid in ids:
    job = jobs[gid]
    assert job["index"] == gid
    np.random.seed(job["seed"])
    G1, _, _ = job["graph_gen_func"]()
    deg = (np.asarray(G1) > 0).sum(1)
    g = df[df.graph_id == gid]
    for s, cached in zip(g["seeds"], g[FEAT]):  # check: recomputed = cached
        max_err = max(max_err, abs(deg[np.array(s.split(), dtype=int)].mean() - cached))
    order = np.sort(deg)
    rows.append({"graph_id": gid, "values": g[FEAT].to_numpy(), "top": order[-N_SEEDS:].mean(),
                 "bottom": order[:N_SEEDS].mean(), "graph_mean_deg": deg.mean(), "max_deg": deg.max()})
print(f"max |recomputed - cached| over {N_SHOW * 20} sets: {max_err:.2e}")

r = pd.DataFrame(rows)
r["mid"] = r["values"].apply(np.mean)
r = r.sort_values("mid").reset_index(drop=True)
vals = np.concatenate(r["values"].to_numpy())
print(f"20 random sets: values {vals.min():.2f}-{vals.max():.2f}, mean within-graph range "
      f"{r['values'].apply(np.ptp).mean():.2f}; top-12 {r.top.min():.1f}-{r.top.max():.1f}; "
      f"bottom-12 {r.bottom.min():.2f}-{r.bottom.max():.2f}")
r["share_of_range"] = r["values"].apply(np.ptp) / (r.top - r.bottom)
print(f"share of [bottom, top] covered by the 20 sets: median {r.share_of_range.median():.3f}")

fig, ax = plt.subplots(figsize=(12, 5.5))
for i, row in r.iterrows():
    ax.plot([i, i], [row.bottom, row.top], color=GRID, lw=1, zorder=1)
    ax.scatter(np.full(20, i), row["values"], s=14, color=BLUE, alpha=0.55, lw=0, zorder=2,
               label="20 cached random seed sets" if i == 0 else None)
    ax.scatter(i, row.top, marker="*", s=90, color=INK, zorder=3, label="12 highest-degree vertices" if i == 0 else None)
    ax.scatter(i, row.bottom, marker="v", s=40, color=MUTED, zorder=3, label="12 lowest-degree vertices" if i == 0 else None)
ax.set_xticks([])
ax.set_xlabel(f"{N_SHOW} PAPER graphs (random sample of the 1000), sorted by the mean of their 20 sets", color=INK)
ax.set_ylabel("Mean degree of the 12 seeds (in G1)", color=INK)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED)
ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1, loc="center left", bbox_to_anchor=(0.01, 0.62), fontsize=9.5)
ax.set_title(f"Random seed sets cover a median {r.share_of_range.median():.0%} of the possible range of mean seed degree (PAPER)",
             loc="left", color=INK, fontsize=12)
fig.savefig(OUT / "spread_prototype_paper_degree.png", dpi=160, bbox_inches="tight")
