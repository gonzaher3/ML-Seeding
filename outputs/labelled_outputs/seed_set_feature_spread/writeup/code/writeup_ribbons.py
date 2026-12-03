"""
Write-up version of the ribbon plots: 2 features (mean seed degree, cascade after 3 steps) x 2 generators.
Band = range of the 20 cached random sets per graph; lines = highest / lowest value over the random sets and the
20 constructed sets (exact for mean seed degree). Run from the repo root with the ML-Seeding env.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
from spread_plot import load, ROOT  # noqa: E402

GENS = {"PAPER": ("gen_PAPER_graphs", 12), "Chung-Lu": ("gen_chung_lu_graphs", 22)}
FEATS = {"G1_avg_seed_deg": ("Mean seed degree", "highest possible", "lowest possible"),
         "extra_cascade_r2_step3": ("Cascade size after 3 steps (share of vertices)",
                                    "highest found (greedy max cascade)", "lowest found")}
INK, MUTED, GRID, BLUE, TOP = "#191919", "#666666", "#e7e7e7", "#257de0", "#0e3d7e"


def data(name, f):
    df = load(GENS[name][0])
    lib = pd.read_pickle(Path(ROOT) / "data" / "extended" / f"spread_library_{name}.pkl")
    R = df[f].to_numpy(float).reshape(-1, 20)
    C = lib.pivot(index="graph_id", columns="set_name", values=f).to_numpy(float)
    A = np.concatenate([R, C], 1)
    return R, np.nanmax(A, 1), np.nanmin(A, 1)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4))
    rows = []
    for c, name in enumerate(GENS):
        for r, (f, (lab, _, _)) in enumerate(FEATS.items()):
            ax = axes[r, c]
            R, hi, lo = data(name, f)
            o = np.argsort(np.median(R, 1), kind="stable")
            x = np.arange(len(R))
            cov = np.nanmedian((R.max(1) - R.min(1)) / (hi - lo))
            rows.append({"generator": name, "feature": f, "median_coverage": cov})
            ax.fill_between(x, R.min(1)[o], R.max(1)[o], color=BLUE, alpha=0.3, lw=0, step="mid")
            ax.plot(x, np.median(R, 1)[o], color=BLUE, lw=1.3)
            ax.plot(x, hi[o], color=TOP, lw=0.7)
            ax.plot(x, lo[o], color=MUTED, lw=1.1, ls="--")
            ax.set_xlim(0, len(R) - 1)
            ax.set_ylim(0, None)
            ax.set_title(f"{name} ({GENS[name][1]} seeds): {lab}\nrandom sets cover a median {cov:.0%} of the range",
                         loc="left", fontsize=10, color=INK)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8.5)
            if r == 1:
                ax.set_xlabel("1000 training graphs, sorted by the median of their 20 random sets", fontsize=9,
                              color=MUTED)
    handles = [Patch(color=BLUE, alpha=0.3, label="range of the graph's 20 random seed sets"),
               Line2D([], [], color=BLUE, lw=1.3, label="median of the 20 random sets"),
               Line2D([], [], color=TOP, lw=0.9, label="highest value (ceiling)"),
               Line2D([], [], color=MUTED, lw=1.1, ls="--", label="lowest value (floor)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("Random seed sets explore only a thin slice of what is possible", x=0.01, ha="left", fontsize=12,
                 color=INK)
    fig.text(0.01, 0.005, "Ceiling / floor: mean seed degree = exact (the 12 / 22 highest- or lowest-degree vertices); "
             "cascade = most extreme of the 20 hand-built sets and the 20 random sets (ceiling "
             "usually the greedy max cascade set).", fontsize=7.8, color=MUTED)
    fig.tight_layout(rect=(0, 0.025, 1, 0.92))
    out = HERE.parent / "feature_spread_writeup.png"
    fig.savefig(out, dpi=150)
    pd.DataFrame(rows).round(3).to_csv(HERE.parent / "feature_spread_writeup.csv", index=False)
    print(out)


if __name__ == "__main__":
    main()
