"""How do the constructed seed sets match vs the 20 random sets on the same graph? (PAPER, Chung-Lu)"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from single_feature_pickers import load, ROOT
from spread_compute import GENS

SCRATCH = Path(__file__).parent
DEST = Path(ROOT) / "outputs" / "labelled_outputs" / "seed_set_feature_spread"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"PAPER": "#2a78d6", "Chung-Lu": "#eb6834"}
NAMES = {
    "deg_top": "highest degree", "deg_bottom": "lowest degree",
    "degstd_max": "largest SD of degree", "degstd_min": "smallest SD of degree",
    "nbrdeg_top": "highest neighbour degree", "nbrdeg_bottom": "lowest neighbour degree",
    "clust_top": "highest clustering", "clust_bottom": "lowest clustering",
    "cluststd_max": "largest SD of clustering", "cluststd_min": "smallest SD of clustering",
    "harm_top": "highest harmonic centrality", "harm_bottom": "lowest harmonic centrality",
    "outlcc_max": "outside largest component first", "outlcc_min": "inside largest component first",
    "cascade_max": "greedy max cascade", "cascade_min": "greedy min cascade",
    "spread_max": "most spread out", "spread_min": "most clustered together",
    "strong2_max": "greedy max strong2", "strong2_min": "greedy min strong2",
}


def table(name):
    gen, _ = GENS[name]
    df = load(gen.__name__)
    R = df["match_ratio"].to_numpy().reshape(-1, 20)
    m = pd.read_pickle(SCRATCH / f"spread_library_{name}_match.pkl")
    M = m.pivot(index="graph_id", columns="set_name", values="match_ratio")
    rmean, rbest = R.mean(1), R.max(1)
    rows = []
    for s in M.columns:
        v = M[s].to_numpy()
        d = v - rmean
        rows.append({"generator": name, "set_name": s, "label": NAMES[s], "mean_match_ratio": v.mean(),
                     "p10": np.quantile(v, .1), "p90": np.quantile(v, .9),
                     "diff_vs_random_mean": d.mean(), "diff_se": d.std(ddof=1) / np.sqrt(len(d)),
                     "share_above_random_mean": (v > rmean).mean(), "share_beats_best_of_20": (v > rbest).mean(),
                     "share_below_worst_of_20": (v < R.min(1)).mean()})
    ref = {"random_mean": rmean.mean(), "best_of_20": rbest.mean(), "worst_of_20": R.min(1).mean(),
           "random_p10": np.quantile(R, .1), "random_p90": np.quantile(R, .9)}
    return pd.DataFrame(rows), ref


def plot(tabs, refs):
    order = tabs[0].sort_values("mean_match_ratio", ascending=False)["set_name"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), sharey=True, gridspec_kw={"wspace": 0.16})
    y = np.arange(len(order))
    for ax, t, (name, ref) in zip(axes, tabs, refs.items()):
        t = t.set_index("set_name").loc[order]
        c = COLORS[name]
        ax.axvspan(ref["random_p10"], ref["random_p90"], color=c, alpha=0.08, lw=0)
        ax.axvline(ref["random_mean"], color=c, lw=1.5, label=f"random set, mean ({ref['random_mean']:.3f})")
        ax.axvline(ref["best_of_20"], color=c, lw=1.5, ls="--", label=f"best of the 20 random, mean ({ref['best_of_20']:.3f})")
        ax.axvline(ref["worst_of_20"], color=c, lw=1.5, ls=":", label=f"worst of the 20 random, mean ({ref['worst_of_20']:.3f})")
        ax.hlines(y, t["p10"], t["p90"], color=MUTED, lw=1.2)
        ax.plot(t["mean_match_ratio"], y, "o", color=INK, ms=6, mec="white", mew=1, label="constructed set: mean (line = 10th-90th pct)")
        for yi, (_, r) in zip(y, t.iterrows()):
            ax.text(1.01, yi, f"{r.share_beats_best_of_20:.0%}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8, color=MUTED)
        ax.text(1.01, 1.0, "beats best of\n20 random", transform=ax.transAxes, fontsize=7.5,
                color=MUTED, va="bottom")
        ax.set_xlim(0, 1)
        ax.set_title(f"{name} ({GENS[name][1]} seeds)", loc="left", color=INK)
        ax.set_xlabel("Match ratio (1000 graphs; shaded = 10th-90th pct of all random sets)", color=INK, fontsize=9.5)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=8.5, ncol=2)
    axes[0].invert_yaxis()
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([NAMES[s] for s in order], color=INK, fontsize=9.5)
    fig.suptitle("How do the constructed seed sets match, compared with the 20 random sets on the same graph?",
                 x=0.01, ha="left", color=INK, fontsize=12.5)
    fig.savefig(DEST / "constructed_sets_match_ratio.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    tabs, refs = [], {}
    for name in GENS:
        t, ref = table(name)
        tabs.append(t)
        refs[name] = ref
        print(f"\n=== {name}: random mean {ref['random_mean']:.3f}, best of 20 {ref['best_of_20']:.3f}, worst {ref['worst_of_20']:.3f}")
        print(t.sort_values("mean_match_ratio", ascending=False).drop(columns=["generator", "label"]).round(3).to_string(index=False))
    pd.concat(tabs).to_csv(DEST / "constructed_sets_match_ratio.csv", index=False)
    plot(tabs, refs)
