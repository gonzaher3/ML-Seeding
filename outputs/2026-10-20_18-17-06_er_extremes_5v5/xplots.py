"""Scratch plots for the ER extremes deep dive."""
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import numpy as np
import pandas as pd

from xtreme import OUT

MODES = {
    "light": dict(SURFACE="#fcfcfb", INK="#0b0b0b", INK2="#52514e", MUTED="#898781", GRID="#e1e0d9",
                  AXIS="#c3c2b7", BEST="#2a78d6", WORST="#eb6834", NEUTRAL="#f0efec",
                  DIV=["#9e2b2a", "#e34948", "#f0efec", "#2a78d6", "#104281"]),
    "dark": dict(SURFACE="#1a1a19", INK="#f0efec", INK2="#c3c2b7", MUTED="#898781", GRID="#2c2c2a",
                 AXIS="#5a5955", BEST="#3987e5", WORST="#d95926", NEUTRAL="#383835",
                 DIV=["#f0a3a2", "#e66767", "#383835", "#3987e5", "#9ec5f4"]),
}


def set_mode(mode):
    """Colour tokens + matplotlib defaults for one theme."""
    g = globals()
    for k, v in MODES[mode].items():
        if k != "DIV":
            g[k] = v
    d = MODES[mode]["DIV"]
    g["DIVERGING"] = LinearSegmentedColormap.from_list("pct", list(zip([0, 0.25, 0.5, 0.75, 1], d)))
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "grid.color": GRID, "legend.labelcolor": INK2,
    })

TIER_TITLES = {
    "C": "C: the matcher run itself",
    "B": "B: uses S2 / the true matching (diagnostic only)",
    "A-sim": "A-sim: G1 + simulated G2 (needs known p, rho)",
    "A": "A: allowed (G1 + S1, whole-graph stats)",
    "placebo": "placebo: pure noise",
}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    "axes.grid": True, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "legend.frameon": False,
})
set_mode("light")


def short(name, width=44):
    return name if len(name) <= width else name[:width - 1] + "…"


def heatmap(blocks, path, title):
    """blocks = [(heading, rows of comparison.csv)]; cells = percentile of each seed set in the population."""
    pct_cols = [f"best{i}_pct" for i in range(1, 6)] + [f"worst{i}_pct" for i in range(1, 6)]
    P, labels, heads, r = [], [], [], []
    for heading, b in blocks:
        heads.append(len(labels))
        P.append(np.full(10, np.nan))
        labels.append(heading)
        r.append(np.nan)
        P.extend(b[pct_cols].to_numpy(float))
        labels.extend(short(f) for f in b.feature)
        r.extend(b["spearman_all"].to_numpy(float))
    P, r = np.array(P), np.array(r)

    h = 0.24 * len(labels) + 1.6
    fig = plt.figure(figsize=(11.5, h))
    gs = fig.add_gridspec(1, 3, width_ratios=[10, 0.25, 3.2], wspace=0.04, top=1 - 1.05 / h, bottom=0.8 / h)
    ax = fig.add_subplot(gs[0])
    axb = fig.add_subplot(gs[2], sharey=ax)

    cmap = DIVERGING.copy()
    cmap.set_bad(SURFACE)
    ax.imshow(np.ma.masked_invalid(P), aspect="auto", cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
    ax.grid(False)
    for x in np.arange(-0.5, 10, 1):
        ax.axvline(x, color=SURFACE, lw=1.5)
    ax.axvline(4.5, color=SURFACE, lw=5)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in heads:
        t = ax.get_yticklabels()[i]
        t.set_fontweight("bold")
        t.set_fontsize(8.5)
        t.set_color(INK)
    ax.set_xticks(range(10), [f"best {i}" for i in range(1, 6)] + [f"worst {i}" for i in range(1, 6)],
                  fontsize=8.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    ok = np.isfinite(r)
    axb.barh(np.flatnonzero(ok), r[ok], height=0.55, color=[BEST if v >= 0 else WORST for v in r[ok]])
    for i in np.flatnonzero(ok):
        v = r[i]
        axb.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:+.2f}", va="center",
                 ha="left" if v >= 0 else "right", fontsize=7.5, color=INK2)
    axb.axvline(0, color=AXIS, lw=1)
    axb.set_xlim(-1.15, 1.15)
    axb.tick_params(axis="y", left=False, labelleft=False)
    axb.set_xlabel("Spearman with match ratio,\nall seed sets in 500 graphs", fontsize=8)
    axb.xaxis.set_label_position("top")
    axb.xaxis.tick_top()
    axb.grid(axis="y", visible=False)

    cax = fig.add_axes([0.13, 0.3 / h, 0.35, 0.13 / h])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(0, 100)), cax=cax,
                      orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_label("cell = where this seed set sits among all seed sets (percentile)", fontsize=8, color=INK2)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, y=1 - 0.12 / h)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def holdup(res, path):
    """Small multiples by tier: 5v5 separation (x) vs all-data Spearman (y), placebo in grey."""
    panels = [("A", False, "A: allowed, seed-set features"), ("A", True, "A: allowed, whole-graph features"),
              ("A-sim", None, TIER_TITLES["A-sim"]), ("B", None, TIER_TITLES["B"]), ("C", None, TIER_TITLES["C"])]
    plac = res[res.tier == "placebo"]
    fig, axes = plt.subplots(1, 5, figsize=(19, 4.6), sharex=True, sharey=True)
    for ax, (tier, glevel, title) in zip(axes, panels):
        sub = res[res.tier == tier]
        if glevel is not None:
            sub = sub[sub.graph_level == glevel]
        x = lambda d: 2 * d.auc_5v5 - 1
        ax.scatter(x(plac), plac.spearman_all, s=22, color=AXIS, edgecolor=SURFACE, lw=1,
                   label="placebo (pure noise)", zorder=2)
        ax.scatter(x(sub), sub.spearman_all, s=26, color=BEST, edgecolor=SURFACE, lw=1,
                   label="features in this tier", zorder=3)
        top = sub.reindex(sub.spearman_all.abs().sort_values(ascending=False).index).head(3)
        for j, (_, r) in enumerate(top.iterrows()):
            ax.annotate(f"{short(r.feature, 30)} ({r.spearman_all:+.2f})", (2 * r.auc_5v5 - 1, r.spearman_all),
                        xytext=(-1.0, 0.9 - 0.12 * j), textcoords="data", fontsize=7, color=INK2,
                        ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8, shrinkA=2, shrinkB=3))
        ax.axhline(0, color=AXIS, lw=1)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_title(f"{title}\n({len(sub)} features)", fontsize=9, loc="left")
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xlabel("5 vs 5 separation\n(-1 = all worst above all best, +1 = reverse)")
    axes[0].set_ylabel("Spearman with match ratio on all seed sets")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("A clean 5 vs 5 split is easy to get by chance (grey dots are pure noise); "
                 "a real signal also sits away from 0 on the vertical axis", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_grid(ten, path, n_first=60):
    """First matches of each chosen run: correct / wrong / not reached."""
    G = np.full((10, n_first), 2)
    labels = []
    for i, r in enumerate(ten.itertuples()):
        e = np.asarray(r.early_correct)[:n_first]
        G[i, :len(e)] = e
        labels.append(f"{r.group} (graph {r.graph_id}, set {r.seed_set})  match ratio {r.match_ratio:.3f}")
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.imshow(G, cmap=ListedColormap([WORST, BEST, NEUTRAL]), vmin=0, vmax=2, aspect="auto",
              interpolation="nearest")
    ax.grid(False)
    for x in np.arange(-0.5, n_first, 1):
        ax.axvline(x, color=SURFACE, lw=1)
    for y in np.arange(-0.5, 10, 1):
        ax.axhline(y, color=SURFACE, lw=2)
    ax.axhline(4.5, color=SURFACE, lw=6)
    ax.set_yticks(range(10), labels, fontsize=8)
    ax.set_xticks(np.arange(0, n_first, 5), np.arange(1, n_first + 1, 5))
    ax.set_xlabel("match number, in the order the matcher made them")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BEST, WORST)]
    ax.legend(h, ["correct match", "wrong match"], loc="upper left", bbox_to_anchor=(0, -0.18), ncol=2, fontsize=8)
    ax.set_title("How the 10 chosen runs started: the best ones never make an early mistake, "
                 "the worst ones go wrong immediately", loc="left", fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def luck(ties, sub, path):
    """Left: re-run success of the tied extreme rows. Right: re-run success across a random population."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    ax = axes[0]
    bins = np.arange(-0.025, 1.05, 0.05)  # one bin per possible share of 20 re-runs
    for mr, color, name in [(ties.match_ratio.max(), BEST, "perfect single run (1.0)"),
                            (ties.match_ratio.min(), WORST, "floor single run (0.0225)")]:
        v = ties.loc[ties.match_ratio == mr, "rerun_success"]
        ax.hist(v, bins=bins, color=color, alpha=0.85, rwidth=0.85, label=f"{name}, n={len(v)}")
    ax.set_xlabel("share of 20 fresh re-runs (new tie-break randomness) that reach match ratio >= 0.9")
    ax.set_ylabel("seed sets")
    ax.set_title("The tied extremes: how repeatable is each outcome?", loc="left", fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[1]
    succ = sub.match_ratio >= 0.5
    bins = np.arange(-0.05, 1.1, 0.1)  # one bin per possible share of 10 re-runs
    ax.hist([sub.loc[succ, "luck.rerun_success"], sub.loc[~succ, "luck.rerun_success"]], bins=bins,
            color=[BEST, WORST], stacked=True, rwidth=0.85,
            label=["original run succeeded (>= 0.5)", "original run failed (< 0.5)"])
    ax.set_xlabel("share of 10 fresh re-runs that reach match ratio >= 0.9")
    ax.set_ylabel("seed sets")
    ax.set_title(f"All {len(sub)} seed sets of graphs 0-{sub.graph_id.max()}: same seeds, re-run",
                 loc="left", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def strips(res, df, ten, feats, path, ncols=4, labels=None):
    """Population histogram per feature, with the 5 best (blue) and 5 worst (orange) marked.
    labels: optional plain-language title per feature."""
    labels = labels or {}
    nrows = int(np.ceil(len(feats) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.75 * nrows))
    for i, (ax, f) in enumerate(zip(axes.ravel(), feats), start=1):
        r = res.set_index("feature").loc[f]
        pop = df.loc[df.graph_id < 500, f].dropna()
        if f.startswith(("luck.", "selfsim.")):
            pop = df.loc[df.graph_id < 60, f].dropna()
        ax.hist(pop, bins=40, color=AXIS, rwidth=0.9)
        top = ax.get_ylim()[1]
        for g, color, yy in [("best", BEST, 1.08), ("worst", WORST, 1.2)]:
            v = ten.loc[ten.group == g, f]
            ax.scatter(v, np.full(len(v), top * yy), s=34, color=color, edgecolor=SURFACE, lw=1.5, zorder=3,
                       clip_on=False)
        ax.set_ylim(0, top * 1.3)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{i}. {labels.get(f, f)}", fontsize=8.5, loc="left", fontweight="bold", pad=17)
        ax.text(0, 1.02, f"{short(f, 34)}  ·  5v5 split {2 * r.auc_5v5 - 1:+.2f}  ·  Spearman {r.spearman_all:+.2f}",
                transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
    for ax in axes.ravel()[len(feats):]:
        ax.set_visible(False)
    h = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=7) for c in (BEST, WORST)]
    fig.legend(h + [plt.Rectangle((0, 0), 1, 1, color=AXIS)],
               ["one of the 5 best seed sets", "one of the 5 worst seed sets", "all seed sets (how common each value is)"],
               loc="upper right", ncol=3, fontsize=9)
    fig.suptitle("Where the 10 seed sets fall in each feature's distribution", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
