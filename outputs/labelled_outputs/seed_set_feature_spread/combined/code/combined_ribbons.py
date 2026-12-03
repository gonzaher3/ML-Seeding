"""
Ribbon plots for the combined set library: per graph, the 20 cached random sets + the 20 constructed
sets (data/extended/spread_library_<name>.pkl). Same features / groups as ../../code/spread_plot.py.
Adds an evenness measure: largest empty gap between a graph's sorted 40 values, as a share of its range.
Run from the repo root with the ML-Seeding env.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
from spread_plot import LABELS, GROUPS_A, GROUPS_B, EXACT, load, ROOT  # noqa: E402

DEST = HERE.parent
GENS = {"PAPER": ("gen_PAPER_graphs", 12), "Chung-Lu": ("gen_chung_lu_graphs", 22)}
INK, MUTED, GRID, BLUE, VIOLET, ORANGE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#6250d6", "#d9822b"


def max_gap(vals, lo, hi):
    """Largest empty stretch between sorted values (ends included), as a share of hi - lo."""
    s = np.sort(vals, 1)
    pts = np.concatenate([lo[:, None], s, hi[:, None]], 1)
    rng = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(rng > 0, np.nanmax(np.diff(pts, axis=1), 1) / rng, np.nan)


def build(name):
    gen, _ = GENS[name]
    df = load(gen)
    lib = pd.read_pickle(Path(ROOT) / "data" / "extended" / f"spread_library_{name}.pkl")
    names = sorted(lib["set_name"].unique())
    out = {}
    for f in LABELS:
        R = df[f].to_numpy(float).reshape(-1, 20)
        C = lib.pivot(index="graph_id", columns="set_name", values=f)[names].to_numpy(float)
        A = np.concatenate([R, C], 1)
        lo, hi = np.nanmin(A, 1), np.nanmax(A, 1)
        if np.all(hi - lo == 0):
            continue  # constant on every graph
        out[f] = dict(R=R, C=C, lo=lo, hi=hi, exact=f in EXACT,
                      gap_rand=max_gap(R, lo, hi), gap_all=max_gap(A, lo, hi))
    return out


def ribbon(ax, f, d):
    R, C, lo, hi = d["R"], d["C"], d["lo"], d["hi"]
    o = np.argsort(np.nanmedian(np.concatenate([R, C], 1), 1), kind="stable")
    x = np.arange(len(R))
    ax.fill_between(x, lo[o], hi[o], color=VIOLET, alpha=0.12, lw=0, step="mid",
                    label="range of all 40 sets (20 random + 20 constructed)")
    ax.fill_between(x, R.min(1)[o], R.max(1)[o], color=BLUE, alpha=0.35, lw=0, step="mid",
                    label="range of the 20 random sets")
    xs = np.repeat(x[:, None], C.shape[1], 1)
    ax.scatter(xs.ravel(), C[o].ravel(), s=1.2, color=VIOLET, alpha=0.35, lw=0, label="each constructed set")
    ax.set_xlim(0, len(R) - 1)
    ax.set_title(f"{LABELS[f]}  ({f})   largest empty gap: median {np.nanmedian(d['gap_all']):.0%} of range "
                 f"(random only: {np.nanmedian(d['gap_rand']):.0%})", loc="left", color=INK, fontsize=10.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.005, 1.0), markerscale=6)


def figures(name, L):
    k = GENS[name][1]
    d = DEST / name.replace("-", "")
    d.mkdir(parents=True, exist_ok=True)
    for tag, groups in [("a_exact", GROUPS_A), ("b_estimate", GROUPS_B)]:
        for gi, group in enumerate(groups, 1):
            feats = [f for f in group if f in L]
            if not feats:
                continue
            fig, axes = plt.subplots(len(feats), 1, figsize=(12, 3.6 * len(feats)), squeeze=False)
            for ax, f in zip(axes[:, 0], feats):
                ribbon(ax, f, L[f])
            axes[-1, 0].set_xlabel(f"All 1000 {name} graphs ({k} seeds), sorted by the median of their 40 sets "
                                   "(separately in each panel)", color=INK)
            fig.suptitle(f"{name}: 20 random + 20 constructed seed sets per graph", x=0.01, ha="left",
                         color=INK, fontsize=12, y=1.0)
            fig.tight_layout()
            fig.savefig(d / f"{tag}_{gi:02d}.png", dpi=140, bbox_inches="tight")
            plt.close(fig)


def summary(all_L):
    rows = []
    for name, L in all_L.items():
        for f, d in L.items():
            rows.append({"generator": name, "feature": f, "label": LABELS[f],
                         "kind": "a_exact" if d["exact"] else "b_estimate",
                         "median_gap_random_only": np.nanmedian(d["gap_rand"]),
                         "median_gap_all40": np.nanmedian(d["gap_all"]),
                         "p90_gap_all40": np.nanquantile(d["gap_all"], .9)})
    s = pd.DataFrame(rows)
    s.to_csv(DEST / "gap_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(16, 12), gridspec_kw={"wspace": 0.95})
    for ax, (name, g) in zip(axes, s.groupby("generator", sort=False)):
        g = g.sort_values("median_gap_all40", ascending=False)
        y = np.arange(len(g))
        ax.barh(y, g["median_gap_random_only"], color=BLUE, alpha=0.35, height=0.75, label="20 random sets only")
        ax.barh(y, g["median_gap_all40"], color=VIOLET, height=0.45, label="all 40 sets")
        ax.axvline(1 / 39, color=ORANGE, lw=1, ls="--", label="perfectly even 40 sets (1/39)")
        ax.set_yticks(y)
        ax.set_yticklabels([("* " if k == "a_exact" else "") + l for k, l in zip(g["kind"], g["label"])],
                           fontsize=8.5, color=INK)
        ax.set_xlim(0, 1)
        ax.set_title(f"{name} ({GENS[name][1]} seeds)", loc="left", color=INK)
        ax.set_xlabel("Largest empty gap in a graph's values, as a share of its full range\n"
                      "(median over 1000 graphs; lower = more even; * = exact range)", color=INK, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Adding the 20 constructed sets: how evenly do the 40 sets fill each feature's range?",
                 x=0.01, ha="left", color=INK, fontsize=13, y=1.0)
    fig.savefig(DEST / "summary_gap.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return s


if __name__ == "__main__":
    all_L = {}
    for name in GENS:
        all_L[name] = build(name)
        figures(name, all_L[name])
        print(f"[{name}] {len(all_L[name])} features plotted")
    s = summary(all_L)
    pd.set_option("display.width", 200)
    print(s.drop(columns="label").round(3).to_string(index=False))
