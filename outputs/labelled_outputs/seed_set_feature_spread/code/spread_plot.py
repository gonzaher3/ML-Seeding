"""
Seed-set feature spread, plot step. Reads spread_library_<name>.pkl + the cached datasets and draws, per
generator, ribbon figures (<= 3 panels, exact (a) and estimated (b) features never mixed) and a summary.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from single_feature_pickers import load, ROOT
from spread_compute import GENS, LIBRARY_SETS

SCRATCH = Path(__file__).parent
DEST = Path(ROOT) / "outputs" / "labelled_outputs" / "seed_set_feature_spread"
INK, MUTED, GRID, BLUE, VIOLET = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#6250d6"

# (a): exact extremes -> (set giving the highest value, set giving the lowest)
EXACT = {
    "G1_avg_seed_deg": ("deg_top", "deg_bottom"), "G1_max_seed_deg": ("deg_top", "deg_bottom"),
    "G1_min_seed_deg": ("deg_top", "deg_bottom"), "G1_seed_deg_std": ("degstd_max", "degstd_min"),
    "G1_avg_seed_neighbor_deg": ("nbrdeg_top", "nbrdeg_bottom"),
    "extra_seed_harmonic_mean": ("harm_top", "harm_bottom"),
    "G1_avg_seed_clustering": ("clust_top", "clust_bottom"), "G1_seed_clustering_std": ("cluststd_max", "cluststd_min"),
    "extra_seeds_deg_le1": ("deg_bottom", "deg_top"), "extra_seeds_outside_lcc": ("outlcc_max", "outlcc_min"),
}
GROUPS_A = [["G1_avg_seed_deg", "G1_max_seed_deg", "G1_min_seed_deg"],
            ["G1_seed_deg_std", "G1_avg_seed_neighbor_deg", "extra_seed_harmonic_mean"],
            ["G1_avg_seed_clustering", "G1_seed_clustering_std"],
            ["extra_seeds_deg_le1", "extra_seeds_outside_lcc"]]
GROUPS_B = [["G1_avg_seed_pairwise_dist", "G1_max_seed_pairwise_dist", "G1_min_seed_pairwise_dist"],
            ["G1_seed_exposure", "G1_avg_dist_to_seeds", "G1_std_dist_to_seeds"],
            ["G1_max_dist_to_seeds", "extra_nearest_seed_dist_reachable", "extra_three_hop_seed_count"],
            ["G1_avg_seed_two_hop_size", "extra_seed_nonseed_deg_mean", "extra_seed_seed_edges"],
            ["extra_strong2", "extra_strong3", "extra_max_seed_nbrs"],
            ["extra_witness_overlap", "extra_witness_pair_mass", "extra_adamic_adar"],
            ["G1_avg_seed_pair_jaccard", "G1_seed_coverage_entropy", "G1_seed_signature_entropy"],
            ["G1_seed_signature_entropy_active", "extra_signature_unique_r3", "extra_crowding_pairs"],
            ["extra_cascade_r2_step2", "extra_cascade_r2_step3", "extra_cascade_r2_final"],
            ["extra_cascade_r2_steps", "extra_cascade_r3_step2", "extra_cascade_r3_final"],
            ["extra_cascade_r3_steps", "extra_W2_edges", "extra_W3_W2_edges"],
            ["extra_next_ge3", "extra_crowding_deg"]]
LABELS = {
    "G1_avg_seed_deg": "mean seed degree", "G1_max_seed_deg": "max seed degree", "G1_min_seed_deg": "min seed degree",
    "G1_seed_deg_std": "SD of seed degrees", "G1_avg_seed_neighbor_deg": "mean neighbour degree of seeds",
    "extra_seed_harmonic_mean": "mean harmonic centrality of seeds", "G1_avg_seed_clustering": "mean seed clustering",
    "G1_seed_clustering_std": "SD of seed clustering", "extra_seeds_deg_le1": "seeds with degree <= 1",
    "extra_seeds_outside_lcc": "seeds outside the largest component",
    "G1_avg_seed_pairwise_dist": "mean seed-to-seed distance", "G1_max_seed_pairwise_dist": "max seed-to-seed distance",
    "G1_min_seed_pairwise_dist": "min seed-to-seed distance", "G1_seed_exposure": "exposure (fraction of vertices next to a seed)",
    "G1_avg_dist_to_seeds": "mean distance to nearest seed", "G1_std_dist_to_seeds": "SD of distance to nearest seed",
    "G1_max_dist_to_seeds": "max distance to nearest seed",
    "extra_nearest_seed_dist_reachable": "mean distance to nearest seed (reachable vertices)",
    "extra_three_hop_seed_count": "seeds within 3 hops of a vertex (mean)",
    "G1_avg_seed_two_hop_size": "seeds' 2-hop neighbourhood size (mean)",
    "extra_seed_nonseed_deg_mean": "seed degree to non-seeds (mean)", "extra_seed_seed_edges": "seed-seed edges",
    "extra_strong2": "non-seeds with >= 2 seed neighbours (strong2)", "extra_strong3": "non-seeds with >= 3 seed neighbours (strong3)",
    "extra_max_seed_nbrs": "max seed neighbours of a non-seed", "extra_witness_overlap": "witness overlap",
    "extra_witness_pair_mass": "witness pair mass", "extra_adamic_adar": "Adamic-Adar over seed pairs",
    "G1_avg_seed_pair_jaccard": "seed-pair neighbourhood Jaccard", "G1_seed_coverage_entropy": "seed coverage entropy",
    "G1_seed_signature_entropy": "seed-signature entropy",
    "G1_seed_signature_entropy_active": "seed-signature entropy (vertices touching >= 2 seeds)",
    "extra_signature_unique_r3": "vertices with a unique seed-distance signature", "extra_crowding_pairs": "crowding (seed pairs)",
    "extra_cascade_r2_step2": "2-neighbour cascade, size after 2 steps", "extra_cascade_r2_step3": "2-neighbour cascade, size after 3 steps",
    "extra_cascade_r2_final": "2-neighbour cascade, final size", "extra_cascade_r2_steps": "2-neighbour cascade, number of steps",
    "extra_cascade_r3_step2": "3-neighbour cascade, size after 2 steps", "extra_cascade_r3_final": "3-neighbour cascade, final size",
    "extra_cascade_r3_steps": "3-neighbour cascade, number of steps", "extra_W2_edges": "edges among likely early matches (W2)",
    "extra_W3_W2_edges": "edges W3-W2", "extra_next_ge3": "next vertices with >= 3 likely-match neighbours",
    "extra_crowding_deg": "crowding (seed degrees)",
}
assert set(EXACT) == {f for g in GROUPS_A for f in g} and len(LABELS) == 45


def lines(name):
    """Per feature: (V (1000x20 random), top, bottom, top_src, bottom_src, exact)."""
    gen, k = GENS[name]
    df = load(gen.__name__)
    lib = pd.read_pickle(SCRATCH / f"spread_library_{name}.pkl").sort_values(["graph_id", "set_name"])
    names = lib["set_name"].unique()
    out, checks = {}, []
    for f in LABELS:
        V = df[f].to_numpy(float).reshape(-1, 20)
        if np.nanmax(V.max(1) - V.min(1)) == 0 and df.groupby("graph_id")[f].nunique().max() == 1:
            continue  # constant within every graph
        Lv = lib.pivot(index="graph_id", columns="set_name", values=f)[names].to_numpy(float)
        if f in EXACT:
            hi, lo = EXACT[f]
            top, bottom = Lv[:, list(names).index(hi)], Lv[:, list(names).index(lo)]
            allv = np.concatenate([V, Lv], 1)
            viol = int(((np.nanmax(allv, 1) > top + 1e-9) | (np.nanmin(allv, 1) < bottom - 1e-9)).sum())
            checks.append((f, viol))
            ts, bs = np.full(1000, hi, object), np.full(1000, lo, object)
        else:
            allv = np.concatenate([Lv, V], 1)
            src = np.array(list(names) + ["random"] * 20, object)
            top, bottom = np.nanmax(allv, 1), np.nanmin(allv, 1)
            ts, bs = src[np.nanargmax(allv, 1)], src[np.nanargmin(allv, 1)]
        out[f] = (V, top, bottom, ts, bs, f in EXACT)
    return out, checks


def share(src):
    s = pd.Series(src).value_counts(normalize=True)
    return s.index[0], s.iloc[0]


def summarize(name, L):
    rows = []
    for f, (V, top, bottom, ts, bs, exact) in L.items():
        rng = top - bottom
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = np.where(rng > 0, (V.max(1) - V.min(1)) / rng, np.nan)
        (t1, t2), (b1, b2) = share(ts), share(bs)
        rows.append({"generator": name, "feature": f, "label": LABELS[f], "kind": "a_exact" if exact else "b_estimate",
                     "median_coverage": np.nanmedian(cov), "p10_coverage": np.nanquantile(cov, .1),
                     "p90_coverage": np.nanquantile(cov, .9), "graphs_zero_range": int((rng == 0).sum()),
                     "random_reaches_top": float(np.mean(V.max(1) >= top - 1e-9)),
                     "random_reaches_bottom": float(np.mean(V.min(1) <= bottom + 1e-9)),
                     "top_source": t1, "top_source_share": t2, "bottom_source": b1, "bottom_source_share": b2})
    return pd.DataFrame(rows)


def ribbon(ax, f, V, top, bottom, ts, bs, exact, cov_med):
    o = np.argsort(np.median(V, 1), kind="stable")
    x = np.arange(len(V))
    c_top, c_bot = (INK, MUTED) if exact else (VIOLET, VIOLET)
    ax.fill_between(x, V.min(1)[o], V.max(1)[o], color=BLUE, alpha=0.25, lw=0, step="mid",
                    label="range of the 20 cached random sets")
    ax.plot(x, np.median(V, 1)[o], color=BLUE, lw=1.2, label="median of the 20 sets")
    if exact:
        lt, lb = "highest possible (exact)", "lowest possible (exact)"
    else:
        (t1, t2), (b1, b2) = share(ts), share(bs)
        lt = f"highest found (estimate; mostly {t1}, {t2:.0%} of graphs)"
        lb = f"lowest found (estimate; mostly {b1}, {b2:.0%} of graphs)"
    ax.plot(x, top[o], color=c_top, lw=0.8, label=lt)
    ax.plot(x, bottom[o], color=c_bot, lw=1.1, ls="--", label=lb)
    ax.set_xlim(0, len(V) - 1)
    ax.set_title(f"{LABELS[f]}  ({f})   random sets cover a median {cov_med:.0%} of the "
                 f"{'possible' if exact else 'found'} range", loc="left", color=INK, fontsize=10.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.005, 1.0))


def figures(name, L, summ):
    gen, k = GENS[name]
    d = DEST / name.replace("-", "")
    d.mkdir(parents=True, exist_ok=True)
    cov = summ.set_index("feature")["median_coverage"]
    for tag, groups in [("a_exact", GROUPS_A), ("b_estimate", GROUPS_B)]:
        for gi, group in enumerate(groups, 1):
            feats = [f for f in group if f in L]
            if not feats:
                continue
            fig, axes = plt.subplots(len(feats), 1, figsize=(12, 3.6 * len(feats)), squeeze=False)
            for ax, f in zip(axes[:, 0], feats):
                ribbon(ax, f, *L[f], cov[f])
            axes[-1, 0].set_xlabel(f"All 1000 {name} graphs ({k} seeds), sorted by the median of their 20 sets "
                                   "(separately in each panel)", color=INK)
            kind = ("exact extremes: sorting a per-vertex value" if tag == "a_exact" else
                    "estimated extremes: most extreme of 20 constructed sets + the 20 random sets")
            fig.suptitle(f"{name}: spread of the 20 random seed sets per graph vs {kind}", x=0.01, ha="left",
                         color=INK, fontsize=12, y=1.0)
            fig.tight_layout()
            fig.savefig(d / f"{tag}_{gi:02d}.png", dpi=140, bbox_inches="tight")
            plt.close(fig)


def summary_plot(summ):
    fig, axes = plt.subplots(1, 2, figsize=(16, 12), sharey=False, gridspec_kw={"wspace": 0.95})
    for ax, (name, s) in zip(axes, summ.groupby("generator", sort=False)):
        s = s.sort_values("median_coverage")
        colors = [INK if k == "a_exact" else VIOLET for k in s["kind"]]
        y = np.arange(len(s))
        ax.barh(y, s["median_coverage"], color=colors, height=0.7)
        ax.errorbar(s["median_coverage"], y, xerr=[s["median_coverage"] - s["p10_coverage"],
                    s["p90_coverage"] - s["median_coverage"]], fmt="none", ecolor=MUTED, elinewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(s["label"], fontsize=8.5, color=INK)
        ax.set_xlim(0, 1)
        ax.set_title(f"{name} ({GENS[name][1]} seeds)", loc="left", color=INK)
        ax.set_xlabel("Share of the range covered by a graph's 20 random sets\n(median over 1000 graphs; whisker = 10th-90th pct)",
                      color=INK, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=INK, label="exact range (a)"),
                        Patch(color=VIOLET, label="estimated range (b): true range may be wider, so true coverage may be lower")],
               loc="upper left", bbox_to_anchor=(0.01, 0.975), ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("How much of each feature's range do the 20 random seed sets per graph cover?", x=0.01, ha="left",
                 color=INK, fontsize=13, y=1.0)
    fig.savefig(DEST / "summary_coverage.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    summs = []
    for name in GENS:
        L, checks = lines(name)
        bad = [c for c in checks if c[1]]
        print(f"[{name}] {len(L)} features; exact-line violations: {bad if bad else 'none'}")
        summ = summarize(name, L)
        summs.append(summ)
        figures(name, L, summ)
    summ = pd.concat(summs)
    summ.to_csv(DEST / "coverage_summary.csv", index=False)
    summary_plot(summ)
    pd.set_option("display.width", 250)
    print(summ[["generator", "feature", "kind", "median_coverage", "p10_coverage", "p90_coverage", "graphs_zero_range",
                "random_reaches_top", "top_source", "top_source_share", "bottom_source", "bottom_source_share"]]
          .round(3).to_string(index=False))
