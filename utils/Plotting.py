from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from config import *
import matplotlib.pyplot as plt
import scipy.stats as st


# All graphs from one run of the program are saved together, under a folder
# stamped with when that run started. Only used when config.SAVE_PLOTS is True.
OUTPUT_ROOT = Path(__file__).resolve().parent.parent / "outputs"
_run_dir = None


def _get_run_dir():
    """
    This run's timestamped output folder, created lazily on the first saved
    plot and reused for every plot saved for the rest of the process.
    """
    global _run_dir

    if _run_dir is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        _run_dir = OUTPUT_ROOT / timestamp
        _run_dir.mkdir(parents=True, exist_ok=True)
        print(f"[plot] saving graphs to {_run_dir}")

    return _run_dir


def _sanitize(text):
    """Turns an arbitrary label (func name, metric name, ...) into a filename-safe fragment."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(text))


def _save_and_close(base_name):
    """
    Displays the current figure (plt.show()) if config.SAVE_PLOTS is False;
    otherwise saves it as a PNG in this run's output folder and closes it.
    """
    if not SAVE_PLOTS:
        plt.show()
        return

    run_dir = _get_run_dir()
    path = run_dir / f"{base_name}.png"

    counter = 2
    while path.exists():
        path = run_dir / f"{base_name}_{counter}.png"
        counter += 1

    plt.savefig(path)
    plt.close()
    print(f"[plot] saved {path}")


def plot_results(results, seed_nums_list=SEED_COUNTS):
    """
    Plots mean accuracy and 95% confidence intervals.

    Parameters
    ----------
    results:
        {
            label:
                {
                    n_seeds:
                        [accuracy scores]
                }
        }

    seed_nums_list:
        list of seed counts tested
    """

    plt.figure(figsize=(10,6))

    for alg in results:

        means = []
        ci_lower = []
        ci_upper = []

        for s in seed_nums_list:

            data = results[alg][s]

            mean_val = np.mean(data)

            se = st.sem(data) if len(data) > 1 else 0
            ci = 1.96 * se

            means.append(mean_val)
            ci_lower.append(mean_val-ci)
            ci_upper.append(mean_val+ci)


        plt.plot(
            seed_nums_list,
            means,
            marker='o',
            label=alg
        )

        plt.fill_between(
            seed_nums_list,
            ci_lower,
            ci_upper,
            alpha=0.2
        )


    plt.xlabel("Number of Seeds")
    plt.ylabel("Match Ratio")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    labels = "_".join(_sanitize(alg) for alg in results)
    _save_and_close(f"match_ratio_vs_seed_count_{labels}" if labels else "match_ratio_vs_seed_count")

    
def format_for_plotting(grouped_results, label_key):
    """
    Converts grouped experiment results into the format expected by plot_results.

    Parameters
    ----------
    grouped_results : list
        Output of run_experiments()

    label_key : str
        Which field should become the plot legend.
        Examples:
            "algorithm"
            "seeding_func"
            "graph_gen_func"
    """

    results = {}

    for experiment in grouped_results:

        label = experiment[label_key].__name__
        seed_count = experiment["seed_count"]

        if label not in results:
            results[label] = {}

        results[label][seed_count] = experiment["scores"]

    return results

def plot_degree_rank(adjacency_matrices, labels, title=None):
    """
    Plots each graph's degree sequence sorted descending (rank on the x-axis,
    degree on the y-axis), overlaid on one figure -- a homogeneous/ER-like
    graph shows a flat, tight curve; hub structure shows a heavy tail. Takes
    raw numpy adjacency matrices directly (what graph_gen_func() returns),
    no networkx conversion needed.
    """

    plt.figure(figsize=(8, 5))

    for adj, label in zip(adjacency_matrices, labels):
        degrees = np.sort(adj.sum(axis=1))[::-1]
        plt.plot(degrees, label=label)

    plt.xlabel("Rank")
    plt.ylabel("Degree")
    if title:
        plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    name = "degree_rank_" + "_".join(_sanitize(l) for l in labels)
    _save_and_close(name)


def plot_match_ratio_by_seed_count(
    df,
    seed_nums_list=SEED_COUNTS,
    seed_col="num_seeds",
    score_col="match_ratio",
    bins=10,
    graph_label=None
):
    """
    Plots one match-ratio histogram per seed count, from a cached feature
    dataset (FeatureEngineering.dataset_cache), one row per trial.

    Parameters
    ----------
    df : pd.DataFrame
        Cached feature dataset with at least seed_col and score_col columns.

    seed_nums_list : list
        Seed counts to plot one histogram for. Values with no matching rows
        are skipped.

    bins : int
        Number of histogram bins, spanning the full [0, 1] match ratio range.

    graph_label : str, optional
        Name of the graph generator these trials came from (e.g.
        "gen_chung_lu_graphs"), shown in the title and filename
        so the plot is identifiable on its own. Omit to leave unlabeled.

    If seed_col is not a column in df (e.g. num_seeds was dropped once the
    dataset was fixed to a single seed count), there is nothing to group by --
    plots one histogram over the whole score_col instead.
    """

    label_suffix = f", {graph_label}" if graph_label else ""
    filename_infix = f"_{_sanitize(graph_label)}" if graph_label else ""

    if seed_col not in df.columns:
        scores = df[score_col]

        plt.figure(figsize=(8, 5))
        plt.hist(scores, bins=bins, range=(0, 1), edgecolor="black")

        plt.xlabel("Match Ratio")
        plt.ylabel("Number of Trials")
        plt.title(f"Match Ratio Distribution (trials={len(scores)}{label_suffix})")

        plt.grid(True)
        plt.tight_layout()
        _save_and_close(f"match_ratio_hist{filename_infix}")
        return

    for s in seed_nums_list:

        scores = df.loc[df[seed_col] == s, score_col]

        if scores.empty:
            print(f"[plot] no rows for {seed_col}={s}, skipping")
            continue

        plt.figure(figsize=(8, 5))
        plt.hist(scores, bins=bins, range=(0, 1), edgecolor="black")

        plt.xlabel("Match Ratio")
        plt.ylabel("Number of Trials")
        plt.title(f"Match Ratio Distribution ({s} seeds, trials={len(scores)}{label_suffix})")

        plt.grid(True)
        plt.tight_layout()
        _save_and_close(f"match_ratio_hist{filename_infix}_seeds_{s}")


def plot_match_ratio_heatmap_by_seed_count(
    df,
    seed_nums_list=SEED_COUNTS,
    seed_col="num_seeds",
    score_col="match_ratio",
    bins=10,
    graph_label=None
):
    """
    Combines the per-seed-count match-ratio histograms
    (plot_match_ratio_by_seed_count) into a single heatmap: x-axis = seed
    count, y-axis = match_ratio bucket, color = fraction of that seed
    count's trials landing in that bucket. Same np.histogram counts as the
    separate histograms, just laid out as columns side by side instead of N
    separate bar charts -- a bimodal split shows as two separated color
    bands in a column, and how that pattern shifts across seed counts is
    visible in one image instead of scanning several PNGs.

    Parameters mirror plot_match_ratio_by_seed_count. Seed counts with no
    matching rows are skipped (same as the per-seed-count histograms); if
    fewer than one seed count has data, nothing is plotted.
    """

    label_suffix = f" ({graph_label})" if graph_label else ""
    filename_infix = f"_{_sanitize(graph_label)}" if graph_label else ""

    bin_edges = np.linspace(0, 1, bins + 1)
    columns = []
    used_seed_counts = []
    trial_counts = []

    for s in seed_nums_list:

        scores = df.loc[df[seed_col] == s, score_col]

        if scores.empty:
            print(f"[plot] no rows for {seed_col}={s}, skipping")
            continue

        counts, _ = np.histogram(scores, bins=bin_edges)
        columns.append(counts / counts.sum())
        used_seed_counts.append(s)
        trial_counts.append(int(counts.sum()))

    if not columns:
        print("[plot] no seed counts had data, skipping heatmap")
        return

    # Trial count is usually the same for every seed count (a sweep runs the
    # same n_trials per seed count); only fall back to a min-max range if a
    # cached dataset has uneven counts per seed count.
    if len(set(trial_counts)) == 1:
        trials_label = f"n={trial_counts[0]} trials each"
    else:
        trials_label = f"n={min(trial_counts)}-{max(trial_counts)} trials"

    # rows = match_ratio bucket (low to high), columns = seed count, evenly
    # spaced by position rather than true numeric value -- seed counts swept
    # are rarely uniformly spaced (e.g. [22,30,40,50,65,80,100]), and a
    # categorical layout keeps every column the same width/legible width.
    density = np.array(columns).T
    n_cols = len(used_seed_counts)

    plt.figure(figsize=(max(8, n_cols), 6))
    img = plt.imshow(
        density,
        aspect="auto",
        origin="lower",
        extent=[-0.5, n_cols - 0.5, 0, 1],
        cmap="viridis",
    )
    plt.colorbar(img, label=f"Fraction of trials ({trials_label})")

    plt.xticks(range(n_cols), used_seed_counts)
    plt.xlabel("Number of Seeds")
    plt.ylabel("Match Ratio")
    plt.title(f"Match Ratio vs Seed Count{label_suffix}")

    plt.tight_layout()
    _save_and_close(f"match_ratio_heatmap{filename_infix}")

# Colours for the variance plots: the first two slots of the default
# categorical palette (colourblind-checked pair), plus primary / muted ink.
_WITHIN_COLOR = "#2a78d6"   # seed-set (within-graph) variation
_BETWEEN_COLOR = "#eb6834"  # graph-to-graph (between-graph) variation
_INK = "#0b0b0b"
_MUTED = "#898781"


def variance_shares(df, group_col="graph_id", score_col="match_ratio"):
    """
    Splits score_col's variance on a grouped dataset (every graph has the
    same number k of seed sets) into a between-graph and a within-graph share.

    One-way random-effects (variance components) estimate:
        within  = mean over graphs of each graph's sample variance (ddof=1)
        between = variance of the graph means (ddof=1) - within / k
    The "- within / k" removes the jitter each graph mean picks up from
    averaging only k noisy values; without it the between share is inflated.

    Returns (between_share, within_share), summing to 1.
    """
    grouped = df.groupby(group_col)[score_col]
    k = grouped.size().iloc[0]

    within = grouped.var(ddof=1).mean()
    between = max(grouped.mean().var(ddof=1) - within / k, 0.0)

    total = between + within
    return between / total, within / total


def plot_graphs_as_columns(df, label, n_graphs=30, group_col="graph_id",
                           score_col="match_ratio", random_state=0):
    """
    One plot (its own PNG) for one grouped dataset: n_graphs randomly chosen
    graphs are the columns (sorted by their average score); every dot is one
    seed set's score on that graph and the black tick is the graph's average.
    Tall columns at a flat height = variation is mostly between seed sets on
    the same graph; short columns whose averages climb left to right =
    variation is mostly between graphs. The title gives the within-graph
    share from variance_shares().

    The y-axis fits the data (not fixed to [0, 1]), since the point is the
    within-vs-between proportion. Note: with few seed sets per graph the
    sorted averages form a rising staircase even with no real graph-to-graph
    difference (sorting noisy means); variance_shares() corrects for that,
    the picture does not.
    """
    rng = np.random.default_rng(random_state)
    graph_ids = df[group_col].unique()
    chosen = rng.choice(graph_ids, size=min(n_graphs, len(graph_ids)), replace=False)
    sub = df[df[group_col].isin(chosen)]
    order = sub.groupby(group_col)[score_col].mean().sort_values().index

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for x, gid in enumerate(order):
        scores = sub.loc[sub[group_col] == gid, score_col].to_numpy()
        jitter = rng.uniform(-0.18, 0.18, size=len(scores))
        ax.scatter(x + jitter, scores, s=14, color=_WITHIN_COLOR, alpha=0.55, linewidths=0)
        ax.hlines(scores.mean(), x - 0.35, x + 0.35, color=_INK, linewidth=2)

    _, within = variance_shares(df, group_col, score_col)
    ax.set_title(f"{label}\n{100 * within:.0f}% of the variation is within graphs", fontsize=11)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(order)} graphs, sorted by their average (black tick)", color=_MUTED)
    ax.set_ylabel("Match ratio (one dot = one seed set)")
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    _save_and_close(f"graphs_as_columns_{_sanitize(label)}")


def plot_variance_shares(datasets, group_col="graph_id", score_col="match_ratio"):
    """
    One horizontal 100% bar per dataset, split into the between-graph and
    within-graph shares of match-ratio variance (variance_shares()). Bars are
    drawn top to bottom in the order given.

    datasets : list of (label, DataFrame) pairs.
    """
    labels = [label for label, _ in datasets]
    shares = [variance_shares(df, group_col, score_col) for _, df in datasets]
    y = np.arange(len(datasets))[::-1]

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(datasets) + 1.4))
    for yi, (between, within) in zip(y, shares):
        ax.barh(yi, within, color=_WITHIN_COLOR, height=0.62, edgecolor="white", linewidth=2)
        ax.barh(yi, between, left=within, color=_BETWEEN_COLOR, height=0.62, edgecolor="white", linewidth=2)
        ax.text(0.015, yi, f"{100 * within:.0f}%", va="center", ha="left", color="white", fontsize=9)
        if between >= 0.06:
            ax.text(0.985, yi, f"{100 * between:.0f}%", va="center", ha="right", color="white", fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of match-ratio variance", color=_MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=_WITHIN_COLOR),
                 plt.Rectangle((0, 0), 1, 1, color=_BETWEEN_COLOR)],
        labels=["Within graphs (which seed set)", "Between graphs (which graph)"],
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
    )
    fig.tight_layout()
    _save_and_close("variance_shares_" + "_".join(_sanitize(l) for l in labels))


# Fixed categorical order (slot 1 = blue, 2 = orange, 3 = aqua, ...).
_CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
_BASELINE_STYLES = ["-", "-.", ":", "--"]


def plot_seeding_comparison(comparisons):
    """
    One panel per dataset: mean match ratio vs K for the model's pick among K
    random seed sets (95% CI band) and the best of those K, plus flat lines for
    the average random seed set and each baseline seeder.

    comparisons : list of (label, DataFrame) pairs from compare_seeding.
    """
    n_cols = min(3, len(comparisons))
    n_rows = int(np.ceil(len(comparisons) / n_cols))
    # At least 7.5 in wide so the legend fits above a single panel.
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(max(4.4 * n_cols, 7.5), 3.4 * n_rows + 0.9), squeeze=False)

    for ax, (label, res) in zip(axes.flat, comparisons):
        k_values = [int(c[len("model_K"):]) for c in res.columns if c.startswith("model_K")]
        baselines = [c for c in res.columns
                     if c not in ("graph_id", "random") and not c.startswith(("model_K", "best_K", "rank_"))]
        model = res[[f"model_K{k}" for k in k_values]]
        ci = 1.96 * model.sem()

        ax.axhline(res["random"].mean(), color=_MUTED, linewidth=2, linestyle=":",
                   label="Random seed set (average)")
        for i, name in enumerate(baselines):
            ax.axhline(res[name].mean(), color=_CATEGORICAL[i + 1], linewidth=2,
                       linestyle=_BASELINE_STYLES[i], label=name.replace("_seeds", "").replace("_", " "))
        ax.plot(k_values, res[[f"best_K{k}" for k in k_values]].mean(), color=_INK, linewidth=2,
                linestyle="--", marker="o", markersize=6, label="Best of K (ceiling)")
        ax.fill_between(k_values, model.mean() - ci, model.mean() + ci,
                        color=_CATEGORICAL[0], alpha=0.15, linewidth=0)
        ax.plot(k_values, model.mean(), color=_CATEGORICAL[0], linewidth=2, marker="o",
                markersize=6, label="Model's pick of K")

        ax.set_xscale("log")
        ax.set_xticks(k_values)
        ax.set_xticklabels([str(k) for k in k_values])
        ax.set_xticks([], minor=True)
        ax.set_title(label, fontsize=11)
        ax.grid(color="#e6e5e1", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    for ax in axes.flat[len(comparisons):]:
        ax.set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.supxlabel("K = random seed sets the model chooses from", color=_MUTED)
    fig.supylabel("Mean match ratio", color=_MUTED)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.8 / fig.get_figheight()))
    _save_and_close("seeding_comparison")


def plot_seeding_methods(comparisons):
    """
    One panel per dataset, one row per seeding method at a single K (the largest in the
    results): mean match ratio over test graphs with 95% CI. RF row also shows its average
    rank among the K sets (1 = best) if rank_K is present. Footnote = paired RF pick minus each method.

    comparisons : list of (label, DataFrame) pairs from compare_seeding.
    """
    fig, axes = plt.subplots(1, len(comparisons), figsize=(5.6 * len(comparisons), 4.4),
                             sharex=True, squeeze=False)
    lo, hi = np.inf, -np.inf
    for ax, (label, res) in zip(axes.flat, comparisons):
        k = max(int(c[len("model_K"):]) for c in res.columns if c.startswith("model_K"))
        baselines = [c for c in res.columns
                     if c not in ("graph_id", "random", "dataset") and not c.startswith(("model_K", "best_K", "rank_"))]
        rows = ([("Random (average)", "random"), (f"RF pick of {k}", f"model_K{k}")]
                + [(b.replace("_seeds", "").replace("_", " ").capitalize(), b) for b in baselines]
                + [(f"Best of {k} (ceiling)", f"best_K{k}")])
        for y, (name, col) in enumerate(reversed(rows)):
            m, ci = res[col].mean(), 1.96 * res[col].sem()
            lo, hi = min(lo, m - ci), max(hi, m + ci)
            is_rf, is_best = col.startswith("model_K"), col.startswith("best_K")
            color = _CATEGORICAL[0] if is_rf else (_INK if is_best else _MUTED)
            ax.plot([m - ci, m + ci], [y, y], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(m, y, "o", markersize=8, color="white" if is_best else color,
                    markeredgecolor=color, markeredgewidth=2)
            ax.text(m, y + 0.22, f"{m:.3f}", ha="center", va="bottom", fontsize=8.5, color=_INK)
            if is_rf and f"rank_K{k}" in res:
                ax.text(m + ci, y, f"   avg rank {res[f'rank_K{k}'].mean():.1f} of {k}\n"
                                   f"   (random pick {res[f'rank_random_K{k}'].mean():.1f})",
                        ha="left", va="center", fontsize=8, color=_INK)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([n for n, _ in reversed(rows)], fontsize=9, color=_INK)
        ax.set_ylim(-0.6, len(rows) - 0.3)
        ax.set_title(label, fontsize=11, loc="left", color=_INK)
        ax.grid(axis="x", color="#e6e5e1", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        diffs = []
        for name, col in rows:
            if col.startswith(("model_K", "best_K")):
                continue
            d = res[f"model_K{k}"] - res[col]
            diffs.append(f"  {name.split(' (')[0].lower()}: {d.mean():+.3f} ± {1.96 * d.sem():.3f}")
        ax.text(0, -0.16, f"RF pick minus (paired over {len(res)} graphs, 95% CI):\n" + "\n".join(diffs),
                transform=ax.transAxes, fontsize=8, color=_MUTED, va="top")
    pad = 0.1 * (hi - lo)
    axes.flat[0].set_xlim(lo - pad, hi + pad)
    fig.text(0.5, 0.995, "Mean match ratio over test graphs (dot) with 95% CI",
             ha="center", va="top", color=_MUTED, fontsize=10)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.88, bottom=0.3, wspace=0.55)
    _save_and_close("seeding_methods")


def plot_extreme_graphs_pred_vs_true(df, y_pred, label="", n_each=3,
                                     group_col="graph_id", score_col="match_ratio"):
    """
    For the n_each graphs with the lowest and highest mean true score: each
    graph's seed-set true scores (blue) beside their predictions (orange),
    with mean ticks and mean bias (pred - true) under each column.
    Returns a per-graph summary DataFrame (true/pred means, bias, within-graph Spearman).
    """
    data = df[[group_col, score_col]].copy()
    data["pred"] = np.asarray(y_pred, dtype=float)

    order = data.groupby(group_col)[score_col].mean().sort_values().index
    chosen = list(order[:n_each]) + list(order[-n_each:])

    fig, ax = plt.subplots(figsize=(9, 5))
    rng = np.random.default_rng(0)
    rows = []

    for i, gid in enumerate(chosen):
        x = i + (0.6 if i >= n_each else 0)  # gap between worst and best groups
        g = data[data[group_col] == gid]
        true, pred = g[score_col].to_numpy(), g["pred"].to_numpy()

        for offset, vals, color in ((-0.17, true, _WITHIN_COLOR), (0.17, pred, _BETWEEN_COLOR)):
            jitter = rng.uniform(-0.08, 0.08, size=len(vals))
            ax.scatter(x + offset + jitter, vals, s=16, color=color, alpha=0.7, linewidths=0)
            ax.hlines(vals.mean(), x + offset - 0.13, x + offset + 0.13, color=_INK, linewidth=2)

        bias = pred.mean() - true.mean()
        rows.append({
            group_col: gid,
            "group": "worst" if i < n_each else "best",
            "true_mean": true.mean(),
            "pred_mean": pred.mean(),
            "bias": bias,
            "within_spearman": st.spearmanr(true, pred)[0],
        })
        ax.text(x, -0.1, f"bias {bias:+.3f}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color=_MUTED)

    ax.set_xticks([i + (0.6 if i >= n_each else 0) for i in range(len(chosen))])
    ax.set_xticklabels([f"graph {gid}" for gid in chosen], fontsize=9)
    ax.set_ylabel("Match ratio (one dot = one seed set)")
    ax.set_title(f"{label}\n{n_each} worst vs {n_each} best graphs (by mean true match ratio)", fontsize=11)
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(
        handles=[plt.Line2D([], [], marker="o", linestyle="", color=_WITHIN_COLOR),
                 plt.Line2D([], [], marker="o", linestyle="", color=_BETWEEN_COLOR)],
        labels=["True", "Predicted (out-of-fold)"],
        loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=False,
    )

    fig.tight_layout()
    _save_and_close(f"extreme_graphs_pred_vs_true_{_sanitize(label)}" if label else "extreme_graphs_pred_vs_true")

    return pd.DataFrame(rows)


def _scatter_panel(ax, x, y, xlabel, ylabel, title):
    """Predicted-vs-true scatter on ax with a y = x reference line and Pearson r in the title."""
    ax.scatter(x, y, s=6, color=_WITHIN_COLOR, alpha=0.25, linewidths=0)
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    ax.plot([lo, hi], [lo, hi], color=_MUTED, linewidth=1, linestyle="--")
    r = np.corrcoef(x, y)[0, 1]
    ax.set_title(f"{title}\nPearson r = {r:.3f}", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(color="#e6e5e1", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_predicted_vs_true(y_true, y_pred, groups=None, label="",
                           pred_label="Predicted match ratio", true_label="True match ratio"):
    """
    Scatter of predicted vs true match ratio (one dot = one seed set).
    If groups (graph_id per row) is given, adds a second panel with each
    graph's mean subtracted from both values, showing within-graph accuracy.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    n_panels = 1 if groups is None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5.5), squeeze=False)
    axes = axes[0]

    _scatter_panel(axes[0], y_true, y_pred, true_label, pred_label, "All seed sets")

    if groups is not None:
        groups = np.asarray(groups)
        _, inverse = np.unique(groups, return_inverse=True)
        counts = np.bincount(inverse)
        true_c = y_true - (np.bincount(inverse, y_true) / counts)[inverse]
        pred_c = y_pred - (np.bincount(inverse, y_pred) / counts)[inverse]
        _scatter_panel(axes[1], true_c, pred_c,
                       "True - graph mean", "Predicted - graph mean",
                       "Within graphs (graph mean removed)")

    if label:
        fig.suptitle(label, fontsize=12)
    fig.tight_layout()
    _save_and_close(f"predicted_vs_true_{_sanitize(label)}" if label else "predicted_vs_true")
