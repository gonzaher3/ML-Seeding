from pathlib import Path
from datetime import datetime

import numpy as np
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

def plot_seed_quality(
    metric_values,
    accuracy_values,
    metric_name,
    xlabel,
    n_trials,
    n_seeds
):
    """
    Plots a seed metric against graph matching accuracy.
    """

    correlation = np.corrcoef(metric_values, accuracy_values)[0, 1]
    print(f"\nPearson correlation: {correlation:.4f}")

    plt.figure(figsize=(8, 6))
    plt.scatter(metric_values, accuracy_values)

    plt.xlabel(xlabel)
    plt.ylabel("Match Ratio")
    plt.title(
        f"{metric_name} ({n_trials} Trials, {n_seeds} Seeds)"
    )

    plt.grid(True)
    _save_and_close(f"seed_quality_{_sanitize(metric_name)}")


def plot_match_ratio_histogram(results,
                               graph_gen_func=None,
                               seeding_func=None,
                               algorithm=None,
                               seed_count=None,
                               bins=10):
    """
    Creates a histogram of match ratios from run_experiments() output.

    Parameters
    ----------
    results : list[dict]
        Output from run_experiments()

    graph_gen_func, seeding_func, algorithm, seed_count : optional
        Filters for selecting specific experiments.
        Leave None to include all.

    bins : int
        Number of match ratio categories.

    """

    # Collect all scores that match filters
    scores = []

    for experiment in results:

        if graph_gen_func is not None:
            if experiment["graph_gen_func"] != graph_gen_func:
                continue

        if seeding_func is not None:
            if experiment["seeding_func"] != seeding_func:
                continue

        if algorithm is not None:
            if experiment["algorithm"] != algorithm:
                continue

        if seed_count is not None:
            if experiment["seed_count"] != seed_count:
                continue

        scores.extend(experiment["scores"])


    if len(scores) == 0:
        raise ValueError("No scores matched the given filters.")

    
    # Create histogram bins
    bin_edges = np.linspace(0, 1, bins + 1)

    counts, edges = np.histogram(
        scores,
        bins=bin_edges
    )

    # Make labels like "0.0-0.1"
    labels = [
        f"{edges[i]:.1f}-{edges[i+1]:.1f}"
        for i in range(len(edges)-1)
    ]


    # Plot
    plt.figure(figsize=(10, 5))

    plt.bar(
        labels,
        counts
    )

    plt.xlabel("Match Ratio Range")
    plt.ylabel("Number of Trials")
    plt.title("Distribution of Graph Matching Performance")

    plt.xticks(rotation=45)

    plt.tight_layout()

    name_parts = ["match_ratio_hist"]
    for func in (graph_gen_func, seeding_func, algorithm):
        if func is not None:
            name_parts.append(_sanitize(getattr(func, "__name__", func)))
    if seed_count is not None:
        name_parts.append(f"seeds{seed_count}")
    _save_and_close("_".join(name_parts))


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
        "gen_correlated_powerlaw_graphs"), shown in the title and filename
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