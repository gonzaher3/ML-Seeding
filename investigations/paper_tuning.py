"""
One-off sweep to tune gen_PAPER_graphs: mean match_ratio vs seed count for a
grid of ER edge probabilities p and ER correlations rho (random seeds).

Run from the project root:
    python -m investigations.paper_tuning
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import *
from ExpandWhenStuck import graph_match_percolation
from Experiments import run_experiments
from utils.Graphs import gen_PAPER_graphs
from utils.SeedingMethods import random_seeds
from utils.Plotting import _get_run_dir, _save_and_close

P_VALUES = [0.001, 0.0025, 0.005, 0.01, 0.02]
RHO_VALUES = [0.6, 0.8]
SWEEP_SEED_COUNTS = [3, 6, 9, 12, 16, 20, 25, 30, 40, 50, 75, 100]
N_TRIALS = 25
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


class PAPERGraphs:
    """gen_PAPER_graphs with p and rho fixed (picklable for the worker pool)."""

    def __init__(self, p, rho):
        self.p = p
        self.rho = rho
        self.__name__ = f"gen_PAPER_graphs_p{p:g}_rho{rho:g}"

    def __call__(self):
        return gen_PAPER_graphs(p=self.p, rho=self.rho)


def mean_degree(p, rho, n_samples=20):
    """Average G1 mean degree over a few samples."""
    rng_state = np.random.get_state()
    np.random.seed(0)
    degs = [gen_PAPER_graphs(p=p, rho=rho)[0].sum(1).mean() for _ in range(n_samples)]
    np.random.set_state(rng_state)
    return np.mean(degs)


if __name__ == "__main__":
    gens = [PAPERGraphs(p, rho) for rho in RHO_VALUES for p in P_VALUES]
    results = run_experiments(gens, [random_seeds], SWEEP_SEED_COUNTS, [graph_match_percolation], N_TRIALS)

    rows = []
    for gen in gens:
        for res in results:
            if res["graph_gen_func"].__name__ == gen.__name__:
                rows.append({"p": gen.p, "rho": gen.rho, "seed_count": res["seed_count"],
                             "mean_match_ratio": np.mean(res["scores"]),
                             "sd": np.std(res["scores"])})
    df = pd.DataFrame(rows).sort_values(["rho", "p", "seed_count"])
    df.to_csv(_get_run_dir() / "paper_tuning.csv", index=False)

    print("\nmean degree of G1:")
    for p in P_VALUES:
        print(f"  p={p:<7g} {mean_degree(p, 0.8):.2f}")
    print("\nmean match_ratio (rows: p, columns: seed count)")
    for rho in RHO_VALUES:
        print(f"\nrho = {rho}")
        print(df[df["rho"] == rho].pivot(index="p", columns="seed_count", values="mean_match_ratio").round(2).to_string())

    fig, axes = plt.subplots(1, len(RHO_VALUES), figsize=(13, 5), sharey=True)
    for ax, rho in zip(axes, RHO_VALUES):
        for p, color in zip(P_VALUES, COLORS):
            sub = df[(df["rho"] == rho) & (df["p"] == p)]
            ax.plot(sub["seed_count"], sub["mean_match_ratio"], marker="o", lw=2, color=color,
                    label=f"p = {p:g} (mean deg {mean_degree(p, rho):.1f})")
        ax.axhline(0.5, color="gray", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xticks(SWEEP_SEED_COUNTS, [str(s) for s in SWEEP_SEED_COUNTS])
        ax.set_xlabel("number of random seeds")
        ax.set_title(f"rho = {rho}")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel(f"mean match ratio ({N_TRIALS} trials)")
    fig.suptitle("gen_PAPER_graphs (400 nodes): match ratio vs seed count")
    fig.tight_layout()
    _save_and_close("paper_tuning")
