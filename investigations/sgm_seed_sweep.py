"""SGM (graspologic graph_match, defaults) seed-count sweep: find the seed count where SGM's mean match ratio
on random seed sets is closest to 0.5.

Coarse: 50 graphs x 4 random sets per seed count (percolation on the same sets for reference).
Fine: 300 graphs x 1 random set at the 5 integers around the coarse 0.5 crossing.
Graphs = the first cached training graphs (rebuilt from their job seeds).

Run: python -m investigations.sgm_seed_sweep [Chung-Lu|PAPER]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from config import BASE_SEED
from Experiments import run_parallel
from ExpandWhenStuck import graph_match_percolation
from investigations import model_seeding as M

OUT_DIR = os.path.join("outputs", "labelled_outputs", "sgm_seed_sweep")
COARSE = [10, 15, 20, 25, 30, 40, 50]


def sgm_ratio(G1, G2, perm, seeds, rng_seed):
    from graspologic.match import graph_match
    res = graph_match(G1, G2, partial_match=np.column_stack((seeds, perm[seeds])), rng=rng_seed)
    perm_hat = np.full(len(perm), -1)
    perm_hat[res.indices_A] = res.indices_B
    return float(np.mean(perm_hat == perm))


def perc_ratio(G1, G2, perm, seeds, rng_seed):
    np.random.seed(rng_seed)
    perm_hat = graph_match_percolation(G1, G2, np.column_stack((seeds, perm[seeds])))
    return float(np.mean(perm_hat == perm))


def sweep_job(job):
    gen, _ = M.CASES[job["case"]]
    np.random.seed(job["graph_seed"])
    G1, G2, perm = gen()
    rows = []
    for k in job["counts"]:
        for s in range(job["sets"]):
            r = M.run_seed(job["graph_seed"], f"sgm_sweep:{k}", s)
            seeds = np.random.default_rng(r).choice(len(perm), k, replace=False)
            row = {"graph": job["graph"], "k": k, "set": s, "sgm": sgm_ratio(G1, G2, perm, seeds, r)}
            if job["perc"]:
                row["percolation"] = perc_ratio(G1, G2, perm, seeds, r)
            rows.append(row)
    return job["index"], rows


def run(case, counts, n_graphs, sets, perc, label):
    jobs = M.graph_jobs(case, n_graphs, BASE_SEED)
    for j in jobs:
        j.update({"counts": counts, "sets": sets, "perc": perc})
    res = run_parallel(jobs, sweep_job, n_procs=M.N_PROCS, label=label)
    return pd.DataFrame([r for rows in res for r in rows])


def summary(df):
    cols = [c for c in ("sgm", "percolation") if c in df]
    g = df.groupby("k")[cols]
    out = g.mean().add_suffix("_mean").join((g.std() / np.sqrt(g.count())).add_suffix("_se"))
    return out.join(df.groupby("k").sgm.std().rename("sgm_sd"))


def crossing(m):
    """Linear interpolation of the seed count where the mean first reaches 0.5."""
    k, v = m.index.to_numpy(float), m.to_numpy()
    i = int(np.argmax(v >= 0.5))
    return k[i - 1] + (0.5 - v[i - 1]) * (k[i] - k[i - 1]) / (v[i] - v[i - 1])


def plot(case, coarse, fine, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (df, title) in zip(axes, [(coarse, "coarse: 50 graphs x 4 sets"), (fine, "fine: 300 graphs x 1 set")]):
        s = summary(df)
        for col, c, lab in (("sgm", "#257de0", "SGM (graspologic)"), ("percolation", "#f47230", "Percolation")):
            if f"{col}_mean" in s:
                ax.errorbar(s.index, s[f"{col}_mean"], yerr=1.96 * s[f"{col}_se"], color=c, marker="o", ms=5,
                            lw=2, capsize=3, label=lab)
        ax.axhline(0.5, color="#c2c2c2", lw=1, zorder=0)
        ax.set_xticks(s.index)
        ax.set_title(f"{case}, {title}", loc="left", fontsize=11, color="#191919")
        ax.set_xlabel("Number of seeds", color="#666666")
        ax.set_ylabel("Mean match ratio (95% CI)", color="#666666")
        ax.grid(axis="y", color="#e7e7e7")
        for sd in ("top", "right"):
            ax.spines[sd].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(case="Chung-Lu"):
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    coarse = run(case, COARSE, 50, 4, True, f"{case} SGM coarse")
    print(summary(coarse).round(3).to_string(), flush=True)
    c = crossing(summary(coarse)["sgm_mean"])
    fine_counts = list(range(int(round(c)) - 2, int(round(c)) + 3))
    print(f"coarse crossing {c:.1f} -> fine counts {fine_counts} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    fine = run(case, fine_counts, 300, 1, False, f"{case} SGM fine")
    fs = summary(fine)
    print(fs.round(3).to_string(), flush=True)
    best = int((fs["sgm_mean"] - 0.5).abs().idxmin())
    print(f"{case}: SGM seed count = {best} (mean {fs.loc[best, 'sgm_mean']:.3f}); "
          f"total {(time.time() - t0) / 60:.1f} min", flush=True)
    tag = case.replace("-", "")
    coarse.to_csv(os.path.join(OUT_DIR, f"coarse_{tag}.csv"), index=False)
    fine.to_csv(os.path.join(OUT_DIR, f"fine_{tag}.csv"), index=False)
    plot(case, coarse, fine, os.path.join(OUT_DIR, f"sgm_seed_sweep_{tag}.png"))


if __name__ == "__main__":
    main(*sys.argv[1:])
