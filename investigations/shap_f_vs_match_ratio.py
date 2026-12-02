"""
SHAP-weighted f vs true match ratio, on the same 5 fresh graphs x 3000 random sets per generator
as investigations.f_vs_match_ratio (reads its saved rows; no matcher runs).

f_shap = sum_j w_j * z_j, z_j = feature j centered within graph and divided by its training SD.
w_j = sign_j * mean_rows |phi_j|: TreeSHAP of the default RF fit on the 1000-graph traced cache
(same 44 centered / scaled features and centered match_ratio as ridge A). sign_j = sign of
corr(z_j, phi_j) on the training rows.

Run from the project root:
    python -m investigations.shap_f_vs_match_ratio compute    # fit RF + TreeSHAP (~15 min), save weights, plot
    python -m investigations.shap_f_vs_match_ratio plot       # replot from saved weights
    python -m investigations.shap_f_vs_match_ratio plot_raw   # same weights, uncentered features -> *_raw.png
"""
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from FeatureEngineering.models.RandomForest import make_random_forest
from investigations.f_vs_match_ratio import (CASES, GRID, INK, MUTED, data_path, load_cache,
                                             seed_set_features, spearman, style)

OUT_DIR = os.path.join("outputs", "labelled_outputs", "shap_f_vs_match_ratio")
COLOR = "#7b4fd6"


def centered(cache, feats):
    """Within-graph centered features / target, features scaled by their SD."""
    g = cache["graph_id"].to_numpy()
    X = cache[feats].astype(float)
    Xc = (X - X.groupby(g).transform("mean")).to_numpy()
    yc = (cache["match_ratio"] - cache.groupby("graph_id")["match_ratio"].transform("mean")).to_numpy()
    sd = Xc.std(0)
    sd[sd == 0] = 1.0
    return Xc / sd, yc, sd


def shap_weights(cache, feats):
    """RF on centered rows -> TreeSHAP on all training rows -> signed mean |phi| per feature."""
    Z, yc, sd = centered(cache, feats)
    rf = make_random_forest().fit(Z, yc)
    t0 = time.time()
    phi = shap.TreeExplainer(rf).shap_values(Z)
    print(f"  TreeSHAP on {len(Z)} rows: {time.time() - t0:.0f}s")
    imp = np.abs(phi).mean(0)
    sign = np.array([np.sign(np.corrcoef(Z[:, j], phi[:, j])[0, 1]) if phi[:, j].std() > 0 else 0.0
                     for j in range(len(feats))])
    w = pd.DataFrame({"feature": feats, "mean_abs_shap": imp, "sign": sign, "weight": sign * imp,
                      "corr_z_phi": [np.corrcoef(Z[:, j], phi[:, j])[0, 1] if phi[:, j].std() > 0 else np.nan
                                     for j in range(len(feats))]})
    return w.sort_values("mean_abs_shap", ascending=False), sd


def score(df, feats, w, sd, center=True):
    """f_shap = sum_j w_j * x_j / sd_j; x centered within graph unless center=False (only shifts each graph)."""
    X = df[feats].astype(float)
    if center:
        X = X - X.groupby(df["graph"].to_numpy()).transform("mean")
    df = df.copy()
    df["f_shap"] = (X.to_numpy() / sd) @ w.set_index("feature").loc[feats, "weight"].to_numpy()
    return df


def train_sd(cache, feats):
    return centered(cache, feats)[2]


def plot_graph(name, d, st, path, center=True):
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    top = max(1, int(round(len(d) * 0.01)))
    ax.scatter(d.f_shap, d.match_ratio, s=5, alpha=0.25, color=COLOR, lw=0, rasterized=True)
    ax.axvline(d.f_shap.nlargest(top).min(), color=MUTED, lw=1, ls="--")
    ax.axhline(st["mean_mr"], color=MUTED, lw=1, ls=":")
    ax.text(0.02, 0.97, f"Spearman {st['spearman_shap']:.2f}\n"
                        f"top 1% by score ({top} sets): mean {st['top1pct_mr_shap']:.3f}\n"
                        f"all sets: mean {st['mean_mr']:.3f}, best {st['best_mr']:.3f}",
            transform=ax.transAxes, va="top", fontsize=9, color=INK,
            bbox=dict(facecolor="white", edgecolor=GRID, alpha=0.9))
    ax.set_xlabel("SHAP-weighted sum of the 44 seed-set features "
                  + ("(within-graph z-scores)" if center else "(raw values / training SD)"), color=INK, fontsize=9.5)
    ax.set_ylabel("True match ratio (one matcher run)", color=INK, fontsize=10)
    style(ax)
    ax.set_title(f"{name}, fresh graph {st['graph']}: {len(d)} random seed sets", color=INK, fontsize=11, loc="left")
    fig.text(0.01, 0.005, "Dashed: top-1% cut-off of the score. Dotted: graph mean match ratio.",
             color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(center=True, refit=True):
    """refit: fit RF + SHAP and save weights; else load saved weights. center=False -> *_raw.png plots."""
    os.makedirs(OUT_DIR, exist_ok=True)
    summ = []
    for name in CASES:
        print(f"[{name}]")
        cache = load_cache(name)
        feats = seed_set_features(cache)
        assert len(feats) == 44, len(feats)
        sub = os.path.join(OUT_DIR, name.replace("-", ""))
        os.makedirs(sub, exist_ok=True)
        wpath = os.path.join(sub, "shap_weights.csv")
        if refit:
            w, sd = shap_weights(cache, feats)
            w.round(6).to_csv(wpath, index=False)
        else:
            w, sd = pd.read_csv(wpath), train_sd(cache, feats)
        df = score(pd.read_pickle(data_path(name)), feats, w, sd, center=center)
        for g, d in df.groupby("graph"):
            top = max(1, int(round(len(d) * 0.01)))
            st = {"dataset": name, "graph": int(g), "mean_mr": d.match_ratio.mean(), "best_mr": d.match_ratio.max()}
            for f, col in (("shap", "f_shap"), ("f1", "f1"), ("A", "A")):
                st[f"spearman_{f}"] = spearman(d[col], d.match_ratio)
                st[f"top1pct_mr_{f}"] = d.nlargest(top, col).match_ratio.mean()
            st["spearman_shap_vs_A"] = spearman(d.f_shap, d.A)
            summ.append(st)
            st["f_min"], st["f_max"] = d.f_shap.min(), d.f_shap.max()
            plot_graph(name, d, st, os.path.join(sub, f"graph_{g}{'' if center else '_raw'}.png"), center=center)
    summ = pd.DataFrame(summ)
    summ.round(4).to_csv(os.path.join(OUT_DIR, "summary.csv" if center else "summary_raw.csv"), index=False)
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string(index=False))
    print(summ.groupby("dataset").mean(numeric_only=True).drop(columns="graph").round(3).to_string())


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "compute"
    {"compute": main, "plot": lambda: main(refit=False),
     "plot_raw": lambda: main(center=False, refit=False)}[mode]()
