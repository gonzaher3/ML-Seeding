"""
Warm-up 1: how well does each seed-set feature, used alone, pick the best of a
graph's 20 seed sets? Compared with the RF (66 and 40 features).
PAPER (12 seeds) and Chung-Lu (22 seeds), traced caches, 1000 graphs x 20 sets.

Single feature: pick the set with the highest sign * feature; the sign is chosen
on the training graphs of a 5-fold GroupKFold (mean within-graph Spearman).
Ties: expected outcome of a random tie-break. RF: centered label, 3 seeds.
"""
import glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

ROOT = r"C:\Users\chito\Desktop\Projects\ML-Seeding"
sys.path.insert(0, ROOT)
from FeatureEngineering.model import feature_frame
from FeatureEngineering.models.RandomForest import make_random_forest

OUT = Path(__file__).parent
K = 20
RF_SEEDS = [42, 1, 2]
DATASETS = {"PAPER": "gen_PAPER_graphs", "Chung-Lu": "gen_chung_lu_graphs"}


def load(gen):
    for m in glob.glob(f"{ROOT}/data/feature_cache/{gen}__*.meta.json"):
        if json.load(open(m)).get("traced"):
            df = pd.read_pickle(m.replace(".meta.json", ".pkl"))
            df = df.sort_values("graph_id", kind="stable").reset_index(drop=True)
            assert (df.groupby("graph_id").size() == K).all()
            return df
    raise FileNotFoundError(gen)


def per_graph(y, s):
    """Tie-aware per-graph (picked value, best, mean, hit prob, Spearman); y, s are (n_graphs, K)."""
    tied = s == s.max(axis=1, keepdims=True)
    picked = (y * tied).sum(1) / tied.sum(1)
    best = y.max(1)
    hit = ((y == best[:, None]) & tied).sum(1) / tied.sum(1)
    ry, rs = rankdata(y, axis=1), rankdata(s, axis=1)
    ry, rs = ry - ry.mean(1, keepdims=True), rs - rs.mean(1, keepdims=True)
    den = np.sqrt((ry ** 2).sum(1) * (rs ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.where(den > 0, (ry * rs).sum(1) / den, 0.0)  # constant score = no ordering = 0
    return picked, best, y.mean(1), hit, rho


def metrics(y, s):
    picked, best, mean, hit, rho = per_graph(y, s)
    reg, rand = best - picked, best - mean
    gain = 1 - reg.sum() / rand.sum()
    d = (rand - reg) - gain * rand  # ratio-estimator SE
    return {"gain": gain, "gain_se": d.std(ddof=1) / np.sqrt(len(d)) / rand.mean(),
            "top1": hit.mean(), "spearman": rho.mean(), "spearman_se": rho.std(ddof=1) / np.sqrt(len(rho)),
            "mr_random": mean.mean(), "mr_pick": picked.mean(), "mr_best": best.mean()}


def run(name, df):
    y = df["match_ratio"].to_numpy()
    Y = y.reshape(-1, K)
    X = feature_frame(df)
    groups = df["graph_id"].to_numpy()
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))
    const = X.groupby(groups).nunique().max() == 1
    seed_feats = list(const.index[~const])
    print(f"{name}: {len(seed_feats)} seed-set features vary within graphs, "
          f"{const.sum()} are constant within every graph (whole-graph)")
    rows = []

    # Single features: sign from training graphs
    for f in seed_feats:
        v = X[f].to_numpy(float)
        F = v.reshape(-1, K)
        g_idx = np.arange(len(F))
        s = np.empty_like(F)
        signs = []
        for tr, te in folds:
            tr_g, te_g = np.unique(tr // K), np.unique(te // K)
            sign = 1.0 if per_graph(Y[tr_g], F[tr_g])[4].mean() >= 0 else -1.0
            signs.append(sign)
            s[te_g] = sign * F[te_g]
        rows.append({"dataset": name, "model": f, "kind": "single", "sign": float(np.mean(signs)), **metrics(Y, s)})

    # RF on 66 and 40 features, centered label, 3 seeds
    centered = y - df.groupby("graph_id")["match_ratio"].transform("mean").to_numpy()
    for label, cols in [("RF, 66 features", list(X.columns)),
                        ("RF, 40 base features", [c for c in X.columns if not c.startswith("extra_")])]:
        Xa = X[cols].to_numpy(float)
        for seed in RF_SEEDS:
            oof = np.empty(len(y))
            for tr, te in folds:
                oof[te] = make_random_forest(random_state=seed).fit(Xa[tr], centered[tr]).predict(Xa[te])
            rows.append({"dataset": name, "model": label, "kind": "rf", "rf_seed": seed,
                         "n_features": len(cols), **metrics(Y, oof.reshape(-1, K))})
            print(f"  {label} seed {seed}: gain {rows[-1]['gain']:.3f}", flush=True)
    return rows


if __name__ == "__main__":
    rows = []
    for name, gen in DATASETS.items():
        rows += run(name, load(gen))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "single_feature_pickers.csv", index=False)
    cols = ["gain", "gain_se", "top1", "spearman", "mr_random", "mr_pick", "mr_best"]
    for name in DATASETS:
        r = res[res.dataset == name]
        print(f"\n=== {name}")
        print(r[r.kind == "rf"].groupby("model")[cols].agg(["mean", "std"]).round(3).to_string())
        print(r[r.kind == "single"].sort_values("gain", ascending=False)
              [["model", "sign"] + cols].head(15).round(3).to_string(index=False))
