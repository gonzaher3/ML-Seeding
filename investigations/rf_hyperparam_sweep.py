"""
How well does the RandomForest rank seed sets on each cached dataset, and do
its hyperparameters matter? Uses the v6 1000x20 caches only (no matcher runs).

  1. baseline: default RF, raw vs centered label -> gain captured, top1,
     within-graph Spearman, test R^2 (ranking_baseline.csv)
  2. trees: structure of the default RF fit on all rows, centered label
     (tree_structure.csv)
  3. sweep: min_samples_leaf x max_features, centered label -> gain
     captured, top1, test / train R^2, pure-leaf share, depth (rf_sweep.csv)

gain captured = 1 - model regret / random-pick regret.

Run from the project root:
    python -m investigations.rf_hyperparam_sweep
"""
import glob
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

from FeatureEngineering.model import cross_validate_model, make_target
from FeatureEngineering.models.RandomForest import make_random_forest
from FeatureEngineering.ranking_eval import _rank_metrics, cross_validate_ranking

CACHE_DIR = os.path.join("data", "feature_cache")
OUT_DIR = os.path.join("outputs", "labelled_outputs", "rf_hyperparam_sweep")
SWEEP_CONFIGS = [(leaf, mf) for leaf in [1, 10, 50, 200] for mf in ["sqrt", 1.0]]


def load_datasets():
    """(short name, df) for every v6 1000x20 cache, skipping the old PAPER and traced caches."""
    for meta_path in sorted(glob.glob(os.path.join(CACHE_DIR, "*.meta.json"))):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("feature_schema_version") != "6" or meta.get("n_graphs") != 1000:
            continue
        if "PPR_ALPHA" in meta["graph_params"] or meta.get("traced"):
            continue
        name = os.path.basename(meta_path).split("__")[0].replace("gen_", "").replace("_graphs", "")
        yield name, meta["seed_nums"][0], pd.read_pickle(meta_path.replace(".meta.json", ".pkl"))


def baseline(name, n_seeds, df):
    """Default RF ranking + R^2, raw vs centered label."""
    g = df.groupby("graph_id")["match_ratio"]
    row = {"dataset": name, "seeds": n_seeds, "mean_mr": df["match_ratio"].mean(),
           "within_sd": g.std().mean(), "between_sd": g.mean().std()}
    for label in ["match_ratio", "centered"]:
        tdf, tcol = make_target(df, label)
        r = cross_validate_ranking(tdf, make_random_forest(), target_column=tcol)
        row[f"top1_{label}"] = r["top1_accuracy_mean"]
        row[f"regret_{label}"] = r["mean_regret_mean"]
        row["random_regret"] = r["mean_random_regret"]
        tmp = pd.DataFrame({"g": tdf["graph_id"].values, "y": df["match_ratio"].values,
                            "p": r["oof_predictions"]})
        rho = tmp.groupby("g")[["y", "p"]].apply(lambda d: d["y"].corr(d["p"], method="spearman"))
        row[f"wg_spearman_{label}"] = rho.mean()
        cv = cross_validate_model(tdf, make_random_forest(), target_column=tcol,
                                  n_splits=5, group_column="graph_id")
        row[f"test_r2_{label}"] = cv["test_r2_mean"]
        row[f"train_r2_{label}"] = cv["train_r2_mean"]
    row["chance_top1"] = 1 / 20
    row["gain_captured_centered"] = 1 - row["regret_centered"] / row["random_regret"]
    return row


def tree_structure(name, df):
    """Depth / leaf stats of the default RF fit on all rows (centered label)."""
    tdf, tcol = make_target(df, "centered")
    X = tdf.drop(columns=[tcol, "graph_id"])
    model = make_random_forest().fit(X, tdf[tcol])
    depths, leaves, leaf_n, leaf_sd = [], [], [], []
    for est in model.estimators_:
        t = est.tree_
        is_leaf = t.children_left == -1
        depths.append(t.max_depth)
        leaves.append(is_leaf.sum())
        leaf_n.extend(t.n_node_samples[is_leaf])
        leaf_sd.extend(np.sqrt(t.impurity[is_leaf]))  # impurity = leaf MSE
    return {"dataset": name, "n_features": X.shape[1],
            "depth_mean": np.mean(depths), "depth_max": np.max(depths),
            "leaves_mean": np.mean(leaves), "leaf_samples_median": np.median(leaf_n),
            "leaf_sd_median": np.median(leaf_sd), "label_sd": tdf[tcol].std(),
            "pure_leaf_frac": np.mean(np.array(leaf_sd) < 1e-9)}


def sweep(name, df):
    """One row per SWEEP_CONFIGS entry; each fold is fit once and scored on everything."""
    tdf, tcol = make_target(df, "centered")
    X = tdf.drop(columns=[tcol, "graph_id"]).values
    y = tdf[tcol].values
    groups = tdf["graph_id"].values
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))
    rows = []
    for leaf, mf in SWEEP_CONFIGS:
        t0 = time.time()
        test_r2, train_r2, gains, top1, pure, depth = [], [], [], [], [], []
        for tr, te in folds:
            model = make_random_forest(min_samples_leaf=leaf, max_features=mf).fit(X[tr], y[tr])
            p_te = model.predict(X[te])
            test_r2.append(r2_score(y[te], p_te))
            train_r2.append(r2_score(y[tr], model.predict(X[tr])))
            rk = _rank_metrics(y[te], p_te, groups[te])
            gains.append(1 - rk["mean_regret"] / rk["mean_random_regret"])
            top1.append(rk["top1_accuracy"])
            for est in model.estimators_:
                t = est.tree_
                is_leaf = t.children_left == -1
                pure.append(np.mean(t.impurity[is_leaf] < 1e-12))
                depth.append(t.max_depth)
        rows.append({"dataset": name, "min_samples_leaf": leaf, "max_features": mf,
                     "gain_captured": np.mean(gains), "gain_sd_folds": np.std(gains),
                     "top1": np.mean(top1), "cv_r2": np.mean(test_r2), "train_r2": np.mean(train_r2),
                     "pure_leaf_frac": np.mean(pure), "depth_mean": np.mean(depth),
                     "secs": time.time() - t0})
        print(name, leaf, mf, f"gain={rows[-1]['gain_captured']:.3f}", flush=True)
    return rows


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    base_rows, tree_rows, sweep_rows = [], [], []
    for name, n_seeds, df in load_datasets():
        base_rows.append(baseline(name, n_seeds, df))
        tree_rows.append(tree_structure(name, df))
        sweep_rows.extend(sweep(name, df))
        pd.DataFrame(base_rows).to_csv(os.path.join(OUT_DIR, "ranking_baseline.csv"), index=False)
        pd.DataFrame(tree_rows).to_csv(os.path.join(OUT_DIR, "tree_structure.csv"), index=False)
        pd.DataFrame(sweep_rows).to_csv(os.path.join(OUT_DIR, "rf_sweep.csv"), index=False)
