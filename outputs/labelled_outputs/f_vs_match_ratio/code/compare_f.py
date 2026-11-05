"""Candidate f for 'f(features) vs true match ratio': f1 = cascade step3 alone; A = ridge weights;
B = +-1 weights (sign of correlation); C = correlation weights. 44 seed-set features, within-graph
centered and scaled; weights/signs fit on training folds of the same 5-fold GroupKFold."""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from single_feature_pickers import load, metrics, K, DATASETS
from FeatureEngineering.model import feature_frame

if __name__ == "__main__":
    rows, weights = [], {}
    for name, gen in DATASETS.items():
        df = load(gen)
        X = feature_frame(df)
        g = df["graph_id"].to_numpy()
        const = X.groupby(g).nunique().max() == 1
        feats = list(const.index[~const])
        Xs = X[feats].astype(float)
        print(name, len(feats), "seed-set features; NaNs:", int(Xs.isna().sum().sum()))
        Xc = (Xs - Xs.groupby(g).transform("mean")).to_numpy()  # within-graph centered
        y = df["match_ratio"].to_numpy()
        yc = y - df.groupby("graph_id")["match_ratio"].transform("mean").to_numpy()
        Y = y.reshape(-1, K)
        scores = {m: np.empty(len(y)) for m in ["f1_cascade_step3", "A_ridge", "B_equal", "C_corr"]}
        f1 = feats.index("extra_cascade_r2_step3")
        alphas = []
        for tr, te in GroupKFold(n_splits=5).split(Xc, y, g):
            sd = Xc[tr].std(0)
            sd[sd == 0] = 1
            Z = Xc / sd
            corr = (Z[tr] * yc[tr, None]).mean(0) / yc[tr].std()
            scores["f1_cascade_step3"][te] = np.sign(corr[f1]) * Z[te, f1]
            r = RidgeCV(alphas=np.logspace(-2, 5, 15), fit_intercept=False).fit(Z[tr], yc[tr])
            alphas.append(r.alpha_)
            scores["A_ridge"][te] = Z[te] @ r.coef_
            scores["B_equal"][te] = Z[te] @ np.sign(corr)
            scores["C_corr"][te] = Z[te] @ corr
        for m, s in scores.items():
            rows.append({"dataset": name, "f": m, **metrics(Y, s.reshape(-1, K))})
        # full-data weights for inspection
        sd = Xc.std(0); sd[sd == 0] = 1; Z = Xc / sd
        r = RidgeCV(alphas=np.logspace(-2, 5, 15), fit_intercept=False).fit(Z, yc)
        corr = (Z * yc[:, None]).mean(0) / yc.std()
        weights[name] = pd.DataFrame({"ridge_w": r.coef_, "corr": corr}, index=feats)
        print(f"  ridge alphas chosen per fold: {np.round(alphas, 1)}; full-data alpha {r.alpha_:.1f}")
    res = pd.DataFrame(rows)
    res.to_csv("compare_f.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    for name, w in weights.items():
        w.to_csv(f"compare_f_weights_{name}.csv")
        print(f"\n{name}: top ridge weights by |w|")
        print(w.reindex(w.ridge_w.abs().sort_values(ascending=False).index).head(12).round(3).to_string())
