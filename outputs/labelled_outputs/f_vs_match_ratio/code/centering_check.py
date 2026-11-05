"""Does within-graph centering matter for ridge? Same folds as compare_f.py."""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from single_feature_pickers import load, metrics, K, DATASETS
from FeatureEngineering.model import feature_frame

AL = np.logspace(-2, 5, 15)
if __name__ == "__main__":
    rows = []
    for name, gen in DATASETS.items():
        df = load(gen)
        X = feature_frame(df)
        g = df["graph_id"].to_numpy()
        const = X.groupby(g).nunique().max() == 1
        seed, allf = list(const.index[~const]), list(X.columns)
        y = df["match_ratio"].to_numpy()
        yc = y - df.groupby("graph_id")["match_ratio"].transform("mean").to_numpy()
        Xs = X[seed].astype(float)
        Xc = (Xs - Xs.groupby(g).transform("mean")).to_numpy()
        variants = {
            "both centered within graph (ours)": (Xc, yc, False),
            "target centered only": (Xs.to_numpy(), yc, True),
            "no centering, 44 seed feats": (Xs.to_numpy(), y, True),
            "no centering, all 66 feats": (X.astype(float).to_numpy(), y, True),
        }
        for vname, (XX, yy, icpt) in variants.items():
            s = np.empty(len(y))
            for tr, te in GroupKFold(n_splits=5).split(XX, y, g):
                if icpt:
                    sc = StandardScaler().fit(XX[tr]); Ztr, Zte = sc.transform(XX[tr]), sc.transform(XX[te])
                else:
                    sd = XX[tr].std(0); sd[sd == 0] = 1; Ztr, Zte = XX[tr] / sd, XX[te] / sd
                s[te] = RidgeCV(alphas=AL, fit_intercept=icpt).fit(Ztr, yy[tr]).predict(Zte)
            rows.append({"dataset": name, "variant": vname, **metrics(y.reshape(-1, K), s.reshape(-1, K))})
    r = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(r[["dataset", "variant", "gain", "gain_se", "top1", "spearman", "mr_random", "mr_pick", "mr_best"]].round(3).to_string(index=False))
