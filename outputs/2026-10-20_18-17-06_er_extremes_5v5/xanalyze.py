"""
Scratch analysis: 5 best vs 5 worst ER seed sets on every feature, checked against the population.
Run from the repo root with PYTHONPATH=<repo root>;<this dir>.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats as st

import xfeat
from xtreme import OUT, CACHE, N_POP_GRAPHS, N_SUBSET_GRAPHS

POP_SUCCESS, POP_FAIL = 0.9, 0.1


def tier_of(col):
    return xfeat.FAMILY_TIER[col.split(".")[0]]


def build_table():
    """One row per (graph, seed set): every feature + match_ratio, for the graphs with features."""
    feats = pd.read_pickle(OUT / "features.pkl")
    runs = pd.read_pickle(OUT / "replay.pkl")
    run_cols = [c for c in runs.columns if c.startswith("run_")]
    runs = runs.rename(columns={c: "run." + c[4:] for c in run_cols})

    cache = pd.read_pickle(CACHE)
    cache["seed_set"] = cache.groupby("graph_id").cumcount()
    repo = cache.drop(columns="match_ratio").rename(
        columns={c: "repo." + c for c in cache.columns if c not in ("graph_id", "seed_set")})

    df = feats.merge(runs, on=["graph_id", "seed_set"]).merge(repo, on=["graph_id", "seed_set"])
    if (OUT / "round2.pkl").exists():
        df = df.merge(pd.read_pickle(OUT / "round2.pkl"), on=["graph_id", "seed_set"])

    chosen = pd.read_pickle(OUT / "chosen.pkl")
    if not (OUT / "expensive.pkl").exists():
        return df, chosen, chosen[["graph_id", "seed_set"]].copy()
    exp = pd.read_pickle(OUT / "expensive.pkl")
    sub = exp[exp.which == "subset"].copy()
    ch = exp[exp.which == "chosen"].copy()
    for frame in (sub, ch):
        frame["luck.rerun_mean"] = frame.luck_ratios.apply(np.mean)
        frame["luck.rerun_success"] = frame.luck_ratios.apply(lambda x: np.mean(np.array(x) >= POP_SUCCESS))
        frame["selfsim.mean_ratio"] = frame.selfsim_ratios.apply(np.mean)
        frame["selfsim.success"] = frame.selfsim_ratios.apply(lambda x: np.mean(np.array(x) >= POP_SUCCESS))
    cols = ["graph_id", "seed_set", "luck.rerun_mean", "luck.rerun_success", "selfsim.mean_ratio", "selfsim.success"]
    df = df.merge(sub[cols], on=["graph_id", "seed_set"], how="left")
    chosen = pd.read_pickle(OUT / "chosen.pkl")
    return df, chosen, ch[cols]


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie), via ranks (Mann-Whitney U)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = st.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def within_graph_spearman_all(df, cols):
    """Mean over graphs of Spearman(col, match_ratio) within each graph, and its standard error, for many columns."""
    g = df["graph_id"]
    R = df[cols].groupby(g).rank()
    R = R - R.groupby(g).transform("mean")
    m = df["match_ratio"].groupby(g).rank()
    m = m - m.groupby(g).transform("mean")
    num = R.mul(m, axis=0).groupby(g).sum()
    den = np.sqrt((R**2).groupby(g).sum().mul((m**2).groupby(g).sum(), axis=0))
    rho = (num / den).replace([np.inf, -np.inf], np.nan)
    n = rho.notna().sum()
    keep = n >= 0.1 * rho.shape[0]  # too few graphs where the feature varies -> no estimate
    return rho.mean().where(keep), (rho.std() / np.sqrt(n)).where(keep), n


def compare(df, chosen, chosen_exp):
    """Per-feature 5v5 comparison plus population checks."""
    key = ["graph_id", "seed_set"]
    ten = chosen[key + ["group"]].merge(df, on=key, how="left")
    ten = ten.drop(columns=[c for c in chosen_exp.columns if c not in key]).merge(chosen_exp, on=key, how="left")
    best = ten[ten.group == "best"]
    worst = ten[ten.group == "worst"]

    feat_cols = [c for c in df.columns if "." in c and c.split(".")[0] in xfeat.FAMILY_TIER]
    pop = df[df.graph_id < N_POP_GRAPHS]
    sub_cols = [c for c in feat_cols if c.startswith(("luck.", "selfsim."))]
    wmean, wse, wn = within_graph_spearman_all(pop, [c for c in feat_cols if c not in sub_cols])
    if sub_cols:
        wm2, ws2, wn2 = within_graph_spearman_all(pop[pop.graph_id < N_SUBSET_GRAPHS], sub_cols)
        wmean, wse, wn = pd.concat([wmean, wm2]), pd.concat([wse, ws2]), pd.concat([wn, wn2])
    out = []
    for c in feat_cols:
        p = pop[["graph_id", "match_ratio", c]].dropna()
        if c.startswith(("luck.", "selfsim.")):
            p = p[p.graph_id < N_SUBSET_GRAPHS]
        if p[c].nunique() < 2:
            continue
        vals = p[c].to_numpy(float)
        sd = vals.std()
        b, w = best[c].to_numpy(float), worst[c].to_numpy(float)
        graph_level = p.groupby("graph_id")[c].nunique().max() == 1
        row = {
            "feature": c, "family": c.split(".")[0], "tier": tier_of(c), "graph_level": graph_level,
            "best_mean": b.mean(), "worst_mean": w.mean(),
            "auc_5v5": auc(b, w), "effect_sd": (b.mean() - w.mean()) / sd if sd > 0 else 0.0,
            "pop_n": len(p), "pop_mean": vals.mean(), "pop_sd": sd,
            "spearman_all": st.spearmanr(p[c], p["match_ratio"]).statistic,
            "auc_success_vs_fail": auc(p.loc[p.match_ratio >= POP_SUCCESS, c], p.loc[p.match_ratio <= POP_FAIL, c]),
        }
        if graph_level:
            gm = p.groupby("graph_id").agg(v=(c, "first"), m=("match_ratio", "mean"))
            row["spearman_within"], row["spearman_within_se"] = np.nan, np.nan
            row["spearman_graph_level"] = st.spearmanr(gm.v, gm.m).statistic
        else:
            row["spearman_within"], row["spearman_within_se"] = wmean[c], wse[c]
            row["within_n_graphs"] = int(wn[c])
            row["spearman_graph_level"] = np.nan
        for i, v in enumerate(b, 1):
            row[f"best{i}"] = v
            row[f"best{i}_pct"] = 100 * ((vals < v).mean() + 0.5 * (vals == v).mean())
        for i, v in enumerate(w, 1):
            row[f"worst{i}"] = v
            row[f"worst{i}_pct"] = 100 * ((vals < v).mean() + 0.5 * (vals == v).mean())

        # each chosen seed set vs the other 19 seed sets of its own graph
        if not graph_level and not c.startswith(("luck.", "selfsim.")):
            gpct = []
            for t in ten.itertuples():
                others = df.loc[(df.graph_id == t.graph_id) & (df.seed_set != t.seed_set), c].to_numpy(float)
                v = ten.loc[t.Index, c]
                gpct.append(100 * ((others < v).mean() + 0.5 * (others == v).mean()))
            gpct = np.array(gpct)
            for i in range(5):
                row[f"best{i + 1}_gpct"] = gpct[i]
                row[f"worst{i + 1}_gpct"] = gpct[5 + i]
            row["within_sep_5v5"] = 2 * auc(gpct[:5], gpct[5:]) - 1
        out.append(row)
    res = pd.DataFrame(out)
    res["sep_5v5"] = (res.auc_5v5 - 0.5).abs() * 2  # 1 = the two groups do not overlap
    return res.sort_values(["sep_5v5", "effect_sd"], ascending=[False, False], key=lambda s: s.abs()), ten


if __name__ == "__main__":
    df, chosen, chosen_exp = build_table()
    res, ten = compare(df, chosen, chosen_exp)
    res.to_csv(OUT / "comparison.csv", index=False)
    ten.to_pickle(OUT / "ten.pkl")
    df.to_pickle(OUT / "table.pkl")
    pd.set_option("display.width", 250)
    print(res.groupby("tier").agg(n=("feature", "size"), perfect_5v5=("sep_5v5", lambda s: (s == 1).sum()),
                                  near_perfect=("sep_5v5", lambda s: (s >= 0.84).sum())))
    show = ["feature", "tier", "auc_5v5", "effect_sd", "best_mean", "worst_mean", "spearman_all",
            "spearman_within", "auc_success_vs_fail"]
    print(res[show].head(60).round(3).to_string(index=False))
