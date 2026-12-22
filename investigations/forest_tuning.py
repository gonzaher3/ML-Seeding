"""
Forest tuning for forest-guided seed selection (2026-12-01). PAPER (12 seeds) and Chung-Lu (22 seeds).

Training data per generator: the 1000 cached training graphs, 20 random sets (traced cache, 66 features)
+ the 20 constructed sets of 2026-11-03 (data/extended/spread_library_*), duplicates per graph removed.
Settings varied: training rows, label, feature set, tree settings. Strategies that use the forest come
from investigations.model_seeding (pick among heuristics, cascade lookahead, hill climbs).

Stages (run from the root: python -m investigations.forest_tuning <stage>):
  screen a | b_mono | b | c   offline: fit each setting on the training graphs, score the DEV library (60 graphs,
            BASE_SEED + 3, 556 candidates with one matcher run each), within-pool rank correlation + pick vs greedy max cascade
  search s1 live strategies for selected settings on the 60 DEV graphs (2 matcher runs per set)
  test      finalists (rule in choose_finalists) + baselines on 200 fresh graphs (BASE_SEED + 5), 3 matcher runs per set
  tws       diagnostic: does training on DEV-library sets near the good sets improve ranking? (offline)
  report    tables + figures
"""
import functools
import os
import sys
import time

import numpy as np
import pandas as pd

from config import BASE_SEED
from Experiments import run_parallel, get_worker_model
from investigations import model_seeding as M

DATA_DIR = M.DATA_DIR
OUT_DIR = os.path.join("outputs", "labelled_outputs", "forest_tuning")
CASES = M.CASES
N_NODES = 400
FILL = {"extra_nearest_seed_dist_reachable": float(N_NODES)}   # NaN when no vertex reaches a seed
TEST_BASE_SEED = BASE_SEED + 5


# ---------------------------------------------------------------- data

@functools.lru_cache(maxsize=None)
def columns(case):
    """(66 feature columns, 44 seed-set columns, 40 base columns) of the traced cache."""
    from FeatureEngineering.model import feature_frame
    from investigations.f_vs_match_ratio import load_cache, seed_set_features
    cache = load_cache(case)
    c66 = list(feature_frame(cache).columns)
    return c66, seed_set_features(cache), [c for c in c66 if not c.startswith(M.EXTRA_PREFIX)]


def train_path(case):
    return os.path.join(DATA_DIR, f"forest_tuning_train_{case}.pkl")


def build_training(case):
    """Random (cache) + constructed (library) rows; one row per distinct set per graph."""
    from investigations.f_vs_match_ratio import load_cache
    c66, _, _ = columns(case)
    cache = load_cache(case).sort_values("graph_id", kind="stable").reset_index(drop=True)
    r = cache[c66 + ["graph_id", "match_ratio", "seeds"]].assign(source="random", set_name="random")
    lib = pd.read_pickle(os.path.join(DATA_DIR, f"spread_library_{case}.pkl")).merge(
        pd.read_pickle(os.path.join(DATA_DIR, f"spread_library_{case}_match.pkl")), on=["graph_id", "set_name"])
    whole = [c for c in c66 if c not in lib.columns]
    lib = lib.merge(cache.groupby("graph_id")[whole].first().reset_index(), on="graph_id")
    c = lib[c66 + ["graph_id", "match_ratio", "seeds", "set_name"]].assign(source="constructed")
    c["seeds"] = c["seeds"].map(lambda s: " ".join(map(str, sorted(map(int, s.split())))))
    r["seeds"] = r["seeds"].map(lambda s: " ".join(map(str, sorted(map(int, str(s).split())))))
    df = pd.concat([r, c], ignore_index=True)
    df = df.drop_duplicates(["graph_id", "seeds"], keep="first").reset_index(drop=True)
    df[c66] = df[c66].fillna(FILL)
    assert not df[c66].isna().any().any()
    return df


def load_training(case):
    if not os.path.exists(train_path(case)):
        build_training(case).to_pickle(train_path(case))
    return pd.read_pickle(train_path(case))


def random_stats(df, graph_col, cols, is_random):
    """Per graph: mean / SD of each column over the graph's random sets."""
    d = df.loc[is_random, [graph_col] + cols]
    return d.groupby(graph_col)[cols].mean(), d.groupby(graph_col)[cols].std(ddof=0)


class Normalizer:
    """Seed-set features relative to the graph's 20 random sets: (x - mean) / SD, SD floored at
    10% of the feature's median per-graph SD (or 1 if that is 0)."""

    def __init__(self, f44, train_sd):
        self.f44 = f44
        med = train_sd.median()
        self.floor = (0.1 * med).where(med > 0, 1.0)


# ---------------------------------------------------------------- settings

GOOD_RULE = "constructed sets whose mean match ratio over the training graphs >= the random sets' mean"


def setting_name(s):
    return "|".join(f"{k}={s[k]}" for k in ("rows", "label", "feats", "msl", "mf", "trees", "mono", "seed"))


def default_setting(**kw):
    s = dict(rows="RC", label="c", feats="f66", msl=50, mf="sqrt", trees=300, mono="none", seed=42)
    s.update(kw)
    return s


class Forest:
    """One forest setting: training rows x label x features x tree settings. score(X, mean, sd) -> scores."""

    def __init__(self, case, s, train=None, cols=None):
        from sklearn.ensemble import RandomForestRegressor
        self.case, self.s = case, s
        c66, f44, c40 = cols or columns(case)
        df = load_training(case) if train is None else train
        rows = s["rows"]
        if rows == "R":
            df = df[df.source == "random"]
        elif rows == "RCgood":
            mr = df.groupby("set_name").match_ratio.mean()
            good = mr[mr >= mr["random"]].index
            df = df[df.set_name.isin(good)]
        elif rows != "RC":
            raise ValueError(rows)
        df = df.reset_index(drop=True)
        rand_mean = df[df.source == "random"].groupby("graph_id").match_ratio.mean()
        if s["label"] == "c":
            y = df.match_ratio - df.graph_id.map(rand_mean)
        elif s["label"] == "rank":
            y = df.groupby("graph_id").match_ratio.rank(pct=True)
        elif s["label"] == "raw":
            y = df.match_ratio
        else:
            raise ValueError(s["label"])
        self.f44, self.c66 = f44, c66
        feats = s["feats"]
        self.cols = {"f66": c66, "f44": f44, "f40": c40, "z66": c66, "z44": f44}[feats]
        X = df[self.cols].astype(float)
        if feats.startswith("z"):
            m, sd = random_stats(df, "graph_id", f44, df.source == "random")
            self.norm = Normalizer(f44, sd)
            X = self.transform(X, m.loc[df.graph_id].reset_index(drop=True), sd.loc[df.graph_id].reset_index(drop=True))
        mono = None
        if s["mono"] != "none":
            mono = self.monotone(df, X, y, s["mono"])
        self.model = RandomForestRegressor(n_estimators=s["trees"], min_samples_leaf=s["msl"],
                                           max_features=s["mf"] if s["mf"] in ("sqrt", "log2") else float(s["mf"]),
                                           random_state=s["seed"], n_jobs=-1, monotonic_cst=mono).fit(X, y)

    def transform(self, X, mean, sd):
        if not self.s["feats"].startswith("z"):
            return X
        Z = X.copy()
        cols = [c for c in self.f44 if c in X.columns]
        s = np.maximum(sd[cols].to_numpy(float), self.norm.floor[cols].to_numpy(float))
        Z[cols] = (X[cols].to_numpy(float) - mean[cols].to_numpy(float)) / s
        return Z

    def monotone(self, df, X, y, rule):
        """Constraint sign per feature: sign of the mean within-graph Spearman with y on random sets,
        for seed-set features with |mean rho| >= threshold (rule 'rho0.1' -> 0.1)."""
        thr = float(rule.replace("rho", ""))
        rnd = (df.source == "random").to_numpy()
        d = X[rnd].assign(_y=y[rnd].to_numpy(), _g=df.graph_id[rnd].to_numpy())
        rk = d.groupby("_g").rank()
        rho = {}
        for c in self.cols:
            if c not in self.f44:
                continue
            a = rk[c].to_numpy().reshape(-1, 20)
            b = rk["_y"].to_numpy().reshape(-1, 20)
            a = a - a.mean(1, keepdims=True)
            b = b - b.mean(1, keepdims=True)
            den = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
            rho[c] = np.nanmean(np.where(den > 0, (a * b).sum(1) / np.where(den > 0, den, 1), np.nan))
        self.rho = pd.Series(rho)
        return [int(np.sign(rho[c])) if c in rho and abs(rho[c]) >= thr else 0 for c in self.cols]

    def score(self, X, mean=None, sd=None):
        X = X[self.cols].astype(float).fillna(FILL)
        if self.s["feats"].startswith("z"):
            X = self.transform(X, mean, sd)
        return self.model.predict(X)


# ---------------------------------------------------------------- screen (offline, DEV library)

SCREEN_POOLS = ["heur", "grasp", "pert_casc", "top3n", "pert_deg", "degp", "R100", "casc_nbhd", "all"]
CORE_POOLS = ["heur", "grasp", "pert_casc", "top3n", "pert_deg"]


def dev_library(case):
    lib = pd.read_pickle(M.dev_path(case)).reset_index(drop=True)
    c66 = columns(case)[0]
    lib[c66] = lib[c66].fillna(FILL)
    _, f44, _ = columns(case)
    is_r20 = ((lib.family == "rand") & (lib.idx < 20)).to_numpy()
    m, sd = random_stats(lib, "graph", f44, is_r20)
    lib_mean = m.loc[lib.graph].reset_index(drop=True)
    lib_sd = sd.loc[lib.graph].reset_index(drop=True)
    return lib, lib_mean, lib_sd


def within_rho(d, s):
    t = d[["graph", "match_ratio"]].assign(s=s)
    r = t.groupby("graph")[["s", "match_ratio"]].rank()
    t = t.assign(rs=r["s"], rm=r["match_ratio"])
    return t.groupby("graph").apply(lambda x: x.rs.corr(x.rm), include_groups=False)


def evaluate_scores(lib, s):
    """Per pool: mean within-graph Spearman and pick minus greedy max cascade (paired, mean over graphs)."""
    base = lib[lib.family == "casc_t3"].set_index("graph")["match_ratio"]
    out = {}
    for p in SCREEN_POOLS:
        mask = M.POOLS[p](lib).to_numpy()
        d = lib[mask]
        rho = within_rho(d, s[mask])
        pick = M.pick_mr(d, s[mask])
        out[f"rho_{p}"] = rho.mean()
        out[f"pick_{p}"] = (pick - base.loc[pick.index]).mean()
    out["rho_core"] = np.mean([out[f"rho_{p}"] for p in CORE_POOLS])
    return out


def screen_settings(stage):
    """Setting lists per screen step (one factor at a time around the current best, then small grids)."""
    if stage == "a":     # rows x label x features at default trees
        return [default_setting(rows=r, label=l, feats=f) for r in ("R", "RC", "RCgood") for l in ("c", "rank", "raw")
                for f in ("f40", "f66", "f44", "z66")]
    bases = [dict(label="raw", feats="f66"), dict(label="c", feats="z66"), dict(label="c", feats="f66")]
    if stage == "b":     # tree settings on the three base combinations (training rows = random + constructed)
        return [default_setting(**b, msl=msl, mf=mf) for b in bases for msl in (5, 20, 50, 150)
                for mf in ("sqrt", "0.33", "1.0")]
    if stage == "b_mono":   # monotone constraints (sign of the within-graph Spearman on random sets)
        return [default_setting(**b, mono=m) for b in bases for m in ("rho0.1", "rho0.05")]
    if stage == "c":     # stability of the best tree settings: other forest seeds, more trees
        tops = [dict(label="c", feats="f66", msl=50, mf="1.0"), dict(label="c", feats="z66", msl=50, mf="1.0"),
                dict(label="raw", feats="f66", msl=20, mf="0.33")]
        return [default_setting(**t, seed=sd) for t in tops for sd in (1, 2)] + \
               [default_setting(**t, trees=1000) for t in tops[:2]] + \
               [default_setting(label="c", feats="f66", seed=sd) for sd in (1, 2)]
    raise ValueError(stage)


def stage_screen(step="a", *cases):
    os.makedirs(OUT_DIR, exist_ok=True)
    cases = cases or tuple(CASES)
    settings = screen_settings(step) if isinstance(step, str) else step
    for case in cases:
        path = os.path.join(OUT_DIR, f"screen_{case}.csv")
        done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["setting"])
        train, cols = load_training(case), columns(case)
        lib, lm, lsd = dev_library(case)
        rows = []
        for s in settings:
            name = setting_name(s)
            if name in set(done.setting):
                continue
            t0 = time.time()
            f = Forest(case, s, train=train, cols=cols)
            sc = f.score(lib, lm, lsd)
            r = {"setting": name, **s, **evaluate_scores(lib, sc), "fit_s": time.time() - t0}
            rows.append(r)
            print(f"[{case}] {name}: rho_core {r['rho_core']:.3f} heur {r['pick_heur']:+.3f} "
                  f"nbhd {r['pick_casc_nbhd']:+.3f} ({r['fit_s']:.0f}s)", flush=True)
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if rows else done
        done.to_csv(path, index=False)


# ---------------------------------------------------------------- live strategies (DEV search / test)

STRATEGIES = ["pick_heur", "lookahead", "hc_deg", "hc_casc"]


def set_key(s):
    return " ".join(map(str, sorted(int(v) for v in s)))


def set_run_seed(g, s, r):
    """Matcher RNG seed for (graph, seed set, repeat): identical sets get identical runs."""
    return M.run_seed(g["seed"], "set:" + set_key(s), r)


def graph_context(g, k):
    """Heuristic sets, the 20 random sets (also used for normalisation) and their features."""
    heur = M.heuristic_sets(g, k)
    rand = M.family_sets(g, k, "rand", 20, heur)
    R = pd.DataFrame([M.set_features(g, s) for s in rand]).fillna(FILL)
    return heur, rand, R


def forest_scorer(g, forest, R):
    f44 = forest.f44
    mean, sd = R[f44].mean().to_frame().T, R[f44].std(ddof=0).to_frame().T

    def score(sets):
        return forest.score(pd.DataFrame([M.set_features(g, s) for s in sets]), mean, sd)
    return score


def build_strategy(strategy, g, k, heur, score, tag):
    if strategy == "pick_heur":
        cands = list(heur.values())
        return cands[int(np.argmax(score(cands)))]
    if strategy == "lookahead":
        return M.lookahead_cascade(score, g, k)
    if strategy == "lookahead8":
        return M.lookahead_cascade(score, g, k, top=8)
    pool = M.top_k(g["deg"], 4 * k, g["deg"])
    if strategy == "hc_deg":
        return M.hill_climb(score, M.rng_for(g["seed"], f"hc_deg:{tag}"), heur["deg_top"], pool)
    if strategy == "hc_casc":
        return M.hill_climb(score, M.rng_for(g["seed"], f"hc_casc:{tag}"), heur["casc_t3"], pool)
    raise ValueError(strategy)


def search_job(job):
    gen, k = CASES[job["case"]]
    forests = get_worker_model()
    g = M.load_graph(gen, job["graph_seed"])
    heur, rand, R = graph_context(g, k)
    sets = {"casc_t3": heur["casc_t3"], "deg_top": heur["deg_top"]}
    scorers = {key: forest_scorer(g, forests[(job["case"], key)], R) for key in job["settings"]}
    for key, score in scorers.items():
        for strat in job["strategies"]:
            sets[f"{strat}:{key}"] = build_strategy(strat, g, k, heur, score, key)
    names = list(sets)
    final = [np.asarray(sets[n], int) for n in names]
    own = {key: score(final) for key, score in scorers.items()}   # each forest's score of every final set
    rows = []
    for i, name in enumerate(names):
        s = final[i]
        assert len(set(s.tolist())) == k, name
        f = M.set_features(g, s)
        row = {"graph": job["graph"], "method": name, "seeds": set_key(s),
               "cascade3": f[f"{M.EXTRA_PREFIX}cascade_r2_step3"], "avg_seed_deg": f["G1_avg_seed_deg"],
               **{f"score_{key}": own[key][i] for key in own}}
        for r in range(job["repeats"]):
            rows.append({**row, "rep": r, "match_ratio": M.match_ratio(g, s, set_run_seed(g, s, r))})
    return job["index"], rows


def fit_forests(case, settings):
    train, cols = load_training(case), columns(case)
    out = {}
    for key, s in settings.items():
        f = Forest(case, s, train=train, cols=cols)
        f.model.set_params(n_jobs=1)
        out[(case, key)] = f
    return out


def summarize(df, ref="casc_t3"):
    m = df.groupby(["graph", "method"]).match_ratio.mean().unstack()
    d = m.sub(m[ref], axis=0)
    per = df.groupby("method")
    out = pd.DataFrame({"mr": m.mean(), "vs_casc": d.mean(), "ci": 1.96 * d.std(ddof=1) / np.sqrt(len(d)),
                        "win": (d > 1e-12).mean(), "loss": (d < -1e-12).mean()})
    if "seeds" in df:
        ref_seeds = df[df.method == ref].groupby("graph").seeds.first()
        first = df.drop_duplicates(["graph", "method"])
        out["same_as_ref"] = first.assign(same=first.seeds.values == ref_seeds.loc[first.graph].values) \
            .groupby("method").same.mean()
        out["cascade3"] = per.cascade3.mean()
        out["avg_seed_deg"] = per.avg_seed_deg.mean()
    return out


# Chosen from the screen (steps a-c) before any live search: the old forest (reference), the user's data
# with default trees, and the best tree settings on three representations.
SEARCH_SETTINGS = {
    "s1": {
        "old": default_setting(rows="R", label="c", feats="f40"),
        "plain": default_setting(),
        "T1": default_setting(mf="1.0"),
        "T2": default_setting(feats="z66", mf="1.0"),
        "T3": default_setting(label="raw", msl=20, mf="0.33"),
    },
}


def search_path(case, tag):
    return os.path.join(DATA_DIR, f"forest_tuning_search_{tag}_{case}.pkl")


def stage_search(tag="s1", *cases, n_graphs=60, repeats=2):
    os.makedirs(OUT_DIR, exist_ok=True)
    cases = cases or tuple(CASES)
    settings = SEARCH_SETTINGS[tag]
    for case in cases:
        t0 = time.time()
        models = fit_forests(case, settings)
        jobs = M.graph_jobs(case, n_graphs, M.DEV_BASE_SEED)
        for j in jobs:
            j.update({"settings": list(settings), "strategies": STRATEGY_SETS[tag], "repeats": repeats})
        res = run_parallel(jobs, search_job, model=models, n_procs=M.N_PROCS, label=f"DEV search {tag}")
        df = pd.DataFrame([r for rows in res for r in rows])
        df.to_pickle(search_path(case, tag))
        summ = summarize(df)
        summ.round(4).to_csv(os.path.join(OUT_DIR, f"search_{tag}_{case}.csv"))
        print(f"\n=== {case}: DEV search {tag}, {n_graphs} graphs, {repeats} runs per set ({(time.time() - t0) / 60:.1f} min)")
        print(summ.sort_values("mr", ascending=False).round(3).to_string(), flush=True)


STRATEGY_SETS = {"s1": STRATEGIES}


# ---------------------------------------------------------------- test (fresh graphs, pre-declared finalists)

# Finalist rule, declared before the DEV search results were seen:
#   1. "best tuned forest" = the setting among T1 / T2 / T3 with the highest DEV difference to greedy max
#      cascade, averaged over the 4 strategies and both generators;
#   2. test rows = that forest with all 4 strategies, + the "plain" forest (all hand-built sets, default trees)
#      with its own best DEV strategy (shows what tuning adds), + "arbiter" (derived, no extra runs): the best
#      tuned forest picks one set among greedy max cascade and its own 4 strategy outputs;
#   3. baselines below; 200 fresh graphs per generator (BASE_SEED + 5), 3 matcher runs per set.
TUNED = ["T1", "T2", "T3"]
TEST_SETTINGS = {}     # key -> setting dict (filled by choose_finalists from the DEV search CSVs)
TEST_FINALISTS = []    # (strategy, setting key)
BASELINES = ["casc_t3", "deg_top", "betweenness", "deg_spread2", "hc_deg_ridge", "lookahead_rf40"]


def choose_finalists(tag="s1"):
    """Apply the finalist rule above to the DEV search results."""
    d = {}
    for case in CASES:
        s = pd.read_csv(os.path.join(OUT_DIR, f"search_{tag}_{case}.csv"), index_col=0)["vs_casc"]
        d[case] = s
    d = pd.DataFrame(d).mean(axis=1)
    per_setting = {key: d[[f"{st}:{key}" for st in STRATEGY_SETS[tag]]].mean() for key in TUNED}
    best = max(per_setting, key=per_setting.get)
    plain_best = max(STRATEGY_SETS[tag], key=lambda st: d[f"{st}:plain"])
    settings = {best: SEARCH_SETTINGS[tag][best], "plain": SEARCH_SETTINGS[tag]["plain"]}
    finalists = [(st, best) for st in STRATEGY_SETS[tag]] + [(plain_best, "plain")]
    return settings, finalists, per_setting, d


def test_job(job):
    gen, k = CASES[job["case"]]
    models = get_worker_model()
    V = models[(job["case"], "validators")]
    g = M.load_graph(gen, job["graph_seed"])
    heur, rand, R = graph_context(g, k)
    rows = []
    # random sets (1 run each) and the current method: RF-40 (random sets only) picks the best of the 20
    mr = [M.match_ratio(g, s, set_run_seed(g, s, 0)) for s in rand]
    rf40 = V.rf40.predict(R[V.c40])
    rows.append({"graph": job["graph"], "method": "random", "rep": 0, "match_ratio": float(np.mean(mr))})
    rows.append({"graph": job["graph"], "method": "rf40_pick20", "rep": 0, "match_ratio": mr[int(np.argmax(rf40))]})
    sets = {"casc_t3": heur["casc_t3"], "deg_top": heur["deg_top"], "betweenness": heur["betweenness"],
            "deg_spread2": heur["deg_spread2"]}
    pool = M.top_k(g["deg"], 4 * k, g["deg"])
    sets["hc_deg_ridge"] = M.hill_climb(M.make_scorer(g, V, "ridge"), M.rng_for(g["seed"], "hc_deg:ridge"),
                                        heur["deg_top"], pool)
    sets["lookahead_rf40"] = M.lookahead_cascade(M.make_scorer(g, V, "rf40"), g, k)
    scorers = {key: forest_scorer(g, models[(job["case"], key)], R) for key in job["settings"]}
    for strat, key in job["finalists"]:
        sets[f"{strat}:{key}"] = build_strategy(strat, g, k, heur, scorers[key], key)
    names = list(sets)
    final = [np.asarray(sets[n], int) for n in names]
    own = {key: score(final) for key, score in scorers.items()}
    for i, name in enumerate(names):
        s = final[i]
        assert len(set(s.tolist())) == k, name
        f = M.set_features(g, s)
        row = {"graph": job["graph"], "method": name, "seeds": set_key(s),
               "cascade3": f[f"{M.EXTRA_PREFIX}cascade_r2_step3"], "avg_seed_deg": f["G1_avg_seed_deg"],
               **{f"score_{key}": own[key][i] for key in own}}
        for r in range(job["repeats"]):
            rows.append({**row, "rep": r, "match_ratio": M.match_ratio(g, s, set_run_seed(g, s, r))})
    return job["index"], rows


def test_path(case):
    return os.path.join(DATA_DIR, f"forest_tuning_test_{case}.pkl")


def stage_test(*cases, n_graphs=200, repeats=3):
    import json
    os.makedirs(OUT_DIR, exist_ok=True)
    cases = cases or tuple(CASES)
    settings, finalists, per_setting, _ = choose_finalists()
    TEST_SETTINGS.update(settings)
    TEST_FINALISTS[:] = finalists
    with open(os.path.join(OUT_DIR, "finalists.json"), "w") as fh:
        json.dump({"settings": settings, "finalists": finalists,
                   "dev_mean_vs_casc_per_tuned_setting": per_setting}, fh, indent=1)
    print("finalists:", finalists, "| DEV mean vs greedy cascade per tuned setting:",
          {k: round(v, 4) for k, v in per_setting.items()}, flush=True)
    for case in cases:
        t0 = time.time()
        models = fit_forests(case, TEST_SETTINGS)
        V = M.Validators(case)
        models[(case, "validators")] = V
        jobs = M.graph_jobs(case, n_graphs, TEST_BASE_SEED)
        for j in jobs:
            j.update({"settings": list(TEST_SETTINGS), "finalists": TEST_FINALISTS, "repeats": repeats})
        res = run_parallel(jobs, test_job, model=models, n_procs=M.N_PROCS, label="test graphs")
        df = pd.DataFrame([r for rows in res for r in rows])
        df.to_pickle(test_path(case))
        summ = summarize(df)
        summ.round(4).to_csv(os.path.join(OUT_DIR, f"test_{case}.csv"))
        print(f"\n=== {case}: {n_graphs} fresh graphs (BASE_SEED + 5), {repeats} runs per set "
              f"({(time.time() - t0) / 60:.1f} min)")
        print(summ.sort_values("mr", ascending=False).round(3).to_string(), flush=True)


# ---------------------------------------------------------------- old techniques, old vs new forest (same test graphs)

def extra_path(case):
    return os.path.join(DATA_DIR, f"forest_tuning_test_extra_{case}.pkl")


def extra_job(job):
    """Missing rows for the old-vs-new comparison: old forest (RF-40) picks among heuristic sets and hill
    climbs from highest degree; tuned forest picks the best of the 20 random sets (1 run, as rf40_pick20)."""
    gen, k = CASES[job["case"]]
    models = get_worker_model()
    V = models[(job["case"], "validators")]
    g = M.load_graph(gen, job["graph_seed"])
    heur, rand, R = graph_context(g, k)
    t1 = forest_scorer(g, models[(job["case"], "T1")], R)
    pick = rand[int(np.argmax(t1(rand)))]
    rows = [{"graph": job["graph"], "method": "pick20:T1", "rep": 0,
             "match_ratio": M.match_ratio(g, pick, set_run_seed(g, pick, 0))}]
    old = M.make_scorer(g, V, "rf40")
    sets = {"pick_heur_rf40": build_strategy("pick_heur", g, k, heur, old, "rf40"),
            "hc_deg_rf40": build_strategy("hc_deg", g, k, heur, old, "rf40")}
    for name, s in sets.items():
        s = np.asarray(s, int)
        for r in range(job["repeats"]):
            rows.append({"graph": job["graph"], "method": name, "rep": r, "seeds": set_key(s),
                         "match_ratio": M.match_ratio(g, s, set_run_seed(g, s, r))})
    return job["index"], rows


def stage_extra(*cases, n_graphs=200, repeats=3):
    for case in cases or tuple(CASES):
        t0 = time.time()
        models = fit_forests(case, {"T1": SEARCH_SETTINGS["s1"]["T1"]})
        models[(case, "validators")] = M.Validators(case)
        jobs = M.graph_jobs(case, n_graphs, TEST_BASE_SEED)
        for j in jobs:
            j["repeats"] = repeats
        res = run_parallel(jobs, extra_job, model=models, n_procs=M.N_PROCS, label="test graphs (extra)")
        pd.DataFrame([r for rows in res for r in rows]).to_pickle(extra_path(case))
        print(f"{case}: done ({(time.time() - t0) / 60:.1f} min)", flush=True)


# ---------------------------------------------------------------- seed-count sweep (final methods, 1 run per set)

SWEEP_BASE_SEED = BASE_SEED + 6


def sweep_path(case):
    return os.path.join(DATA_DIR, f"forest_tuning_sweep_{case}.pkl")


def sweep_job(job):
    """All FINAL_LABELS methods on one graph at seed count job['k']; T1 is trained at the family's own count."""
    gen, _ = CASES[job["case"]]
    k = job["k"]
    g = M.load_graph(gen, job["graph_seed"])
    heur, rand, R = graph_context(g, k)
    score = forest_scorer(g, get_worker_model()[(job["case"], "T1")], R)
    mr = [M.match_ratio(g, s, set_run_seed(g, s, 0)) for s in rand]
    out = {"random": float(np.mean(mr)), "pick20:T1": mr[int(np.argmax(score(rand)))]}
    sets = {m: heur[m] for m in ("betweenness", "deg_top", "casc_t3")}
    for st in job["strategies"]:
        sets[f"{st}:T1"] = build_strategy(st, g, k, heur, score, "T1")
    for name, s in sets.items():
        out[name] = M.match_ratio(g, np.asarray(s, int), set_run_seed(g, s, 0))
    return job["index"], [{"graph": job["graph"], "k": k, "method": m, "match_ratio": v} for m, v in out.items()]


SWEEP_COUNTS = {"PAPER": [3, 8, 12, 20, 40], "Chung-Lu": [3, 10, 22, 40, 70]}   # from the seed-count heatmaps
SWEEP_STRATEGIES = ["pick_heur"]   # lookahead / hc_deg left out to keep the run short


def stage_sweep(*cases, n_graphs=10):
    for case in cases or tuple(CASES):
        t0 = time.time()
        models = fit_forests(case, {"T1": SEARCH_SETTINGS["s1"]["T1"]})
        ks = SWEEP_COUNTS[case]
        jobs = [{**j, "k": k, "strategies": SWEEP_STRATEGIES, "index": i * len(ks) + n}
                for i, j in enumerate(M.graph_jobs(case, n_graphs, SWEEP_BASE_SEED)) for n, k in enumerate(ks)]
        res = run_parallel(jobs, sweep_job, model=models, n_procs=M.N_PROCS, label=f"{case} seed sweep")
        pd.DataFrame([r for rows in res for r in rows]).to_pickle(sweep_path(case))
        print(f"{case}: done ({(time.time() - t0) / 60:.1f} min)", flush=True)


def plot_sweep_classic(case, path):
    """Original utils.Plotting.plot_results style: line + dots per method, shaded 95% CI, grid; plus a title."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scipy.stats as st
    df = pd.read_pickle(sweep_path(case))
    ks = sorted(df.k.unique())
    plt.figure(figsize=(10, 6))
    for meth in [m for m in FINAL_LABELS if m in set(df.method)]:
        d = df[df.method == meth].groupby("k").match_ratio
        means = np.array([d.get_group(k).mean() for k in ks])
        ci = np.array([1.96 * st.sem(d.get_group(k)) for k in ks])
        plt.plot(ks, means, marker="o", label=FINAL_LABELS[meth])
        plt.fill_between(ks, means - ci, means + ci, alpha=0.2)
    plt.xlabel("Number of Seeds")
    plt.ylabel("Match Ratio")
    plt.title(f"{case}: match ratio vs number of seeds ({df.graph.nunique()} fresh graphs per seed count, "
              f"forest trained at {CASES[case][1]} seeds)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_sweep(path):
    """Mean match ratio vs seed count, one line per method (heuristics grey shades, forest methods blue shades)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"random": ("#c2c2c2", "--"), "betweenness": ("#9a9a9a", ":"), "deg_top": ("#666666", "-."),
             "casc_t3": ("#191919", "-"), "pick20:T1": ("#84b9f3", "-"), "pick_heur:T1": ("#338ced", "-"),
             "lookahead:T1": ("#1b64be", "-"), "hc_deg:T1": ("#f47230", "-")}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    rows = []
    for ax, case in zip(axes, CASES):
        df = pd.read_pickle(sweep_path(case))
        m = df.groupby(["k", "method"]).match_ratio.mean().unstack()
        rows.append(m.assign(dataset=case))
        for meth, lab in FINAL_LABELS.items():
            c, ls = style[meth]
            ax.plot(m.index, m[meth], ls, color=c, lw=2.2 if ":" in meth or meth == "casc_t3" else 1.6,
                    marker="o", ms=4, label=lab)
        ax.axvline(CASES[case][1], color=GRID, lw=6, zorder=0)
        ax.text(CASES[case][1], 0.02, " training seed count", color=MUTED, fontsize=8, rotation=90, va="bottom")
        ax.set_xticks(m.index)
        ax.set_ylim(0, 1)
        ax.set_title(f"{case}, {df.graph.nunique()} fresh graphs per seed count", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Number of seeds", fontsize=9, color=MUTED)
        ax.set_ylabel("Mean match ratio", fontsize=9, color=MUTED)
        style_axis(ax, "y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("Seeding strategies across seed counts (1 matcher run per set; forest trained at the shaded count only)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 0.78, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    pd.concat(rows).round(4).to_csv(path.replace(".png", ".csv"))


# ---------------------------------------------------------------- diagnostic: train where you search (offline)

def stage_tws(*cases, key="T1"):
    """Does the forest rank near-top sets better if it also trains on sets like them? 5-fold over the 60 DEV
    graphs: forest <key> trained on the training graphs (random + constructed) + the DEV library of 48 DEV
    graphs, scored on the 12 held-out DEV graphs. Label centered on each graph's 20 random sets. No matcher runs."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupKFold
    cases = cases or tuple(CASES)
    s = SEARCH_SETTINGS["s1"][key]
    assert s["feats"] == "f66" and s["label"] == "c" and s["rows"] == "RC"
    out = []
    for case in cases:
        c66 = columns(case)[0]
        train = load_training(case)
        ytr = train.match_ratio - train.graph_id.map(train[train.source == "random"].groupby("graph_id").match_ratio.mean())
        lib, _, _ = dev_library(case)
        r20 = (lib.family == "rand") & (lib.idx < 20)
        ylib = lib.match_ratio - lib.graph.map(lib[r20].groupby("graph").match_ratio.mean())
        graphs = np.array(sorted(lib.graph.unique()))
        sc_base = Forest(case, s, train=train).score(lib)
        sc_tws = np.full(len(lib), np.nan)
        for tr, te in GroupKFold(5).split(graphs, groups=graphs):
            fit_rows = lib.graph.isin(graphs[tr]).to_numpy()
            X = pd.concat([train[c66], lib.loc[fit_rows, c66]], ignore_index=True).astype(float)
            y = np.r_[ytr.to_numpy(), ylib[fit_rows].to_numpy()]
            m = RandomForestRegressor(s["trees"], min_samples_leaf=s["msl"], max_features=float(s["mf"]),
                                      random_state=s["seed"], n_jobs=int(os.environ.get("TWS_JOBS", -1))).fit(X, y)
            held = lib.graph.isin(graphs[te]).to_numpy()
            sc_tws[held] = m.predict(lib.loc[held, c66].astype(float))
        for name, sc in (("training graphs only", sc_base), ("+ DEV library of other DEV graphs", sc_tws)):
            out.append({"dataset": case, "forest": f"{key}, {name}", **evaluate_scores(lib, sc)})
        print(pd.DataFrame(out[-2:]).set_index("forest")[[f"rho_{p}" for p in SCREEN_POOLS] + ["pick_heur", "pick_casc_nbhd"]]
              .round(3).to_string(), flush=True)
    pd.DataFrame(out).round(4).to_csv(os.path.join(OUT_DIR, "train_where_you_search_dev.csv"), index=False)


def add_arbiter(df, key, strategies=STRATEGIES):
    """Derived method 'arbiter:<key>': forest <key> picks one set among greedy max cascade and its own
    strategy outputs (highest score; ties in the listed order). No extra matcher runs."""
    cands = ["casc_t3"] + [f"{st}:{key}" for st in strategies]
    d = df[df.method.isin(cands)].copy()
    d["order"] = d.method.map({m: i for i, m in enumerate(cands)})
    first = d.drop_duplicates(["graph", "method"]).sort_values(["graph", f"score_{key}", "order"],
                                                               ascending=[True, False, True])
    pick = first.groupby("graph").method.first()
    arb = d[d.method == d.graph.map(pick)].assign(method=f"arbiter:{key}").drop(columns="order")
    return pd.concat([df, arb], ignore_index=True)


# ---------------------------------------------------------------- report

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]          # ordinal blue (validated, --ordinal)
POOL_LABELS = {"R100": "100 random sets", "degp": "120 degree-weighted random sets",
               "top3n": "60 random subsets of the top-3k degree", "pert_deg": "60 tweaks of highest degree",
               "heur": "16 heuristic sets", "pert_casc": "60 tweaks of greedy max cascade",
               "grasp": "140 randomized greedy cascades"}
LEVERS = [   # cumulative steps from the old forest to the tuned one
    ("Old forest: 40 features, random sets only", default_setting(rows="R", label="c", feats="f40")),
    ("66 features, random sets only", default_setting(rows="R", label="c", feats="f66")),
    ("66 features + hand-built sets", default_setting()),
    ("+ all features at every split (tuned, T1)", default_setting(mf="1.0")),
]


def style_axis(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sd in ("top", "right"):
        ax.spines[sd].set_visible(False)
    for sd in ("left", "bottom"):
        ax.spines[sd].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def plot_levers(path):
    """Within-graph rank correlation per DEV pool for the cumulative steps in LEVERS."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pools = list(POOL_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.2), sharey=True)
    rows = []
    for ax, case in zip(axes, CASES):
        s = pd.read_csv(os.path.join(OUT_DIR, f"screen_{case}.csv")).set_index("setting")
        h = 0.8 / len(LEVERS)
        for i, ((lab, st), col) in enumerate(zip(LEVERS, RAMP)):
            y = np.arange(len(pools)) - 0.4 + h / 2 + i * h
            v = np.array([s.loc[setting_name(st), f"rho_{p}"] for p in pools])
            ax.barh(y, v, height=h - 0.02, color=col, label=lab)
            rows += [{"dataset": case, "step": lab, "pool": p, "rho": vv} for p, vv in zip(pools, v)]
            if i in (0, len(LEVERS) - 1):   # label the old and the tuned forest only
                for yy, vv in zip(y, v):
                    ax.text(max(vv, 0) + 0.008, yy, f"{vv:.2f}", va="center", fontsize=7.3, color=INK)
        ax.set_yticks(np.arange(len(pools)))
        ax.set_yticklabels([POOL_LABELS[p] for p in pools], fontsize=9, color=INK)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_xlim(min(-0.05, ax.get_xlim()[0]), 0.8)
        ax.set_title(f"{case} ({CASES[case][1]} seeds), 60 DEV graphs", loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("Rank correlation of forest score with match ratio inside the pool\n"
                      "(mean over graphs; higher = the forest orders these sets better)", fontsize=8.8, color=MUTED)
        style_axis(ax)
    axes[0].invert_yaxis()   # shared y axis: invert once
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8.8, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("What made the forest better: each step added in turn (DEV candidate pools, no new matcher runs)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).round(4).to_csv(path.replace(".png", ".csv"), index=False)


def plot_dev_heatmap(tag, path):
    """Strategy x forest: DEV mean match ratio minus greedy max cascade (diverging red - gray - blue)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    keys = list(SEARCH_SETTINGS[tag])
    klab = {"old": "Old forest\n(40 feat., random\nsets only)", "plain": "66 feat. +\nhand-built sets\n(default trees)",
            "T1": "T1: + all features\nper split", "T2": "T2: T1 with features\nrelative to random sets",
            "T3": "T3: raw label,\nleaf 20, 1/3 features"}
    slab = {"pick_heur": "Forest picks among\n16 heuristic sets", "lookahead": "Greedy cascade +\nforest lookahead",
            "hc_deg": "Hill climb from\nhighest degree", "hc_casc": "Hill climb from\ngreedy max cascade",
            "arbiter": "Forest picks among greedy\ncascade + its 4 outputs"}
    strategies = STRATEGY_SETS[tag] + ["arbiter"]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 10.2))
    tabs = []
    for ax, case in zip(axes, CASES):
        df = pd.read_pickle(search_path(case, tag))
        for key in keys:
            df = add_arbiter(df, key)
        summ = summarize(df)
        t = pd.DataFrame([[summ.loc[f"{st}:{key}", "vs_casc"] for key in keys] for st in strategies],
                         index=strategies, columns=keys)
        tabs.append(t.assign(dataset=case))
        ax.imshow(t.to_numpy(float), cmap=cmap, vmin=-0.04, vmax=0.04, aspect="auto")
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                ax.text(j, i, f"{t.iat[i, j]:+.3f}", ha="center", va="center", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([klab[k] for k in keys], fontsize=8, color=INK)
        ax.set_yticks(range(len(strategies)))
        ax.set_yticklabels([slab[s] for s in strategies], fontsize=8.5, color=INK)
        ax.set_title(f"{case} ({CASES[case][1]} seeds), 60 DEV graphs, 2 runs per set", loc="left",
                     fontsize=10.5, color=INK)
        for sd in ax.spines.values():
            sd.set_visible(False)
        ax.tick_params(length=0)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-0.04, 0.04))
    cb = fig.colorbar(sm, ax=axes, shrink=0.8, pad=0.015)
    cb.set_label("match ratio minus greedy max cascade\n(blue = better, red = worse)", color=MUTED, fontsize=8.5)
    cb.outline.set_visible(False)
    fig.suptitle("DEV search: each forest used by each strategy (95% CIs about ±0.010-0.016)", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    pd.concat(tabs).round(4).to_csv(path.replace(".png", ".csv"))


GROUP_COLORS = {"new": "#257de0", "old": "#f47230", "ridge": "#00b894", "heuristic": "#9a9a9a"}
GROUP_LABELS = {"new": "Forest trained with hand-built sets (new)", "old": "Old forest (random sets only)",
                "ridge": "Ridge (not a forest, reference)", "heuristic": "Heuristic (no model)"}


def plot_test(panels, labels, groups, path, ref="casc_t3", title=""):
    """panels: list of (title, DataFrame graph x method). Dot = mean, line = 95% CI; text = paired diff to ref."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    methods = list(labels)
    fig, axes = plt.subplots(1, len(panels), figsize=(7.8 * len(panels) + 1.6, 0.46 * len(methods) + 2.1),
                             sharex=True, squeeze=False)
    lo, hi = np.inf, -np.inf
    for ax, (name, m) in zip(axes.flat, panels):
        ax.axvline(m[ref].mean(), color=AXIS, lw=0.9, zorder=0)
        for y, meth in enumerate(reversed(methods)):
            if meth not in m:
                continue
            col = m[meth]
            mu, ci = col.mean(), 1.96 * col.std(ddof=1) / np.sqrt(col.notna().sum())
            d = m[meth] - m[ref]
            lo, hi = min(lo, mu - ci), max(hi, mu + ci)
            c = GROUP_COLORS[groups[meth]]
            ax.plot([mu - ci, mu + ci], [y, y], color=c, linewidth=2, solid_capstyle="round")
            ax.plot(mu, y, "o", markersize=8, color=c, markeredgecolor="white", markeredgewidth=1.5)
            txt = f"{mu:.3f}  (the bar)" if meth == ref else \
                f"{mu:.3f}  ({d.mean():+.3f} ± {1.96 * d.std(ddof=1) / np.sqrt(d.notna().sum()):.3f})"
            ax.text(mu + ci, y, "  " + txt, va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([labels[mm] for mm in reversed(methods)], fontsize=9, color=INK)
        ax.set_title(name, fontsize=11, loc="left", color=INK)
        style_axis(ax)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Match ratio", fontsize=9, color=MUTED)
    axes.flat[0].set_xlim(lo - 0.01, hi + 0.125)
    used = [gk for gk in GROUP_COLORS if gk in set(groups.values())]
    fig.legend(handles=[Line2D([], [], color=GROUP_COLORS[gk], marker="o", linewidth=2, label=GROUP_LABELS[gk])
                        for gk in used], loc="upper center", ncol=len(used), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.955), labelcolor=INK)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.008, "Dot = mean match ratio over the graphs, line = 95% CI. In brackets: paired difference to "
             "greedy max cascade (± 95% CI); grey vertical line = greedy max cascade.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


TEST_LABELS = {
    "random": "Random set (average of 20)",
    "rf40_pick20": "Old forest picks best of 20 random (current use)",
    "betweenness": "Highest betweenness",
    "deg_top": "Highest degree",
    "deg_spread2": "Highest degree, no two seeds adjacent",
    "casc_t3": "Greedy max cascade (3 steps)",
    "lookahead_rf40": "Greedy cascade + old forest lookahead",
    "hc_deg_ridge": "Hill climb from highest degree (ridge)",
    "lookahead:plain": "Greedy cascade + forest lookahead (default trees)",
    "pick_heur:T1": "Tuned forest picks among 16 heuristic sets",
    "hc_casc:T1": "Hill climb from greedy max cascade (tuned forest)",
    "lookahead:T1": "Greedy cascade + tuned forest lookahead",
    "hc_deg:T1": "Hill climb from highest degree (tuned forest)",
    "arbiter:T1": "Tuned forest picks among cascade + its 4 outputs",
}
TEST_GROUPS = {"random": "heuristic", "rf40_pick20": "old", "betweenness": "heuristic", "deg_top": "heuristic",
               "deg_spread2": "heuristic", "casc_t3": "heuristic", "lookahead_rf40": "old", "hc_deg_ridge": "ridge"}


FINAL_LABELS = {   # the old forest techniques (model_seeding test_methods_forest.png), now with the tuned forest
    "random": "Random set (average of 20)",
    "betweenness": "Highest betweenness",
    "deg_top": "Highest degree",
    "casc_t3": "Greedy max cascade",
    "pick20:T1": "Forest picks best of 20 random sets",
    "pick_heur:T1": "Forest picks among 16 heuristic sets",
    "lookahead:T1": "Greedy cascade + forest lookahead",
    "hc_deg:T1": "Hill climb from highest degree (forest)",
}
OLD_NEW = {"pick20:T1": "rf40_pick20", "pick_heur:T1": "pick_heur_rf40", "lookahead:T1": "lookahead_rf40",
           "hc_deg:T1": "hc_deg_rf40"}


def final_table(case):
    df = pd.concat([pd.read_pickle(test_path(case)), pd.read_pickle(extra_path(case))])
    return df.groupby(["graph", "method"]).match_ratio.mean().unstack()


OVERLAP_TAGS = {"random": "Random", "betweenness": "Betweenness", "deg_top": "Degree", "casc_t3": "Cascade",
                "pick20:T1": "F: best of 20", "pick_heur:T1": "F: heuristics", "lookahead:T1": "F: lookahead",
                "hc_deg:T1": "F: hill climb"}


def overlap_path(case):
    return os.path.join(DATA_DIR, f"forest_tuning_overlap_sets_{case}.pkl")


def overlap_job(job):
    """The 20 random sets and the tuned forest's pick among them (+ its 1-run match ratio, as a check)."""
    gen, k = CASES[job["case"]]
    g = M.load_graph(gen, job["graph_seed"])
    heur, rand, R = graph_context(g, k)
    pick = rand[int(np.argmax(forest_scorer(g, get_worker_model()[(job["case"], "T1")], R)(rand)))]
    return job["index"], {"graph": job["graph"], "rand": [set_key(s) for s in rand], "pick20:T1": set_key(pick),
                          "pick20_mr": M.match_ratio(g, pick, set_run_seed(g, pick, 0))}


def stage_overlap_sets(*cases, n_graphs=200):
    for case in cases or tuple(CASES):
        models = fit_forests(case, {"T1": SEARCH_SETTINGS["s1"]["T1"]})
        res = run_parallel(M.graph_jobs(case, n_graphs, TEST_BASE_SEED), overlap_job, model=models,
                           n_procs=M.N_PROCS, label=f"{case} overlap sets")
        df = pd.DataFrame(res)
        stored = final_table(case)["pick20:T1"]
        print(case, "pick-of-20 reproduces stored match ratio on",
              int(np.isclose(df.set_index("graph").pick20_mr, stored.loc[df.graph]).sum()), "of", len(df), "graphs")
        df.to_pickle(overlap_path(case))


def overlap_matrix(case):
    """Mean share of shared seeds for each pair of FINAL_LABELS methods over the test graphs; 'random' = mean over
    the graph's 20 random sets (random vs random: mean over pairs of different random sets)."""
    test = pd.read_pickle(test_path(case)).drop_duplicates(["graph", "method"])
    seeds = test.pivot(index="graph", columns="method", values="seeds")
    extra = pd.read_pickle(overlap_path(case)).set_index("graph")
    seeds["pick20:T1"] = extra["pick20:T1"]
    return overlap_table(seeds, extra["rand"], CASES[case][1])


def overlap_table(seeds, rand_sets, k, meths=None):
    """seeds: graph x method seed strings; rand_sets: graph -> list of the graph's random-set seed strings."""
    meths = meths or list(FINAL_LABELS)
    tot = np.zeros((len(meths), len(meths)))
    for gr, row in seeds.iterrows():
        sets = {m: set(row[m].split()) for m in meths if m != "random"}
        rand = [set(s.split()) for s in rand_sets.loc[gr]]
        for i, a in enumerate(meths):
            for j, b in enumerate(meths):
                if a == "random" and b == "random":
                    v = np.mean([len(x & y) for n, x in enumerate(rand) for y in rand[n + 1:]])
                elif a == "random" or b == "random":
                    v = np.mean([len(x & sets[b if a == "random" else a]) for x in rand])
                else:
                    v = len(sets[a] & sets[b])
                tot[i, j] += v / k
    return pd.DataFrame(tot / len(seeds), index=meths, columns=meths)


def plot_methods_overlap(case, m, ov, path, k=None, matcher=None):
    """Left: test-method dot plot; right: lower-triangle seed-overlap heatmap, rows aligned with the dot plot.
    k / matcher: seed count (default: the family's) and matcher name shown in the title (default: none)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    meths, ref = list(FINAL_LABELS), "casc_t3"
    n = len(meths)
    fig, (ax, hx) = plt.subplots(1, 2, figsize=(15.5, 6.2), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    groups = {k: ("new" if ":" in k else "heuristic") for k in meths}
    ax.axvline(m[ref].mean(), color=AXIS, lw=0.9, zorder=0)
    lo, hi = np.inf, -np.inf
    for i, meth in enumerate(meths):
        y = n - 1 - i
        col = m[meth]
        mu, ci = col.mean(), 1.96 * col.std(ddof=1) / np.sqrt(len(col))
        d = col - m[ref]
        lo, hi = min(lo, mu - ci), max(hi, mu + ci)
        c = GROUP_COLORS[groups[meth]]
        ax.plot([mu - ci, mu + ci], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(mu, y, "o", ms=8, color=c, mec="white", mew=1.5)
        txt = f"{mu:.3f}  (the bar)" if meth == ref else \
            f"{mu:.3f}  ({d.mean():+.3f} ± {1.96 * d.std(ddof=1) / np.sqrt(len(d)):.3f})"
        ax.text(mu + ci, y, "  " + txt, va="center", fontsize=8, color=INK)
    ax.set_xlim(lo - 0.01, hi + 0.075)
    ax.set_yticks(range(n))
    ax.set_yticklabels([FINAL_LABELS[mm] for mm in reversed(meths)], fontsize=9, color=INK)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("Match ratio (dot = mean, line = 95% CI; in brackets: paired difference to greedy max cascade)",
                  fontsize=8.5, color=MUTED)
    ax.set_title("Performance", loc="left", fontsize=11, color=INK)
    style_axis(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], color=GROUP_COLORS[gk], marker="o", lw=2, label=GROUP_LABELS[gk])
                       for gk in ("heuristic", "new")], loc="lower left", frameon=False, fontsize=8.5)
    cmap = LinearSegmentedColormap.from_list("seq", ["#f2f7fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    cols = meths[:-1]
    for i, a in enumerate(meths):
        for j, b in enumerate(cols):
            if j >= i:
                continue
            v = ov.loc[a, b]
            hx.add_patch(plt.Rectangle((j - 0.48, n - 1 - i - 0.48), 0.96, 0.96, color=cmap(v), lw=0))
            hx.text(j, n - 1 - i, f"{v:.0%}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.5 else INK)
    hx.set_xlim(-0.6, len(cols) - 0.4)
    hx.set_xticks(range(len(cols)))
    hx.set_xticklabels([OVERLAP_TAGS[c] for c in cols], rotation=40, ha="right", fontsize=8.5, color=INK)
    hx.tick_params(length=0)
    for sd in hx.spines.values():
        sd.set_visible(False)
    hx.set_title("Seed overlap: share of seeds two methods have in common", loc="left", fontsize=11, color=INK)
    hx.text(len(cols) - 0.4, n - 1.0, f"two random sets share\n{ov.loc['random', 'random']:.0%} by chance",
            ha="right", va="center", fontsize=8, color=MUTED)
    k = k or CASES[case][1]
    head = f"{case} ({k} seeds)" + (f", {matcher} matching" if matcher else "")
    fig.suptitle(f"{head}, 200 fresh test graphs: how well each method does, and how similar their seed sets are",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, f"Overlap = shared seeds / {k}, averaged over the 200 graphs. 'Random' = average over the "
             "graph's 20 random sets. F = guided by the tuned forest.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def stage_methods_overlap():
    for case in CASES:
        ov = overlap_matrix(case)
        tag = case.replace("-", "")
        ov.round(4).to_csv(os.path.join(OUT_DIR, f"seed_overlap_{tag}.csv"))
        plot_methods_overlap(case, final_table(case), ov, os.path.join(OUT_DIR, f"final_methods_overlap_{tag}.png"))
        print(case, "\n", (ov * 100).round(0).to_string())


def plot_old_new(panels, path, title="Same seeding techniques, old forest vs new forest "
                                     "(200 fresh test graphs per generator)"):
    """Per old technique: old forest (hollow) -> tuned forest (filled); text = paired gain ± 95% CI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    techs = list(OLD_NEW)
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.9), sharex=True)
    rows = []
    for ax, (name, m) in zip(axes, panels):
        ax.axvline(m["casc_t3"].mean(), color=AXIS, lw=0.9, zorder=0)
        ax.text(m["casc_t3"].mean(), len(techs) - 0.45, "greedy max cascade", fontsize=7.5, color=MUTED, ha="center")
        for y, t in enumerate(reversed(techs)):
            old, new = m[OLD_NEW[t]].mean(), m[t].mean()
            d = m[t] - m[OLD_NEW[t]]
            ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
            rows.append({"dataset": name.split(" ")[0], "technique": FINAL_LABELS[t], "old": old, "new": new,
                         "gain": d.mean(), "ci": ci})
            ax.annotate("", xy=(new, y), xytext=(old, y),
                        arrowprops=dict(arrowstyle="-|>", color="#257de0", lw=1.6, shrinkA=5, shrinkB=5))
            ax.plot(old, y, "o", ms=8, mfc="white", mec="#f47230", mew=2)
            ax.plot(new, y, "o", ms=8, color="#257de0", mec="white", mew=1.5)
            ax.text(max(old, new) + 0.006, y, f"{d.mean():+.3f} ± {ci:.3f}", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(range(len(techs)))
        ax.set_yticklabels([FINAL_LABELS[t] for t in reversed(techs)], fontsize=9, color=INK)
        ax.set_ylim(-0.6, len(techs) - 0.2)
        ax.set_title(name, fontsize=11, loc="left", color=INK)
        style_axis(ax)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Match ratio", fontsize=9, color=MUTED)
    lo = min(r["old"] for r in rows + [{"old": 1}]) - 0.01
    axes[0].set_xlim(min(lo, min(r["new"] for r in rows) - 0.01), max(max(r["old"], r["new"]) for r in rows) + 0.045)
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=8, mfc="white", mec="#f47230", mew=2,
                               label="Old forest (40 features, random sets only)"),
                        Line2D([], [], ls="", marker="o", ms=8, color="#257de0", label="New forest (tuned)")],
               loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "Number = paired gain of the new forest over the old one (± 95% CI over graphs).",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).round(4).to_csv(path.replace(".png", ".csv"), index=False)


def stage_final():
    panels = [(f"{case} ({CASES[case][1]} seeds), {200} fresh test graphs", final_table(case)) for case in CASES]
    groups = {k: ("new" if ":" in k else "heuristic") for k in FINAL_LABELS}
    plot_test(panels, FINAL_LABELS, groups, os.path.join(OUT_DIR, "final_methods.png"),
              title="Seed selection on fresh graphs: heuristics vs techniques guided by the tuned forest")
    plot_old_new(panels, os.path.join(OUT_DIR, "old_vs_new_forest.png"))


def test_table(case, best="T1"):
    df = add_arbiter(pd.read_pickle(test_path(case)), best)
    return df, df.groupby(["graph", "method"]).match_ratio.mean().unstack()


def stage_report():
    os.makedirs(OUT_DIR, exist_ok=True)
    plot_levers(os.path.join(OUT_DIR, "screen_levers.png"))
    if all(os.path.exists(search_path(c, "s1")) for c in CASES):
        plot_dev_heatmap("s1", os.path.join(OUT_DIR, "dev_search_heatmap.png"))
    if all(os.path.exists(test_path(c)) for c in CASES):
        panels, rows = [], []
        for case in CASES:
            df, m = test_table(case)
            panels.append((f"{case} ({CASES[case][1]} seeds), {len(m)} fresh test graphs", m))
            for meth in m.columns:
                for ref in ("casc_t3", "deg_top", "hc_deg_ridge", "rf40_pick20", "lookahead_rf40"):
                    d = m[meth] - m[ref]
                    rows.append({"dataset": case, "method": meth, "ref": ref, "mr": m[meth].mean(),
                                 "diff": d.mean(), "ci": 1.96 * d.std(ddof=1) / np.sqrt(len(d)),
                                 "win_share": float((d > 1e-12).mean()), "loss_share": float((d < -1e-12).mean())})
        pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT_DIR, "test_summary.csv"), index=False)
        groups = {k: TEST_GROUPS.get(k, "new") for k in TEST_LABELS}
        plot_test(panels, TEST_LABELS, groups, os.path.join(OUT_DIR, "test_methods.png"),
                  title="Final test: forest-guided seed selection vs heuristics on fresh graphs (3 matcher runs per set)")
    print("report written to", OUT_DIR)


if __name__ == "__main__":
    {"screen": stage_screen, "search": stage_search, "test": stage_test, "tws": stage_tws, "extra": stage_extra, "final": stage_final, "sweep": stage_sweep, "overlap_sets": stage_overlap_sets, "overlap": stage_methods_overlap,
     "sweep_plot": lambda: [plot_sweep_classic(c, os.path.join(OUT_DIR, f"seed_count_sweep_{c.replace('-', '')}.png"))
                            for c in CASES],
     "report": stage_report}[sys.argv[1]](*sys.argv[2:])
