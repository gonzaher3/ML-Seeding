"""
Disk cache for feature-engineering training data.

Building one training row runs the percolation matcher on a freshly sampled
graph pair, so a full dataset costs minutes. Nothing about that computation is
random run-to-run (Experiments.build_jobs derives every per-job seed from
config.BASE_SEED), so once a dataset is generated there is no reason to
regenerate it unless a parameter that shapes it actually changes.

Everything that shapes a dataset -- the graph generator plus the config
constants it reads, the seeding funcs, seed counts, algorithms, trials per row,
BASE_SEED, and the feature schema version -- is hashed into a short fingerprint.
A dataset is stored at

    <cache_dir>/<graph_gen_func>__<fingerprint>.pkl

with a human-readable "<...>.meta.json" sidecar next to it. Change any of those
parameters and the fingerprint changes, so you get a *new* cache file and the
old one is left untouched (handy for A/B-ing regimes).

There is one file per graph generator, so extra graph types can be added later
without recomputing the ones already cached. build_training_dataset() generates
(or reuses) each generator's file and returns them concatenated;
load_training_dataset() only reads -- it never generates.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config
from config import BASE_SEED
from FeatureEngineering.data import (
    FEATURE_SCHEMA_VERSION,
    generate_feature_dataset,
    generate_grouped_feature_dataset,
)


# data/feature_cache/ under the project root.
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "feature_cache"


# The config constants each generator in utils/Graphs.py actually reads. Only
# these go into that generator's fingerprint, so editing an unrelated constant
# in config.py does not invalidate its cache. A generator not listed here falls
# back to hashing every UPPERCASE config constant except the denylist below.
_GRAPH_PARAM_KEYS = {
    "gen_ER_graphs": ["N_ER_NODES", "EDGE_PROBABILITY", "ER_RHO"],
    "gen_IER_graphs": ["N_IER_NODES", "IER_RHO", "IER_BETA_A", "IER_BETA_B"],
    "gen_SBM_graphs": ["N_PER_BLOCK", "N_BLOCKS", "SBM_RHO", "BLOCK_PROBS"],
    "gen_correlated_powerlaw_graphs": ["N_PL_NODES", "ALPHA", "PL_RHO"],
    "gen_PAPER_graphs": ["N_PPR_NODES", "PPR_ALPHA", "PPR_EDGE_PROBABILITY", "PPR_RHO"],
}

# Config constants that do not change the data values themselves: parallelism,
# comparison-sweep knobs, the in-memory model slot. Excluded from the
# unknown-generator fallback fingerprint.
_FALLBACK_DENYLIST = {"N_PROCS", "RF_MODEL", "TRIALS_PER_SEED_NUMBER", "SEED_COUNTS"}


def _to_jsonable(value):
    """Make numpy scalars / arrays JSON-serialisable and stable across runs."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _graph_params(graph_gen_func):
    """
    The config constants that define this generator's graphs. A parameterised
    generator (e.g. utils.Graphs.IERGraphs) is looked up by its base_name and
    its own graph_params override the config defaults, so each parameter
    setting gets its own fingerprint.
    """
    keys = _GRAPH_PARAM_KEYS.get(
        getattr(graph_gen_func, "base_name", graph_gen_func.__name__)
    )

    if keys is None:
        keys = [
            name for name in dir(config)
            if name.isupper()
            and not name.startswith("_")
            and name not in _FALLBACK_DENYLIST
        ]

    params = {key: _to_jsonable(getattr(config, key)) for key in sorted(keys)}
    params.update({
        key: _to_jsonable(value)
        for key, value in getattr(graph_gen_func, "graph_params", {}).items()
    })
    return params


def dataset_metadata(graph_gen_func, seeding_funcs, seed_nums, algorithms, n_trials):
    """
    The full, human-readable parameter set that identifies one per-generator
    dataset. Hashed for the cache filename and also written to the .meta.json
    sidecar so a cache directory is self-describing.
    """
    return {
        "graph_gen_func": graph_gen_func.__name__,
        "graph_params": _graph_params(graph_gen_func),
        "seeding_funcs": [f.__name__ for f in seeding_funcs],
        "algorithms": [a.__name__ for a in algorithms],
        "seed_nums": [int(s) for s in seed_nums],
        "n_trials": int(n_trials),
        "base_seed": int(BASE_SEED),
        "feature_schema_version": str(FEATURE_SCHEMA_VERSION),
    }


def grouped_dataset_metadata(graph_gen_func, seeding_funcs, seed_nums, algorithms, n_graphs, k_seed_sets):
    """
    Like dataset_metadata, but for the graph-grouped ranking dataset
    (generate_grouped_feature_dataset): n_graphs distinct graphs x
    k_seed_sets seed-set draws each, instead of one flat n_trials. The
    explicit "kind" marker guarantees this never collides with a
    dataset_metadata fingerprint even if every other parameter matched.
    """
    return {
        "kind": "grouped",
        "graph_gen_func": graph_gen_func.__name__,
        "graph_params": _graph_params(graph_gen_func),
        "seeding_funcs": [f.__name__ for f in seeding_funcs],
        "algorithms": [a.__name__ for a in algorithms],
        "seed_nums": [int(s) for s in seed_nums],
        "n_graphs": int(n_graphs),
        "k_seed_sets": int(k_seed_sets),
        "base_seed": int(BASE_SEED),
        "feature_schema_version": str(FEATURE_SCHEMA_VERSION),
    }


def _fingerprint(metadata):
    blob = json.dumps(metadata, sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()[:12]


def _paths(metadata, cache_dir):
    stem = f"{metadata['graph_gen_func']}__{_fingerprint(metadata)}"
    cache_dir = Path(cache_dir)
    return cache_dir / f"{stem}.pkl", cache_dir / f"{stem}.meta.json"


def _concat(frames, graph_gen_funcs):
    """Concatenate per-generator frames, checking they share feature columns."""
    if len(frames) == 1:
        return frames[0].reset_index(drop=True)

    reference = set(frames[0].columns)
    for func, frame in zip(graph_gen_funcs[1:], frames[1:]):
        if set(frame.columns) != reference:
            mismatch = reference.symmetric_difference(frame.columns)
            raise ValueError(
                f"Feature columns for {func.__name__} differ from "
                f"{graph_gen_funcs[0].__name__}; mismatched: {sorted(mismatch)}. "
                f"Regenerate all caches with a consistent feature schema."
            )

    combined = pd.concat(frames, ignore_index=True)
    print(
        f"[cache] combined dataset: {len(combined)} rows "
        f"from {len(frames)} generator(s)"
    )
    return combined


def build_training_dataset(
    graph_gen_funcs,
    seeding_funcs,
    seed_nums,
    algorithms,
    n_trials,
    cache_dir=DEFAULT_CACHE_DIR,
    overwrite=False,
):
    """
    Generate (or reuse) one cached feature dataset per graph generator and
    return them concatenated into a single DataFrame.

    For each generator: if a cache file whose parameters match already exists
    and ``overwrite`` is False, it is loaded from disk; otherwise the dataset is
    generated with ``generate_feature_dataset``, pickled, and given a
    ``.meta.json`` sidecar.

    Parameters
    ----------
    graph_gen_funcs : list of callables
        One dataset is cached per entry. Add more later without recomputing the
        ones already on disk.
    seeding_funcs, seed_nums, algorithms, n_trials
        Passed straight through to ``generate_feature_dataset``.
    cache_dir : path
        Where the ``.pkl`` / ``.meta.json`` files live.
    overwrite : bool
        Regenerate and overwrite even if a matching cache file exists.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[cache] dir: {cache_dir}")

    frames = []

    for graph_gen_func in graph_gen_funcs:
        meta = dataset_metadata(
            graph_gen_func, seeding_funcs, seed_nums, algorithms, n_trials
        )
        pkl_path, meta_path = _paths(meta, cache_dir)

        if pkl_path.exists() and not overwrite:
            print(f"[cache] hit  {graph_gen_func.__name__}: {pkl_path.name}")
            frames.append(pd.read_pickle(pkl_path))
            continue

        print(
            f"[cache] miss {graph_gen_func.__name__}: generating "
            f"~{len(seed_nums) * n_trials} rows -> {pkl_path.name}"
        )

        df = generate_feature_dataset(
            graph_gen_funcs=[graph_gen_func],
            seeding_funcs=seeding_funcs,
            seed_nums=seed_nums,
            algorithms=algorithms,
            n_trials=n_trials,
        )

        df.to_pickle(pkl_path)
        meta_path.write_text(
            json.dumps(
                {
                    **meta,
                    "n_rows": len(df),
                    "written": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=2,
            )
        )
        print(f"[cache] wrote {len(df)} rows -> {pkl_path.name}")
        frames.append(df)

    return _concat(frames, graph_gen_funcs)


def load_training_dataset(
    graph_gen_funcs,
    seeding_funcs,
    seed_nums,
    algorithms,
    n_trials,
    cache_dir=DEFAULT_CACHE_DIR,
):
    """
    Load and concatenate the cached datasets for the given generators.

    Never generates anything: raises ``FileNotFoundError`` if any generator's
    cache file is missing (parameters must match what ``build_training_dataset``
    was called with). Use this on every run after the first.
    """
    cache_dir = Path(cache_dir)
    frames = []

    for graph_gen_func in graph_gen_funcs:
        meta = dataset_metadata(
            graph_gen_func, seeding_funcs, seed_nums, algorithms, n_trials
        )
        pkl_path, _ = _paths(meta, cache_dir)

        if not pkl_path.exists():
            raise FileNotFoundError(
                f"No cached dataset for {graph_gen_func.__name__} at {pkl_path}. "
                f"Run build_training_dataset(...) with the same parameters first "
                f"(or pass overwrite=True to force a rebuild)."
            )

        print(f"[cache] load {graph_gen_func.__name__}: {pkl_path.name}")
        frames.append(pd.read_pickle(pkl_path))

    return _concat(frames, graph_gen_funcs)


def build_grouped_training_dataset(
    graph_gen_funcs,
    seeding_funcs,
    seed_nums,
    algorithms,
    n_graphs,
    k_seed_sets,
    cache_dir=DEFAULT_CACHE_DIR,
    overwrite=False,
):
    """
    Like build_training_dataset, but for the graph-grouped ranking dataset:
    n_graphs distinct graphs x k_seed_sets seed-set draws each (see
    generate_grouped_feature_dataset), cached under its own fingerprint
    (grouped_dataset_metadata) so it never collides with the single-row cache.

    Deliberately a separate function rather than a shared/refactored one, so
    the existing single-row cache path is never at risk from this addition.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[cache] dir: {cache_dir}")

    frames = []

    for graph_gen_func in graph_gen_funcs:
        meta = grouped_dataset_metadata(
            graph_gen_func, seeding_funcs, seed_nums, algorithms, n_graphs, k_seed_sets
        )
        pkl_path, meta_path = _paths(meta, cache_dir)

        if pkl_path.exists() and not overwrite:
            print(f"[cache] hit  {graph_gen_func.__name__}: {pkl_path.name}")
            frames.append(pd.read_pickle(pkl_path))
            continue

        print(
            f"[cache] miss {graph_gen_func.__name__}: generating "
            f"~{n_graphs * k_seed_sets} rows ({n_graphs} graphs x "
            f"{k_seed_sets} seed sets) -> {pkl_path.name}"
        )

        df = generate_grouped_feature_dataset(
            graph_gen_funcs=[graph_gen_func],
            seeding_funcs=seeding_funcs,
            seed_nums=seed_nums,
            algorithms=algorithms,
            n_graphs=n_graphs,
            k_seed_sets=k_seed_sets,
        )

        df.to_pickle(pkl_path)
        meta_path.write_text(
            json.dumps(
                {
                    **meta,
                    "n_rows": len(df),
                    "written": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=2,
            )
        )
        print(f"[cache] wrote {len(df)} rows -> {pkl_path.name}")
        frames.append(df)

    return _concat(frames, graph_gen_funcs)


def load_grouped_training_dataset(
    graph_gen_funcs,
    seeding_funcs,
    seed_nums,
    algorithms,
    n_graphs,
    k_seed_sets,
    cache_dir=DEFAULT_CACHE_DIR,
):
    """
    Load and concatenate the cached grouped-ranking datasets for the given
    generators. Never generates anything: raises FileNotFoundError if any
    generator's cache file is missing.
    """
    cache_dir = Path(cache_dir)
    frames = []

    for graph_gen_func in graph_gen_funcs:
        meta = grouped_dataset_metadata(
            graph_gen_func, seeding_funcs, seed_nums, algorithms, n_graphs, k_seed_sets
        )
        pkl_path, _ = _paths(meta, cache_dir)

        if not pkl_path.exists():
            raise FileNotFoundError(
                f"No cached grouped dataset for {graph_gen_func.__name__} at "
                f"{pkl_path}. Run build_grouped_training_dataset(...) with the "
                f"same parameters first (or pass overwrite=True to force a rebuild)."
            )

        print(f"[cache] load {graph_gen_func.__name__}: {pkl_path.name}")
        frames.append(pd.read_pickle(pkl_path))

    return _concat(frames, graph_gen_funcs)
