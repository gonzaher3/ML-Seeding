"""
Disk cache for the grouped feature datasets.

One <generator>__<fingerprint>.pkl (+ .meta.json) per generator in
data/feature_cache/. The fingerprint hashes everything that shapes the
data (generator + its config constants, seeding funcs, algorithms, seed
counts, n_graphs, k_seed_sets, BASE_SEED, FEATURE_SCHEMA_VERSION), so
changing any of them writes a new file.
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
    generate_grouped_feature_dataset,
    generate_grouped_traced_dataset,
)
from FeatureEngineering.extra_features import EXTRA_FEATURE_VERSION


# data/feature_cache/ under the project root.
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "feature_cache"


# Config constants each generator reads; only these go into its fingerprint.
# Unlisted generators hash every UPPERCASE config constant except the denylist.
_GRAPH_PARAM_KEYS = {
    "gen_ER_graphs": ["N_ER_NODES", "EDGE_PROBABILITY", "ER_RHO"],
    "gen_IER_graphs": ["N_IER_NODES", "IER_RHO", "IER_BETA_A", "IER_BETA_B"],
    "gen_SBM_graphs": ["N_PER_BLOCK", "N_BLOCKS", "SBM_RHO", "BLOCK_PROBS"],
    "gen_chung_lu_graphs": ["N_CL_NODES", "CL_PARETO_SHAPE", "CL_EDGE_PROBABILITY", "CL_RHO"],
    "gen_PAPER_graphs": ["N_PAPER_NODES", "PAPER_ALPHA", "PAPER_BETA", "PAPER_EDGE_PROBABILITY", "PAPER_RHO"],
}

# Constants that don't affect the data; excluded from the fallback fingerprint.
_FALLBACK_DENYLIST = {"N_PROCS", "TRIALS_PER_SEED_NUMBER", "SEED_COUNTS"}


def _to_jsonable(value):
    """Convert numpy scalars / arrays to JSON-serialisable values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _graph_params(graph_gen_func):
    """
    Config constants that define this generator's graphs, plus any
    graph_params set on the generator (e.g. IERGraphs beta values).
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


def grouped_dataset_metadata(graph_gen_func, seeding_funcs, seed_nums, algorithms, n_graphs, k_seed_sets, traced=False):
    """
    Parameters identifying one grouped dataset; hashed into the cache
    filename and written to the .meta.json sidecar. traced=True adds the
    traced flag and EXTRA_FEATURE_VERSION (untraced fingerprints unchanged).
    """
    meta = {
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
    if traced:
        meta["traced"] = True
        meta["extra_feature_version"] = str(EXTRA_FEATURE_VERSION)
    return meta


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


def build_grouped_training_dataset(
    graph_gen_funcs,
    seeding_funcs,
    seed_nums,
    algorithms,
    n_graphs,
    k_seed_sets,
    cache_dir=DEFAULT_CACHE_DIR,
    overwrite=False,
    traced=False,
):
    """
    Load each generator's grouped dataset from cache, or generate and cache
    it; return them concatenated. overwrite=True forces regeneration.
    traced=True: same rows plus round1_coverage / round1_correct / seeds /
    extra_* features (generate_grouped_traced_dataset), in a separate cache file.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[cache] dir: {cache_dir}")

    frames = []

    for graph_gen_func in graph_gen_funcs:
        meta = grouped_dataset_metadata(
            graph_gen_func, seeding_funcs, seed_nums, algorithms, n_graphs, k_seed_sets, traced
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

        generate = generate_grouped_traced_dataset if traced else generate_grouped_feature_dataset
        df = generate(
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
    traced=False,
):
    """Load cached grouped datasets only; raises FileNotFoundError if one is missing."""
    cache_dir = Path(cache_dir)
    frames = []

    for graph_gen_func in graph_gen_funcs:
        meta = grouped_dataset_metadata(
            graph_gen_func, seeding_funcs, seed_nums, algorithms, n_graphs, k_seed_sets, traced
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
