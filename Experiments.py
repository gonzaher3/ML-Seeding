import numpy as np
from multiprocessing import Pool
from config import *

# Model shared with the process running trials. In the worker pool it is set
# once per worker by _init_worker (the Pool initializer); in the main process
# it can be set directly with set_shared_model(). Seeding methods read it via
# get_worker_model() so the model only has to be loaded/pickled once per
# process instead of once per job.
WORKER_MODEL = None


def set_shared_model(model):
    """Store the model that seeding methods should read on this process."""
    global WORKER_MODEL
    WORKER_MODEL = model


def get_worker_model():
    """Return the model shared with this process, or None if none was set."""
    return WORKER_MODEL


def _init_worker(model):
    """Pool initializer: hand each worker the shared model, loaded once."""
    set_shared_model(model)


def build_jobs(graph_gen_funcs, seeding_funcs, seed_nums, algorithms, n_trials, base_seed=BASE_SEED):
    """
    Creates a list of independent graph matching jobs.

    Each job also carries:
      - "index": its position in the list, used to reassemble results in order.
      - "seed": a deterministic per-job RNG seed derived from base_seed, so
        trials are reproducible no matter how the pool schedules them.
        Job i gets the same seed for any job count, so pass another base_seed
        for graphs that must differ from the cached training graphs.
    """
    jobs = []

    for n_seeds in seed_nums:
        for _ in range(n_trials):
            for algorithm in algorithms:
                for seeding_func in seeding_funcs:
                    for graph_gen_func in graph_gen_funcs:
                        jobs.append(
                            {
                                "graph_gen_func": graph_gen_func,
                                "seeding_func": seeding_func,
                                "seed_count": n_seeds,
                                "algorithm": algorithm,
                            }
                        )

    # One independent, well-distributed seed per job.
    per_job_seeds = np.random.SeedSequence(base_seed).generate_state(len(jobs))

    for index, job in enumerate(jobs):
        job["index"] = index
        job["seed"] = int(per_job_seeds[index])

    return jobs


def run_parallel(jobs, task_fn, model=None, n_procs=N_PROCS, label="trials"):
    """
    Runs task_fn(job) for every job across n_procs worker processes.

    task_fn must return a (job["index"], result) pair. Every worker is given
    `model` once at startup via the Pool initializer; pass None when the tasks
    do not need a model.

    Returns
    -------
    list
        Results ordered by job index.
    """
    results = [None] * len(jobs)
    next_print = 10

    with Pool(
        processes=n_procs,
        initializer=_init_worker,
        initargs=(model,),
    ) as pool:

        for done, (index, result) in enumerate(
            pool.imap_unordered(task_fn, jobs),
            start=1,
        ):
            results[index] = result

            percent_complete = (done / len(jobs)) * 100
            if percent_complete >= next_print:
                print(
                    f"Completed {percent_complete:.0f}% "
                    f"({done}/{len(jobs)} {label})"
                )
                next_print += 10

    return results


def run_trial(graph_gen_func, seeding_func, n_seeds, algorithm):
    """
    Runs a single graph matching trial using one algorithm, one seeding method,
    one graph gen func.

    Returns
    -------
    float
        Match accuracy for this trial.
    """
    # Generate graph pair
    G1, G2_shuffled, optimal_perm = graph_gen_func()

    # Generate seeds
    seeds_G1, seeds_G2 = seeding_func(G1, G2_shuffled, n_seeds, optimal_perm)
    partial_match = np.column_stack((seeds_G1, seeds_G2))

    # Generate prediction and return score
    predicted_perm = algorithm(G1, G2_shuffled, partial_match)
    score = np.mean(predicted_perm == optimal_perm)
    return score


def run_trial_wrapper(job):
    """Seeds this trial deterministically, runs it, tags the result with its index."""
    np.random.seed(job["seed"])
    return job["index"], run_trial(
        job["graph_gen_func"],
        job["seeding_func"],
        job["seed_count"],
        job["algorithm"],
    )


def run_experiments(graph_gen_funcs, seeding_funcs, seed_nums, algorithms, n_trials, model=None):
    """
    Runs a full sweep of graph matching trials in parallel.

    `model` is broadcast to every worker (once each) for seeding methods that
    need it; pass None otherwise.

    Returns
    -------
    list of dict, one per (graph_gen_func, seeding_func, algorithm, seed_count):
        {
            "graph_gen_func", "seeding_func", "algorithm", "seed_count",
            "scores": [accuracy, ...],
        }
    """
    jobs = build_jobs(
        graph_gen_funcs,
        seeding_funcs,
        seed_nums,
        algorithms,
        n_trials,
    )

    scores = run_parallel(
        jobs,
        run_trial_wrapper,
        model=model,
        label="trials",
    )

    # Group identical experiments together (keyed by name, not object identity,
    # so callable-class seeders survive the trip through the pool).
    grouped = {}

    for job, score in zip(jobs, scores):

        key = (
            job["graph_gen_func"].__name__,
            job["seeding_func"].__name__,
            job["algorithm"].__name__,
            job["seed_count"],
        )

        if key not in grouped:
            grouped[key] = {
                "graph_gen_func": job["graph_gen_func"],
                "seeding_func": job["seeding_func"],
                "algorithm": job["algorithm"],
                "seed_count": job["seed_count"],
                "scores": [],
            }

        grouped[key]["scores"].append(score)

    return list(grouped.values())
