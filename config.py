
import os
import numpy as np
# SBM Constants
N_PER_BLOCK = 200
N_BLOCKS = 3
SBM_RHO = .5
BLOCK_PROBS = np.array([
            [0.7, 0.3, 0.4],
            [0.3, 0.7, 0.3],
            [0.4, 0.3, 0.7]
        ])

#Erdos Renyi Constants
N_ER_NODES = 400
EDGE_PROBABILITY = .06
ER_RHO = .6

#Power Law Constants
N_PL_NODES = 600
ALPHA = 2.5
PL_RHO = .8

# PAPER Constants
N_PPR_NODES = 600
PPR_ALPHA = 2.5
PPR_EDGE_PROBABILITY = .001
PPR_RHO = .8

#Experiment Constants
TRIALS_PER_SEED_NUMBER = 25
SEED_COUNTS = [3,6,9,12,16,20,25,30]

# Plotting: True saves each graph as a PNG under outputs/<timestamp>/
# (utils/Plotting.py); False displays it in a window (plt.show()) instead.
SAVE_PLOTS = False

# Parallelism: worker processes used by Experiments.run_parallel.
N_PROCS = min(8, os.cpu_count() or 1)

# Base RNG seed. Each job derives its own deterministic seed from this
# (see Experiments.build_jobs), so trials are reproducible regardless of how
# the pool schedules them.
BASE_SEED = 1234
np.random.seed(BASE_SEED)

# Random Forest Regressor
RF_MODEL = None