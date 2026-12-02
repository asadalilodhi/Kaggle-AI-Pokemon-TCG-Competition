"""Standalone Kaggle entrypoint for the RL agent (numpy only)."""
import os
import sys

# Kaggle exec()s this file without __file__; the code object keeps its path.
HERE = os.path.dirname(os.path.abspath(sys._getframe().f_code.co_filename))
if not os.path.exists(os.path.join(HERE, "deck.csv")):
    HERE = "/kaggle_simulations/agent"
sys.path.insert(0, HERE)

import numpy as np

from rl.policy import choose

with open(os.path.join(HERE, "deck.csv")) as f:
    DECK = [int(x) for x in f.read().split() if x.isdigit()]
with np.load(os.path.join(HERE, "rl", "best_model.npz")) as data:
    WEIGHTS = {k: data[k] for k in data.files}


def agent(obs):
    if obs.get("select") is None:
        return DECK
    try:
        return choose(WEIGHTS, obs)
    except Exception as error:  # never forfeit on an unexpected observation
        print(f"RL fallback: {type(error).__name__}: {error}")
        select = obs["select"]
        return list(range(min(max(select["minCount"], min(1, select["maxCount"])), len(select["option"]))))
