"""Re-evaluate RL checkpoints on fresh games (independent of training evals)."""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

GAMES = 1000


def job(path):
    from src.agents.heuristic_agent.agent import heuristic_agent
    from src.agents.random_agent import random_agent
    from src.agents.rl_agent.train import win_rate
    with np.load(path) as d:
        w = {k: d[k] for k in d.files}
    return {"run": path.parent.name, "checkpoint": path.stem, "games": GAMES,
            "vs_heuristic": win_rate(w, heuristic_agent, GAMES), "vs_random": win_rate(w, random_agent, GAMES)}


if __name__ == "__main__":
    paths = sorted(Path("runs").glob("s*_seed*/*.npz"))
    with Pool(6) as pool:
        df = pd.DataFrame(pool.map(job, paths, chunksize=1))
    df.to_csv("evaluation/rl_checkpoints.csv", index=False)
    print(df.to_string(index=False))
