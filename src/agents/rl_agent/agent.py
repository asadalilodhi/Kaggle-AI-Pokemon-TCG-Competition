"""Reinforcement learning inference agent (Member 3)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.env.local_runner import load_deck
from .policy import choose

_DECK = load_deck()
_MODEL_PATH = Path(__file__).resolve().parent / "best_model.npz"
_WEIGHTS: dict | None = None


def get_weights() -> dict:
    global _WEIGHTS
    if _WEIGHTS is None:
        if not _MODEL_PATH.exists():
            raise FileNotFoundError(f"No trained weights at {_MODEL_PATH}; run src.agents.rl_agent.train first.")
        with np.load(_MODEL_PATH) as data:
            _WEIGHTS = {k: data[k] for k in data.files}
    return _WEIGHTS


def rl_agent(obs: dict[str, Any]) -> list[int]:
    """Greedy action-masked DQN agent."""
    if obs.get("select") is None:
        return _DECK.copy()
    return choose(get_weights(), obs)


if __name__ == "__main__":
    from src.env.local_runner import run_bo3_match
    res = run_bo3_match(rl_agent, "random")
    print(f"RL vs Random: winner P{res['bo3_winner']}, series {res['series_score']}")
