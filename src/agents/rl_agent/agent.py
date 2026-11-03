"""Reinforcement Learning inference agent (Member 3)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.env.local_runner import load_deck
from src.parsing.state_extractor import extract_state_features, state_to_feature_vector
from src.agents.rl_agent.model import MaskedDQN

_DECK = load_deck()
_MODEL_PATH = Path(__file__).resolve().parent / "best_model.pth"

# Lazy-loaded singleton model
_MODEL: MaskedDQN | None = None


def get_model() -> MaskedDQN:
    global _MODEL
    if _MODEL is None:
        _MODEL = MaskedDQN(state_dim=15, max_actions=32)
        if _MODEL_PATH.exists():
            try:
                _MODEL.load_state_dict(torch.load(_MODEL_PATH, map_location="cpu"))
            except Exception as e:
                print(f"Warning: Failed to load checkpoint {_MODEL_PATH}: {e}")
        _MODEL.eval()
    return _MODEL


def rl_agent(obs: dict[str, Any]) -> list[int]:
    """Action-masked neural network agent for Pokémon TCG."""
    select = obs.get("select")
    if select is None:
        return _DECK

    options = select.get("option", [])
    max_count = select.get("maxCount", 1)

    if not options or max_count <= 0:
        return [0]

    num_options = min(len(options), 32)
    state = extract_state_features(obs)
    feat_vec = state_to_feature_vector(state)

    state_tensor = torch.tensor(feat_vec, dtype=torch.float32).unsqueeze(0)
    mask = torch.zeros((1, 32), dtype=torch.float32)
    mask[0, :num_options] = 1.0

    model = get_model()
    with torch.no_grad():
        q_values = model(state_tensor, mask=mask).squeeze(0).numpy()

    # Get indices of top Q-values within legal bounds
    legal_q = [(idx, float(q_values[idx])) for idx in range(num_options)]
    legal_q.sort(key=lambda x: x[1], reverse=True)

    count = min(max_count, num_options)
    return [idx for idx, _ in legal_q[:count]]


if __name__ == "__main__":
    from src.env.local_runner import run_bo3_match
    print("Testing RL Agent vs Random in Best-of-3...")
    res = run_bo3_match(rl_agent, "random")
    print(f"Result: Winner P{res['bo3_winner']} with series score {res['series_score']}")

