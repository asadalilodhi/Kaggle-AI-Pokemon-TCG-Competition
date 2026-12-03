"""Torch-free inference, shared by training, local matches and Kaggle."""
from __future__ import annotations

import numpy as np

from .features import encode_options, encode_state


def q_values(w: dict, state: np.ndarray, options: np.ndarray) -> np.ndarray:
    h = np.maximum(w["state_in_weight"] @ state + w["state_in_bias"] + options @ w["option_in_weight"].T, 0.0)
    h = np.maximum(h @ w["mid_weight"].T + w["mid_bias"], 0.0)
    return (h @ w["out_weight"].T + w["out_bias"])[:, 0]


def choose(w: dict, obs: dict, epsilon: float = 0.0, rng=None, trace: list | None = None) -> list[int]:
    """Pick between minCount and maxCount distinct legal options, one at a time.

    Each pick is its own decision. STOP becomes legal once minCount is met.
    If `trace` is given, appends (state, candidate_features, chosen) per pick.
    """
    select = obs["select"]
    n = len(select["option"])
    low = min(int(select.get("minCount", 0)), n)
    high = min(int(select.get("maxCount", 1)), n)
    if n == 0 or high <= 0:
        return []
    features = encode_options(obs, include_stop=True)
    remaining = list(range(n))
    picked: list[int] = []
    while len(picked) < high:
        candidates = remaining + ([n] if len(picked) >= low else [])
        if len(candidates) == 1:
            action = 0  # forced: nothing to learn
        else:
            state, rows = encode_state(obs, len(picked)), features[candidates]
            if epsilon > 0.0 and rng.random() < epsilon:
                action = int(rng.integers(len(candidates)))
            else:
                action = int(np.argmax(q_values(w, state, rows)))
            if trace is not None:
                trace.append((state, rows, action))
        if candidates[action] == n:
            break
        picked.append(remaining.pop(action))
    return picked
