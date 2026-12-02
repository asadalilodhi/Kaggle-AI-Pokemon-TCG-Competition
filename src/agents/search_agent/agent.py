from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

from .determinization import load_deck

SDK_PATH = (
    Path(__file__).resolve().parents[3]
    / "kaggle_data"
    / "extracted"
    / "sample_submission"
    / "sample_submission"
    / "sample_submission"
)

if SDK_PATH.exists():
    sys.path.insert(0, str(SDK_PATH))

_DECK = load_deck()

NUM_SAMPLES = 3
ROLLOUT_DEPTH = 5

STATS = {
    "search_decisions": 0,
    "fallback_decisions": 0,
    "search_errors": 0
}


def fallback_action(select):
    options = select.get("option", [])

    maximum = min(
        select.get("maxCount", 1),
        len(options)
    )

    return random.sample(range(len(options)), maximum)


def can_search(obs):
    state = obs.get("current")
    select = obs.get("select")

    if not state or not select:
        return False

    player = state["yourIndex"]

    return (
        state["turn"] >= 3
        and state["result"] == -1
        and select["type"] == 0
        and select["minCount"] == 1
        and select["maxCount"] == 1
        and len(select["option"]) >= 2
        and not state.get("looking")
        and select.get("deck") is None
        and all(
            p["active"] and p["active"][0] is not None
            for p in state["players"]
        )
        and all(
            card is None
            for p in state["players"]
            for card in p["prize"]
        )
        and state["players"][1 - player]["hand"] is None
    )


def search_agent(obs: dict[str, Any]) -> list[int]:

    select = obs.get("select")

    if select is None:
        return _DECK.copy()

    if not can_search(obs):
        STATS["fallback_decisions"] += 1
        return fallback_action(select)

    try:
        from .rollout import evaluate_actions

        best_action, scores = evaluate_actions(
            obs,
            _DECK,
            num_samples=NUM_SAMPLES,
            depth=ROLLOUT_DEPTH
        )

        STATS["search_decisions"] += 1

        return [best_action]

    except Exception as error:

        STATS["search_errors"] += 1
        STATS["fallback_decisions"] += 1

        print(
            f"Search error: {type(error).__name__}: {error}"
        )

        return fallback_action(select)