"""Random baseline agent for Pokémon TCG."""
from __future__ import annotations

import random
from typing import Any
from src.env.local_runner import load_deck

_DECK = load_deck()


def random_agent(obs: dict[str, Any]) -> list[int]:
    """Uniformly sample legal move indices or return starting deck."""
    select = obs.get("select")
    if select is None:
        return _DECK

    options = select.get("option", [])
    min_count = int(select.get("minCount", 0))
    max_count = int(select.get("maxCount", 1))

    if not options or max_count <= 0:
        return []

    low = min(min_count, len(options))
    high = min(max_count, len(options))
    count = random.randint(low, high)
    return random.sample(range(len(options)), count) if count > 0 else []


if __name__ == "__main__":
    from src.env.local_runner import run_local_match
    result = run_local_match(random_agent, "random")
    print("Random baseline self-play result:", result)
