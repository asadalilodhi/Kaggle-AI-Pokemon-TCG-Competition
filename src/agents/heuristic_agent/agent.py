"""Heuristic / Rule-Based Expert Agent (Member 1).

Implements domain-logic move prioritization:
1. Prioritizing guaranteed Knockouts and high-value attacks.
2. Attaching energy to active attackers or key bench Pokémon.
3. Playing draw/trainer cards when hand size is low.
4. Benched Pokémon management and evolution.
5. Strategic retreat when Active Pokémon is near fainting.
"""
from __future__ import annotations

import random
from typing import Any

from src.env.local_runner import load_deck
from src.parsing.state_extractor import extract_state_features

_DECK = load_deck()


def score_option(option: dict[str, Any], state: Any) -> float:
    """Assign a domain heuristic priority score to a single legal option."""
    score = 0.0
    opt_type = option.get("type", 0)

    # In CABT engine:
    # Common action types correspond to attack, attach energy, play trainer, pass/end turn.
    # Higher scores represent higher priority actions.

    # 1. Attacking options (generally high positive weight)
    if opt_type == 1:
        score += 50.0
        # If opponent active is low on HP, prioritize finishing blow
        if state.opponent_state.active and state.opponent_state.active.hp <= 50:
            score += 30.0

    # 2. Energy attachment (vital setup in early/mid game)
    elif opt_type == 2:
        score += 40.0
        if state.my_state.active and state.my_state.active.energy_count < 2:
            score += 15.0

    # 3. Evolution / benching Pokémon
    elif opt_type == 3:
        score += 35.0

    # 4. Trainer / Item cards
    elif opt_type == 4:
        score += 30.0
        if state.my_state.hand_count <= 3:
            score += 20.0  # draw cards when low on hand

    # 5. Retreating
    elif opt_type == 5:
        if state.my_state.active and state.my_state.active.hp < 30:
            score += 45.0  # save dying active pokemon
        else:
            score -= 10.0

    # 6. Pass / End turn (lowest priority unless nothing else is possible)
    elif opt_type == 0:
        score -= 10.0

    # Small tie-breaking noise
    score += random.uniform(0.0, 0.5)
    return score


def heuristic_agent(obs: dict[str, Any]) -> list[int]:
    """Domain-heuristic decision agent for Pokémon TCG."""
    select = obs.get("select")
    if select is None:
        return _DECK

    options = select.get("option", [])
    max_count = select.get("maxCount", 1)

    if not options or max_count <= 0:
        return [0]

    state = extract_state_features(obs)

    # Score each option
    scored_indices = []
    for idx, opt in enumerate(options):
        s = score_option(opt, state)
        scored_indices.append((idx, s))

    # Sort descending by priority score
    scored_indices.sort(key=lambda x: x[1], reverse=True)

    count = min(max_count, len(options))
    return [idx for idx, _ in scored_indices[:count]]


if __name__ == "__main__":
    from src.env.local_runner import run_bo3_match
    print("Testing Heuristic Agent vs Random in Best-of-3...")
    res = run_bo3_match(heuristic_agent, "random")
    print(f"Result: Winner P{res['bo3_winner']} with series score {res['series_score']}")

"""to be worked on!
    - Damage Math
    - Energy Efficiency
    - Prize Differential
    - Threat assessment
"""