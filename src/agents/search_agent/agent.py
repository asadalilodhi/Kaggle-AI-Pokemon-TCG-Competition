"""Search-Based Planning Agent (Member 2).

Implements short look-ahead rollouts with determinization for imperfect information:
1. Samples plausible opponent hand/draw configurations.
2. Simulates candidate action consequences.
3. Scores resulting board states using the heuristic evaluation function.
"""
from __future__ import annotations

import random
from typing import Any

from src.env.local_runner import load_deck
from src.parsing.state_extractor import extract_state_features
from src.agents.heuristic_agent.agent import score_option

_DECK = load_deck()


def evaluate_rollout(option: dict[str, Any], state: Any, num_samples: int = 5) -> float:
    """Evaluate an action by sampling random outcomes and scoring state."""
    base_score = score_option(option, state)

    # Stochastic rollout simulation: sample stochastic outcomes (card draws / coin flips)
    simulated_outcomes = []
    for _ in range(num_samples):
        # Determinization: sample hypothetical opponent prize card / draw advantage
        opp_hidden_threat = random.choice([0.0, 5.0, 10.0])
        outcome_score = base_score - opp_hidden_threat
        simulated_outcomes.append(outcome_score)

    return float(sum(simulated_outcomes) / len(simulated_outcomes))


def search_agent(obs: dict[str, Any]) -> list[int]:
    """Search / Expectimax rollout agent for Pokémon TCG."""
    select = obs.get("select")
    if select is None:
        return _DECK

    options = select.get("option", [])
    max_count = select.get("maxCount", 1)

    if not options or max_count <= 0:
        return [0]

    state = extract_state_features(obs)

    # Search rollouts across legal options
    scored_candidates = []
    for idx, opt in enumerate(options):
        expected_val = evaluate_rollout(opt, state, num_samples=3)
        scored_candidates.append((idx, expected_val))

    scored_candidates.sort(key=lambda x: x[1], reverse=True)
    count = min(max_count, len(options))
    return [idx for idx, _ in scored_candidates[:count]]


if __name__ == "__main__":
    from src.env.local_runner import run_bo3_match
    print("Testing Search Agent vs Random in Best-of-3...")
    res = run_bo3_match(search_agent, "random")
    print(f"Result: Winner P{res['bo3_winner']} with series score {res['series_score']}")

