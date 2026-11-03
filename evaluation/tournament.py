"""Local Round-Robin Tournament Harness for Pokémon TCG AI Agents.

Runs matches between:
- Random Baseline
- Heuristic Agent (Member 1)
- Search Agent (Member 2)
- RL Agent (Member 3)

Measures win rates, average match steps, and prize differential.
"""
from __future__ import annotations

import argparse
import time
from typing import Any

import pandas as pd

from src.env.local_runner import run_bo3_match
from src.agents.random_agent import random_agent
from src.agents.heuristic_agent.agent import heuristic_agent
from src.agents.search_agent.agent import search_agent
from src.agents.rl_agent.agent import rl_agent

AGENTS = {
    "Random": random_agent,
    "Heuristic": heuristic_agent,
    "Search": search_agent,
    "RL": rl_agent,
}


def run_round_robin_tournament(matches_per_pair: int = 5) -> pd.DataFrame:
    """Run round-robin tournament across all agent pairs."""
    agent_names = list(AGENTS.keys())
    matrix = {a: {b: 0.0 for b in agent_names} for a in agent_names}
    durations = {a: [] for a in agent_names}

    print(f"Starting Round-Robin Tournament ({matches_per_pair} Bo3 series per matchup)...")

    for i, name_a in enumerate(agent_names):
        for j, name_b in enumerate(agent_names):
            if i == j:
                matrix[name_a][name_b] = 0.5
                continue
            if i > j:
                # Mirror result
                continue

            print(f"\n--- Matchup: {name_a} vs {name_b} ---")
            a_wins = 0
            b_wins = 0

            for m in range(matches_per_pair):
                start = time.perf_counter()
                res = run_bo3_match(AGENTS[name_a], AGENTS[name_b])
                elapsed = time.perf_counter() - start

                durations[name_a].append(elapsed / 2.0)
                durations[name_b].append(elapsed / 2.0)

                if res["bo3_winner"] == 0:
                    a_wins += 1
                elif res["bo3_winner"] == 1:
                    b_wins += 1

                print(f"  Match {m+1}/{matches_per_pair}: Winner={name_a if res['bo3_winner']==0 else name_b} ({res['series_score']})")

            win_rate_a = a_wins / matches_per_pair
            win_rate_b = b_wins / matches_per_pair
            matrix[name_a][name_b] = round(win_rate_a, 2)
            matrix[name_b][name_a] = round(win_rate_b, 2)

    df = pd.DataFrame(matrix)
    print("\n=== Final Win-Rate Matrix ===")
    print(df)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PTCG AI Tournament")
    parser.add_argument("--matches", type=int, default=2, help="Matches per agent pair")
    args = parser.parse_args()
    run_round_robin_tournament(matches_per_pair=args.matches)

