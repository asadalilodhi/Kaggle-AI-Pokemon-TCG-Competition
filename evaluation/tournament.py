"""Local Round-Robin Tournament Harness for Pokémon TCG AI Agents.

Runs Best-of-3 matchups between:
- Random Baseline
- Heuristic Agent (Member 1)
- Search Agent (Member 2)
- RL Agent (Member 3 — trained masked DQN)

Measures exact win rates, game length (turns and steps), prize-card differential,
and average per-move inference latency (ms).
"""
from __future__ import annotations

import argparse
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.env.local_runner import run_bo3_match
from src.agents.random_agent import random_agent
from src.agents.heuristic_agent.agent import heuristic_agent
from src.agents.search_agent.agent import search_agent, STATS as SEARCH_STATS
from src.agents.rl_agent.agent import rl_agent
from evaluation.plots import plot_win_rate_heatmap, plot_decision_times

AGENTS: dict[str, Callable[[dict[str, Any]], list[int]]] = {
    "Random": random_agent,
    "Heuristic": heuristic_agent,
    "Search": search_agent,
    "RL": rl_agent,
}


def _timed_wrapper(
    agent_fn: Callable[[dict[str, Any]], list[int]],
    move_times_ms: list[float],
) -> Callable[[dict[str, Any]], list[int]]:
    """Measure per-move inference time in milliseconds without altering outputs."""
    def _wrapped(obs: dict[str, Any]) -> list[int]:
        if obs.get("select") is None:
            return agent_fn(obs)
        t0 = time.perf_counter()
        action = agent_fn(obs)
        move_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return action

    return _wrapped


def run_round_robin_tournament(
    matches_per_pair: int = 5,
    save_plots: bool = True,
) -> pd.DataFrame:
    """Run round-robin tournament across all agent pairs."""
    agent_names = list(AGENTS.keys())
    matrix = {a: {b: 0.0 for b in agent_names} for a in agent_names}
    move_times_ms: dict[str, list[float]] = {a: [] for a in agent_names}
    step_counts: dict[str, list[int]] = {a: [] for a in agent_names}
    turn_counts: dict[str, list[int]] = {a: [] for a in agent_names}
    prize_diffs: dict[str, list[int]] = {a: [] for a in agent_names}
    overall_bo3_wins: dict[str, int] = {a: 0 for a in agent_names}
    overall_bo3_played: dict[str, int] = {a: 0 for a in agent_names}

    for key in SEARCH_STATS:
        SEARCH_STATS[key] = 0

    print(f"Starting Round-Robin Tournament ({matches_per_pair} Bo3 series per matchup)...")

    for i, name_a in enumerate(agent_names):
        for j, name_b in enumerate(agent_names):
            if i == j:
                matrix[name_a][name_b] = 0.5
                continue
            if i > j:
                continue

            print(f"\n--- Matchup: {name_a} vs {name_b} ---")
            a_wins = 0
            b_wins = 0
            wrapped_a = _timed_wrapper(AGENTS[name_a], move_times_ms[name_a])
            wrapped_b = _timed_wrapper(AGENTS[name_b], move_times_ms[name_b])

            for m in range(matches_per_pair):
                # Swap series order every other match so neither agent always gets slot 0.
                swapped = m % 2 == 1
                res = run_bo3_match(wrapped_b, wrapped_a) if swapped else run_bo3_match(wrapped_a, wrapped_b)

                for g in res["games"]:
                    step_counts[name_a].append(g["steps"])
                    step_counts[name_b].append(g["steps"])
                    turn_counts[name_a].append(g["turns"])
                    turn_counts[name_b].append(g["turns"])
                    p0_rem, p1_rem = g["prizes_remaining"][::-1] if swapped else g["prizes_remaining"]
                    # Prize differential = opponent prizes left - my prizes left
                    prize_diffs[name_a].append(p1_rem - p0_rem)
                    prize_diffs[name_b].append(p0_rem - p1_rem)

                overall_bo3_played[name_a] += 1
                overall_bo3_played[name_b] += 1
                winner = res["bo3_winner"]
                if swapped and winner >= 0:
                    winner = 1 - winner
                if winner == 0:
                    a_wins += 1
                    overall_bo3_wins[name_a] += 1
                    winner_label = name_a
                elif winner == 1:
                    b_wins += 1
                    overall_bo3_wins[name_b] += 1
                    winner_label = name_b
                else:
                    winner_label = "Draw"

                print(f"  Match {m + 1}/{matches_per_pair}: Winner={winner_label} ({res['series_score']})")

            matrix[name_a][name_b] = round(a_wins / matches_per_pair, 2)
            matrix[name_b][name_a] = round(b_wins / matches_per_pair, 2)

    df = pd.DataFrame.from_dict(matrix, orient="index")
    print("\n=== Final Win-Rate Matrix (Row vs. Column) ===")
    print(df)

    print("\n=== Agent Performance & Efficiency Summary ===")
    summary_rows = []
    for name in agent_names:
        played = overall_bo3_played[name]
        win_pct = (overall_bo3_wins[name] / played * 100.0) if played else 0.0
        avg_steps = float(np.mean(step_counts[name])) if step_counts[name] else 0.0
        avg_pdiff = float(np.mean(prize_diffs[name])) if prize_diffs[name] else 0.0
        avg_ms = float(np.mean(move_times_ms[name])) if move_times_ms[name] else 0.0
        summary_rows.append({
            "Agent": name,
            "Bo3_WinRate_%": round(win_pct, 1),
            "Avg_Turns": round(float(np.mean(turn_counts[name])), 1) if turn_counts[name] else 0.0,
            "Avg_Steps": round(avg_steps, 1),
            "Avg_Prize_Diff": round(avg_pdiff, 2),
            "Avg_Move_ms": round(avg_ms, 3),
        })
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))
    df.to_csv("evaluation/win_rates.csv")
    summary_df.to_csv("evaluation/summary.csv", index=False)

    total_search = SEARCH_STATS["search_decisions"]
    total_fb = SEARCH_STATS["fallback_decisions"]
    if total_search == 0 and total_fb > 0:
        print(
            "\n[Note] Search Agent ran in fallback mode (0 native search decisions) "
            "because the external Kaggle CABT SDK (`kaggle_data/.../cg`) is not present locally."
        )

    if save_plots:
        plot_win_rate_heatmap(df, "evaluation/win_rates.png")
        plot_decision_times(move_times_ms, "evaluation/inference_times.png", unit_label="ms")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PTCG AI Tournament")
    parser.add_argument("--matches", type=int, default=5, help="Bo3 matches per agent pair")
    parser.add_argument("--no-plots", action="store_true", help="Skip saving PNG plots")
    args = parser.parse_args()
    run_round_robin_tournament(matches_per_pair=args.matches, save_plots=not args.no_plots)
