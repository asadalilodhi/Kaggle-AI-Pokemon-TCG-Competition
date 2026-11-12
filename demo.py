"""Interactive Demo Runner for Group 17 Interim Presentation.

Runs a showcase match: Heuristic Expert Agent vs. Baseline Agent.
Outputs live decision commentary and generates an interactive HTML visualizer
that opens automatically in the web browser.
"""
from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

import kaggle_environments

from src.agents.heuristic_agent.agent import heuristic_agent
from src.agents.random_agent import random_agent
from src.parsing.state_extractor import extract_state_features


def run_showcase_demo(auto_open_browser: bool = False):
    print("=" * 70)
    print("   POKÉMON TCG AI BATTLE CHALLENGE - GROUP 17 INTERIM DEMO")
    print("   Showcase: Domain Heuristic Agent (Member 1) vs. Random Baseline")
    print("=" * 70)

    decision_log = []

    def logged_heuristic_agent(obs: dict) -> list[int]:
        select = obs.get("select")
        if select is None:
            from src.env.local_runner import load_deck
            return load_deck()

        options = select.get("option", [])
        state = extract_state_features(obs)
        turn = state.turn

        # Call the core heuristic agent
        actions = heuristic_agent(obs)

        # Log decision rationale for demo commentary
        if options and actions:
            chosen_opt = options[actions[0]]
            opt_type = chosen_opt.get("type", 0)
            type_names = {
                0: "Pass/End Turn",
                1: "Attack (Prioritize Knockouts)",
                2: "Attach Energy",
                3: "Evolve/Bench Pokémon",
                4: "Play Trainer Card",
                5: "Retreat to Safety",
            }
            type_str = type_names.get(opt_type, f"Action Type {opt_type}")
            active_hp = state.my_state.active.hp if state.my_state.active else 0
            opp_hp = state.opponent_state.active.hp if state.opponent_state.active else 0
            log_entry = f"Turn {turn:2d} | My Active HP: {active_hp:3d} | Opponent HP: {opp_hp:3d} | Choice: {type_str}"
            decision_log.append(log_entry)

        return actions

    print("\n[1/3] Simulating match on native CABT engine...")
    env = kaggle_environments.make("cabt")
    env.run([logged_heuristic_agent, random_agent])

    r0 = env.state[0].reward if env.state[0].reward is not None else 0
    r1 = env.state[1].reward if env.state[1].reward is not None else 0
    winner_str = "Heuristic Agent (P0)" if r0 > r1 else ("Random Agent (P1)" if r1 > r0 else "Draw")

    print(f"\n[2/3] Match Completed in {len(env.steps)} steps!")
    print(f"      Result: {winner_str} (Rewards: P0={r0}, P1={r1})")

    if decision_log:
        print("\n--- Key Heuristic Decision Highlights ---")
        for entry in decision_log[:8]:
            print(f"  • {entry}")

    # Generate interactive HTML visualizer
    replay_file = Path(__file__).resolve().parent / "demo_replay.html"
    print(f"\n[3/3] Rendering interactive graphical battle visualizer to:\n      {replay_file}")
    html = env.render(mode="html")
    with open(replay_file, "w", encoding="utf-8") as f:
        f.write(html)

    if auto_open_browser:
        print("\nOpening battle visualizer in your browser now...")
        webbrowser.open(replay_file.as_uri())
    else:
        print(f"\nTo view the graphical battle with cards, open in your browser:\n  {replay_file}")

    print("\n" + "=" * 70)
    print("Demo ready! You can scrub through every turn visually in the browser.")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Interim Demo Showcase")
    parser.add_argument("--open", action="store_true", help="Automatically open visual replay in browser")
    args = parser.parse_args()
    run_showcase_demo(auto_open_browser=args.open)
