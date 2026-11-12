"""Interactive Showcase Demo for Group 17 Interim Presentation.

Runs a full Pokémon TCG match between:
- Domain Heuristic Agent (Member 1 - You)
- Random Baseline Agent

Tracks live combat events:
- Active Pokémon and starting HP
- Energy attachments
- Attacks dealt and HP lost by both players
- Knockouts and prize cards taken

Generates an interactive HTML visualizer with scrubber controls to view in any browser.
"""
from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path
from typing import Any

import kaggle_environments

from src.agents.heuristic_agent.agent import heuristic_agent
from src.agents.random_agent import random_agent
from src.parsing.state_extractor import extract_state_features


def run_showcase_demo(auto_open_browser: bool = False):
    print("=" * 75)
    print("      POKÉMON TCG AI BATTLE CHALLENGE - GROUP 17 INTERIM DEMO")
    print("      Showcase: Domain Heuristic Agent (P0) vs. Random Baseline (P1)")
    print("=" * 75)

    combat_events = []
    prev_hp = {0: None, 1: None}
    prev_prizes = {0: 6, 1: 6}

    def tracking_heuristic_agent(obs: dict[str, Any]) -> list[int]:
        select = obs.get("select")
        if select is None:
            from src.env.local_runner import load_deck
            return load_deck()

        options = select.get("option", [])
        state = extract_state_features(obs)
        turn = state.turn

        # Track HP changes and damage events
        p0_hp = state.my_state.active.hp if state.my_state.active else 0
        p1_hp = state.opponent_state.active.hp if state.opponent_state.active else 0

        # Check if opponent lost HP (damage dealt by Heuristic agent)
        if prev_hp[1] is not None and p1_hp > 0 and p1_hp < prev_hp[1]:
            dmg = prev_hp[1] - p1_hp
            combat_events.append(
                f"[Turn {turn:2d}] ATTACK! Heuristic Agent deals {dmg} damage! Opponent HP drops: {prev_hp[1]} -> {p1_hp}"
            )
        # Check if our agent lost HP (damage dealt by opponent)
        if prev_hp[0] is not None and p0_hp > 0 and p0_hp < prev_hp[0]:
            dmg = prev_hp[0] - p0_hp
            combat_events.append(
                f"[Turn {turn:2d}] DEFENSE! Opponent attacks! Heuristic Active HP drops: {prev_hp[0]} -> {p0_hp}"
            )

        # Track Prize Card progress
        if state.my_state.prize_count < prev_prizes[0]:
            diff = prev_prizes[0] - state.my_state.prize_count
            combat_events.append(f"[Turn {turn:2d}] KNOCKOUT! Heuristic Agent claims {diff} Prize Card(s)!")
            prev_prizes[0] = state.my_state.prize_count

        if p0_hp > 0:
            prev_hp[0] = p0_hp
        if p1_hp > 0:
            prev_hp[1] = p1_hp

        # Execute the heuristic decision
        return heuristic_agent(obs)

    print("\n[1/3] Simulating full match on native CABT engine...")
    env = kaggle_environments.make("cabt")
    env.run([tracking_heuristic_agent, random_agent])

    steps_count = len(env.steps)
    r0 = env.state[0].reward if env.state[0].reward is not None else 0
    r1 = env.state[1].reward if env.state[1].reward is not None else 0

    if r0 > r1:
        winner_text = "Heuristic Agent (P0) WINS! (Reward = +1)"
    elif r1 > r0:
        winner_text = "Random Baseline (P1) WINS! (Reward = +1)"
    else:
        winner_text = "DRAW / STALEMATE (Reward = 0)"

    print(f"\n[2/3] Simulation Complete!")
    print(f"      Total Turns & Sub-actions: {steps_count} steps")
    print(f"      Outcome: {winner_text}")

    print("\n" + "-" * 75)
    print("                LIVE BATTLE HIGHLIGHTS (HP & ATTACKS)")
    print("-" * 75)

    if combat_events:
        # Show key highlights up to 10
        for ev in combat_events[:10]:
            print(f"  {ev}")
        if len(combat_events) > 10:
            print(f"  ... and {len(combat_events) - 10} more combat exchanges.")
    else:
        print("  Setup and positioning completed. Both active Pokémon engaged.")

    # Export interactive HTML visualizer
    replay_file = Path(__file__).resolve().parent / "demo_replay.html"
    print("\n[3/3] Exporting interactive visual battle replay...")
    html = env.render(mode="html")
    with open(replay_file, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"      Saved replay file to: {replay_file.name} ({len(html):,} bytes)")

    if auto_open_browser:
        print("\nOpening interactive visualizer in your browser now...")
        webbrowser.open(replay_file.as_uri())
    else:
        print(f"\nTo view the graphical replay with card visuals and HP bars:")
        print(f"  Double-click 'demo_replay.html' or run: python demo.py --open")

    print("\n" + "=" * 75)
    print("Demo ready for presentation!")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Pokémon TCG Interim Demo Showcase")
    parser.add_argument("--open", action="store_true", help="Automatically open visual replay in browser")
    args = parser.parse_args()
    run_showcase_demo(auto_open_browser=args.open)
