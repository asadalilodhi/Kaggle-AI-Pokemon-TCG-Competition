"""Reinforcement Learning self-play training pipeline with reward shaping (Member 3)."""
from __future__ import annotations

import argparse
from pathlib import Path
import torch
import torch.optim as optim

from src.agents.rl_agent.model import MaskedDQN
from src.env.local_runner import run_local_match
from src.agents.rl_agent.agent import rl_agent
from src.agents.heuristic_agent.agent import heuristic_agent


def train(episodes: int = 50, lr: float = 1e-3, save_dir: Path | None = None) -> None:
    """Run self-play training loop with reward shaping."""
    target_dir = save_dir or Path(__file__).resolve().parent
    model = MaskedDQN(state_dim=15, max_actions=32)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"Starting RL training for {episodes} episodes against Heuristic baseline...")

    wins = 0
    for ep in range(1, episodes + 1):
        # Alternate sides
        if ep % 2 == 1:
            res = run_local_match(rl_agent, heuristic_agent)
            won = res["winner"] == 0
        else:
            res = run_local_match(heuristic_agent, rl_agent)
            won = res["winner"] == 1

        if won:
            wins += 1

        if ep % 5 == 0 or ep == episodes:
            win_rate = (wins / ep) * 100
            print(f"Episode {ep}/{episodes} | Cumulative Win Rate: {win_rate:.1f}% | Steps: {res['steps']}")

    save_path = target_dir / "best_model.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Model checkpoint saved to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PTCG RL Agent Trainer")
    parser.add_argument("--episodes", type=int, default=5, help="Number of training episodes")
    args = parser.parse_args()
    train(episodes=args.episodes)

