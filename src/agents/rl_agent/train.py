"""Double-DQN training with n-step returns and optional reward shaping.

    python -m src.agents.rl_agent.train --reward shaped --seed 0 --episodes 30000

Opponents: random early on, then the heuristic agent mixed with frozen past
snapshots of the learner (self-play). Saves best.npz (highest, noisy, training
evaluation) and last.npz. Compare them with evaluation.rl_checkpoints, then copy
the chosen one to best_model.npz in this folder.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kaggle_data/extracted/sample_submission/sample_submission/sample_submission"))

from cg import game  # noqa: E402

from src.agents.heuristic_agent.agent import heuristic_agent  # noqa: E402
from src.agents.random_agent import random_agent  # noqa: E402
from src.env.local_runner import load_deck  # noqa: E402
from .features import OPTION_DIM, STATE_DIM, potential  # noqa: E402
from .model import MaskedDQN  # noqa: E402
from .policy import choose  # noqa: E402

DECK = load_deck()
MAX_SELECTIONS = 2000


def play(learner, opponent, seat: int, on_decision=None) -> float:
    """Play one game on the native engine. Returns +1/-1/0 for the learner."""
    obs, start = game.battle_start(DECK, DECK)
    if obs is None:
        raise RuntimeError(f"battle_start failed: {start.errorType}")
    try:
        for _ in range(MAX_SELECTIONS):
            result = obs["current"]["result"]
            if result != -1:
                return 1.0 if result == seat else (-1.0 if result == 1 - seat else 0.0)
            if obs["current"]["yourIndex"] == seat:
                if on_decision:
                    on_decision(obs)
                action = learner(obs)
            else:
                action = opponent(obs)
            obs = game.battle_select(action)
        return 0.0
    finally:
        game.battle_finish()


def win_rate(weights: dict, opponent, games: int) -> float:
    score = sum(play(lambda o: choose(weights, o), opponent, i % 2) > 0 for i in range(games))
    return score / games


class Replay:
    def __init__(self, capacity: int):
        self.capacity, self.items, self.pos = capacity, [], 0

    def add(self, item) -> None:
        if len(self.items) < self.capacity:
            self.items.append(item)
        else:
            self.items[self.pos] = item
            self.pos = (self.pos + 1) % self.capacity

    def sample(self, n: int):
        return random.choices(self.items, k=n)


def add_episode(replay: Replay, steps: list, outcome: float, shaped: bool, gamma: float, n_step: int) -> float:
    """Convert (state, rows, action, potential) steps into n-step transitions."""
    total = len(steps)
    rewards = []
    for i in range(total):
        last = i == total - 1
        r = outcome if last else 0.0
        if shaped:  # potential-based (Ng et al. 1999): keeps the optimal policy
            r += (0.0 if last else gamma * steps[i + 1][3]) - steps[i][3]
        rewards.append(r)
    for i in range(total):
        end = min(i + n_step, total)
        ret = sum(gamma ** (k - i) * rewards[k] for k in range(i, end))
        state, rows, action, _ = steps[i]
        if end < total:
            replay.add((state, rows[action], ret, gamma ** (end - i), steps[end][0], steps[end][1]))
        else:
            replay.add((state, rows[action], ret, 0.0, None, None))
    return sum(rewards)


def learn(model, target, optimizer, batch) -> float:
    n = len(batch)
    states = torch.from_numpy(np.stack([b[0] for b in batch]))
    chosen = torch.from_numpy(np.stack([b[1] for b in batch]))
    returns = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    live = [i for i, b in enumerate(batch) if b[4] is not None]
    if live:
        next_states = torch.from_numpy(np.stack([batch[i][4] for i in live]))
        next_rows = torch.from_numpy(np.concatenate([batch[i][5] for i in live]))
        counts = torch.tensor([len(batch[i][5]) for i in live])
        owner = torch.repeat_interleave(torch.arange(len(live)), counts)
        with torch.no_grad():
            online = model(next_states, next_rows, owner)
            # Double DQN: online net picks the legal argmax, target net values it.
            padded = torch.full((len(live), int(counts.max())), -1e9)
            starts = torch.cumsum(counts, 0) - counts
            column = torch.arange(len(owner)) - starts[owner]
            padded[owner, column] = online
            best = starts + padded.argmax(1)
            value = target(next_states, next_rows[best], torch.arange(len(live)))
        discounts = torch.tensor([batch[i][3] for i in live], dtype=torch.float32)
        returns[live] += discounts * value
    q = model(states, chosen, torch.arange(n))
    loss = torch.nn.functional.smooth_l1_loss(q, returns)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    return float(loss.detach())


def train(args) -> None:
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    shaped = args.reward == "shaped"
    out = Path(args.out) / f"{args.reward}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    model, target = MaskedDQN(), MaskedDQN()
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    replay = Replay(args.replay)
    weights = model.export()
    snapshots = [weights]
    best, updates, losses, outcomes, returns = -1.0, 0, [], [], []
    started = time.time()

    with open(out / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["episode", "seconds", "epsilon", "loss", "train_win_rate", "train_return", "eval_random", "eval_heuristic"])
        for ep in range(1, args.episodes + 1):
            progress = ep / args.episodes
            epsilon = max(0.03, 0.4 * (1 - progress / 0.5))
            for group in optimizer.param_groups:
                group["lr"] = args.lr * (1.0 - 0.9 * progress)
            roll = random.random()
            if roll < max(0.1, 0.6 - 2.5 * progress):
                opponent = random_agent
            elif roll < 0.7:
                opponent = heuristic_agent
            else:
                frozen = random.choice(snapshots)
                opponent = lambda o, w=frozen: choose(w, o, 0.05, rng)

            steps: list = []
            now = [0.0]

            def act(obs):
                trace: list = []
                action = choose(weights, obs, epsilon, rng, trace)
                steps.extend((s, r, a, now[0]) for s, r, a in trace)
                return action

            seat = ep % 2

            def record(obs):
                now[0] = potential(obs, seat)

            outcome = play(act, opponent, seat, record)
            outcomes.append(outcome > 0)
            if steps:
                returns.append(add_episode(replay, steps, outcome, shaped, args.gamma, args.n_step))

            if len(replay.items) >= 5000:
                for _ in range(args.updates):
                    losses.append(learn(model, target, optimizer, replay.sample(args.batch)))
                    updates += 1
                    if updates % 1000 == 0:
                        target.load_state_dict(model.state_dict())
                weights = model.export()
            if ep % 1000 == 0:
                snapshots = (snapshots + [weights])[-10:]
            if ep % args.eval_every == 0 or ep == args.episodes:
                wr_r = win_rate(weights, random_agent, 100)
                wr_h = win_rate(weights, heuristic_agent, args.eval_games)
                if wr_h > best:
                    best = wr_h
                    np.savez(out / "best.npz", **weights)
                row = [ep, round(time.time() - started), round(epsilon, 3), round(float(np.mean(losses[-2000:] or [0])), 5),
                       round(float(np.mean(outcomes[-1000:])), 3), round(float(np.mean(returns[-1000:] or [0])), 3), wr_r, wr_h]
                log.writerow(row)
                f.flush()
                print(out.name, row, flush=True)
    np.savez(out / "last.npz", **weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="PTCG RL trainer")
    p.add_argument("--reward", choices=["shaped", "sparse"], default="shaped")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=30000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-games", type=int, default=200)
    p.add_argument("--updates", type=int, default=6, help="gradient steps per episode")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--replay", type=int, default=150000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--n-step", type=int, default=5)
    p.add_argument("--out", default="runs")
    train(p.parse_args())
