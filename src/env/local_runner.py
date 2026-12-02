"""Local match runner and Best-of-3 evaluator for Pokémon TCG AI agents."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable

DEFAULT_DECK_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "deck.csv"


def load_deck(deck_path: Path | str | None = None) -> list[int]:
    """Load a 60-card deck list from CSV."""
    path = Path(deck_path) if deck_path else DEFAULT_DECK_PATH
    if not path.exists():
        # Fallback to standard 60-card starter distribution
        return [721, 721, 722, 722, 722, 722, 723, 723, 723, 723, 1092, 1121, 1121,
                1145, 1145, 1163, 1163, 1219, 1219, 1219, 1219, 1227, 1227, 1227, 1227,
                1262, 1262] + [3] * 33

    deck = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or not row[0].strip().isdigit():
                continue
            deck.append(int(row[0].strip()))

    if len(deck) != 60:
        raise ValueError(f"Deck at {path} must contain exactly 60 cards, found {len(deck)}.")
    return deck


def run_local_match(
    agent0: str | Callable[[dict], list[int]],
    agent1: str | Callable[[dict], list[int]],
    deck0: list[int] | None = None,
    deck1: list[int] | None = None,
    bo: int = 1,
    debug: bool = False,
) -> dict[str, Any]:
    """Run a local match between two agents using CABT v2.

    Args:
        agent0: First player (agent function or registered string like 'random').
        agent1: Second player.
        deck0: 60-card deck list for player 0.
        deck1: 60-card deck list for player 1.
        bo: Number of rounds in the match (1 for single game, 3 for native Bo3).
        debug: Enable debug logging in kaggle_environments.

    Returns:
        dict: Match results containing winner (0, 1, or -1 for draw), rewards,
              step count, final prizes remaining, and status.
    """
    import kaggle_environments  # lazy: slow import, not needed for training

    config: dict[str, Any] = {"bo": bo, "version": 2}
    if deck0 or deck1:
        d0 = deck0 or load_deck()
        d1 = deck1 or load_deck()
        config["decks"] = [d0, d1]

    env = kaggle_environments.make("cabt", configuration=config, debug=debug)
    env.run([agent0, agent1])

    r0 = env.state[0].reward if env.state[0].reward is not None else 0
    r1 = env.state[1].reward if env.state[1].reward is not None else 0
    rewards = [r0, r1]
    steps = len(env.steps)

    if rewards[0] > rewards[1]:
        winner = 0
    elif rewards[1] > rewards[0]:
        winner = 1
    else:
        winner = -1

    # Extract remaining prize cards from the last recorded observation
    prizes_remaining = [6, 6]
    turns = 0
    if env.steps:
        for idx in (0, 1):
            last_obs = env.steps[-1][idx].get("observation") or {}
            cur = last_obs.get("current") or {}
            turns = max(turns, int(cur.get("turn") or 0))
            players = cur.get("players") or []
            if len(players) == 2:
                prizes_remaining[0] = len(players[0].get("prize") or [])
                prizes_remaining[1] = len(players[1].get("prize") or [])
                break

    return {
        "winner": winner,
        "rewards": rewards,
        "steps": steps,
        "turns": turns,
        "prizes_remaining": prizes_remaining,
        "status": [env.state[0].status, env.state[1].status],
    }


def run_bo3_match(
    agent0: str | Callable[[dict], list[int]],
    agent1: str | Callable[[dict], list[int]],
    deck0: list[int] | None = None,
    deck1: list[int] | None = None,
) -> dict[str, Any]:
    """Run a Best-of-3 (Bo3) match of individual single games, alternating sides."""
    wins = [0, 0]
    draws = 0
    games = []

    for game_idx in range(3):
        # Alternate sides for game 2 to balance first-turn advantage
        if game_idx % 2 == 0:
            result = run_local_match(agent0, agent1, deck0, deck1, bo=1)
            p0_win = result["winner"] == 0
            p1_win = result["winner"] == 1
            prizes = result["prizes_remaining"]
        else:
            result = run_local_match(agent1, agent0, deck1, deck0, bo=1)
            p0_win = result["winner"] == 1
            p1_win = result["winner"] == 0
            prizes = [result["prizes_remaining"][1], result["prizes_remaining"][0]]

        if p0_win:
            wins[0] += 1
            winner = 0
        elif p1_win:
            wins[1] += 1
            winner = 1
        else:
            draws += 1
            winner = -1

        games.append({
            "game": game_idx + 1,
            "winner": winner,
            "steps": result["steps"],
            "turns": result["turns"],
            "prizes_remaining": prizes,
        })

        # Early exit if a player clinches 2 wins
        if wins[0] == 2 or wins[1] == 2:
            break

    bo3_winner = 0 if wins[0] > wins[1] else (1 if wins[1] > wins[0] else -1)
    return {
        "bo3_winner": bo3_winner,
        "series_score": f"{wins[0]}-{wins[1]}",
        "draws": draws,
        "games": games,
    }


if __name__ == "__main__":
    print("Testing local runner with random vs random in a Best-of-3...")
    bo3_result = run_bo3_match("random", "random")
    print(f"Bo3 Finished! Winner: Player {bo3_result['bo3_winner']} (Score: {bo3_result['series_score']})")
    for g in bo3_result["games"]:
        print(f"  - Game {g['game']}: Winner: Player {g['winner']}, Steps: {g['steps']}")
