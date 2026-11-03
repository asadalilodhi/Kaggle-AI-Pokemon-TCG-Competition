"""Kaggle submission entrypoint template.

Requirements for Kaggle:
- Must be named main.py at top-level of the .tar.gz archive.
- Must import and return action indices for obs_dict.
- Must run cleanly inside /kaggle_simulations/agent/
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import Any

# Ensure local imports resolve inside Kaggle container
AGENT_DIR = Path(__file__).resolve().parent
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))


def load_deck(deck_file: str = "deck.csv") -> list[int]:
    """Load the 60-card deck list."""
    path = AGENT_DIR / deck_file
    deck = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or not row[0].strip().isdigit():
                continue
            deck.append(int(row[0].strip()))
    return deck


_DECK = load_deck()


def agent(obs: dict[str, Any]) -> list[int]:
    """Top-level agent called by Kaggle evaluator."""
    select = obs.get("select")
    if select is None:
        return _DECK

    options = select.get("option", [])
    max_count = select.get("maxCount", 1)

    if not options or max_count <= 0:
        return [0]

    # Heuristic move selection
    scored = []
    for idx, opt in enumerate(options):
        score = 0.0
        opt_type = opt.get("type", 0)
        if opt_type == 1:    # Attack
            score += 50.0
        elif opt_type == 2:  # Energy
            score += 40.0
        elif opt_type == 3:  # Evolution
            score += 35.0
        elif opt_type == 4:  # Trainer
            score += 30.0
        elif opt_type == 0:  # Pass
            score -= 10.0
        scored.append((idx, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    count = min(max_count, len(options))
    return [idx for idx, _ in scored[:count]]

