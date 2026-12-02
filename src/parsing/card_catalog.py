"""CABT engine enums and verified card metadata for the fixed 60-card deck."""
from __future__ import annotations

import json
from enum import IntEnum
from pathlib import Path
from typing import Any

_REF_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "card_reference" / "deck_cards.json"


class OptionType(IntEnum):
    NUMBER = 0
    YES = 1
    NO = 2
    CARD = 3
    TOOL_CARD = 4
    ENERGY_CARD = 5
    ENERGY = 6
    PLAY = 7
    ATTACH = 8
    EVOLVE = 9
    ABILITY = 10
    DISCARD = 11
    RETREAT = 12
    ATTACK = 13
    END = 14
    SKILL = 15
    SPECIAL_CONDITION = 16


class SelectType(IntEnum):
    MAIN = 0
    CARD = 1
    ENERGY = 4
    SKILL = 5
    COUNT = 8
    YES_NO = 9


class SelectContext(IntEnum):
    MAIN = 0
    SETUP_ACTIVE = 1
    SETUP_BENCH = 2
    FORCE_SWITCH_OPPONENT = 3
    PROMOTE_AFTER_KO = 4
    SEARCH_DECK = 7
    DISCARD_COST = 8
    RECOVER_DISCARD = 22
    PAY_ENERGY_COST = 30
    CHOOSE_COUNT = 38
    GO_FIRST_OR_SECOND = 41


class AreaType(IntEnum):
    DECK = 1
    HAND = 2
    DISCARD = 3
    ACTIVE = 4
    BENCH = 5
    PRIZE = 6
    STADIUM = 7
    ENERGY = 8
    TOOL = 9


ENERGY_ID = 3
BASIC_POKEMON_IDS = (721, 722)
EVOLUTION_POKEMON_IDS = (723,)
POKEMON_IDS = (721, 722, 723)
TOOL_IDS = (1163,)
TRAINER_IDS = (1092, 1121, 1145, 1163, 1219, 1227, 1262)

# Target energy thresholds needed to unlock key attacks
TARGET_ENERGY = {
    721: 3,  # Attack 1043 costs 3 energy (130 dmg)
    722: 2,  # Pre-evolution of 723 (which needs 2 for 1046, 3 for 1047)
    723: 3,  # Unlocks both 1046 (2 energy) and 1047 (3 energy)
}

POKEMON_MAX_HP = {721: 150, 722: 90, 723: 350}


def load_card_reference() -> dict[str, Any]:
    """Load verified deck card and attack metadata from JSON."""
    if not _REF_PATH.exists():
        return {"cards": {}, "attacks": {}}
    with open(_REF_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


CARD_REFERENCE = load_card_reference()

