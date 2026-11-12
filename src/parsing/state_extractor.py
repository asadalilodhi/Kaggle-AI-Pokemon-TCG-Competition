"""Shared state parser converting raw CABT obs_dict into structured features.

This component is the shared foundation used across:
- Heuristic Agent (rule evaluation)
- Search Agent (state evaluation in rollouts)
- RL Agent (state feature vector for neural networks)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class PokemonInfo:
    card_id: int = 0
    hp: int = 0
    max_hp: int = 0
    energy_count: int = 0
    is_active: bool = False
    is_poisoned: bool = False
    is_burned: bool = False
    is_asleep: bool = False
    is_paralyzed: bool = False
    is_confused: bool = False


@dataclass
class PlayerState:
    player_index: int = 0
    prize_count: int = 6
    deck_count: int = 60
    hand_count: int = 7
    active: PokemonInfo | None = None
    bench: list[PokemonInfo] = field(default_factory=list)
    discard_count: int = 0


@dataclass
class ParsedGameState:
    turn: int = 0
    your_index: int = 0
    my_state: PlayerState = field(default_factory=PlayerState)
    opponent_state: PlayerState = field(default_factory=PlayerState)
    num_legal_options: int = 0
    select_max_count: int = 1
    select_type: int = 0
    raw_options: list[dict[str, Any]] = field(default_factory=list)


def _parse_pokemon(poke_data: Any, is_active: bool = False) -> PokemonInfo:
    """Safely parse a pokemon dictionary or list from player data."""
    if not poke_data:
        return PokemonInfo(is_active=is_active)

    if isinstance(poke_data, list):
        if len(poke_data) == 0 or poke_data[0] is None:
            return PokemonInfo(is_active=is_active)
        data = poke_data[0]
    elif isinstance(poke_data, dict):
        data = poke_data
    else:
        return PokemonInfo(is_active=is_active)

    if not isinstance(data, dict):
        return PokemonInfo(is_active=is_active)

    return PokemonInfo(
        card_id=int(data.get("id", data.get("cardId", 0)) or 0),
        hp=int(data.get("hp", data.get("currentHp", 0)) or 0),
        max_hp=int(data.get("maxHp", data.get("hp", 0)) or 0),
        energy_count=len(data.get("energy", []) or []),
        is_active=is_active,
    )


def extract_state_features(obs: dict[str, Any]) -> ParsedGameState:
    """Parse a CABT observation dictionary into a typed ParsedGameState."""
    current = obs.get("current", {}) or {}
    your_index = current.get("yourIndex", 0)
    players = current.get("players", [])

    my_raw = players[your_index] if len(players) > your_index else {}
    opp_index = 1 - your_index
    opp_raw = players[opp_index] if len(players) > opp_index else {}

    # Prize count (can be a list or integer)
    my_prize_data = my_raw.get("side", my_raw.get("prize", []))
    opp_prize_data = opp_raw.get("side", opp_raw.get("prize", []))
    my_prizes = len(my_prize_data) if isinstance(my_prize_data, list) else int(my_prize_data or 6)
    opp_prizes = len(opp_prize_data) if isinstance(opp_prize_data, list) else int(opp_prize_data or 6)

    my_bench = [_parse_pokemon(p, is_active=False) for p in (my_raw.get("bench") or []) if p is not None]
    opp_bench = [_parse_pokemon(p, is_active=False) for p in (opp_raw.get("bench") or []) if p is not None]

    # Hand count (note: opponent's hand is hidden, so opp_raw['hand'] is None)
    my_hand = my_raw.get("hand") or []
    my_hand_count = int(my_raw.get("handCount", len(my_hand)))
    opp_hand_count = int(opp_raw.get("handCount", 0))

    my_state = PlayerState(
        player_index=your_index,
        prize_count=my_prizes,
        deck_count=int(my_raw.get("deckCount", 0)),
        hand_count=my_hand_count,
        active=_parse_pokemon(my_raw.get("active"), is_active=True),
        bench=my_bench,
        discard_count=len(my_raw.get("discard") or []),
    )

    opponent_state = PlayerState(
        player_index=opp_index,
        prize_count=opp_prizes,
        deck_count=int(opp_raw.get("deckCount", 0)),
        hand_count=opp_hand_count,
        active=_parse_pokemon(opp_raw.get("active"), is_active=True),
        bench=opp_bench,
        discard_count=len(opp_raw.get("discard") or []),
    )

    select = obs.get("select", {}) or {}
    options = select.get("option", []) or []

    return ParsedGameState(
        turn=int(current.get("turn", 0)),
        your_index=your_index,
        my_state=my_state,
        opponent_state=opponent_state,
        num_legal_options=len(options),
        select_max_count=int(select.get("maxCount", 1)),
        select_type=int(select.get("type", 0)),
        raw_options=options,
    )


def state_to_feature_vector(parsed: ParsedGameState) -> np.ndarray:
    """Convert parsed game state into a fixed-length numerical feature vector for RL."""
    features = [
        # Turn and progression
        float(parsed.turn) / 100.0,
        float(parsed.select_type) / 20.0,
        float(parsed.num_legal_options) / 30.0,
        # My state
        float(parsed.my_state.prize_count) / 6.0,
        float(parsed.my_state.hand_count) / 20.0,
        float(parsed.my_state.deck_count) / 60.0,
        float(len(parsed.my_state.bench)) / 5.0,
        float(parsed.my_state.active.hp if parsed.my_state.active else 0) / 300.0,
        float(parsed.my_state.active.energy_count if parsed.my_state.active else 0) / 10.0,
        # Opponent state
        float(parsed.opponent_state.prize_count) / 6.0,
        float(parsed.opponent_state.hand_count) / 20.0,
        float(parsed.opponent_state.deck_count) / 60.0,
        float(len(parsed.opponent_state.bench)) / 5.0,
        float(parsed.opponent_state.active.hp if parsed.opponent_state.active else 0) / 300.0,
        float(parsed.opponent_state.active.energy_count if parsed.opponent_state.active else 0) / 10.0,
    ]
    return np.array(features, dtype=np.float32)
