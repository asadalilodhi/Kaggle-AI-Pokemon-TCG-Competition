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
    serial: int = 0
    hp: int = 0
    max_hp: int = 0
    energy_count: int = 0
    energies: list[int] = field(default_factory=list)
    tools: list[int] = field(default_factory=list)
    pre_evolution_count: int = 0
    appear_this_turn: bool = False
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
    hand_ids: list[int] = field(default_factory=list)
    active: PokemonInfo | None = None
    bench: list[PokemonInfo] = field(default_factory=list)
    discard_ids: list[int] = field(default_factory=list)
    discard_count: int = 0


@dataclass
class ParsedGameState:
    turn: int = 0
    your_index: int = 0
    supporter_played: bool = False
    energy_attached: bool = False
    retreated: bool = False
    my_state: PlayerState = field(default_factory=PlayerState)
    opponent_state: PlayerState = field(default_factory=PlayerState)
    num_legal_options: int = 0
    select_min_count: int = 0
    select_max_count: int = 1
    select_type: int = 0
    select_context: int = 0
    raw_options: list[dict[str, Any]] = field(default_factory=list)
    effect_card_id: int = 0
    deck_search_cards: list[int] = field(default_factory=list)


def _parse_pokemon(
    poke_data: Any,
    is_active: bool = False,
    status_flags: dict[str, bool] | None = None,
) -> PokemonInfo | None:
    """Safely parse a Pokémon dictionary or single-element list from CABT player data."""
    if isinstance(poke_data, list):
        if len(poke_data) == 0 or poke_data[0] is None:
            return None
        data = poke_data[0]
    else:
        data = poke_data

    if not isinstance(data, dict) or not data:
        return None

    # CABT exposes attached energy in "energies" (list of card IDs) and "energyCards"
    raw_energies = data.get("energies")
    if raw_energies is None:
        raw_energies = data.get("energyCards") or data.get("energy") or []
    energies = [int(e) for e in raw_energies if isinstance(e, int)]
    if not energies and isinstance(raw_energies, list):
        energies = [int(e.get("id", 0)) for e in raw_energies if isinstance(e, dict)]

    raw_tools = data.get("tools") or []
    tools = [int(t.get("id", 0)) if isinstance(t, dict) else int(t) for t in raw_tools if t is not None]
    flags = status_flags or {}

    return PokemonInfo(
        card_id=int(data.get("id", data.get("cardId", 0)) or 0),
        serial=int(data.get("serial", 0) or 0),
        hp=int(data.get("hp", data.get("currentHp", 0)) or 0),
        max_hp=int(data.get("maxHp", data.get("hp", 0)) or 0),
        energy_count=len(energies),
        energies=energies,
        tools=tools,
        pre_evolution_count=len(data.get("preEvolution") or []),
        appear_this_turn=bool(data.get("appearThisTurn", False)),
        is_active=is_active,
        is_poisoned=bool(flags.get("poisoned", False)),
        is_burned=bool(flags.get("burned", False)),
        is_asleep=bool(flags.get("asleep", False)),
        is_paralyzed=bool(flags.get("paralyzed", False)),
        is_confused=bool(flags.get("confused", False)),
    )


def _extract_player_state(raw_player: dict[str, Any], player_index: int) -> PlayerState:
    """Parse one player's visible zone state from CABT observation."""
    prize_data = raw_player.get("side", raw_player.get("prize", []))
    prizes = len(prize_data) if isinstance(prize_data, list) else int(prize_data or 6)

    status_flags = {
        "poisoned": bool(raw_player.get("poisoned", False)),
        "burned": bool(raw_player.get("burned", False)),
        "asleep": bool(raw_player.get("asleep", False)),
        "paralyzed": bool(raw_player.get("paralyzed", False)),
        "confused": bool(raw_player.get("confused", False)),
    }

    active = _parse_pokemon(raw_player.get("active"), is_active=True, status_flags=status_flags)
    raw_bench = [_parse_pokemon(p, is_active=False) for p in (raw_player.get("bench") or [])]
    bench = [p for p in raw_bench if p is not None]

    hand_cards = raw_player.get("hand") or []
    hand_ids = [int(c.get("id", 0)) for c in hand_cards if isinstance(c, dict)]
    hand_count = int(raw_player.get("handCount", len(hand_cards)))

    discard_cards = raw_player.get("discard") or []
    discard_ids = [int(c.get("id", 0)) for c in discard_cards if isinstance(c, dict)]

    return PlayerState(
        player_index=player_index,
        prize_count=prizes,
        deck_count=int(raw_player.get("deckCount", 0)),
        hand_count=hand_count,
        hand_ids=hand_ids,
        active=active,
        bench=bench,
        discard_ids=discard_ids,
        discard_count=len(discard_cards),
    )


def extract_state_features(obs: dict[str, Any]) -> ParsedGameState:
    """Parse a CABT observation dictionary into a typed ParsedGameState."""
    current = obs.get("current", {}) or {}
    your_index = int(current.get("yourIndex", 0))
    players = current.get("players", [])

    my_raw = players[your_index] if len(players) > your_index else {}
    opp_index = 1 - your_index
    opp_raw = players[opp_index] if len(players) > opp_index else {}

    select = obs.get("select", {}) or {}
    options = select.get("option", []) or []
    effect = select.get("effect") or {}
    deck_cards = select.get("deck") or []

    return ParsedGameState(
        turn=int(current.get("turn", 0)),
        your_index=your_index,
        supporter_played=bool(current.get("supporterPlayed", False)),
        energy_attached=bool(current.get("energyAttached", False)),
        retreated=bool(current.get("retreated", False)),
        my_state=_extract_player_state(my_raw, your_index),
        opponent_state=_extract_player_state(opp_raw, opp_index),
        num_legal_options=len(options),
        select_min_count=int(select.get("minCount", 0)),
        select_max_count=int(select.get("maxCount", 1)),
        select_type=int(select.get("type", 0)),
        select_context=int(select.get("context", 0)),
        raw_options=options,
        effect_card_id=int(effect.get("id", 0)) if isinstance(effect, dict) else 0,
        deck_search_cards=[int(c.get("id", 0)) for c in deck_cards if isinstance(c, dict)],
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
        float(parsed.my_state.active.hp if parsed.my_state.active else 0) / 350.0,
        float(parsed.my_state.active.energy_count if parsed.my_state.active else 0) / 10.0,
        # Opponent state
        float(parsed.opponent_state.prize_count) / 6.0,
        float(parsed.opponent_state.hand_count) / 20.0,
        float(parsed.opponent_state.deck_count) / 60.0,
        float(len(parsed.opponent_state.bench)) / 5.0,
        float(parsed.opponent_state.active.hp if parsed.opponent_state.active else 0) / 350.0,
        float(parsed.opponent_state.active.energy_count if parsed.opponent_state.active else 0) / 10.0,
    ]
    return np.array(features, dtype=np.float32)
