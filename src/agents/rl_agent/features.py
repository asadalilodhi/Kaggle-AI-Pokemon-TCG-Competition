"""State and action features for the RL agent.

Legal options have no fixed meaning by position, so every option is described
by its own feature vector and the network scores (state, option) pairs.
"""
from __future__ import annotations

from typing import Any

import numpy as np

CARD_VOCAB = [3, 721, 722, 723, 1092, 1121, 1145, 1163, 1219, 1227, 1262]
CARD_INDEX = {cid: i for i, cid in enumerate(CARD_VOCAB)}
N_CARD = len(CARD_VOCAB) + 1  # last slot = unknown card
POKEMON_INDEX = {721: 0, 722: 1, 723: 2}
CONTEXTS = [0, 1, 2, 3, 4, 7, 8, 22, 30, 34, 38, 41]
CONTEXT_INDEX = {c: i for i, c in enumerate(CONTEXTS)}
N_CONTEXT = len(CONTEXTS) + 1
ATTACKS = [1042, 1043, 1044, 1045, 1046, 1047]
ATTACK_INDEX = {a: i for i, a in enumerate(ATTACKS)}
FIXED_DAMAGE = {1042: 40.0, 1043: 130.0, 1044: 10.0, 1045: 30.0, 1047: 200.0}
DECK_ENERGY = 33
N_OPTION_TYPE = 17
N_AREA = 13
POKE_DIM = 9
N_STOP = 1

PLAYER_DIM = 3 + 5 + N_CARD + 6 * POKE_DIM
STATE_DIM = 6 + N_CONTEXT + 3 + N_CARD + N_CARD + 1 + 2 * PLAYER_DIM
OPTION_DIM = N_OPTION_TYPE + N_STOP + N_CARD + N_AREA + 1 + POKE_DIM + len(ATTACKS) + 4


def _card_slot(card_id: int) -> int:
    return CARD_INDEX.get(card_id, N_CARD - 1)


def _write_pokemon(out: np.ndarray, at: int, poke: Any) -> None:
    if not isinstance(poke, dict):
        return
    out[at + POKEMON_INDEX.get(poke.get("id", 0), 3)] = 1.0
    max_hp = poke.get("maxHp") or 1
    out[at + 4] = poke.get("hp", 0) / 350.0
    out[at + 5] = 1.0 - poke.get("hp", 0) / max_hp
    out[at + 6] = len(poke.get("energies") or []) / 4.0
    out[at + 7] = float(bool(poke.get("tools")))
    out[at + 8] = float(bool(poke.get("appearThisTurn")))


def _active(player: dict) -> dict | None:
    active = player.get("active") or []
    return active[0] if active and isinstance(active[0], dict) else None


def _write_card_counts(out: np.ndarray, at: int, cards: Any) -> None:
    for card in cards or []:
        if isinstance(card, dict):
            slot = _card_slot(card.get("id", 0))
            out[at + slot] += 0.05 if slot == 0 else 0.25


def _write_player(out: np.ndarray, at: int, player: dict) -> None:
    out[at] = len(player.get("prize") or []) / 6.0
    out[at + 1] = player.get("deckCount", 0) / 60.0
    out[at + 2] = player.get("handCount", 0) / 10.0
    for i, key in enumerate(("poisoned", "burned", "asleep", "paralyzed", "confused")):
        out[at + 3 + i] = float(bool(player.get(key)))
    at += 8
    _write_card_counts(out, at, player.get("discard"))
    at += N_CARD
    _write_pokemon(out, at, _active(player))
    for i, poke in enumerate((player.get("bench") or [])[:5]):
        _write_pokemon(out, at + (i + 1) * POKE_DIM, poke)


def unseen_energy_ratio(me: dict) -> float:
    """Expected fraction of energy among my own unseen cards (deck + prizes)."""
    seen = 0
    for zone in ("hand", "discard"):
        seen += sum(1 for c in me.get(zone) or [] if isinstance(c, dict) and c.get("id") == 3)
    for poke in (me.get("active") or []) + (me.get("bench") or []):
        if isinstance(poke, dict):
            seen += len(poke.get("energyCards") or poke.get("energies") or [])
    unseen = me.get("deckCount", 0) + len(me.get("prize") or [])
    return min(1.0, max(0, DECK_ENERGY - seen) / max(1, unseen))


def encode_state(obs: dict, picked: int = 0) -> np.ndarray:
    cur, select = obs["current"], obs["select"]
    idx = cur["yourIndex"]
    me, opp = cur["players"][idx], cur["players"][1 - idx]
    out = np.zeros(STATE_DIM, dtype=np.float32)
    out[0] = min(cur.get("turn", 0), 60) / 30.0
    out[1] = min(cur.get("turnActionCount", 0), 40) / 20.0
    out[2] = float(bool(cur.get("supporterPlayed")))
    out[3] = float(bool(cur.get("energyAttached")))
    out[4] = float(bool(cur.get("retreated")))
    out[5] = float(cur.get("firstPlayer") == idx)
    at = 6
    out[at + CONTEXT_INDEX.get(select.get("context", 0), N_CONTEXT - 1)] = 1.0
    at += N_CONTEXT
    out[at] = picked / 3.0
    out[at + 1] = select.get("minCount", 0) / 3.0
    out[at + 2] = select.get("maxCount", 1) / 3.0
    at += 3
    effect = select.get("effect")
    if isinstance(effect, dict):
        out[at + _card_slot(effect.get("id", 0))] = 1.0
    at += N_CARD
    _write_card_counts(out, at, me.get("hand"))
    at += N_CARD
    out[at] = unseen_energy_ratio(me)
    at += 1
    _write_player(out, at, me)
    _write_player(out, at + PLAYER_DIM, opp)
    return out


def _resolve(obs: dict, area: Any, index: Any, owner: int) -> dict | None:
    """Find the visible card/Pokemon an option refers to (None if hidden)."""
    cur = obs["current"]
    player = cur["players"][owner]
    zone = {
        1: obs["select"].get("deck"), 2: player.get("hand"), 3: player.get("discard"),
        4: player.get("active"), 5: player.get("bench"), 6: player.get("prize"),
        7: cur.get("stadium"), 12: cur.get("looking"),
    }.get(area)
    if zone and isinstance(index, int) and 0 <= index < len(zone) and isinstance(zone[index], dict):
        return zone[index]
    return None


def encode_options(obs: dict, include_stop: bool = False) -> np.ndarray:
    """One row per legal option, plus a final STOP row when stopping is legal."""
    options = obs["select"]["option"]
    cur = obs["current"]
    idx = cur["yourIndex"]
    me, opp = cur["players"][idx], cur["players"][1 - idx]
    out = np.zeros((len(options) + int(include_stop), OPTION_DIM), dtype=np.float32)
    opp_active = _active(opp)
    for row, opt in zip(out, options):
        kind = opt.get("type", 0)
        if 0 <= kind < N_OPTION_TYPE:
            row[kind] = 1.0
        at = N_OPTION_TYPE + N_STOP
        owner = opt.get("playerIndex")
        owner = idx if owner is None else owner
        area = 2 if kind == 7 else opt.get("area")
        card = _resolve(obs, area, opt.get("index"), owner)
        card_id = card.get("id") if card else opt.get("cardId")
        if card_id:
            row[at + _card_slot(card_id)] = 1.0
        at += N_CARD
        if isinstance(area, int) and 0 <= area < N_AREA:
            row[at + area] = 1.0
        at += N_AREA
        row[at] = float(owner != idx)
        at += 1
        target = None
        if opt.get("inPlayArea") is not None:
            target = _resolve(obs, opt["inPlayArea"], opt.get("inPlayIndex"), idx)
            row[at - 1 - N_AREA + 11] = float(opt["inPlayArea"] == 4)  # targets my active
        elif area in (4, 5):
            target = card
        _write_pokemon(row, at, target)
        at += POKE_DIM
        attack = opt.get("attackId")
        if attack is not None:
            if attack in ATTACK_INDEX:
                row[at + ATTACK_INDEX[attack]] = 1.0
            damage = 600.0 * unseen_energy_ratio(me) if attack == 1046 else FIXED_DAMAGE.get(attack, 0.0)
            if opp_active and any(t.get("id") == 1163 for t in opp_active.get("tools") or []):
                damage = max(0.0, damage - 30.0)
            row[at + len(ATTACKS)] = damage / 350.0
            row[at + len(ATTACKS) + 1] = float(bool(opp_active) and damage >= opp_active.get("hp", 9999))
        at += len(ATTACKS) + 2
        row[at] = (opt.get("number") or 0) / 6.0
        row[at + 1] = float(me.get("deckCount", 0) <= 6)
    if include_stop:
        out[-1, N_OPTION_TYPE] = 1.0
    return out


def potential(obs: dict, player: int) -> float:
    """Shaping potential: prize lead plus net damage currently on the board."""
    players = obs["current"]["players"]
    mine, theirs = players[player], players[1 - player]
    if not mine.get("prize") and not theirs.get("prize"):
        return 0.0  # prizes are not dealt yet (setup)

    def damage(p: dict) -> float:
        pokes = (p.get("active") or []) + (p.get("bench") or [])
        return sum(x["maxHp"] - x["hp"] for x in pokes if isinstance(x, dict))

    prizes = len(theirs["prize"]) - len(mine["prize"])
    return 0.1 * prizes + 0.1 * (damage(theirs) - damage(mine)) / 350.0
