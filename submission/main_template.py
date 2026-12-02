"""Standalone Kaggle submission entrypoint (Heuristic Expert Agent — Group 17).

Requirements for Kaggle:
- Must be named main.py at top-level of the .tar.gz archive alongside deck.csv.
- Must expose `agent(obs)` returning list[int] legal action indices.
- Must run cleanly inside /kaggle_simulations/agent/ with zero external repo imports.
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path
from typing import Any

# Kaggle exec()s this file without __file__; the code object keeps its path.
AGENT_DIR = Path(sys._getframe().f_code.co_filename).resolve().parent
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))


def load_deck(deck_file: str = "deck.csv") -> list[int]:
    """Load the 60-card deck list from the submission directory or repo data/."""
    path = AGENT_DIR / deck_file
    if not path.exists():
        path = AGENT_DIR.parent / "data" / deck_file
    deck: list[int] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or not row[0].strip().isdigit():
                continue
            deck.append(int(row[0].strip()))
    return deck


_DECK = load_deck()
_TOTAL_ENERGY = _DECK.count(3)

_DISCARD_PRIORITY = {
    3: 10.0,
    1163: 25.0,
    1092: 30.0,
    1219: 35.0,
    1121: 40.0,
    1262: 50.0,
    1145: 55.0,
    721: 60.0,
    722: 65.0,
    1227: 75.0,
    723: 100.0,
}

_TARGET_ENERGY = {721: 3, 722: 2, 723: 3}
_MAX_HP = {721: 150, 722: 90, 723: 350}


def _active_poke(player: dict[str, Any]) -> dict[str, Any] | None:
    act = player.get("active") or []
    return act[0] if (isinstance(act, list) and act and isinstance(act[0], dict)) else None


def _bench_pokes(player: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for p in (player.get("bench") or []) if isinstance(p, dict)]


def _energies_of(poke: dict[str, Any]) -> list[int]:
    raw = poke.get("energies")
    if raw is None:
        raw = poke.get("energyCards") or []
    return [int(e) for e in raw if isinstance(e, int)]


def _tools_of(poke: dict[str, Any]) -> list[int]:
    return [int(t.get("id", 0)) if isinstance(t, dict) else int(t) for t in (poke.get("tools") or []) if t is not None]


def _readiness(poke: dict[str, Any]) -> float:
    cid = int(poke.get("id", 0))
    base = {723: 120.0, 721: 65.0, 722: 20.0}.get(cid, 40.0)
    hp = int(poke.get("hp", 0))
    mhp = int(poke.get("maxHp", _MAX_HP.get(cid, 100)) or 100)
    return base * (hp / max(1, mhp)) + min(len(_energies_of(poke)), 3) * 25.0


def _est_energy_ratio(me: dict[str, Any]) -> float:
    hand_ids = [c.get("id", 0) for c in (me.get("hand") or []) if isinstance(c, dict)]
    disc_ids = [c.get("id", 0) for c in (me.get("discard") or []) if isinstance(c, dict)]
    vis = hand_ids.count(3) + disc_ids.count(3)
    act = _active_poke(me)
    if act:
        vis += _energies_of(act).count(3)
    for b in _bench_pokes(me):
        vis += _energies_of(b).count(3)
    unseen_e = max(0, _TOTAL_ENERGY - vis)
    prizes = len(me.get("prize") or [])
    return min(1.0, unseen_e / max(1, int(me.get("deckCount", 0)) + prizes))


def _est_damage(attack_id: int, me: dict[str, Any], opp: dict[str, Any]) -> float:
    opp_act = _active_poke(opp)
    reduction = 30.0 if (opp_act and 1163 in _tools_of(opp_act)) else 0.0
    if attack_id == 1042:
        raw = 40.0
    elif attack_id == 1043:
        raw = 130.0
    elif attack_id == 1044:
        raw = 10.0
    elif attack_id == 1045:
        raw = 30.0
    elif attack_id == 1046:
        raw = 6.0 * _est_energy_ratio(me) * 100.0
    elif attack_id == 1047:
        raw = 200.0
    else:
        raw = 40.0
    return max(0.0, raw - reduction)


def _opp_threat(me: dict[str, Any], opp: dict[str, Any]) -> float:
    opp_act = _active_poke(opp)
    if not opp_act:
        return 0.0
    my_act = _active_poke(me)
    red = 30.0 if (my_act and 1163 in _tools_of(my_act)) else 0.0
    e = len(_energies_of(opp_act))
    cid = int(opp_act.get("id", 0))
    if cid == 723:
        raw = 300.0 if e >= 2 else 0.0
    elif cid == 721:
        raw = 130.0 if e >= 3 else (60.0 if e >= 1 else 0.0)
    elif cid == 722:
        raw = 30.0 if e >= 2 else (10.0 if e >= 1 else 0.0)
    else:
        raw = 50.0 if e >= 2 else 0.0
    return max(0.0, raw - red)


def _score_main(opt: dict[str, Any], cur: dict[str, Any], me: dict[str, Any], opp: dict[str, Any]) -> float:
    otype = int(opt.get("type", 0))
    hand_ids = [c.get("id", 0) for c in (me.get("hand") or []) if isinstance(c, dict)]
    my_act = _active_poke(me)
    my_bench = _bench_pokes(me)
    opp_act = _active_poke(opp)
    opp_bench = _bench_pokes(opp)

    if otype == 9:  # EVOLVE
        area, idx = opt.get("inPlayArea"), opt.get("inPlayIndex", 0)
        tgt = my_act if area == 4 else (my_bench[idx] if area == 5 and idx < len(my_bench) else None)
        s = 420.0 + (20.0 if area == 4 else 0.0)
        if tgt and len(_energies_of(tgt)) >= 2:
            s += 25.0
        return s

    if otype == 7:  # PLAY
        h_idx = opt.get("index", -1)
        cid = hand_ids[h_idx] if 0 <= h_idx < len(hand_ids) else 0
        blen = len(my_bench)
        if cid in (721, 722):
            if blen == 0:
                return 410.0
            if blen == 1:
                return 350.0
            if cid == 722 and 723 in hand_ids:
                return 330.0
            return 275.0 if blen < 4 else 40.0
        has_722 = (my_act and my_act.get("id") == 722) or any(b.get("id") == 722 for b in my_bench)
        if cid == 1145:
            return 395.0 if has_722 else 280.0
        if cid == 1227:
            return 380.0 if len(hand_ids) <= 4 else 340.0
        if cid in (1219, 1092):
            return 370.0 if not cur.get("supporterPlayed") else 305.0
        if cid == 1121:
            if blen == 0 and len(hand_ids) >= 3:
                return 390.0
            if has_722 and 723 not in hand_ids and len(hand_ids) >= 3:
                return 360.0
            spare = sum(1 for x in hand_ids if x in (3, 1163, 1092, 1219))
            return 320.0 if (len(hand_ids) >= 4 and spare >= 2) else 35.0
        if cid == 1262:
            if not opp_bench or not my_act or len(_energies_of(my_act)) < 1:
                return 10.0
            opp_hp = int(opp_act.get("hp", 999)) if opp_act else 999
            if min(int(b.get("hp", 999)) for b in opp_bench) < opp_hp and min(int(b.get("hp", 999)) for b in opp_bench) <= 150:
                return 335.0
            if any(b.get("id") == 723 and len(_energies_of(b)) >= 2 for b in opp_bench) and opp_hp > 150:
                return 285.0
            return 15.0
        return 270.0

    if otype == 10:  # ABILITY
        return 325.0

    if otype == 8:  # ATTACH
        h_idx = opt.get("index", -1)
        cid = hand_ids[h_idx] if 0 <= h_idx < len(hand_ids) else 3
        area, idx = opt.get("inPlayArea"), opt.get("inPlayIndex", 0)
        tgt = my_act if area == 4 else (my_bench[idx] if area == 5 and idx < len(my_bench) else None)
        if cid == 1163:
            if not tgt:
                return 270.0
            if 1163 in _tools_of(tgt):
                return 30.0
            return (315.0 if tgt.get("id") == 723 else 285.0) + (15.0 if area == 4 else 0.0)
        if not tgt:
            return 270.0
        tid = int(tgt.get("id", 0))
        ecnt = len(_energies_of(tgt))
        s = 290.0 + (35.0 if ecnt < _TARGET_ENERGY.get(tid, 3) else -40.0)
        if area == 4:
            if tid == 723 and ecnt in (1, 2):
                s += 45.0
            elif tid == 721 and ecnt in (0, 2):
                s += 35.0
            elif tid == 722 and ecnt == 0 and 723 in hand_ids:
                s += 30.0
            else:
                s += 10.0
        else:
            s += {723: 40.0, 721: 20.0}.get(tid, 18.0 if 723 in hand_ids else 8.0)
        return s

    if otype == 12:  # RETREAT
        if not my_act or not my_bench:
            return -50.0
        if my_act.get("id") == 722 and any(b.get("id") == 723 and len(_energies_of(b)) >= 2 for b in my_bench):
            return 295.0
        if _opp_threat(me, opp) >= int(my_act.get("hp", 0)) and max(_readiness(b) for b in my_bench) > _readiness(my_act) + 20.0:
            return 265.0
        return -25.0

    if otype == 13:  # ATTACK
        aid = int(opt.get("attackId", 0))
        dmg = _est_damage(aid, me, opp)
        opp_hp = int(opp_act.get("hp", 999)) if opp_act else 999
        s = 110.0 + min(dmg, 400.0) * 0.12
        is_ko = dmg >= opp_hp
        if is_ko:
            s += 60.0 + (25.0 if aid in (1043, 1045, 1047) else 0.0)
        if aid == 1046:
            if int(me.get("deckCount", 0)) <= 6 and not (is_ko and len(opp.get("prize") or []) <= 2):
                s -= 90.0
            elif not is_ko and my_act and len(_energies_of(my_act)) >= 3 and opp_hp <= 170:
                s -= 15.0
        if aid == 1047 and not is_ko and int(me.get("deckCount", 0)) > 10:
            s -= 12.0
        return s

    if otype == 14:  # END
        return -100.0
    return 10.0


def agent(obs: dict[str, Any]) -> list[int]:
    """Top-level Kaggle entrypoint."""
    select = obs.get("select")
    if select is None:
        return _DECK

    options = select.get("option", [])
    min_c = int(select.get("minCount", 0))
    max_c = min(int(select.get("maxCount", 1)), len(options))
    if not options or max_c <= 0:
        return []

    cur = obs.get("current") or {}
    my_idx = int(cur.get("yourIndex", 0))
    players = cur.get("players", [{}, {}])
    me = players[my_idx]
    opp = players[1 - my_idx]
    stype = int(select.get("type", 0))
    ctx = int(select.get("context", 0))

    if stype != 0:
        hand_ids = [c.get("id", 0) for c in (me.get("hand") or []) if isinstance(c, dict)]
        if ctx == 41:
            return [next((i for i, o in enumerate(options) if o.get("type") == 1), 0)]
        if ctx == 1:
            pref = 722 if (723 in hand_ids or 1145 in hand_ids) else 721
            return [max(range(len(options)), key=lambda i: 2 if (options[i].get("index", -1) < len(hand_ids) and hand_ids[options[i]["index"]] == pref) else 1)]
        if ctx in (2, 22):
            return list(range(max_c))
        if ctx == 4:
            bench = _bench_pokes(me)
            return [max(range(len(options)), key=lambda i: _readiness(bench[options[i]["index"]]) if options[i].get("index", 99) < len(bench) else 0.0)]
        if ctx == 3:
            opp_bench = _bench_pokes(opp)
            return [max(range(len(options)), key=lambda i: max(0.0, 350.0 - int(opp_bench[options[i]["index"]].get("hp", 350))) + (80.0 if opp_bench[options[i]["index"]].get("id") == 723 else 20.0) if options[i].get("index", 99) < len(opp_bench) else 0.0)]
        if ctx == 7:
            deck_cards = [c.get("id", 0) for c in (select.get("deck") or []) if isinstance(c, dict)]
            my_act = _active_poke(me)
            my_bench = _bench_pokes(me)
            has_722 = (my_act and my_act.get("id") == 722) or any(b.get("id") == 722 for b in my_bench)
            def _sp(i: int) -> float:
                di = options[i].get("index", -1)
                cid = deck_cards[di] if 0 <= di < len(deck_cards) else 0
                if cid == 723: return 120.0 if has_722 else 85.0
                if cid == 722: return 115.0 if (723 in hand_ids or not my_bench) else 75.0
                if cid == 721: return 95.0 if len(my_bench) < 2 else 60.0
                if cid == 1227: return 112.0 if not cur.get("supporterPlayed") else 70.0
                if cid == 1145: return 108.0 if has_722 else 65.0
                if cid == 1121: return 114.0 if (not my_bench and len(hand_ids) >= 3) else (96.0 if has_722 else 75.0)
                return 80.0 if cid == 1262 else 40.0
            return sorted(range(len(options)), key=_sp, reverse=True)[:max_c]
        if ctx == 8:
            ranked = sorted(range(len(options)), key=lambda i: _DISCARD_PRIORITY.get(hand_ids[options[i]["index"]] if options[i].get("index", -1) < len(hand_ids) else 0, 50.0))
            return ranked[: max(min_c, min(max_c, len(ranked)))]
        if ctx == 38:
            return [max(range(len(options)), key=lambda i: int(options[i].get("number", i)))]
        cnt = max(min_c, min(max_c, len(options)))
        return list(range(cnt)) if cnt > 0 else []

    scored = [(i, _score_main(opt, cur, me, opp) + random.uniform(0.0, 1e-3)) for i, opt in enumerate(options)]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [i for i, _ in scored[: max(min_c, min(max_c, len(options)))]]
