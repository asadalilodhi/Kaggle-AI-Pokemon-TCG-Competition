"""Heuristic / Rule-Based Expert Agent (Member 1 — Asad Ali Lodhi).

Implements a domain-knowledge POMDP action-utility evaluator h(s, a) grounded in
official CABT engine enums and verified card mechanics for the fixed 60-card deck.

Turn-Phase Architecture (PTCG attacks immediately end the turn):
  Phase 1 — Setup & Value (score 260..450):
    1. Evolve 722 -> 723 (+260 HP, unlocks 200-400+ dmg)
    2. Play Basic Pokémon onto empty/thin bench (prevents bench-out losses)
    3. Play Draw Supporter (1227) and Tutor Items (1145, 1219, 1092, 1121)
    4. Activate beneficial Abilities (OptionType.ABILITY)
    5. Attach Energy (3) to optimal attack-breakpoint target & Tool (1163)
    6. Situational Boss's Orders (1262) only when gust secures an easier/higher-value KO
    7. Tactical Retreat only when Active is threatened or swapping in a ready 723
  Phase 2 — Combat (score 100..240):
    - Damage math with card-counting EV for mill attack (1046), tool reduction (-30),
      deck-out guard, and deterministic KO preference (1047/1043 over risky 1046).
  Phase 3 — End / Low-value actions (score < 50):
    - Avoid wasting Boss's Orders (1262), unnecessary Retreats, or premature END.
"""
from __future__ import annotations

import random
from typing import Any

from src.env.local_runner import load_deck
from src.parsing.card_catalog import (
    AreaType,
    BASIC_POKEMON_IDS,
    ENERGY_ID,
    OptionType,
    POKEMON_MAX_HP,
    SelectContext,
    SelectType,
    TARGET_ENERGY,
)
from src.parsing.state_extractor import ParsedGameState, PokemonInfo, extract_state_features

_DECK = load_deck()
_TOTAL_DECK_ENERGY = _DECK.count(ENERGY_ID)

# Hand-card utility for discard choices (lower = safer to discard)
_DISCARD_PRIORITY = {
    ENERGY_ID: 10.0,  # Excess energy is easiest to spare
    1163: 25.0,       # Tool
    1092: 30.0,       # Trainer search
    1219: 35.0,       # Trainer search
    1121: 40.0,       # Ultra Ball
    1262: 50.0,       # Boss's Orders
    1145: 55.0,       # Evolution search
    721: 60.0,        # Basic attacker
    722: 65.0,        # Pre-evolution
    1227: 75.0,       # Draw Supporter
    723: 100.0,       # Main Stage-1 powerhouse (keep!)
}


def _estimate_remaining_energy_ratio(state: ParsedGameState) -> float:
    """Estimate fraction of unseen deck cards that are Basic Energy via card counting."""
    my = state.my_state
    visible_energy = my.hand_ids.count(ENERGY_ID) + my.discard_ids.count(ENERGY_ID)
    if my.active:
        visible_energy += my.active.energies.count(ENERGY_ID)
    for b in my.bench:
        visible_energy += b.energies.count(ENERGY_ID)

    unseen_energy = max(0, _TOTAL_DECK_ENERGY - visible_energy)
    unseen_total = max(1, my.deck_count + my.prize_count)
    return min(1.0, unseen_energy / unseen_total)


def estimate_attack_damage(attack_id: int, state: ParsedGameState) -> float:
    """Estimate expected net damage of an attack against the opponent's active Pokémon."""
    opp_active = state.opponent_state.active
    reduction = 30.0 if (opp_active and 1163 in opp_active.tools) else 0.0

    if attack_id == 1042:
        raw_dmg = 40.0
    elif attack_id == 1043:
        raw_dmg = 130.0
    elif attack_id == 1044:
        raw_dmg = 10.0
    elif attack_id == 1045:
        raw_dmg = 30.0
    elif attack_id == 1046:
        # Mills top 6 cards, dealing 100 dmg per Energy milled
        p_energy = _estimate_remaining_energy_ratio(state)
        raw_dmg = 6.0 * p_energy * 100.0
    elif attack_id == 1047:
        raw_dmg = 200.0
    else:
        raw_dmg = 40.0

    return max(0.0, raw_dmg - reduction)


def _estimate_opponent_threat(state: ParsedGameState) -> float:
    """Estimate maximum damage opponent's active Pokémon can inflict next turn."""
    opp = state.opponent_state.active
    if not opp:
        return 0.0

    my_active = state.my_state.active
    my_reduction = 30.0 if (my_active and 1163 in my_active.tools) else 0.0
    e = opp.energy_count

    if opp.card_id == 723:
        raw = 300.0 if e >= 2 else 0.0
    elif opp.card_id == 721:
        raw = 130.0 if e >= 3 else (60.0 if e >= 1 else 0.0)
    elif opp.card_id == 722:
        raw = 30.0 if e >= 2 else (10.0 if e >= 1 else 0.0)
    else:
        raw = 50.0 if e >= 2 else 0.0

    return max(0.0, raw - my_reduction)


def _pokemon_readiness(poke: PokemonInfo) -> float:
    """Score how strong and battle-ready an in-play Pokémon is."""
    base_tier = {723: 120.0, 721: 65.0, 722: 20.0}.get(poke.card_id, 40.0)
    hp_ratio = poke.hp / max(1, poke.max_hp or POKEMON_MAX_HP.get(poke.card_id, 100))
    energy_bonus = min(poke.energy_count, 3) * 25.0
    return base_tier * hp_ratio + energy_bonus


def _get_target_pokemon(option: dict[str, Any], state: ParsedGameState) -> PokemonInfo | None:
    """Resolve the in-play target Pokémon referenced by an ATTACH or EVOLVE option."""
    area = option.get("inPlayArea")
    idx = option.get("inPlayIndex", 0)
    if area == AreaType.ACTIVE:
        return state.my_state.active
    if area == AreaType.BENCH and 0 <= idx < len(state.my_state.bench):
        return state.my_state.bench[idx]
    return None


def _score_attack(option: dict[str, Any], state: ParsedGameState) -> float:
    """Evaluate an ATTACK option (Phase 2: runs after all setup/attach/evolve actions)."""
    attack_id = int(option.get("attackId", 0))
    exp_dmg = estimate_attack_damage(attack_id, state)
    opp_active = state.opponent_state.active
    opp_hp = opp_active.hp if opp_active else 999

    # Keep all attack scores in [100, 240] so setup/value actions (260+) run first
    score = 110.0 + min(exp_dmg, 400.0) * 0.12

    is_ko = exp_dmg >= opp_hp
    if is_ko:
        score += 60.0
        # Prefer deterministic flat-damage KO (1047/1043) over stochastic (1046/1042)
        if attack_id in (1043, 1045, 1047):
            score += 25.0

    # Deck-out safety guard for 1046 (mills 6 cards from own deck)
    if attack_id == 1046:
        if state.my_state.deck_count <= 6:
            if not (is_ko and state.opponent_state.prize_count <= 2):
                score -= 90.0
        elif not is_ko and state.my_state.active and state.my_state.active.energy_count >= 3:
            # Prefer flat 200 dmg (1047) if opp HP is within deterministic range
            if opp_hp <= 170:
                score -= 15.0

    # Prefer keeping energy (1046) over discarding energy (1047) when 1047 doesn't KO
    if attack_id == 1047 and not is_ko and state.my_state.deck_count > 10:
        score -= 12.0

    return score


def _score_attach(option: dict[str, Any], state: ParsedGameState) -> float:
    """Evaluate attaching Energy (3) or Tool (1163) (Phase 1: runs before attacking)."""
    hand_idx = option.get("index", -1)
    hand_ids = state.my_state.hand_ids
    card_id = hand_ids[hand_idx] if 0 <= hand_idx < len(hand_ids) else ENERGY_ID
    target = _get_target_pokemon(option, state)
    is_active = option.get("inPlayArea") == AreaType.ACTIVE

    if card_id == 1163:
        if not target:
            return 270.0
        if 1163 in target.tools:
            return 30.0  # Diminishing return if already equipped
        score = 315.0 if target.card_id == 723 else 285.0
        if is_active:
            score += 15.0
        return score

    # Energy attachment (card_id == 3)
    if not target:
        return 270.0

    target_req = TARGET_ENERGY.get(target.card_id, 3)
    e_cnt = target.energy_count
    score = 290.0

    if e_cnt < target_req:
        score += 35.0
    else:
        score -= 40.0  # Over-stacking already-powered Pokémon wastes tempo

    if is_active:
        if target.card_id == 723 and e_cnt in (1, 2):
            score += 45.0
        elif target.card_id == 721 and e_cnt in (0, 2):
            score += 35.0
        elif target.card_id == 722 and e_cnt == 0 and 723 in hand_ids:
            score += 30.0
        elif target.card_id == 722 and state.my_state.bench:
            threat = _estimate_opponent_threat(state)
            if threat >= target.hp and 723 not in hand_ids:
                score -= 35.0
        else:
            score += 10.0
    else:
        if target.card_id == 723:
            score += 40.0
        elif target.card_id == 721:
            score += 20.0
        elif target.card_id == 722:
            score += 18.0 if 723 in hand_ids else 8.0

    return score


def _score_evolve(option: dict[str, Any], state: ParsedGameState) -> float:
    """Evaluate evolving 722 -> 723 (Phase 1: highest setup priority)."""
    target = _get_target_pokemon(option, state)
    score = 420.0
    if option.get("inPlayArea") == AreaType.ACTIVE:
        score += 20.0
    if target and target.energy_count >= 2:
        score += 25.0
    return score


def _score_play_from_hand(option: dict[str, Any], state: ParsedGameState) -> float:
    """Evaluate playing a Basic Pokémon, Item, or Supporter from hand (Phase 1)."""
    hand_idx = option.get("index", -1)
    hand_ids = state.my_state.hand_ids
    card_id = hand_ids[hand_idx] if 0 <= hand_idx < len(hand_ids) else 0
    bench_len = len(state.my_state.bench)

    # 1. Basic Pokémon onto bench — always maintain bench presence
    if card_id in BASIC_POKEMON_IDS:
        if bench_len == 0:
            return 410.0
        if bench_len == 1:
            return 350.0
        if card_id == 722 and 723 in hand_ids:
            return 330.0
        return 275.0 if bench_len < 4 else 40.0

    # 2. Evolution Search (1145 -> fetches 723)
    if card_id == 1145:
        has_722 = (state.my_state.active and state.my_state.active.card_id == 722) or any(
            b.card_id == 722 for b in state.my_state.bench
        )
        return 395.0 if has_722 else 280.0

    # 3. Draw Supporter (1227)
    if card_id == 1227:
        return 380.0 if state.my_state.hand_count <= 4 else 340.0

    # 4. Trainer Search (1219 / 1092)
    if card_id in (1219, 1092):
        return 370.0 if not state.supporter_played else 305.0

    # 5. Ultra Ball (1121: discard 2 -> search Pokémon)
    if card_id == 1121:
        if bench_len == 0 and state.my_state.hand_count >= 3:
            return 390.0
        has_722 = (state.my_state.active and state.my_state.active.card_id == 722) or any(
            b.card_id == 722 for b in state.my_state.bench
        )
        if has_722 and 723 not in hand_ids and state.my_state.hand_count >= 3:
            return 360.0
        spare_cards = sum(1 for cid in hand_ids if cid in (ENERGY_ID, 1163, 1092, 1219))
        if state.my_state.hand_count >= 4 and spare_cards >= 2:
            return 320.0
        return 35.0  # Keep below ATTACK if hand is too tight

    # 6. Boss's Orders (1262: gust opponent's bench Pokémon into Active)
    if card_id == 1262:
        opp_bench = state.opponent_state.bench
        opp_active = state.opponent_state.active
        if not opp_bench:
            return 5.0
        my_act = state.my_state.active
        can_attack_now = my_act is not None and my_act.energy_count >= 1
        if not can_attack_now:
            return 15.0
        weakest_bench_hp = min(b.hp for b in opp_bench)
        active_hp = opp_active.hp if opp_active else 999
        if weakest_bench_hp < active_hp and weakest_bench_hp <= 150:
            return 335.0  # Gust in an easy KO / prize
        if any(b.card_id == 723 and b.energy_count >= 2 for b in opp_bench) and active_hp > 150:
            return 285.0
        return 15.0  # Save Boss's Orders rather than wasting Supporter-for-turn

    return 270.0


def _score_retreat(state: ParsedGameState) -> float:
    """Evaluate retreating Active Pokémon based on threat assessment and bench readiness."""
    my_active = state.my_state.active
    bench = state.my_state.bench
    if not my_active or not bench:
        return -50.0

    best_bench_score = max(_pokemon_readiness(b) for b in bench)
    active_score = _pokemon_readiness(my_active)
    threat = _estimate_opponent_threat(state)

    if my_active.card_id == 722 and any(b.card_id == 723 and b.energy_count >= 2 for b in bench):
        return 295.0
    if threat >= my_active.hp and best_bench_score > active_score + 20.0:
        return 265.0

    return -25.0


def score_option(option: dict[str, Any], state: ParsedGameState) -> float:
    """Assign a domain heuristic priority score to a single legal CABT option."""
    opt_type = int(option.get("type", 0))

    if opt_type == OptionType.EVOLVE:
        score = _score_evolve(option, state)
    elif opt_type == OptionType.PLAY:
        score = _score_play_from_hand(option, state)
    elif opt_type == OptionType.ABILITY:
        score = 325.0
    elif opt_type == OptionType.ATTACH:
        score = _score_attach(option, state)
    elif opt_type == OptionType.RETREAT:
        score = _score_retreat(state)
    elif opt_type == OptionType.ATTACK:
        score = _score_attack(option, state)
    elif opt_type == OptionType.END:
        score = -100.0
    else:
        score = 10.0

    return score + random.uniform(0.0, 1e-3)


def _handle_sub_selection(obs: dict[str, Any], state: ParsedGameState) -> list[int]:
    """Handle non-MAIN selection prompts (setup, promotion, search, discard, gust)."""
    select = obs["select"]
    options = select.get("option", [])
    min_count = int(select.get("minCount", 0))
    max_count = min(int(select.get("maxCount", 1)), len(options))
    ctx = state.select_context

    if not options or max_count <= 0:
        return []

    if ctx == SelectContext.GO_FIRST_OR_SECOND:
        for i, opt in enumerate(options):
            if opt.get("type") == OptionType.YES:
                return [i]
        return [0]

    if ctx == SelectContext.SETUP_ACTIVE:
        hand_ids = state.my_state.hand_ids
        has_evo_line = (723 in hand_ids) or (1145 in hand_ids)
        preferred = 722 if has_evo_line else 721
        best_idx = max(
            range(len(options)),
            key=lambda i: (
                2
                if (options[i].get("index", -1) < len(hand_ids) and hand_ids[options[i]["index"]] == preferred)
                else 1
            ),
        )
        return [best_idx]

    if ctx == SelectContext.SETUP_BENCH:
        return list(range(max_count))

    if ctx == SelectContext.PROMOTE_AFTER_KO:
        bench = state.my_state.bench
        best_idx = max(
            range(len(options)),
            key=lambda i: _pokemon_readiness(bench[options[i]["index"]])
            if options[i].get("index", 99) < len(bench)
            else 0.0,
        )
        return [best_idx]

    if ctx == SelectContext.FORCE_SWITCH_OPPONENT:
        opp_bench = state.opponent_state.bench
        def _gust_value(opt_idx: int) -> float:
            b_idx = options[opt_idx].get("index", -1)
            if not (0 <= b_idx < len(opp_bench)):
                return 0.0
            b = opp_bench[b_idx]
            ko_ease = max(0.0, 350.0 - b.hp)
            value = 80.0 if b.card_id == 723 else 20.0
            return ko_ease + value + b.energy_count * 15.0

        best_idx = max(range(len(options)), key=_gust_value)
        return [best_idx]

    if ctx == SelectContext.SEARCH_DECK:
        deck_cards = state.deck_search_cards
        has_722 = (state.my_state.active and state.my_state.active.card_id == 722) or any(
            b.card_id == 722 for b in state.my_state.bench
        )
        has_723_hand = 723 in state.my_state.hand_ids

        def _search_priority(opt_idx: int) -> float:
            d_idx = options[opt_idx].get("index", -1)
            if not (0 <= d_idx < len(deck_cards)):
                return 0.0
            cid = deck_cards[d_idx]
            if cid == 723:
                return 120.0 if has_722 else 85.0
            if cid == 722:
                return 115.0 if has_723_hand or not state.my_state.bench else 75.0
            if cid == 721:
                return 95.0 if len(state.my_state.bench) < 2 else 60.0
            if cid == 1227:
                return 112.0 if not state.supporter_played else 70.0
            if cid == 1145:
                return 108.0 if has_722 else 65.0
            if cid == 1121:
                if len(state.my_state.bench) == 0 and state.my_state.hand_count >= 3:
                    return 114.0
                return 96.0 if has_722 else 75.0
            if cid == 1262:
                return 80.0
            return 40.0

        ranked = sorted(range(len(options)), key=_search_priority, reverse=True)
        return ranked[:max_count]

    if ctx == SelectContext.DISCARD_COST:
        hand_ids = state.my_state.hand_ids
        def _keep_cost(opt_idx: int) -> float:
            h_idx = options[opt_idx].get("index", -1)
            cid = hand_ids[h_idx] if 0 <= h_idx < len(hand_ids) else 0
            return _DISCARD_PRIORITY.get(cid, 50.0)

        ranked = sorted(range(len(options)), key=_keep_cost)
        count = max(min_count, min(max_count, len(ranked)))
        return ranked[:count]

    if ctx == SelectContext.RECOVER_DISCARD:
        return list(range(max_count))

    if ctx == SelectContext.CHOOSE_COUNT:
        # Mulligan bonus draw: pick the maximum allowed count
        best_idx = max(range(len(options)), key=lambda i: int(options[i].get("number", i)))
        return [best_idx]

    count = max(min_count, min(max_count, len(options)))
    return list(range(count)) if count > 0 else []


def heuristic_agent(obs: dict[str, Any]) -> list[int]:
    """Domain-heuristic expert agent for Pokémon TCG (CABT v2)."""
    select = obs.get("select")
    if select is None:
        return _DECK

    options = select.get("option", [])
    min_count = int(select.get("minCount", 0))
    max_count = int(select.get("maxCount", 1))

    if not options or max_count <= 0:
        return []

    state = extract_state_features(obs)

    if state.select_type != SelectType.MAIN:
        return _handle_sub_selection(obs, state)

    scored_indices = [(idx, score_option(opt, state)) for idx, opt in enumerate(options)]
    scored_indices.sort(key=lambda x: x[1], reverse=True)

    count = max(min_count, min(max_count, len(options)))
    return [idx for idx, _ in scored_indices[:count]]


if __name__ == "__main__":
    from src.env.local_runner import run_bo3_match
    print("Testing Heuristic Agent vs Random in Best-of-3...")
    res = run_bo3_match(heuristic_agent, "random")
    print(f"Result: Winner P{res['bo3_winner']} with series score {res['series_score']}")
