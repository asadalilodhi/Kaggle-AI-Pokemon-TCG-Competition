DEFAULT_WEIGHTS = {
    "prizes_taken": 100.0,
    "total_hp": 0.1,
    "active_hp": 0.1,
    "bench_count": 5.0,
    "energy_count": 10.0,
    "active_energy": 5.0,
    "hand_count": 2.0,
    "deck_count": 0.0
}


def get_player_features(player):
    active = [p for p in player.active if p is not None]
    bench = [p for p in player.bench if p is not None]

    pokemon = active + bench

    return {
        "prizes_taken": 6 - len(player.prize),
        "total_hp": sum(p.hp for p in pokemon),
        "active_hp": sum(p.hp for p in active),
        "bench_count": len(bench),
        "energy_count": sum(len(p.energies) for p in pokemon),
        "active_energy": sum(len(p.energies) for p in active),
        "hand_count": player.handCount,
        "deck_count": player.deckCount
    }
    
    
def evaluate_state(obs, player_index, weights=None):
    if weights is None:
        weights = DEFAULT_WEIGHTS
    state = obs.current

    if state.result == player_index:
        return 10000.0

    if state.result == 1 - player_index:
        return -10000.0

    if state.result == 2:
        return 0.0

    my_features = get_player_features(
        state.players[player_index]
    )

    opp_features = get_player_features(
        state.players[1 - player_index]
    )

    score = 0.0

    for feature, weight in weights.items():
        difference = my_features[feature] - opp_features[feature]
        score += weight * difference

    return score