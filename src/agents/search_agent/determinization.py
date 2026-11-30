import csv
import random
from collections import Counter
from pathlib import Path


DECK_PATH = Path(__file__).resolve().parents[3] / "data" / "deck.csv"


def load_deck():
    with open(DECK_PATH, "r") as file:
        reader = csv.DictReader(file)
        deck = [int(row["card_id"]) for row in reader]

    return deck



def get_visible_cards(obs, player_index):
    state = obs["current"]
    player = state["players"][player_index]

    visible = []

    for zone in ["hand", "discard", "prize"]:
        for card in player.get(zone) or []:
            if card is not None:
                visible.append(card["id"])

    for zone in ["active", "bench"]:
        for pokemon in player.get(zone) or []:
            if pokemon is None:
                continue

            visible.append(pokemon["id"])

            for attachment in ["energyCards", "tools", "preEvolution"]:
                for card in pokemon.get(attachment) or []:
                    if card is not None:
                        visible.append(card["id"])

    for card in state.get("stadium") or []:
        if card is not None and card["playerIndex"] == player_index:
            visible.append(card["id"])

    return visible



def get_unknown_cards(obs, player_index, deck):
    original = Counter(deck)
    visible = Counter(get_visible_cards(obs, player_index))

    for card_id, count in visible.items():
        if count > original[card_id]:
            raise ValueError(
                f"Invalid card count for card {card_id}"
            )

    remaining = original - visible

    return list(remaining.elements())


def sample_hidden_cards(obs, player_index, deck):
    player = obs["current"]["players"][player_index]

    unknown = get_unknown_cards(obs, player_index, deck)

    deck_count = player["deckCount"]

    visible_hand = player.get("hand") or []
    known_hand_count = sum(card is not None for card in visible_hand)
    hidden_hand_count = player["handCount"] - known_hand_count

    prize_count = sum(
        card is None for card in (player.get("prize") or [])
    )

    total_hidden = deck_count + hidden_hand_count + prize_count

    if hidden_hand_count < 0 or len(unknown) != total_hidden:
        raise ValueError(
            f"Player {player_index}: Expected {total_hidden} "
            f"unknown cards, but found {len(unknown)}"
        )

    random.shuffle(unknown)

    deck_end = deck_count
    hand_end = deck_end + hidden_hand_count

    sampled_deck = unknown[:deck_end]
    sampled_hand = unknown[deck_end:hand_end]
    sampled_prize = unknown[hand_end:]

    return {
        "deck": sampled_deck,
        "hand": sampled_hand,
        "prize": sampled_prize
    }
    
    
    
def create_determinization(obs, deck):
    state = obs["current"]
    my_index = state["yourIndex"]
    opp_index = 1 - my_index

    my_sample = sample_hidden_cards(obs, my_index, deck)
    opp_sample = sample_hidden_cards(obs, opp_index, deck)

    return {
        "your_deck": my_sample["deck"],
        "your_prize": my_sample["prize"],
        "opponent_deck": opp_sample["deck"],
        "opponent_prize": opp_sample["prize"],
        "opponent_hand": opp_sample["hand"],
        "opponent_active": []
    }