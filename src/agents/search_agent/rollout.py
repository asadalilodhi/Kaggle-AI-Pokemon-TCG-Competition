import random

from cg.api import (
    to_observation_class,
    search_begin,
    search_step,
    search_end
)

from .state_evaluator import evaluate_state
from .determinization import create_determinization

def rollout(start_node, root_player, depth=5):
    node = start_node
    steps = 0

    for _ in range(depth):

        if node.observation.current.result != -1:
            break

        select = node.observation.select

        if select is None:
            break

        options = select.option
        minimum = select.minCount
        maximum = min(select.maxCount, len(options))

        if minimum > maximum:
            raise ValueError("Invalid selection limits")

        count = random.randint(minimum, maximum)

        selected_indices = random.sample(
            range(len(options)), count
        )

        node = search_step(node.searchId, selected_indices)

        steps += 1

    score = evaluate_state(node.observation, root_player)

    return score, steps



def evaluate_actions(raw, deck, num_samples=3, depth=5):
    root_player = raw["current"]["yourIndex"]
    select = raw["select"]
    options = select["option"]

    if num_samples < 1:
        raise ValueError("At least one sample is required")

    if select["minCount"] != 1 or select["maxCount"] != 1:
        raise ValueError("Expected a single-choice decision")

    if not options:
        raise ValueError("No available actions")

    scores = {i: [] for i in range(len(options))}

    obs = to_observation_class(raw)

    for _ in range(num_samples):

        sample = create_determinization(raw, deck)

        root = search_begin(obs, **sample)

        try:
            for action_index in range(len(options)):

                child = search_step(
                    root.searchId, [action_index]
                )

                score, steps = rollout(
                    child, root_player, depth
                )

                scores[action_index].append(score)

        finally:
            search_end()

    average_scores = {
        index: sum(values) / len(values)
        for index, values in scores.items()
    }

    best_action = max(
        average_scores, key=average_scores.get
    )

    return best_action, average_scores



