"""Compare observed answers for standard and held-out Bootstrap demonstrations."""

from typing import Any


def example_output(example: dict[str, Any]) -> dict[str, Any]:
    """Prefer the runner's actual answer, even when empty, over older result shapes."""
    value = example.get("actual", example.get("actual_output", example.get("outputs")))
    return value if isinstance(value, dict) else {}


def example_diversity(candidate: dict[str, Any], selected: list[dict[str, Any]]) -> float:
    """Return the distance to the nearest selected input and answer pair."""
    if not selected:
        return float("inf")
    distances = []
    cand_raw = candidate.get("inputs")
    cand_inputs: dict[str, Any] = cand_raw if isinstance(cand_raw, dict) else {}
    for prior in selected:
        prior_raw = prior.get("inputs")
        prior_inputs: dict[str, Any] = prior_raw if isinstance(prior_raw, dict) else {}
        distance = 0
        for left, right in (
            (cand_inputs, prior_inputs),
            (example_output(candidate), example_output(prior)),
        ):
            distance += sum(left.get(key) != right.get(key) for key in left.keys() | right.keys())
        distances.append(distance)
    return min(distances)


def select_diverse(examples: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Greedily diversify the sample, using source order to break equal scores."""
    remaining = examples.copy()
    selected: list[dict[str, Any]] = []
    while remaining and len(selected) < limit:
        index = max(range(len(remaining)), key=lambda i: example_diversity(remaining[i], selected))
        selected.append(remaining.pop(index))
    return selected
