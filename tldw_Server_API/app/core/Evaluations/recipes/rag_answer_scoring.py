"""Scoring configuration shared by the RAG answer-quality recipe and its worker."""

import math
import statistics
from collections.abc import Mapping

from tldw_Server_API.app.core.exceptions import RecipeScoringConfigError

DEFAULT_WEIGHTS = {
    "grounding": 0.4,
    "answer_relevance": 0.3,
    "format_style": 0.2,
    "abstention_behavior": 0.1,
}
DEFAULT_GROUNDING_THRESHOLD = 0.65


def normalize_weights(value: object) -> dict[str, float]:
    """Fill missing components with their defaults and normalize their relative weights."""
    if value is None:
        return DEFAULT_WEIGHTS.copy()
    if not isinstance(value, Mapping):
        raise RecipeScoringConfigError("run_config.weights must be an object.")
    if any(key not in DEFAULT_WEIGHTS for key in value):
        raise RecipeScoringConfigError(
            "run_config.weights may only contain grounding, answer_relevance, format_style, and abstention_behavior."
        )
    try:
        weights = {key: float(value.get(key, default)) for key, default in DEFAULT_WEIGHTS.items()}
    except (ValueError, TypeError, OverflowError) as exc:
        raise RecipeScoringConfigError("run_config.weights must contain finite nonnegative numbers.") from exc
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise RecipeScoringConfigError("run_config.weights must contain finite nonnegative numbers.")
    total = sum(weights.values())
    if total == 0:
        raise RecipeScoringConfigError("run_config.weights must sum to a positive value.")
    if not math.isfinite(total):
        # Preserve relative contributions even when finite weights overflow their sum.
        largest = max(weights.values())
        weights = {key: weight / largest for key, weight in weights.items()}
        total = math.fsum(weights.values())
    return {key: weight / total for key, weight in weights.items()}


def normalize_grounding_threshold(value: object) -> float:
    """Accept finite grounding thresholds from zero through one, inclusively."""
    if value is None:
        return DEFAULT_GROUNDING_THRESHOLD
    message = "run_config.grounding_threshold must be a finite number between 0 and 1."
    try:
        threshold = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise RecipeScoringConfigError(message) from exc
    if not 0 <= threshold <= 1:
        raise RecipeScoringConfigError(message)
    return threshold


def weighted_quality_score(weights: Mapping[str, float], metrics: Mapping[str, float]) -> float:
    """Compute the weighted mean of the four component scores."""
    return statistics.fmean((metrics[key] for key in weights), weights=weights.values())
