"""Scoring configuration shared by the RAG answer-quality recipe and its worker."""

import math
import statistics
import sys
from collections.abc import Mapping
from decimal import Context, Decimal, InvalidOperation

from tldw_Server_API.app.core.exceptions import RecipeScoringConfigError

DEFAULT_WEIGHTS = {
    "grounding": 0.4,
    "answer_relevance": 0.3,
    "format_style": 0.2,
    "abstention_behavior": 0.1,
}
DEFAULT_GROUNDING_THRESHOLD = 0.65


def _nonnegative_number(value: object, message: str) -> Decimal:
    """Validate the supplied number before binary64 rounding can hide an invalid bound."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise RecipeScoringConfigError(message)
    try:
        if isinstance(value, str) and "_" in value:
            # Decimal ignores misplaced underscores that the existing float syntax rejects.
            float(value)
        number = Decimal.from_float(value) if isinstance(value, float) else Decimal(value)
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise RecipeScoringConfigError(message) from exc
    if not number.is_finite() or number < 0:
        raise RecipeScoringConfigError(message)
    return number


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
    message = "run_config.weights must contain finite nonnegative numbers."
    exact = {key: _nonnegative_number(value.get(key, default), message) for key, default in DEFAULT_WEIGHTS.items()}
    largest = max(exact.values())
    if not largest:
        raise RecipeScoringConfigError("run_config.weights must sum to a positive value.")
    weights = {key: float(number) for key, number in exact.items()}
    try:
        total = math.fsum(weights.values())
    except OverflowError:
        total = math.inf
    if not math.isfinite(total) or any(number and weights[key] < sys.float_info.min for key, number in exact.items()):
        # Divide before converting when binary64 would lose the scale of the inputs.
        context = Context(prec=34)
        weights = {key: float(context.divide(number, largest)) for key, number in exact.items()}
        total = math.fsum(weights.values())
    return {key: weight / total for key, weight in weights.items()}


def normalize_grounding_threshold(value: object) -> float:
    """Accept finite grounding thresholds from zero through one, inclusively."""
    if value is None:
        return DEFAULT_GROUNDING_THRESHOLD
    message = "run_config.grounding_threshold must be a finite number between 0 and 1."
    threshold = _nonnegative_number(value, message)
    if threshold > 1:
        raise RecipeScoringConfigError(message)
    rounded = float(threshold)
    if threshold > 0 and rounded == 0:
        # Preserve the distinction between a positive gate and one that permits zero evidence.
        return math.ulp(0.0)
    return rounded


def weighted_quality_score(weights: Mapping[str, float], metrics: Mapping[str, float]) -> float:
    """Compute the weighted mean of the four component scores."""
    return statistics.fmean((metrics[key] for key in weights), weights=weights.values())
