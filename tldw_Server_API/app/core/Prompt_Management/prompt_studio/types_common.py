"""
types_common.py

Shared type definitions for Prompt Studio to avoid circular imports.
"""

from enum import Enum


class UnsupportedMetricError(ValueError):
    """The selected metric is unknown or unavailable for the requested evaluation."""

    def __init__(self) -> None:
        super().__init__("unsupported_metric: the requested metric is unavailable for these test cases")


class MetricType(str, Enum):
    """Types of metrics for evaluation in Prompt Studio."""

    ACCURACY = "accuracy"
    AGGREGATE_SCORE = "aggregate_score"
    REWARD = "reward"
    F1_SCORE = "f1_score"
    PRECISION = "precision"
    RECALL = "recall"
    EXACT_MATCH = "exact_match"
    SIMILARITY = "similarity"

    @classmethod
    def from_config(cls, value: object) -> "MetricType":
        """Reject unknown metric names without exposing user-provided configuration."""
        try:
            return cls(value)
        except ValueError:
            raise UnsupportedMetricError() from None
