"""Dependency-free configuration leaves shared by evaluations writers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

EvaluationLimitField = Literal[
    "evaluations_per_minute",
    "batch_evaluations_per_minute",
    "evaluations_per_day",
    "total_tokens_per_day",
    "burst_size",
]

_LIMIT_FIELDS = frozenset(
    {
        "evaluations_per_minute",
        "batch_evaluations_per_minute",
        "evaluations_per_day",
        "total_tokens_per_day",
        "burst_size",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationLimitChange:
    """One validated state-setting change, ordered by the containing effect."""

    field: EvaluationLimitField
    value: int = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.field) is not str or self.field not in _LIMIT_FIELDS:
            raise ValueError("Invalid evaluation limit field")
        if type(self.value) is not int or self.value < 0:
            raise ValueError("Invalid evaluation limit value")
