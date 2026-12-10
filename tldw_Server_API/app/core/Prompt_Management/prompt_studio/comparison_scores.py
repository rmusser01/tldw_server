"""Scoring of a fixed set of Prompt Studio optimizer cases."""

from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from math import isfinite
from typing import Any, ParamSpec

from tldw_Server_API.app.core.LLM_Calls.provider_results import PROVIDER_STREAM_ERROR_MESSAGES

P = ParamSpec("P")
Failure = dict[str, str | int]

# Nested MCTS refinement and concurrent optimization runs each own their diagnostics.
_active_failures: ContextVar[list[Failure] | None] = ContextVar("optimizer_case_failures", default=None)


@contextmanager
def collect_evaluation_failures(*, trial: int | None = None) -> Iterator[list[Failure]]:
    """Collect failed cases in this comparison and propagate them to the containing run."""
    parent = _active_failures.get()
    failures: list[Failure] = []
    token = _active_failures.set(failures)
    try:
        yield failures
    finally:
        _active_failures.reset(token)
        if trial is not None:
            for failure in failures:
                failure["trial"] = trial
        if parent is not None:
            parent.extend(failures)


def report_evaluation_failures(
    optimize: Callable[P, Awaitable[dict[str, Any]]],
) -> Callable[P, Awaitable[dict[str, Any]]]:
    """Include case diagnostics in the optimizer's returned and durable final metrics."""

    @wraps(optimize)
    async def wrapped(*args: P.args, **kwargs: P.kwargs) -> dict[str, Any]:
        with collect_evaluation_failures() as failures:
            result = await optimize(*args, **kwargs)
        if failures:
            result.setdefault("final_metrics", {})["evaluation_failures"] = failures
        return result

    return wrapped


class CaseScores:
    """Give each selected test case equal weight, including failed or unscored cases."""

    def __init__(self, prompt_id: int) -> None:
        self.prompt_id = prompt_id
        self.attempted = 0
        self.validated = 0
        self.total = 0.0

    def fail(self, case_id: int, reason: str) -> None:
        """Count this case as zero and retain a bounded reason for the current run."""
        self.attempted += 1
        failures = _active_failures.get()
        if failures is not None:
            failures.append({"prompt_id": self.prompt_id, "test_case_id": case_id, "reason": reason})

    def add(
        self, case_id: int, result: dict[str, Any], metric: str = "aggregate_score", *, fallback: bool = False
    ) -> None:
        """Preserve each strategy's metric selection and count every attempted case."""
        scores = result.get("scores")
        if not result.get("success"):
            actual = result.get("actual")
            code = actual.get("error_code") if isinstance(actual, Mapping) else None
            # Only public, normalized provider codes may be included in durable results.
            reason = code if isinstance(code, str) and code in PROVIDER_STREAM_ERROR_MESSAGES else "case_failed"
            self.fail(case_id, reason)
            return
        value = scores.get(metric) if isinstance(scores, Mapping) else None
        if value is None and fallback and isinstance(scores, Mapping):
            value = scores.get("aggregate_score")
        elif isinstance(scores, Mapping) and metric not in scores and "aggregate_score" in scores:
            # MIPRO historically gives successful aggregate-only runs zero for an absent named metric.
            value = 0.0
        try:
            score = float(value)
        except (TypeError, ValueError, OverflowError):
            self.fail(case_id, "invalid_score")
            return
        if not isfinite(score):
            self.fail(case_id, "invalid_score")
            return
        self.total += score
        self.attempted += 1
        self.validated += 1

    @property
    def mean(self) -> float:
        """Return the arithmetic mean over the original selected cases."""
        return self.total / self.attempted if self.attempted else 0.0
