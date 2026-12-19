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


def reviewed_grading_mode(result: Mapping[str, Any]) -> str | None:
    """Read the grading contract carried by a reviewed case's execution result."""
    scores = result.get("scores")
    return scores.get("grading_mode") if isinstance(scores, Mapping) else None


class CaseScores:
    """Give each automatically evaluated case equal weight, including failed attempts."""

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
        """Apply the case's grading contract before the strategy's ordinary metric selection."""
        grading_mode = reviewed_grading_mode(result)
        if grading_mode == "human_review":
            return
        if grading_mode == "exact_response" and metric == "accuracy":
            metric = "aggregate_score"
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
        if value is None:
            self.fail(case_id, "invalid_score")
            return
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
        """Return the arithmetic mean over automatically evaluated cases."""
        return self.total / self.attempted if self.attempted else 0.0


def side_outcome(result: dict[str, Any], metric: str = "aggregate_score") -> dict[str, Any]:
    """Preserve scored zeroes and distinguish inference/evaluation failures from grades."""
    actual = result.get("actual") or {}
    run_id = result.get("id")
    program = result.get("program_eval") or {}
    program_mode = (program.get("metrics") or {}).get("mode")
    evaluated = result.get("success") or program_mode == "sandbox"
    reason = "case_failed"
    if actual.get("error") or actual.get("error_code"):
        code = actual.get("error_code")
        if code in PROVIDER_STREAM_ERROR_MESSAGES or code == "timeout":
            reason = code
    elif evaluated and program_mode != "heuristic":
        scores = result.get("scores") or {}
        # The Studio runner exposes accuracy for these graders as aggregate_score.
        value = scores.get("aggregate_score" if metric == "accuracy" else metric)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value):
            return {"outcome": "graded", "score": value, "reason": None, "run_id": run_id}
        reason = "invalid_score"
    return {"outcome": "failed", "score": None, "reason": reason, "run_id": run_id}


def held_out_report(snapshot: dict, sides: dict, candidate_id: int | None = None,
                    reason: str | None = None) -> dict:
    """Summarize complete pairs and recommend only from full, strictly improving evidence."""
    preview = snapshot["preview"]
    baseline_id = snapshot["prompt"]["id"]
    report = {key: preview[key] for key in ("protocol", "eligible_count", "target_metric", "model_config")}
    report.update(held_out_count=len(preview["held_out_ids"]), pairs=[], graded_pair_count=0, gained=0,
                  regressed=0, unchanged=0, incomplete=0, failed_side_count=0, not_run_side_count=0,
                  baseline_mean=None, candidate_mean=None, candidate_prompt_id=candidate_id,
                  recommended_prompt_id=baseline_id)
    baseline_scores, candidate_scores = [], []
    missing = {"outcome": "not_run", "score": None, "run_id": None, "reason": reason or "pending"}
    for case_id in preview["held_out_ids"]:
        key = str(case_id)
        pair = {"case_id": case_id, "grader": snapshot["graders"][key]}
        for name in ("baseline", "candidate"):
            side = sides.get(key, {}).get(name, missing)
            if side["outcome"] == "not_run" and reason:
                side = {**side, "reason": reason}
            pair[name] = side
            if side["outcome"] in ("failed", "not_run"):
                report[f"{side['outcome']}_side_count"] += 1
        report["pairs"].append(pair)
        if all(pair[name]["outcome"] == "graded" for name in ("baseline", "candidate")):
            left, right = pair["baseline"]["score"], pair["candidate"]["score"]
            baseline_scores.append(left)
            candidate_scores.append(right)
            report["graded_pair_count"] += 1
            report["gained" if right > left else "regressed" if right < left else "unchanged"] += 1
        else:
            report["incomplete"] += 1

    if not preview["ready"]:
        decision = "insufficient_groups"
    elif report["incomplete"] or not candidate_id:
        decision = reason or ("incomplete_evidence" if candidate_id else "no_usable_examples")
    else:
        report["baseline_mean"] = sum(baseline_scores) / len(baseline_scores)
        report["candidate_mean"] = sum(candidate_scores) / len(candidate_scores)
        # Fully scored checkpoints can still be cancelled or lose authorization.
        if reason is not None:
            decision = reason
        elif report["candidate_mean"] > report["baseline_mean"]:
            decision = "candidate_improved"
            report["recommended_prompt_id"] = candidate_id
        else:
            decision = "tie" if report["candidate_mean"] == report["baseline_mean"] else "candidate_regressed"
    report["decision_reason"] = decision
    return report


def matches_checkpointed_report(state: dict | None, report: dict, *, db: Any = None) -> bool:
    """Validate a redelivery's result from durable work when no new inference was needed."""
    if not state:
        return False
    if state.get("snapshot", {}).get("protocol") == "studio_ablation_v1":
        from .ablation_evidence import verified_report

        if db is None:
            return False
        try:
            reason = "source_changed" if report.get("decision_reason") == "source_changed" else None
            return report == verified_report(db, state, terminal=True, reason=reason)
        except (KeyError, TypeError, ValueError):
            return False
    if "candidate_id" not in state:
        return False
    candidate = state["candidate_id"]
    if candidate is None and not state.get("training_exhausted"):
        return False
    expected = held_out_report(
        state["snapshot"], state["sides"], candidate_id=candidate,
        reason="no_usable_demonstrations" if candidate is None else None,
    )
    if candidate is not None and expected["not_run_side_count"]:
        return False
    return report == expected
