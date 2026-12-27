"""Reporting models for recipe evaluations."""

from __future__ import annotations

import math
from collections.abc import Mapping
from statistics import mean
from typing import Any

from pydantic import BaseModel, Field

from tldw_Server_API.app.core.Evaluations.evaluation_recipe_schemas import (
    ConfidenceSummary,
    RecipeRunRecord,
    RecommendationSlot,
)
from tldw_Server_API.app.core.Evaluations.scoring import geval_scale_max, normalize_geval_metric


class RecipeRunReport(BaseModel):
    """A lightweight report payload for a recipe run."""

    run: RecipeRunRecord
    confidence_summary: ConfidenceSummary | None = None
    recommendation_slots: dict[str, RecommendationSlot] = Field(default_factory=dict)


def reference_judgment_score(comparison: object) -> float | None:
    """Average the available G-Eval dimensions on their individual scales."""
    if not isinstance(comparison, Mapping) or comparison.get("status") == "error":
        return None
    metrics = comparison.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    scores = []
    for name in ("consistency", "relevance", "coherence", "fluency"):
        raw = metrics.get(name)
        if isinstance(raw, bool) or raw is None:
            continue
        try:
            numeric = float(raw)
        except (OverflowError, TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            scores.append(normalize_geval_metric(name, numeric))
    return mean(scores) if scores else None


def _summary_judgment_unavailable(sample: dict[str, Any]) -> bool:
    """Read explicit outcomes and the raw-score format persisted by older workers."""
    if "judgment_status" in sample:
        return bool(sample["judgment_status"] == "error")
    # Earlier workers saved a supplied reference without comparing against it.
    if sample.get("reference_summary"):
        return True
    assessment = sample.get("assessment")
    if isinstance(assessment, str) and (
        assessment == "Provider evaluation failed." or assessment.startswith("Validation error:")
    ):
        return True
    if not {"summary", "reference_summary", "average_score"}.issubset(sample):
        return False
    # A worker stored raw 1-based scores. Zero indicated a failed parse, and fixture fluency exceeded its rubric.
    metrics = sample.get("metrics")
    if not isinstance(metrics, dict):
        return True
    for metric in ("coherence", "consistency", "relevance", "fluency"):
        score = metrics.get(metric)
        if not isinstance(score, (int, float)) or not 1 <= score <= geval_scale_max(metric):
            return True
    return False


def candidates_with_judgments(
    candidates: list[dict[str, Any]], *, reference_comparison: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """A candidate can be compared only when all its required judgments are available."""
    eligible = []
    unavailable = {}
    for candidate_index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            continue
        samples = candidate.get("sample_results") or candidate.get("results") or []
        missing = []
        for index, sample in enumerate(samples):
            if not isinstance(sample, dict):
                missing.append(str(index))
                continue
            if reference_comparison:
                failed = reference_judgment_score(sample.get("reference_comparison")) is None
            else:
                failed = _summary_judgment_unavailable(sample)
            if failed:
                missing.append(str(sample.get("sample_id", index)))
        if missing or (reference_comparison and not samples):
            name = candidate.get("candidate_id") or candidate.get("candidate_run_id") or candidate.get("model")
            if name is None:
                name = f"candidate-{candidate_index + 1}"
            unavailable[str(name)] = missing
        else:
            eligible.append(candidate)
    return eligible, unavailable


def record_unavailable_judgments(
    unavailable: dict[str, list[str]], confidence: ConfidenceSummary, slots: dict[str, RecommendationSlot],
) -> None:
    """Explain missing observations and withhold confidence when no judged candidate remains."""
    if not unavailable:
        return
    note = "Candidates with missing judgments were excluded from recommendations."
    confidence.notes = " ".join(filter(None, (confidence.notes, note)))
    if confidence.sample_count == 0 and all(slot.candidate_run_id is None for slot in slots.values()):
        confidence.confidence = 0
        for slot in slots.values():
            slot.reason_code = "judge_unavailable"
            slot.explanation = "Required judgments were unavailable for every candidate."
            slot.confidence = 0
