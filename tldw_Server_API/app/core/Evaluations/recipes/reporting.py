"""Reporting models for recipe evaluations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from tldw_Server_API.app.core.Evaluations.evaluation_recipe_schemas import (
    ConfidenceSummary,
    RecommendationSlot,
    RecipeRunRecord,
)


class RecipeRunReport(BaseModel):
    """A lightweight report payload for a recipe run."""

    run: RecipeRunRecord
    confidence_summary: ConfidenceSummary | None = None
    recommendation_slots: dict[str, RecommendationSlot] = Field(default_factory=dict)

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
                comparison = sample.get("reference_comparison") or {}
                failed = not (
                    isinstance(comparison, dict) and comparison.get("status") != "error" and comparison.get("metrics")
                )
            else:
                # Older summary workers stored a supplied reference without passing it to the judge.
                failed = sample.get("judgment_status") == "error" or (
                    sample.get("reference_summary") and "judgment_status" not in sample
                )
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
