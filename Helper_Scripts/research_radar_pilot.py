"""Measure the Research Radar pilot locally from aggregate counts. Never authorizes release."""

from __future__ import annotations

import argparse
import csv
import json
from decimal import Decimal, DecimalException
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from Helper_Scripts.research_radar_worksheet import Enrollment, reconcile

Count = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(gt=0)]


class Pilot(BaseModel):
    """One pilot window. Include every incident count, even when zero."""

    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)

    kind: Literal["simulated", "measured"]
    observed_days: Positive
    disciplines: Positive
    eligible: Count
    provider_misses: Count
    pipeline_misses: Count
    judged_lists: Count
    relevant: Count
    smaller_lists: Count
    incomplete_lists: Count
    missing_judgments: Count
    delivered: Count
    repeated: Count
    audited: Count
    unsupported: Count
    fixture_failures: Count
    missing_evidence: Count
    disclosures: Count
    lost_work: Count
    duplicate_sends: Count
    unexplained_omissions: Count
    unapproved_spend: Count


def _metric(numerator: int, denominator: int, *, percent: int, minimum: bool) -> dict[str, int | bool | None]:
    """Compare integers exactly, preserving an unknown result for empty samples."""
    if not 0 <= numerator <= denominator:
        raise ValueError("Inconsistent counts")
    at_least = 100 * numerator >= percent * denominator
    return {
        "numerator": numerator,
        "denominator": denominator,
        "met": (at_least if minimum else not at_least) if denominator else None,
    }


def assess(data: dict[str, Any]) -> dict[str, Any]:
    """Keep data limitations and stop conditions independent of the four proposed targets."""
    p = Pilot.model_validate(data)
    if p.judged_lists + p.incomplete_lists + p.smaller_lists < p.observed_days:
        raise ValueError("Missing daily lists")
    if not p.incomplete_lists <= p.missing_judgments <= 10 * p.incomplete_lists:
        raise ValueError("Inconsistent missing judgments")

    limitations = []
    if p.kind == "simulated":
        limitations.append("simulated")
    if p.observed_days < 30:
        limitations.append("short_pilot")
    if p.disciplines < 2:
        limitations.append("single_discipline")
    if p.audited < 100:
        limitations.append("small_audit")

    discovered = p.eligible - p.provider_misses - p.pipeline_misses
    counts = p.model_dump()
    incidents = (
        "fixture_failures",
        "missing_evidence",
        "disclosures",
        "lost_work",
        "duplicate_sends",
        "unexplained_omissions",
        "unapproved_spend",
    )
    return {
        "counts": counts,
        "limitations": limitations,
        "incidents": {key: counts[key] for key in incidents if counts[key]},
        "metrics": {
            "recall": _metric(discovered, p.eligible, percent=85, minimum=True),
            "precision_at_ten": _metric(p.relevant, 10 * p.judged_lists, percent=70, minimum=True),
            "repeat_rate": _metric(p.repeated, p.delivered, percent=1, minimum=False),
            "unsupported_rate": _metric(p.unsupported, p.audited, percent=5, minimum=False),
        },
    }


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Refuse duplicate incident keys before JSON parsing can overwrite a previous count."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate field")
    return result


def main(argv: list[str] | None = None) -> None:
    """Print aggregate JSON without logging any rejected input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args(argv)
    try:
        report = assess(json.loads(args.bundle.read_text(encoding="utf-8"), object_pairs_hook=_unique_object))
        folder = args.bundle.parent
        record = folder / "enrollment.json"
        if report["counts"]["kind"] == "measured":
            report["worksheet"] = "unchecked"
            if record.exists() or (folder / "daily.csv").exists() or folder.name == ".research-radar-pilot":
                data = json.loads(
                    record.read_text(encoding="utf-8"), object_pairs_hook=_unique_object, parse_float=Decimal
                )
                reconcile(folder, Enrollment.model_validate(data), report["counts"])
                report["worksheet"] = "reconciled"
    except (ValueError, OSError, RecursionError, csv.Error, DecimalException, OverflowError):
        parser.error("Invalid Radar counts or worksheet. Check approval, local dates, costs and daily totals.")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
