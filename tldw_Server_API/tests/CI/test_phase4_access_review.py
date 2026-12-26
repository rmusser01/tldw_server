"""Check that the Phase 4 handoff accounts for every Phase 3 review entry."""

import csv
from pathlib import Path


def test_phase4_review_completeness() -> None:
    """Preserve the original review population, including SQLite declarations."""
    docs = Path(__file__).resolve().parents[3] / "Docs" / "Operations"
    with (docs / "phase3_table_review.csv").open(encoding="utf-8") as file:
        expected = {
            row["table"]: row["disposition"]
            for row in csv.DictReader(file)
            if row["disposition"] not in {"Fixed", "Migration", "Service lease", "Existing policy"}
        }
    with (docs / "phase4_table_review.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(expected) == 217 + 58
    assert {row["table"]: row["phase3"] for row in rows} == expected
    assert sum(row["phase3"] == "SQLite source" for row in rows) == 58
    assert all(row["decision"] and row["boundary"] and row["declaration"] for row in rows)
    assert sum(row["decision"] == "Forced RLS" for row in rows) == 15
    assert sum(row["decision"] == "Owner check" for row in rows) == 8
