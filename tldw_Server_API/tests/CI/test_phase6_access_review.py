"""Reconcile the Phase 6 register with its immutable Phase 5 input."""

import csv
from pathlib import Path

OPERATIONS = Path(__file__).resolve().parents[3] / "Docs" / "Operations"


def _rows(phase: int) -> list[dict[str, str]]:
    with (OPERATIONS / f"phase{phase}_table_review.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_review_register_covers_every_remaining_table_once():
    completed = {"Changed", "Tested", "Parent check", "Privileged"}
    previous = {row["table"]: row for row in _rows(5) if row["decision"] not in completed}
    review = _rows(6)
    assert len(previous) == len(review) == 230
    assert {row["table"] for row in review} == set(previous)
    priority = {name for name, row in previous.items() if row["decision"] == "Caller review"}
    assert len(priority) == 30
    assert {row["table"] for row in review if row["level"] == "Caller review"} == priority
    for row in review:
        assert row["family"] == previous[row["table"]]["family"]
        assert 0 <= int(row["writes_without_literal_filter"]) <= int(row["sql_sites"])
        assert row["decision"] and row["evidence"] and row["boundary"] and row["next_check"]
        if row["table"] in priority:
            assert row["decision"] in {"Changed", "Tested", "Parent check", "Privileged", "Scoped"}
        else:
            assert row["level"] == "Static"
