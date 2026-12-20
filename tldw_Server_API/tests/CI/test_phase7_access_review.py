"""Check Phase 7 coverage and its distinction between writes and static evidence."""

import csv
from pathlib import Path

REGISTERS = Path(__file__).resolve().parents[3] / "Docs" / "Operations"


def _records(phase: int) -> list[dict[str, str]]:
    with (REGISTERS / f"phase{phase}_table_review.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_every_remaining_entry_has_a_disposition():
    previous = {row["table"]: row for row in _records(6) if row["level"] == "Static"}
    current = _records(7)
    assert len(current) == len(previous) == 200
    assert {row["table"] for row in current} == set(previous)
    writes = {name for name, row in previous.items() if row["decision"] == "Write review"}
    assert len(writes) == 73
    assert {row["table"] for row in current if row["level"] == "Write review"} == writes
    for row in current:
        name = row["table"]
        assert row["family"] == previous[name]["family"]
        assert row["evidence"] and row["decision"] and row["boundary"] and row["next_check"]
        assert row["write_candidates"] == previous[name]["writes_without_literal_filter"]
        if name in writes:
            assert row["operations"] and row["decision"] != "Static"
        else:
            assert row["level"] == "Static" and row["decision"] == "Static"
