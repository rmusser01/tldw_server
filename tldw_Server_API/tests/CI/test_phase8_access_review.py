"""Keep priority reviews and insert-only evidence distinct in the Phase 8 register."""

import csv
from pathlib import Path

REGISTERS = Path(__file__).resolve().parents[3] / "Docs" / "Operations"


def _records(phase: int) -> list[dict[str, str]]:
    with (REGISTERS / f"phase{phase}_table_review.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_phase8_accounts_for_every_remaining_entry():
    previous = {row["table"]: row for row in _records(7) if row["decision"] in {"Static", "Follow-up"}}
    current = _records(8)
    assert len(current) == len(previous) == 132
    assert {row["table"] for row in current} == set(previous)
    assert {row["table"] for row in current if row["level"] == "Priority"} == {
        name for name, row in previous.items() if row["decision"] == "Follow-up"
    }
    assert {row["table"] for row in current if row["decision"] == "Changed"} == {
        "api_keys",
        "users",
        "sessions",
        "tasks",
        "prototype_workspaces",
        "vn_play_scene_state",
    }
    assert sum(int(row["inserts"]) for row in current) == 202
    assert sum(row["decision"] == "Follow-up" for row in current) == 97
    for row in current:
        assert row["family"] == previous[row["table"]]["family"]
        assert row["boundary"] and row["evidence"] and row["next_check"]
        assert row["decision"] in {"Changed", "Scoped", "Internal", "Follow-up"}
        if int(row["inserts"]):
            assert row["operations"] and row["insert_evidence"]
            assert len(row["insert_evidence"].split(" | ")) == int(row["inserts"])
        if row["level"] == "Static":
            assert row["decision"] == "Follow-up"
