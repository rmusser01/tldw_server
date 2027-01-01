"""Keep follow-up scope and direct evidence reproducible across phases."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REGISTERS = ROOT / "Docs" / "Operations"


def _records(phase: int) -> list[dict[str, str]]:
    with (REGISTERS / f"phase{phase}_table_review.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_phase9_covers_every_open_entry():
    """Preserve all names, including unresolved callers and mixed-scope tables."""
    previous = {r["table"]: r for r in _records(8) if r["decision"] == "Follow-up"}
    current = _records(9)
    assert len(current) == len(previous) == 97
    assert {r["table"] for r in current} == set(previous)
    assert {r["table"] for r in current if r["level"] == "Priority"} == {
        k for k, row in previous.items() if row["level"] == "Targeted"
    }
    for row in current:
        assert row["family"] == previous[row["table"]]["family"]
        assert row["boundary"] and row["next_check"]
        assert row["decision"] in {"Changed", "Scoped", "Internal", "Follow-up"}
        if row["level"] == "Static":
            assert row["decision"] == "Follow-up"
        for writer in row["evidence"].split(" | "):
            file, location = writer.split(":")
            _, function = location.split()
            module = ROOT / "tldw_Server_API" / "app" / file
            assert f"def {function}(" in module.read_text(encoding="utf-8")
