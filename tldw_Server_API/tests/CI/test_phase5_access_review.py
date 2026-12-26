"""Keep the Phase 5 inventory aligned with the Phase 4 handoff."""

import csv
from collections import Counter
from pathlib import Path


def test_phase5_register() -> None:
    """Check each remaining name and its evidence, independent of future RLS baselines."""
    root = Path(__file__).resolve().parents[3]
    docs = root / "Docs" / "Operations"
    with (docs / "phase4_table_review.csv").open(encoding="utf-8") as source:
        expected = {
            row["table"]: row["phase3"]
            for row in csv.DictReader(source)
            if row["decision"] in {"Follow-up", "SQLite review"}
        }
    with (docs / "phase5_table_review.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == len(expected) == 252
    assert {row["table"]: row["family"] for row in rows} == expected
    assert sum(row["family"] == "SQLite source" for row in rows) == 57
    assert all(row["finding"] and row["evidence"] and row["next_check"] for row in rows)
    assert Counter(row["decision"] for row in rows)["Changed"] == 6
    for row in rows:
        for example in row["evidence"].split(" | "):
            assert (root / "tldw_Server_API" / "app" / example.split(":")[0]).is_file(), example
