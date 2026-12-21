"""Keep the Phase 10 register in sync with the Phase 9 follow-up list."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _records(phase: int) -> list[dict[str, str]]:
    """Load one review register."""
    path = ROOT / "Docs" / "Operations" / f"phase{phase}_table_review.csv"
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_phase10_accounts_for_all_open_entries() -> None:
    """Preserve pending checks and point to real writers and caller modules."""
    previous = {r["table"]: r["family"] for r in _records(9) if r["decision"] == "Follow-up"}
    current = _records(10)
    assert len(current) == len(previous) == 55
    assert {r["table"]: r["family"] for r in current} == previous
    app = ROOT / "tldw_Server_API" / "app"
    for row in current:
        assert row["boundary"] and row["next_check"]
        assert row["decision"] in {"Changed", "Scoped", "Internal", "Follow-up"}
        assert row["level"] in {"Priority", "Targeted"}
        assert (app / row["caller"]).is_file()
        for writer in row["evidence"].split(" | "):
            file, location = writer.split(":")
            _, function = location.split()
            assert f"def {function}(" in (app / file).read_text(encoding="utf-8")
