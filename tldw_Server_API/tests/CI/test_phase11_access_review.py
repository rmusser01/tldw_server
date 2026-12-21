"""Keep the final Watchlist review and deployment check tied to the original inventory."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _records(phase: int) -> list[dict[str, str]]:
    """Read one committed register."""
    path = ROOT / "Docs" / "Operations" / f"phase{phase}_table_review.csv"
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_phase11_covers_only_remaining_entry() -> None:
    """A repository result must retain the separate operational check."""
    remaining = [r for r in _records(10) if r["decision"] == "Follow-up"]
    current = _records(11)
    assert len(remaining) == len(current) == 1
    row = current[0]
    assert row["table"] == remaining[0]["table"] == "watchlist_content_alerts"
    assert row["family"] == remaining[0]["family"]
    assert row["decision"] == "Changed"
    assert row["boundary"] and row["next_check"]
    app = ROOT / "tldw_Server_API" / "app"
    assert (app / row["caller"]).is_file()
    for writer in row["evidence"].split(" | "):
        module, location = writer.split(":")
        _, function = location.split()
        assert f"def {function}(" in (app / module).read_text(encoding="utf-8")
