"""Keep the historical Phase 3 register complete without freezing future ratchet changes."""

import csv
import hashlib
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("kind", "count", "digest"),
    [
        ("table", 343, "8e3aa8ba1e01d2fb1e09426c0883853e20a2f8898b576140d7a312671b5a83d5"),
        ("route", 130, "f41282e10b527f5b401076d61ec570c1375931e1339b82ca3d297e08921e6e5d"),
    ],
)
def test_phase3_register_covers_original_baseline(kind: str, count: int, digest: str) -> None:
    """Compare with sorted non-comment baseline lines from 410fc93a8e3."""
    root = Path(__file__).resolve().parents[3]
    with (root / "Docs" / "Operations" / f"phase3_{kind}_review.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = sorted(row[kind] for row in rows)
    assert len(set(names)) == len(rows) == count
    assert hashlib.sha256("\n".join(names).encode()).hexdigest() == digest
    for row in rows:
        assert all(row[field].strip() for field in ("disposition", "evidence", "control"))
