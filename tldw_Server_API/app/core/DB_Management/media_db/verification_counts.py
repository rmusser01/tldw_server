"""Durable, owner-scoped counts for verified RAG claims."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.Utils.claims_owner_identity import is_routable_claims_owner_id_text

VERIFICATION_COUNTS_DDL = """
CREATE TABLE IF NOT EXISTS claims_verification_counts (
    owner_user_id TEXT NOT NULL,
    bucket_sec BIGINT NOT NULL,
    checked_count BIGINT NOT NULL CHECK (checked_count > 0),
    unsupported_count BIGINT NOT NULL CHECK (unsupported_count BETWEEN 0 AND checked_count),
    PRIMARY KEY (owner_user_id, bucket_sec)
);
"""


def add_verification_counts(db: Any, owner: str, bucket: int, checked: int, unsupported: int) -> None:
    """Atomically add both counts to the owner's UTC second."""
    if not is_routable_claims_owner_id_text(owner):
        raise ValueError("Verification counts require a workspace owner")
    with db.transaction() as conn:
        db._execute_with_connection(
            conn,
            "INSERT INTO claims_verification_counts (owner_user_id, bucket_sec, checked_count, unsupported_count) "
            "VALUES (?, ?, ?, ?) ON CONFLICT (owner_user_id, bucket_sec) DO UPDATE SET "
            "checked_count = claims_verification_counts.checked_count + excluded.checked_count, "
            "unsupported_count = claims_verification_counts.unsupported_count + excluded.unsupported_count",
            (owner, bucket, checked, unsupported),
        )


def verification_ratios(
    db: Any, owner: str, window_sec: int, baseline_sec: int, *, end: int
) -> dict[str, float | None]:
    """Read two overlapping half-open windows from one database snapshot."""
    start = max(0, end - max(1, window_sec))
    baseline = max(0, end - max(1, baseline_sec))
    row = db.execute_query(
        "SELECT SUM(CASE WHEN bucket_sec >= ? THEN unsupported_count ELSE 0 END) AS window_unsupported, "
        "SUM(CASE WHEN bucket_sec >= ? THEN checked_count ELSE 0 END) AS window_checked, "
        "SUM(CASE WHEN bucket_sec >= ? THEN unsupported_count ELSE 0 END) AS baseline_unsupported, "
        "SUM(CASE WHEN bucket_sec >= ? THEN checked_count ELSE 0 END) AS baseline_checked "
        "FROM claims_verification_counts WHERE owner_user_id = ? AND bucket_sec >= ? AND bucket_sec < ?",
        (start, start, baseline, baseline, owner, min(start, baseline), end),
    ).fetchone()
    return {
        "window_ratio": float(row["window_unsupported"] / row["window_checked"]) if row["window_checked"] else None,
        "baseline_ratio": float(row["baseline_unsupported"] / row["baseline_checked"])
        if row["baseline_checked"]
        else None,
    }
