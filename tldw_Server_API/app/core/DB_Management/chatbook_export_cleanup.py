"""Owner-scoped storage operations for retryable Chatbook archive cleanup."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .ChaChaNotes_DB import CharactersRAGDB


def expired_page(db: CharactersRAGDB, owner: str, cutoff: str, after: str, limit: int) -> Any:
    """Read one keyset page, including expired rows that still have a file reference."""
    return db.execute_query(
        "SELECT job_id, output_path FROM export_jobs "
        "WHERE user_id = ? AND expires_at < ? AND job_id > ? "
        "AND (status = 'completed' OR (status = 'expired' AND output_path <> '')) "
        "ORDER BY job_id LIMIT ?",
        (owner, cutoff, after, limit),
        read_only=True,
    )


def expire_export(db: CharactersRAGDB, owner: str, cutoff: str, job_id: str, path: str | None) -> bool:
    """Retire the observed download before unlink, retaining its path through interruptions."""
    with db.transaction():
        cursor = db.execute_query(
            "UPDATE export_jobs SET status = ?, download_url = NULL "
            "WHERE job_id = ? AND user_id = ? AND expires_at < ? AND status IN ('completed', 'expired') "
            "AND COALESCE(output_path, '') = ?",
            ("expired", job_id, owner, cutoff, path or ""),
            commit=False,
            log_params=False,
        )
        return bool(cursor.rowcount == 1)


def has_live_reference(db: CharactersRAGDB, owner: str, path: str) -> bool:
    """Older exports could reuse an archive filename still published by another job."""
    cursor = db.execute_query(
        "SELECT 1 FROM export_jobs WHERE user_id = ? AND output_path = ? "
        "AND status IN ('pending', 'in_progress', 'completed') LIMIT 1",
        (owner, path),
        read_only=True,
        log_params=False,
    )
    return cursor.fetchone() is not None


def finish_cleanup(db: CharactersRAGDB, owner: str, job_id: str, path: str) -> None:
    """Release only this expired job's observed file reference."""
    with db.transaction():
        db.execute_query(
            "UPDATE export_jobs SET output_path = NULL "
            "WHERE user_id = ? AND job_id = ? AND status = 'expired' AND output_path = ?",
            (owner, job_id, path),
            commit=False,
            log_params=False,
        )
