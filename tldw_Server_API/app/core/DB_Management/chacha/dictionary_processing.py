"""Owner-scoped ChaCha reads and cooldown claims for live dictionary processing."""

from datetime import datetime, timedelta, timezone
from typing import Any


def normalize_entry_order(conn: Any) -> None:
    """Repair only out-of-order legacy SQLite rows during catalog setup."""
    repairs = conn.execute(
        """
        SELECT id, position FROM (
            SELECT id, sort_order, ROW_NUMBER() OVER (
                PARTITION BY dictionary_id ORDER BY COALESCE(sort_order, id), id
            ) AS position FROM dictionary_entries
        ) WHERE sort_order IS NOT position
        """
    ).fetchall()
    if repairs:
        conn.executemany(
            "UPDATE dictionary_entries SET sort_order = ? WHERE id = ?",
            [(row["position"], row["id"]) for row in repairs],
        )


def load_catalog(conn: Any) -> dict[int, dict[str, Any]]:
    """Keep inactive roots distinguishable from missing roots for ordered requests."""
    rows = conn.execute(
        """
        SELECT id, is_active, included_dictionary_ids, default_token_budget
        FROM chat_dictionaries WHERE deleted = ?
        ORDER BY LOWER(name), id
        """,
        (False,),
    ).fetchall()
    return {row["id"]: dict(row) for row in rows}


def load_entries(conn: Any, dictionary_ids: list[int], group: str | None) -> dict[int, list[dict[str, Any]]]:
    """Read each eligible dictionary once with room for legacy SQLite bind limits."""
    entries: dict[int, list[dict[str, Any]]] = {}
    for start in range(0, len(dictionary_ids), 500):
        batch = dictionary_ids[start : start + 500]
        placeholders = ", ".join("?" for _ in batch)
        query = (
            "SELECT e.* FROM dictionary_entries e "  # nosec B608 - placeholders only
            "JOIN chat_dictionaries d ON e.dictionary_id = d.id "
            "WHERE d.deleted = ? AND d.is_active = ? AND e.enabled = ? "
            f"AND e.dictionary_id IN ({placeholders})"
        )
        params: list[Any] = [False, True, True, *batch]
        if group:
            query += " AND e.group_name = ?"
            params.append(group)
        query += " ORDER BY e.dictionary_id, COALESCE(e.sort_order, e.id), e.id"
        for row in conn.execute(query, tuple(params)).fetchall():
            entries.setdefault(row["dictionary_id"], []).append(dict(row))
    return entries


def claim_cooldown(conn: Any, entry_id: int, count: int, now: datetime, seconds: int) -> bool:
    """Accept a live replacement only if the previous trigger has expired.

    Both backends store UTC without a timezone. Bind the same sortable format as
    SQLite CURRENT_TIMESTAMP with extra precision for subsecond boundaries.
    """
    now_utc = now.astimezone(timezone.utc) if now.tzinfo is not None else now
    try:
        cutoff = now_utc - timedelta(seconds=seconds)
    except OverflowError:
        cutoff = datetime.min
    cursor = conn.execute(
        """
        UPDATE dictionary_entries
        SET last_used_at = ?, usage_count = COALESCE(usage_count, 0) + ?
        WHERE id = ? AND enabled = ?
          AND (last_used_at IS NULL OR last_used_at <= ?)
        """,
        (
            now_utc.replace(tzinfo=None).isoformat(" ", timespec="microseconds"),
            count,
            entry_id,
            True,
            cutoff.replace(tzinfo=None).isoformat(" ", timespec="microseconds"),
        ),
    )
    return bool(cursor.rowcount == 1)
