"""Media ID selection for scheduled and manual Claims rebuilds."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

_ROW_ERRORS = (IndexError, KeyError, StopIteration, TypeError, ValueError, OverflowError)


def _coerce_claims_rebuild_media_ids(rows: list[Any]) -> list[int]:
    mids: list[int] = []
    for row in rows:
        try:
            mids.append(int(row["id"]))
            continue
        except _ROW_ERRORS:
            pass
        try:
            mids.append(int(row[0]))
            continue
        except _ROW_ERRORS:
            pass
        try:
            if isinstance(row, dict):
                mids.append(int(next(iter(row.values()))))
        except _ROW_ERRORS:
            continue
    return mids


def list_claims_rebuild_media_ids(
    query_db: Any,
    *,
    policy: str,
    limit: int | None = None,
    stale_days: int | None = None,
    compare_media_last_modified: bool = True,
    after_media_id: int | None = None,
) -> list[int]:
    """Select eligible active media in ID order, optionally continuing a sweep."""
    normalized_policy = str(policy or "missing").lower()
    sql = "SELECT id FROM Media m WHERE m.deleted = 0 AND m.is_trash = 0"
    params: list[int] = []
    if after_media_id is not None:
        sql += " AND m.id > ?"
        params.append(int(after_media_id))

    if normalized_policy == "stale":
        # Aggregate just this media's active claims via the Claims(media_id) index.
        sql += " AND (SELECT MAX(c.last_modified) IS NULL OR "
        if compare_media_last_modified:
            sql += "MAX(c.last_modified) < m.last_modified"
        else:
            if getattr(query_db, "backend_type", None) == BackendType.POSTGRESQL:
                sql += "MAX(c.last_modified)::timestamptz <= CURRENT_TIMESTAMP - (? * INTERVAL '1 day')"
            else:
                sql += "julianday('now') - julianday(MAX(c.last_modified)) >= ?"
            params.append(int(stale_days or 7))
        sql += " FROM Claims c WHERE c.media_id = m.id AND c.deleted = 0)"
    elif normalized_policy != "all":
        sql += " AND NOT EXISTS (SELECT 1 FROM Claims c WHERE c.media_id = m.id AND c.deleted = 0)"

    sql += " ORDER BY m.id"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))

    rows = query_db.execute_query(sql, tuple(params)) if params else query_db.execute_query(sql)
    return _coerce_claims_rebuild_media_ids(rows.fetchall())
