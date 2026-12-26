"""Package-owned claims search helper."""

from __future__ import annotations

import sqlite3
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.fts_translator import (
    FTSQueryTranslator,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.noncritical import (
    MEDIA_NONCRITICAL_EXCEPTIONS,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.claims_visibility import claim_visibility
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope


_MEDIA_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = MEDIA_NONCRITICAL_EXCEPTIONS


def _count_from_row(row: Any) -> int:
    if row is None:
        return 0
    try:
        value = row["total"]
    except (KeyError, TypeError, IndexError):
        value = row[0]
    return int(value if value is not None else 0)


def search_claims(
    self,
    query: str,
    *,
    limit: int = 20,
    offset: int = 0,
    fallback_to_like: bool = True,
    owner_user_id: int | None = None,
    include_total: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], int]:
    """Search claims using the configured backend."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return ([], 0) if include_total else []

    try:
        limit = max(1, int(limit))
    except (TypeError, ValueError):
        limit = 20
    try:
        offset = max(0, int(offset))
    except (TypeError, ValueError):
        offset = 0

    results: list[dict[str, Any]] = []
    total_matches = 0
    visible, params = claim_visibility(get_scope(), owner_user_id=owner_user_id)

    try:
        try:
            with self.read_transaction() as conn:
                if self.backend_type == BackendType.SQLITE:
                    sql = (
                        "SELECT c.id, c.media_id, c.chunk_index, c.claim_text, c.claim_cluster_id, "  # nosec B608
                        "       bm25(claims_fts) AS relevance_score "
                        "FROM claims_fts JOIN Claims c ON claims_fts.rowid = c.id "
                        "JOIN Media m ON c.media_id = m.id "
                        f"WHERE claims_fts MATCH ? AND {visible} "
                        "ORDER BY relevance_score ASC LIMIT ? OFFSET ?"
                    )
                    count_sql = (
                        "SELECT COUNT(*) AS total "  # nosec B608
                        "FROM claims_fts JOIN Claims c ON claims_fts.rowid = c.id "
                        "JOIN Media m ON c.media_id = m.id "
                        f"WHERE claims_fts MATCH ? AND {visible}"
                    )
                    if include_total:
                        total_matches = _count_from_row(
                            self._fetchone_with_connection(conn, count_sql, (cleaned_query, *params))
                        )
                    rows = self._fetchall_with_connection(conn, sql, (cleaned_query, *params, limit, offset))
                    results.extend(dict(row) for row in rows)
                elif self.backend_type == BackendType.POSTGRESQL:
                    tsquery = FTSQueryTranslator.normalize_query(cleaned_query, "postgresql")
                    if tsquery:
                        sql = (
                            "SELECT c.id, c.media_id, c.chunk_index, c.claim_text, c.claim_cluster_id, "  # nosec B608
                            "       ts_rank(c.claims_fts_tsv, to_tsquery('english', ?)) AS relevance_score "
                            "FROM claims c JOIN media m ON c.media_id = m.id "
                            f"WHERE c.claims_fts_tsv @@ to_tsquery('english', ?) AND {visible} "
                            "ORDER BY relevance_score DESC LIMIT ? OFFSET ?"
                        )
                        count_sql = (
                            "SELECT COUNT(*) AS total "  # nosec B608
                            "FROM claims c JOIN media m ON c.media_id = m.id "
                            f"WHERE c.claims_fts_tsv @@ to_tsquery('english', ?) AND {visible}"
                        )
                        if include_total:
                            total_matches = _count_from_row(
                                self._fetchone_with_connection(conn, count_sql, (tsquery, *params))
                            )
                        rows = self._fetchall_with_connection(conn, sql, (tsquery, tsquery, *params, limit, offset))
                        results.extend(dict(row) for row in rows)
                else:
                    raise NotImplementedError(
                        f"Claims search not implemented for backend {self.backend_type}"
                    )
        except sqlite3.DatabaseError as exc:
            if not fallback_to_like:
                raise
            # The index is missing or damaged, or the query is not valid FTS5 syntax. A damaged index can
            # also fail the end of the transaction, so the text match below needs a transaction of its own.
            logger.warning(
                "Claims index search failed, matching text instead (error_type={}). "
                "If valid queries keep failing, try rebuilding the index with POST /api/v1/claims/rebuild_fts.",
                type(exc).__name__,
            )
            results, total_matches = [], 0

        has_fts_matches = total_matches > 0 if include_total else bool(results)
        if fallback_to_like and not has_fts_matches:
            like_pattern = f"%{cleaned_query}%"
            operator = "ILIKE" if self.backend_type == BackendType.POSTGRESQL else "LIKE"
            source = (
                "FROM Claims c JOIN Media m ON m.id = c.media_id "
                f"WHERE c.claim_text {operator} ? AND {visible}"
            )
            like_sql = (
                f"SELECT c.id, c.media_id, c.chunk_index, c.claim_text, c.claim_cluster_id {source} "  # nosec B608
                "ORDER BY c.id LIMIT ? OFFSET ?"
            )
            like_count_sql = f"SELECT COUNT(*) AS total {source}"  # nosec B608
            with self.read_transaction() as conn:
                if include_total:
                    total_matches = _count_from_row(
                        self._fetchone_with_connection(conn, like_count_sql, (like_pattern, *params))
                    )
                fallback_rows = self._fetchall_with_connection(
                    conn,
                    like_sql,
                    (like_pattern, *params, limit, offset),
                )
                for row in fallback_rows:
                    row_dict = dict(row)
                    row_dict.setdefault("relevance_score", 0.0)
                    results.append(row_dict)
    except _MEDIA_NONCRITICAL_EXCEPTIONS as exc:
        logger.exception("Failed to search claims: {}", exc)
        return ([], 0) if include_total else []

    return (results, total_matches) if include_total else results
