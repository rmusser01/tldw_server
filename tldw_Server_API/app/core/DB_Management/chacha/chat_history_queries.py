"""Owner-scoped Chat evidence queries using a caller-owned query executor.

The executor retains its adapter or path fallback, error policy, and connection
lifecycle. These helpers own only query construction and row selection.
"""

import sqlite3
from collections.abc import Callable
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

QueryExecutor = Callable[[str, tuple[Any, ...]], list[dict[str, Any]]]

_CHAT_EVIDENCE_COLUMNS = """
            m.id,
            m.conversation_id,
            m.content,
            m.sender,
            m.timestamp,
            conv.character_id,
            conv.source AS conversation_source,
            conv.title AS conversation_title,
            cc.name AS character_name
"""


def _search_chat_history_fts(
    execute_query: QueryExecutor,
    query: str,
    owner_clause: str,
    owner_params: tuple[Any, ...],
    limit: int,
    *,
    is_postgres: bool,
) -> list[dict[str, Any]]:
    """FTS-indexed chat evidence search (was a leading-wildcard LIKE over all content)."""
    if is_postgres:
        from tldw_Server_API.app.core.DB_Management.backends.fts_translator import (
            FTSQueryTranslator,
        )

        tsquery = FTSQueryTranslator.normalize_query(query, "postgresql")
        if not tsquery:
            return []
        sql = f"""
            SELECT
                {_CHAT_EVIDENCE_COLUMNS.strip()}
            FROM messages m
            JOIN conversations conv ON m.conversation_id = conv.id
            LEFT JOIN character_cards cc ON conv.character_id = cc.id
            WHERE m.deleted = FALSE
              AND conv.deleted = FALSE
              {owner_clause}
              AND m.messages_fts_tsv @@ to_tsquery('english', ?)
              AND COALESCE(conv.source, '') != ?
            ORDER BY m.timestamp DESC
            LIMIT ?
        """  # nosec B608 - fixed owner predicate; every value remains bound.
        return execute_query(sql, (*owner_params, tsquery, "knowledge_qa", limit))

    # SQLite: phrase-match the quoted literal against messages_fts (mirrors
    # message_store.search_messages_by_content escaping).
    safe_literal = query.replace('"', '""')
    match_term = f'"{safe_literal}"'
    sql = f"""
        SELECT
            {_CHAT_EVIDENCE_COLUMNS.strip()}
        FROM messages_fts, messages m
        JOIN conversations conv ON m.conversation_id = conv.id
        LEFT JOIN character_cards cc ON conv.character_id = cc.id
        WHERE messages_fts.rowid = m.rowid
          AND messages_fts MATCH ?
          AND m.deleted = 0
          AND conv.deleted = 0
          {owner_clause}
          AND COALESCE(conv.source, '') != ?
        ORDER BY m.timestamp DESC
        LIMIT ?
    """  # nosec B608 - fixed owner predicate; every value remains bound.
    return execute_query(sql, (*owner_params, match_term, "knowledge_qa", limit))


def _search_chat_history_like(
    execute_query: QueryExecutor,
    query: str,
    owner_clause: str,
    owner_params: tuple[Any, ...],
    limit: int,
) -> list[dict[str, Any]]:
    """Legacy substring fallback for FTS-incompatible inputs only."""
    sql = f"""
        SELECT
            {_CHAT_EVIDENCE_COLUMNS.strip()}
        FROM messages m
        JOIN conversations conv ON m.conversation_id = conv.id
        LEFT JOIN character_cards cc ON conv.character_id = cc.id
        WHERE m.deleted = 0
          AND conv.deleted = 0
          {owner_clause}
          AND m.content LIKE ?
          AND COALESCE(conv.source, '') != ?
        ORDER BY m.timestamp DESC
        LIMIT ?
    """  # nosec B608 - fixed owner predicate; every value remains bound.
    return execute_query(sql, (*owner_params, f"%{query}%", "knowledge_qa", limit))


def search_chat_history(
    execute_query: QueryExecutor,
    query: str,
    *,
    db_adapter: Any = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Return recent active Chat evidence, excluding saved Knowledge QA history.

    Matches message content via the FTS index (SQLite ``messages_fts`` /
    PostgreSQL ``messages_fts_tsv``); falls back to the legacy substring
    LIKE only when the FTS match itself errors. PostgreSQL shares tables
    across users and requires the adapter's owner predicate; SQLite uses
    the caller's per-user database file.
    """
    is_postgres = getattr(db_adapter, "backend_type", None) == BackendType.POSTGRESQL
    owner_clause = "AND conv.client_id = ?" if is_postgres else ""
    owner_params = (str(db_adapter.client_id),) if is_postgres else ()
    try:
        return _search_chat_history_fts(
            execute_query, query, owner_clause, owner_params, limit, is_postgres=is_postgres
        )
    except Exception as exc:  # noqa: BLE001 - executor may wrap driver errors
        # Warning, not debug: with quoted-literal escaping, user input cannot
        # cause FTS syntax errors — an exception here means a persistent index
        # fault silently reverting every call to the legacy full scan.
        logger.warning("Chat-history FTS match failed ({}) falling back to LIKE", type(exc).__name__)
        return _search_chat_history_like(execute_query, query, owner_clause, owner_params, limit)


def get_chat_history_metadata(
    execute_query: QueryExecutor,
    message_id: str,
    *,
    db_adapter: Any = None,
) -> dict[str, Any]:
    """Return an active message's metadata within the caller's database scope."""
    is_postgres = getattr(db_adapter, "backend_type", None) == BackendType.POSTGRESQL
    owner_clause = "AND conv.client_id = ?" if is_postgres else ""
    owner_params = (str(db_adapter.client_id),) if is_postgres else ()
    results = execute_query(
        f"""
        SELECT m.*, conv.character_id
        FROM messages m
        JOIN conversations conv ON m.conversation_id = conv.id
        WHERE m.id = ?
          AND m.deleted = 0 AND conv.deleted = 0
          {owner_clause}
        """,  # nosec B608 - fixed owner predicate; every value remains bound.
        (message_id, *owner_params),
    )
    return dict(results[0]) if results else {}
