"""FTS maintenance helpers for the package-native Media DB runtime."""

from __future__ import annotations

import os
import re
import sqlite3
from typing import Any

from loguru import logger as logging

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.runtime.noncritical import (
    MEDIA_NONCRITICAL_EXCEPTIONS,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.logging_safety import exception_type_for_log

_MEDIA_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = MEDIA_NONCRITICAL_EXCEPTIONS


def sqlite_fts_synonyms() -> dict[str, list[str]]:
    """Load the corpus dictionary for a write or a full index rebuild."""
    try:
        from tldw_Server_API.app.core.RAG.rag_service.synonyms_registry import get_corpus_synonyms

        return get_corpus_synonyms(os.getenv("DEFAULT_FTS_CORPUS", "").strip() or None)
    except _MEDIA_NONCRITICAL_EXCEPTIONS:
        return {}


def sqlite_fts_content(title: str, content: str | None, synonyms: dict[str, list[str]]) -> str:
    """Append configured title and content aliases to the indexed body."""
    content = content or ""
    if not synonyms:
        return content
    try:
        # Stable token order also makes a capped expansion reproducible on reopen.
        tokens = dict.fromkeys(re.findall(r"\w+", f"{title} {content}".lower()))
        aliases = [alias for token in tokens for alias in synonyms.get(token, ()) if alias]
        limit = int(os.getenv("FTS_SYNONYM_EXPANSION_LIMIT", "200") or 200)
        return " ".join([content, *aliases[:limit]])
    except _MEDIA_NONCRITICAL_EXCEPTIONS:
        return content


def _update_fts_media(
    self: Any,
    conn: sqlite3.Connection,
    media_id: int,
    title: str,
    content: str | None,
) -> None:
    if self.backend_type == BackendType.SQLITE:
        if content == "" and conn.execute(
            "SELECT 1 FROM Media WHERE id = ? AND type = 'image' AND content = ''",
            (media_id,),
        ).fetchone() is not None:
            self._delete_fts_media(conn, media_id)
            return
        fts_content = sqlite_fts_content(title, content, sqlite_fts_synonyms())
        try:
            conn.execute(
                "INSERT OR REPLACE INTO media_fts (rowid, title, content) VALUES (?, ?, ?)",
                (media_id, title, fts_content),
            )
            logging.debug("Updated SQLite FTS entry for Media ID {}", media_id)
        except sqlite3.Error as exc:
            logging.error("Media FTS update failed (error_type={})", exception_type_for_log(exc))
            raise DatabaseError(f"Failed to update FTS for Media ID {media_id}: {exc}") from exc  # noqa: TRY003
        return

    if self.backend_type == BackendType.POSTGRESQL:
        try:
            from tldw_Server_API.app.core.testing import env_flag_enabled

            enable_synonyms = env_flag_enabled("PG_FTS_ENABLE_SYNONYMS")
            if enable_synonyms:
                try:
                    ensure_fn = getattr(self.backend, "ensure_synonyms_support", None)
                    if callable(ensure_fn):
                        ensure_fn(connection=conn)
                except _MEDIA_NONCRITICAL_EXCEPTIONS as syn_err:
                    logging.debug(f"Synonyms support ensure failed (non-fatal): {syn_err}")
            if enable_synonyms:
                sql = (
                    "UPDATE media SET media_fts_tsv = CASE "
                    "WHEN deleted IS FALSE THEN "
                    " setweight(to_tsvector('english', synonyms_expand(coalesce(title, ''))),'A') || "
                    " setweight(to_tsvector('english', synonyms_expand(coalesce(content, ''))),'C') "
                    "ELSE NULL END WHERE id = ? AND system_operation_id IS NULL"
                )
            else:
                sql = (
                    "UPDATE media SET media_fts_tsv = CASE "
                    "WHEN deleted IS FALSE THEN "
                    " setweight(to_tsvector('english', coalesce(title, '')),'A') || "
                    " setweight(to_tsvector('english', coalesce(content, '')),'C') "
                    "ELSE NULL END WHERE id = ? AND system_operation_id IS NULL"
                )
            self._execute_with_connection(conn, sql, (media_id,))
            logging.debug("Updated PostgreSQL FTS vector for Media ID {}", media_id)
        except DatabaseError as exc:
            logging.error("Media FTS update failed (error_type={})", exception_type_for_log(exc))
            raise
        return


def _delete_fts_media(
    self: Any,
    conn: sqlite3.Connection,
    media_id: int,
):
    if self.backend_type == BackendType.SQLITE:
        try:
            conn.execute("DELETE FROM media_fts WHERE rowid = ?", (media_id,))
            logging.debug("Deleted SQLite FTS entry for Media ID {}", media_id)
        except sqlite3.Error as exc:
            logging.error("Media FTS removal failed (error_type={})", exception_type_for_log(exc))
            raise DatabaseError(f"Failed to delete FTS for Media ID {media_id}: {exc}") from exc  # noqa: TRY003
        return

    if self.backend_type == BackendType.POSTGRESQL:
        try:
            self._execute_with_connection(
                conn,
                "UPDATE media SET media_fts_tsv = NULL "
                "WHERE id = ? AND system_operation_id IS NULL",
                (media_id,),
            )
            logging.debug("Cleared PostgreSQL FTS vector for Media ID {}", media_id)
        except DatabaseError as exc:
            logging.error("Media FTS removal failed (error_type={})", exception_type_for_log(exc))
            raise
        return


def _update_fts_keyword(
    self: Any,
    conn: sqlite3.Connection,
    keyword_id: int,
    keyword: str,
):
    if self.backend_type == BackendType.SQLITE:
        try:
            conn.execute(
                "INSERT OR REPLACE INTO keyword_fts (rowid, keyword) VALUES (?, ?)",
                (keyword_id, keyword),
            )
            logging.debug("Updated SQLite FTS entry for Keyword ID {}", keyword_id)
        except sqlite3.Error as exc:
            logging.error("Keyword FTS update failed (error_type={})", exception_type_for_log(exc))
            raise DatabaseError(f"Failed to update FTS for Keyword ID {keyword_id}: {exc}") from exc  # noqa: TRY003
        return

    if self.backend_type == BackendType.POSTGRESQL:
        try:
            self._execute_with_connection(
                conn,
                (
                    "UPDATE keywords SET keyword_fts_tsv = CASE "
                    "WHEN deleted IS FALSE THEN to_tsvector('english', coalesce(keyword, '')) "
                    "ELSE NULL END WHERE id = ?"
                ),
                (keyword_id,),
            )
            logging.debug("Updated PostgreSQL FTS vector for Keyword ID {}", keyword_id)
        except DatabaseError as exc:
            logging.error("Keyword FTS update failed (error_type={})", exception_type_for_log(exc))
            raise
        return


def _delete_fts_keyword(
    self: Any,
    conn: sqlite3.Connection,
    keyword_id: int,
):
    if self.backend_type == BackendType.SQLITE:
        try:
            conn.execute("DELETE FROM keyword_fts WHERE rowid = ?", (keyword_id,))
            logging.debug("Deleted SQLite FTS entry for Keyword ID {}", keyword_id)
        except sqlite3.Error as exc:
            logging.error("Keyword FTS removal failed (error_type={})", exception_type_for_log(exc))
            raise DatabaseError(f"Failed to delete FTS for Keyword ID {keyword_id}: {exc}") from exc  # noqa: TRY003
        return

    if self.backend_type == BackendType.POSTGRESQL:
        try:
            self._execute_with_connection(
                conn,
                "UPDATE keywords SET keyword_fts_tsv = NULL WHERE id = ?",
                (keyword_id,),
            )
            logging.debug("Cleared PostgreSQL FTS vector for Keyword ID {}", keyword_id)
        except DatabaseError as exc:
            logging.error("Keyword FTS removal failed (error_type={})", exception_type_for_log(exc))
            raise
        return


def sync_refresh_fts_for_entity(
    self: Any,
    conn,
    *,
    entity: str,
    entity_uuid: str,
    operation: str,
    payload: dict[str, Any] | None = None,
) -> None:
    payload = payload or {}

    if entity == "Media":
        row = self._fetchone_with_connection(
            conn,
            "SELECT id, title, content, deleted FROM Media WHERE uuid = ? "
            "AND system_operation_id IS NULL",
            (entity_uuid,),
        )
        if not row:
            logging.warning("FTS refresh skipped: source row unavailable")
            return

        media_id = int(row["id"])
        if operation == "delete" or bool(row.get("deleted", 0)):
            self._delete_fts_media(conn, media_id)
            return

        if operation in {"create", "update"}:
            if operation == "update" and not any(
                key in payload for key in ("type", "title", "content", "deleted")
            ):
                return
            self._update_fts_media(
                conn,
                media_id,
                str(row.get("title") or ""),
                row.get("content"),
            )
        return

    if entity == "Keywords":
        row = self._fetchone_with_connection(
            conn,
            "SELECT id, keyword, deleted FROM Keywords WHERE uuid = ?",
            (entity_uuid,),
        )
        if not row:
            logging.warning("FTS refresh skipped: source row unavailable")
            return

        keyword_id = int(row["id"])
        if operation == "delete" or bool(row.get("deleted", 0)):
            self._delete_fts_keyword(conn, keyword_id)
            return

        if operation in {"create", "update"}:
            if operation == "update" and not any(
                key in payload for key in ("keyword", "deleted")
            ):
                return
            self._update_fts_keyword(conn, keyword_id, str(row.get("keyword") or ""))
        return


def sync_get_media_fts_values(
    self: Any,
    conn,
    *,
    entity_uuid: str,
) -> dict[str, str]:
    """Return current Media values needed for legacy sync FTS refreshes."""

    row = self._fetchone_with_connection(
        conn,
        "SELECT title, content FROM Media WHERE uuid = ? "
        "AND system_operation_id IS NULL",
        (entity_uuid,),
    )
    if row is None:
        return {}
    return {
        "title": str(row.get("title") or ""),
        "content": str(row.get("content") or ""),
    }


__all__ = [
    "_delete_fts_keyword",
    "_delete_fts_media",
    "_update_fts_keyword",
    "_update_fts_media",
    "sync_get_media_fts_values",
    "sync_refresh_fts_for_entity",
]
