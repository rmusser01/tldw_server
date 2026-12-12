"""Runtime-owned state mutation wrappers for canonical MediaDatabase methods."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import (
    ConflictError,
    DatabaseError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.noncritical import (
    MEDIA_NONCRITICAL_EXCEPTIONS,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.structure_index_ops import (
    replace_chunk_structure,
)


@contextmanager
def _reprocess_transaction(db: Any) -> Iterator[Any]:
    """Keep a failed publication isolated if the caller owns the surrounding transaction."""
    conn = db._get_txn_conn()
    if conn is None:
        with db.transaction() as conn:
            yield conn
        return

    db._execute_with_connection(conn, "SAVEPOINT media_reprocess")
    try:
        yield conn
    except BaseException:
        db._execute_with_connection(conn, "ROLLBACK TO SAVEPOINT media_reprocess")
        db._execute_with_connection(conn, "RELEASE SAVEPOINT media_reprocess")
        raise
    db._execute_with_connection(conn, "RELEASE SAVEPOINT media_reprocess")


def update_media_reprocess_state(
    self,
    media_id: int,
    *,
    chunking_status: str | None,
    reset_vector_processing: bool,
    source_revision: tuple[str, int] | None = None,
    replacement_chunks: list[dict[str, Any]] | None = None,
) -> None:
    """Publish normalized chunks and state against the Media UUID/version read before chunking.

    Omitting replacement_chunks preserves existing chunks. An empty list clears them.
    State-only callers may omit the source revision to update the current version.
    """
    if replacement_chunks is not None:
        if source_revision is None:
            raise InputError("Chunk replacement requires the source media revision.")  # noqa: TRY003
        for chunk in replacement_chunks:
            if (
                not isinstance(chunk, dict)
                or not isinstance(chunk.get("chunk_text"), str)
                or not chunk["chunk_text"].strip()
                or not isinstance(chunk.get("chunk_index"), int)
            ):
                raise InputError("Each replacement chunk requires text and an integer index.")  # noqa: TRY003

    try:
        with _reprocess_transaction(self) as conn:
            select_media = (
                "SELECT uuid, version FROM Media WHERE id = ? AND deleted = 0 "
                "AND is_trash = 0 AND system_operation_id IS NULL"
            )
            # SQLite writers use BEGIN IMMEDIATE. PostgreSQL needs the parent row
            # lock before deleting children so competing publishers check the winner's revision.
            if source_revision is not None and self.backend_type == BackendType.POSTGRESQL:
                select_media += " FOR UPDATE"
            row = self._fetchone_with_connection(conn, select_media, (media_id,))
            if source_revision is not None and (not row or (row["uuid"], row["version"]) != source_revision):
                raise ConflictError(entity="Media", identifier=media_id)  # noqa: TRY301
            if not row:
                raise InputError(f"Media {media_id} not found or inactive.")  # noqa: TRY003, TRY301
            if replacement_chunks is not None:
                self.clear_unvectorized_chunks(media_id)
                if replacement_chunks:
                    self.process_unvectorized_chunks(media_id, replacement_chunks)
                replace_chunk_structure(self, conn, media_id, replacement_chunks, text_field="chunk_text")

            media_uuid = row["uuid"]
            current_version = row["version"]
            next_version = current_version + 1
            now = self._get_current_utc_timestamp_str()

            set_parts = ["last_modified = ?", "version = ?", "client_id = ?"]
            params: list[Any] = [now, next_version, self.client_id]
            payload: dict[str, Any] = {"last_modified": now}

            if chunking_status is not None:
                set_parts.append("chunking_status = ?")
                params.append(chunking_status)
                payload["chunking_status"] = chunking_status

            if reset_vector_processing:
                set_parts.append("vector_processing = ?")
                params.append(0)
                payload["vector_processing"] = 0

            update_sql = f"UPDATE Media SET {', '.join(set_parts)} WHERE id = ? AND version = ? AND system_operation_id IS NULL"  # nosec B608
            update_params = (*params, media_id, current_version)
            cursor = self._execute_with_connection(conn, update_sql, update_params)
            if cursor.rowcount == 0:
                raise ConflictError("Media", media_id)  # noqa: TRY301

            self._log_sync_event(conn, "Media", media_uuid, "update", next_version, payload)
    except (InputError, ConflictError):
        raise
    except (DatabaseError, sqlite3.Error) as exc:
        logger.error(f"Error updating reprocess state for media {media_id}: {exc}", exc_info=True)
        if isinstance(exc, DatabaseError):
            raise
        raise DatabaseError(f"Failed updating reprocess state: {exc}") from exc  # noqa: TRY003
    except MEDIA_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Unexpected error updating reprocess state for media {media_id}: {exc}", exc_info=True)
        raise DatabaseError(f"Unexpected error updating reprocess state: {exc}") from exc  # noqa: TRY003


def mark_embeddings_error(self, media_id: int, error_message: str) -> None:
    """Mark embeddings processing as failed for a media item."""
    try:
        with self.transaction() as conn:
            row = self._fetchone_with_connection(
                conn,
                "SELECT uuid, version, vector_processing, chunking_status FROM Media WHERE id = ? AND deleted = 0 "
                "AND is_trash = 0 AND system_operation_id IS NULL",
                (media_id,),
            )
            if not row:
                raise InputError(f"Media {media_id} not found or inactive.")  # noqa: TRY003, TRY301
            media_uuid = row["uuid"]
            current_version = row["version"]
            next_version = current_version + 1
            now = self._get_current_utc_timestamp_str()

            safe_message = str(error_message).replace("\r", " ").replace("\n", " ").strip()
            if not safe_message:
                safe_message = "unknown error"
            max_error_len = 500
            if len(safe_message) > max_error_len:
                safe_message = f"{safe_message[: max_error_len - 3]}..."
            error_status = f"embeddings_error: {safe_message}"
            if row["vector_processing"] == -1 and row["chunking_status"] == error_status:
                return
            params: list[Any] = [
                now,
                next_version,
                self.client_id,
                -1,
                error_status,
            ]
            payload: dict[str, Any] = {
                "last_modified": now,
                "vector_processing": -1,
                "chunking_status": error_status,
            }

            update_sql = (
                "UPDATE Media SET last_modified = ?, version = ?, client_id = ?, "
                "vector_processing = ?, chunking_status = ? WHERE id = ? AND version = ? "
                "AND system_operation_id IS NULL"
            )
            update_params = (*params, media_id, current_version)
            cursor = self._execute_with_connection(conn, update_sql, update_params)
            if cursor.rowcount == 0:
                raise ConflictError("Media", media_id)  # noqa: TRY301

            self._log_sync_event(conn, "Media", media_uuid, "update", next_version, payload)
    except (InputError, ConflictError):
        raise
    except (DatabaseError, sqlite3.Error) as exc:
        logger.error(f"Error marking embeddings error for media {media_id}: {exc}", exc_info=True)
        if isinstance(exc, DatabaseError):
            raise
        raise DatabaseError(f"Failed marking embeddings error: {exc}") from exc  # noqa: TRY003
    except MEDIA_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Unexpected error marking embeddings error for media {media_id}: {exc}", exc_info=True)
        raise DatabaseError(f"Unexpected error marking embeddings error: {exc}") from exc  # noqa: TRY003


__all__ = [
    "mark_embeddings_error",
    "update_media_reprocess_state",
]
