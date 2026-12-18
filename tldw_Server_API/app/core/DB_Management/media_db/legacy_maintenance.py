"""Legacy maintenance helpers extracted from the media DB shim."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone

import yaml
from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
)
from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.db_migration import MigrationError
from tldw_Server_API.app.core.DB_Management.media_db.errors import ConflictError, DatabaseError, InputError
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import (
    MediaDbLike,
    require_media_database_like,
)

_MAINTENANCE_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    BackendDatabaseError,
    ConflictError,
    DatabaseError,
    InputError,
    MigrationError,
    KeyError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
    json.JSONDecodeError,
    sqlite3.Error,
    yaml.YAMLError,
)


def empty_trash(db_instance: MediaDbLike, days_threshold: int) -> tuple[int, int]:
    db_instance = require_media_database_like(
        db_instance,
        error_message="db_instance required.",
    )
    if not isinstance(days_threshold, int) or days_threshold < 0:
        raise ValueError("Days must be non-negative int.")  # noqa: TRY003

    cutoff = datetime.now(timezone.utc) - timedelta(days=days_threshold)
    processed_count = 0
    logger.info(
        f"Emptying trash older than {days_threshold} days ({cutoff}) on DB {db_instance.db_path_str}"
    )
    try:
        find_sql = (
            "SELECT id, title, trash_date FROM Media WHERE system_operation_id IS NULL "
            "AND is_trash = 1 AND deleted = 0"
        )
        sqlite = getattr(db_instance, "backend_type", BackendType.SQLITE) == BackendType.SQLITE
        if sqlite:
            find_sql += " AND julianday(trash_date) <= julianday(?)"
        else:
            find_sql += " AND trash_date <= ?"
        cursor_find = db_instance.execute_query(find_sql, (cutoff.isoformat() if sqlite else cutoff,))
        items_to_process = cursor_find.fetchall()
        if not items_to_process:
            logger.info("No items found in trash older than threshold.")
        else:
            logger.info(f"Found {len(items_to_process)} items to process.")
            for item in items_to_process:
                media_id, title = item["id"], item["title"]
                logger.debug(
                    "Processing item ID {} ({}) for sync delete from trash.",
                    media_id,
                    title,
                )
                try:
                    trash_date = item["trash_date"]
                    if sqlite:
                        # SQLite date functions round to milliseconds. Check the original ISO value
                        # before pinning that exact timestamp in the conditional UPDATE.
                        parsed = datetime.fromisoformat(trash_date.replace("Z", "+00:00"))
                        if parsed.tzinfo is None:
                            parsed = parsed.replace(tzinfo=timezone.utc)
                        if parsed > cutoff:
                            continue
                    success = db_instance.soft_delete_media(
                        media_id=media_id, cascade=True, eligible_trash_date=trash_date
                    )
                    if success:
                        processed_count += 1
                    else:
                        logger.warning(
                            f"Failed process item ID {media_id} during trash emptying."
                        )
                except ConflictError as exc:
                    logger.warning(
                        f"Conflict processing item ID {media_id} during trash emptying: {exc}"
                    )
                except DatabaseError:
                    logger.exception(
                        f"DB error processing item ID {media_id} during trash emptying"
                    )
                except _MAINTENANCE_NONCRITICAL_EXCEPTIONS as exc:
                    logger.error(
                        f"Unexpected error processing item ID {media_id} during trash emptying: {exc}",
                        exc_info=True,
                    )

        cursor_remain = db_instance.execute_query(
            "SELECT COUNT(*) AS trash_remaining FROM Media WHERE is_trash = 1 "
            "AND deleted = 0 AND system_operation_id IS NULL"
        )
        remain_row = cursor_remain.fetchone()
        remaining_count = remain_row["trash_remaining"] if remain_row else 0
        logger.info(
            f"Trash emptying complete. Processed (sync deleted): {processed_count}. Remaining in UI trash: {remaining_count}."
        )
    except (DatabaseError, sqlite3.Error) as exc:
        logger.error(
            f"Error emptying trash DB '{db_instance.db_path_str}': {exc}",
            exc_info=True,
        )
        return 0, -1
    except _MAINTENANCE_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(
            f"Unexpected error emptying trash DB '{db_instance.db_path_str}': {exc}",
            exc_info=True,
        )
        return 0, -1
    else:
        return processed_count, remaining_count


def _invalidate_intra_doc_vectors(media_ids: list[int]) -> None:
    """Drop the cached intra-document vectors of deleted media; best effort.

    The one place this persistence module reaches into RAG for that.
    """
    try:
        from tldw_Server_API.app.core.RAG.rag_service.agentic_chunker import (
            invalidate_intra_doc_vectors,
        )

        for media_id in media_ids:
            invalidate_intra_doc_vectors(str(media_id))
    except _MAINTENANCE_NONCRITICAL_EXCEPTIONS:
        pass


def permanently_delete_items(
    db_instance: MediaDbLike,
    media_ids: list[int],
    *,
    chunk_size: int = 500,
    deleted_ids_out: list[int] | None = None,
    trash_only: bool = False,
) -> int:
    """Permanently delete many media items in chunked batch transactions.

    Per-item parity with ``permanently_delete_item``: atomic conditional delete
    (``system_operation_id IS NULL``, and ``is_trash = 1 AND deleted = 0`` when
    ``trash_only`` is true), FTS cleanup, RAG intra-doc vector invalidation.
    Returns the number of deleted items. When ``deleted_ids_out`` is supplied,
    successfully deleted IDs are appended after each committed chunk.
    """
    db_instance = require_media_database_like(
        db_instance,
        error_message="db_instance required.",
    )
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")  # noqa: TRY003
    unique_ids = list(dict.fromkeys(int(mid) for mid in media_ids))
    deleted_total = 0
    for chunk_start in range(0, len(unique_ids), chunk_size):
        chunk = unique_ids[chunk_start:chunk_start + chunk_size]
        if not chunk:
            continue
        placeholders = ",".join("?" * len(chunk))
        deleted_ids: list[int] = []
        deleted_count = 0
        try:
            with db_instance.transaction() as conn:
                delete_sql = (
                    f"DELETE FROM Media WHERE id IN ({placeholders}) "  # nosec B608 - placeholders only; values bound
                    "AND system_operation_id IS NULL"
                )
                if trash_only:
                    delete_sql += " AND is_trash = 1 AND deleted = 0"
                delete_sql += " RETURNING id"
                del_cur = db_instance.execute_query(
                    delete_sql,
                    tuple(chunk),
                    commit=False,
                    connection=conn,
                )
                deleted_ids = [int(row["id"]) for row in del_cur.fetchall()]
                deleted_count = len(deleted_ids)
                for media_id in deleted_ids:
                    try:
                        db_instance._delete_fts_media(conn, media_id)
                    except _MAINTENANCE_NONCRITICAL_EXCEPTIONS as exc:
                        logger.debug(f"FTS cleanup during batch permanent delete skipped/failed: {exc}")
            deleted_total += deleted_count
            if deleted_ids_out is not None and deleted_ids:
                deleted_ids_out.extend(deleted_ids)
        except (sqlite3.Error, BackendDatabaseError, DatabaseError) as exc:
            logger.error(f"Error permanently deleting media batch: {exc}", exc_info=True)
            raise DatabaseError(f"Failed permanently delete batch: {exc}") from exc  # noqa: TRY003
        except _MAINTENANCE_NONCRITICAL_EXCEPTIONS as exc:
            logger.error(f"Unexpected error permanently deleting media batch: {exc}", exc_info=True)
            raise DatabaseError(f"Unexpected permanent delete batch error: {exc}") from exc  # noqa: TRY003
        if deleted_ids:
            _invalidate_intra_doc_vectors(deleted_ids)
    return deleted_total


def permanently_delete_item(db_instance: MediaDbLike, media_id: int, *, trash_only: bool = False) -> bool:
    """Hard-delete a published item, optionally requiring current UI trash membership."""
    db_instance = require_media_database_like(
        db_instance,
        error_message="db_instance required.",
    )

    logger.warning(
        f"!!! PERMANENT DELETE initiated Media ID: {media_id} DB {db_instance.db_path_str}. NOT SYNCED !!!"
    )
    try:
        with db_instance.transaction() as conn:
            delete_sql = "DELETE FROM Media WHERE id = ? AND system_operation_id IS NULL"
            if trash_only:
                delete_sql += " AND is_trash = 1 AND deleted = 0"
            del_cur = db_instance.execute_query(
                delete_sql,
                (media_id,),
                commit=False,
                connection=conn,
            )
            if del_cur.rowcount != 1:
                return False

            try:
                db_instance._delete_fts_media(conn, media_id)
            except _MAINTENANCE_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"FTS cleanup during permanent delete skipped/failed: {exc}")

        logger.info(f"Permanently deleted Media ID: {media_id}. NO sync log generated.")
        _invalidate_intra_doc_vectors([media_id])
    except sqlite3.Error as exc:
        logger.error(f"Error permanently deleting Media {media_id}: {exc}", exc_info=True)
        raise DatabaseError(f"Failed permanently delete item: {exc}") from exc  # noqa: TRY003
    except _MAINTENANCE_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(
            f"Unexpected error permanently deleting Media {media_id}: {exc}",
            exc_info=True,
        )
        raise DatabaseError(f"Unexpected permanent delete error: {exc}") from exc  # noqa: TRY003
    else:
        return True


__all__ = [
    "empty_trash",
    "permanently_delete_item",
    "permanently_delete_items",
]
