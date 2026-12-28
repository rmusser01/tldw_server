from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import (
    ConflictError,
    DatabaseError,
    InactiveMediaParentError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.safe_metadata_write_ops import (
    update_version_safe_metadata_in_transaction,
    version_write_savepoint,
    write_version_identifiers,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import MediaDbLike
from tldw_Server_API.app.core.Ingestion_Media_Processing.logging_safety import exception_type_for_log

# Equal range bounds keep media_id in the index order on both backends.
# PostgreSQL can drop that order key for a plain equality and read the
# global version_number index instead. Wrap the deleted comparison so
# SQLite can use the media/version key before ANALYZE.
_LATEST_SOURCE_VERSION = """
    FROM DocumentVersions dv
    WHERE dv.media_id BETWEEN m.id AND m.id
      AND COALESCE(dv.deleted = 0, FALSE)
    ORDER BY dv.media_id DESC, dv.version_number DESC, dv.id DESC
    LIMIT 1
"""
LATEST_SOURCE_METADATA = f"(SELECT dv.safe_metadata {_LATEST_SOURCE_VERSION}) AS safe_metadata"  # nosec B608
# Keep both fields on one indexed lookup. PostgreSQL can otherwise hash the
# full version table for a join on a correlated ID. SQLite uses the rowid.
LATEST_SOURCE_JOIN_SQLITE = f"LEFT JOIN DocumentVersions latest ON latest.id = (SELECT dv.id {_LATEST_SOURCE_VERSION})"  # nosec B608
LATEST_SOURCE_JOIN_POSTGRES = (
    f"LEFT JOIN LATERAL (SELECT dv.safe_metadata, dv.analysis_content {_LATEST_SOURCE_VERSION}) latest ON TRUE"  # nosec B608
)


def _page_map_part(metadata: dict[str, Any]) -> dict[str, Any]:
    """The page locations, with the hash of their text and, except in older versions, of the PDF they came from."""
    return {key: value for key, value in metadata.items() if key.startswith("page_map")}


class DocumentVersionsRepository:
    """Repository for document version persistence and lookup."""

    def __init__(self, session: MediaDbLike):
        self.session = session

    @classmethod
    def from_legacy_db(cls, db: MediaDbLike) -> DocumentVersionsRepository:
        return cls(session=db)

    def _lock_active_parent(self, conn: Any, media_id: int) -> dict[str, Any] | None:
        """Serialize version creation and metadata selection, including a first version."""
        query = "SELECT uuid FROM Media WHERE id=? AND deleted=0 AND is_trash=0 AND system_operation_id IS NULL"
        if self.session.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        parent: dict[str, Any] | None = self.session._fetchone_with_connection(conn, query, (media_id,))
        return parent

    @contextmanager
    def active_version_for_update(
        self, media_id: int, version_number: int | None = None, *, include_content: bool = False
    ) -> Iterator[tuple[Any, dict[str, Any] | None]]:
        """Hold the active parent and the selected version until its dependent writes finish."""
        with self.session.transaction() as conn:
            current = None
            if self._lock_active_parent(conn, media_id):
                current = self.get(media_id, version_number, include_content=include_content, for_update=True)
            yield conn, current

    def _with_page_map_of_same_text(
        self, conn: Any, media_id: int, content: str, safe_metadata: str | None
    ) -> str | None:
        """Keep the page locations when a new version repeats a text that has them."""
        content_hash = hashlib.sha256(content.encode()).hexdigest()
        try:
            metadata = json.loads(safe_metadata) if safe_metadata else {}
            if not isinstance(metadata, dict) or metadata.get("page_map_content_hash") == content_hash:
                return safe_metadata
            row = self.session._fetchone_with_connection(
                conn,
                "SELECT safe_metadata FROM DocumentVersions WHERE media_id = ? AND deleted = 0 "
                "AND safe_metadata LIKE ? ORDER BY version_number DESC LIMIT 1",
                (media_id, f'%"page_map_content_hash"%{content_hash}%'),
            )
            source = json.loads(row["safe_metadata"]) if row else {}
        except (TypeError, ValueError, RecursionError):
            return safe_metadata
        if not isinstance(source, dict) or source.get("page_map_content_hash") != content_hash:
            return safe_metadata
        other = {key: value for key, value in metadata.items() if not key.startswith("page_map")}
        return json.dumps({**other, **_page_map_part(source)}, ensure_ascii=False)

    def has_other_text_since(self, media_id: int, content: str) -> bool:
        """Tell whether another text, deleted or not, followed the first version with this one."""
        row = self.session.execute_query(
            """SELECT 1 AS found FROM DocumentVersions WHERE media_id = ? AND content <> ? AND version_number > (
                   SELECT MIN(version_number) FROM DocumentVersions WHERE media_id = ? AND content = ?
               ) LIMIT 1""",
            (media_id, content, media_id, content),
        ).fetchone()
        return row is not None

    def create(
        self,
        media_id: int,
        content: str,
        prompt: str | None = None,
        analysis_content: str | None = None,
        safe_metadata: str | None = None,
        version_uuid: str | None = None,
    ) -> dict[str, Any]:
        if content is None:
            raise InputError("Content is required for a document version.")  # noqa: TRY003

        db = self.session
        current_time = db._get_current_utc_timestamp_str()
        client_id = db.client_id
        new_uuid = version_uuid or db._generate_uuid()
        new_version = 1

        try:
            with db.transaction() as conn, version_write_savepoint(db, conn):
                def _exec(query: str, params: tuple | list | dict | None = None):
                    return db._execute_with_connection(conn, query, params)

                def _fetchone(query: str, params: tuple | list | dict | None = None):
                    return db._fetchone_with_connection(conn, query, params)

                media_info = self._lock_active_parent(conn, media_id)
                if not media_info:
                    raise InactiveMediaParentError(f"Parent Media ID {media_id} not found or deleted.")
                media_uuid = media_info["uuid"]
                safe_metadata = self._with_page_map_of_same_text(conn, media_id, content, safe_metadata)

                next_version_row = _fetchone(
                    "SELECT COALESCE(MAX(version_number), 0) + 1 AS next_version FROM DocumentVersions WHERE media_id = ?",
                    (media_id,),
                )
                local_version_number = next_version_row["next_version"] if next_version_row else 1
                logger.debug(
                    "Creating document version {} for media ID {}, UUID {}",
                    local_version_number,
                    media_id,
                    new_uuid,
                )

                insert_data = {
                    "media_id": media_id,
                    "version_number": local_version_number,
                    "content": content,
                    "prompt": prompt,
                    "analysis_content": analysis_content,
                    "safe_metadata": safe_metadata,
                    "created_at": current_time,
                    "uuid": new_uuid,
                    "last_modified": current_time,
                    "version": new_version,
                    "client_id": client_id,
                    "deleted": 0,
                    "media_uuid": media_uuid,
                }
                try:
                    insert_sql = """
                        INSERT INTO DocumentVersions (
                            media_id, version_number, content, prompt, analysis_content, safe_metadata, created_at,
                            uuid, last_modified, version, client_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """
                    insert_params = (
                        insert_data["media_id"],
                        insert_data["version_number"],
                        insert_data["content"],
                        insert_data["prompt"],
                        insert_data["analysis_content"],
                        insert_data["safe_metadata"],
                        insert_data["created_at"],
                        insert_data["uuid"],
                        insert_data["last_modified"],
                        insert_data["version"],
                        insert_data["client_id"],
                    )
                    if db.backend_type.name == "POSTGRESQL":
                        insert_sql += " RETURNING id"
                    insert_cursor = _exec(insert_sql, insert_params)
                except DatabaseError as exc:
                    message = str(exc).lower()
                    if "safe_metadata" in message and "no column" in message:
                        insert_sql = """
                            INSERT INTO DocumentVersions (
                                media_id, version_number, content, prompt, analysis_content, created_at,
                                uuid, last_modified, version, client_id
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """
                        insert_params = (
                            insert_data["media_id"],
                            insert_data["version_number"],
                            insert_data["content"],
                            insert_data["prompt"],
                            insert_data["analysis_content"],
                            insert_data["created_at"],
                            insert_data["uuid"],
                            insert_data["last_modified"],
                            insert_data["version"],
                            insert_data["client_id"],
                        )
                        insert_data["safe_metadata"] = None
                        if db.backend_type.name == "POSTGRESQL":
                            insert_sql += " RETURNING id"
                        insert_cursor = _exec(insert_sql, insert_params)
                    else:
                        raise

                if db.backend_type.name == "POSTGRESQL":
                    inserted_row = insert_cursor.fetchone()
                    version_id = inserted_row["id"] if inserted_row else None
                else:
                    version_id = insert_cursor.lastrowid
                if not version_id:
                    raise DatabaseError("Failed to get last row ID for new document version.")  # noqa: TRY003, TRY301

                metadata = insert_data.get("safe_metadata")
                if isinstance(metadata, str) and metadata:
                    try:
                        metadata = json.loads(metadata)
                    except (ValueError, RecursionError):
                        metadata = None
                if isinstance(metadata, dict):
                    write_version_identifiers(db, version_id, metadata, conn)

                db._log_sync_event(conn, "DocumentVersions", new_uuid, "create", new_version, insert_data)
        except (InputError, DatabaseError, sqlite3.Error) as exc:
            if "foreign key constraint failed" in str(exc).lower():
                logger.error("Document version creation failed (error_type={})", exception_type_for_log(exc))
                raise InputError(f"Cannot create document version: Media ID {media_id} not found.") from exc  # noqa: TRY003
            logger.error("Document version creation failed (error_type={})", exception_type_for_log(exc))
            if isinstance(exc, (InputError, DatabaseError)):
                raise
            raise DatabaseError(f"Failed create document version: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error("Document version creation failed (error_type={})", exception_type_for_log(exc))
            raise DatabaseError(f"Unexpected error creating document version: {exc}") from exc  # noqa: TRY003
        else:
            return {
                "id": version_id,
                "uuid": new_uuid,
                "media_id": media_id,
                "version_number": local_version_number,
            }

    def get(
        self,
        media_id: int,
        version_number: int | None = None,
        include_content: bool = True,
        *,
        for_update: bool = False,
    ) -> dict[str, Any] | None:
        db = self.session
        if not isinstance(media_id, int):
            raise TypeError("media_id must be an integer.")  # noqa: TRY003
        if version_number is not None and (not isinstance(version_number, int) or version_number < 1):
            raise ValueError("Version number must be a positive integer.")  # noqa: TRY003

        log_msg = f"Getting {'latest' if version_number is None else f'version {version_number}'} for media_id={media_id}"
        logger.debug("{} (active only) from DB: {}", log_msg, db.db_path_str)
        try:
            select_cols = [
                "dv.id",
                "dv.uuid",
                "dv.media_id",
                "dv.version_number",
                "dv.created_at",
                "dv.prompt",
                "dv.analysis_content",
                "dv.safe_metadata",
                "dv.last_modified",
                "dv.version",
                "dv.client_id",
                "dv.deleted",
            ]
            if include_content:
                select_cols.append("dv.content")
            select_clause = ", ".join(select_cols)
            params: list[Any] = [media_id]
            query_base = (
                "FROM DocumentVersions dv JOIN Media m ON dv.media_id = m.id "
                "WHERE dv.media_id = ? AND dv.deleted = 0 AND m.deleted = 0 "
                "AND m.system_operation_id IS NULL"
            )
            order_limit = ""
            if version_number is None:
                order_limit = "ORDER BY dv.version_number DESC LIMIT 1"
            else:
                query_base += " AND dv.version_number = ?"
                params.append(version_number)
            final_query = f"SELECT {select_clause} {query_base} {order_limit}"
            if for_update and db.backend_type == BackendType.POSTGRESQL:
                final_query += " FOR UPDATE OF dv"
            cursor = db.execute_query(final_query, tuple(params))
            result = cursor.fetchone()
            if not result:
                logger.warning(
                    "Active doc version {} not found for active media {}",
                    version_number or "latest",
                    media_id,
                )
                return None
            return dict(result)
        except (DatabaseError, sqlite3.Error) as exc:
            logger.error("Error retrieving {} from DB '{}': {}", log_msg, db.db_path_str, exc, exc_info=True)
            raise DatabaseError(f"DB error retrieving version: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error(
                "Unexpected error retrieving {} from DB '{}': {}",
                log_msg,
                db.db_path_str,
                exc,
                exc_info=True,
            )
            raise DatabaseError(f"Unexpected error retrieving version: {exc}") from exc  # noqa: TRY003

    def update_metadata(
        self,
        media_id: int,
        metadata: dict[str, Any] | None,
        *,
        version_number: int | None = None,
        merge: bool = True,
        new_version: bool = False,
        content: str | None = None,
        prompt: str | None = None,
        analysis_content: str | None = None,
        null_if_empty: bool = False,
    ) -> bool:
        """Update an exact or latest active version, or create a version from the locked source."""
        db = self.session
        with self.active_version_for_update(media_id, version_number, include_content=new_version) as (conn, current):
            if not current:
                return False
            if not new_version and any(value is not None for value in (content, prompt, analysis_content)):
                raise InputError("When new_version=false, only safe_metadata updates are allowed")

            existing = current.get("safe_metadata")
            if isinstance(existing, str):
                try:
                    existing = json.loads(existing)
                except ValueError:
                    existing = None
            merged = dict(existing) if isinstance(existing, dict) else {}
            if metadata is not None and not merge:
                # The page locations describe the text, not the metadata that a user replaces.
                merged = _page_map_part(merged)
            if metadata is not None:
                merged.update(metadata)
            try:
                encoded = None if null_if_empty and not merged else json.dumps(merged, ensure_ascii=False)
            except (TypeError, ValueError) as exc:
                raise InputError("safe_metadata is not JSON-serializable") from exc

            if new_version:
                self.create(
                    media_id,
                    content if content is not None else (current["content"] or ""),
                    prompt if prompt is not None else current["prompt"],
                    analysis_content if analysis_content is not None else current["analysis_content"],
                    safe_metadata=encoded,
                )
            else:
                update_version_safe_metadata_in_transaction(
                    db, current["id"], encoded, merged, conn, expected_version=current["version"]
                )
        return True

    def list(
        self,
        media_id: int,
        *,
        include_content: bool = False,
        include_deleted: bool = False,
        limit: int | None = None,
        offset: int | None = 0,
    ) -> list[dict[str, Any]]:
        db = self.session
        if not isinstance(media_id, int):
            raise TypeError("media_id must be an integer.")  # noqa: TRY003
        if not isinstance(include_content, bool):
            raise TypeError("include_content must be a boolean.")  # noqa: TRY003
        if not isinstance(include_deleted, bool):
            raise TypeError("include_deleted must be a boolean.")  # noqa: TRY003
        if limit is not None and (not isinstance(limit, int) or limit < 1):
            raise ValueError("Limit must be a positive integer.")  # noqa: TRY003
        if offset is not None and (not isinstance(offset, int) or offset < 0):
            raise ValueError("Offset must be a non-negative integer.")  # noqa: TRY003

        logger.debug(
            "Listing {} document versions for media_id={} from DB: {}",
            "all" if include_deleted else "active",
            media_id,
            db.db_path_str,
        )
        try:
            select_cols_list = [
                "dv.id",
                "dv.uuid",
                "dv.media_id",
                "dv.version_number",
                "dv.created_at",
                "dv.prompt",
                "dv.analysis_content",
                "dv.safe_metadata",
                "dv.last_modified",
                "dv.version",
                "dv.client_id",
                "dv.deleted",
            ]
            if include_content:
                select_cols_list.append("dv.content")
            select_clause = ", ".join(select_cols_list)

            params: list[Any] = [media_id]
            where_conditions = [
                "dv.media_id = ?",
                "m.deleted = 0",
                "m.system_operation_id IS NULL",
            ]
            if not include_deleted:
                where_conditions.append("dv.deleted = 0")

            limit_offset_clause = ""
            if limit is not None:
                limit_offset_clause += " LIMIT ?"
                params.append(limit)
                if offset is not None and offset > 0:
                    limit_offset_clause += " OFFSET ?"
                    params.append(offset)

            query_parts = [
                f"SELECT {select_clause}",
                "FROM DocumentVersions dv",
                "JOIN Media m ON dv.media_id = m.id",
                f"WHERE {' AND '.join(where_conditions)}",
                "ORDER BY dv.version_number DESC",
            ]
            if limit_offset_clause:
                query_parts.append(limit_offset_clause)
            final_query = " ".join(query_parts)

            cursor = db.execute_query(final_query, tuple(params))
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as exc:
            logger.error(
                "SQLite error retrieving versions for media_id {} from {}: {}",
                media_id,
                db.db_path_str,
                exc,
                exc_info=True,
            )
            raise DatabaseError(f"Failed to retrieve document versions: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error(
                "Unexpected error retrieving versions for media_id {} from {}: {}",
                media_id,
                db.db_path_str,
                exc,
                exc_info=True,
            )
            raise DatabaseError(f"An unexpected error occurred: {exc}") from exc  # noqa: TRY003

    def soft_delete(self, version_uuid: str) -> bool:
        if not version_uuid:
            raise InputError("Version UUID required.")  # noqa: TRY003

        db = self.session
        current_time = db._get_current_utc_timestamp_str()
        client_id = db.client_id
        logger.debug("Attempting soft delete DocVersion UUID: {}", version_uuid)
        try:
            with db.transaction() as conn:
                lookup = (
                    "SELECT dv.id, dv.media_id, dv.version, m.uuid as media_uuid "
                    "FROM DocumentVersions dv "
                    "JOIN Media m ON dv.media_id = m.id "
                    "WHERE dv.uuid = ? AND dv.deleted = 0 "
                    "AND m.system_operation_id IS NULL"
                )
                # Creation takes the same parent lock. SQLite already holds its writer slot.
                if db.backend_type == BackendType.POSTGRESQL:
                    lookup += " FOR UPDATE OF m"
                version_info = db._fetchone_with_connection(conn, lookup, (version_uuid,))
                if not version_info:
                    logger.warning("DocVersion UUID {} not found/deleted.", version_uuid)
                    return False
                version_id = version_info["id"]
                media_id = version_info["media_id"]
                current_sync_version = version_info["version"]
                media_uuid = version_info["media_uuid"]
                new_sync_version = current_sync_version + 1

                active_row = db._fetchone_with_connection(
                    conn,
                    "SELECT COUNT(*) AS active_count FROM DocumentVersions WHERE media_id = ? AND deleted = 0",
                    (media_id,),
                )
                active_count = int((active_row or {}).get("active_count", 0))
                if active_count <= 1:
                    logger.warning("Cannot delete DocVersion UUID {} - last active.", version_uuid)
                    return False

                update_cursor = db._execute_with_connection(
                    conn,
                    "UPDATE DocumentVersions SET deleted=1, last_modified=?, version=?, client_id=? WHERE id=? AND version=?",
                    (current_time, new_sync_version, client_id, version_id, current_sync_version),
                )
                if getattr(update_cursor, "rowcount", 0) == 0:
                    raise ConflictError("DocumentVersions", version_id)  # noqa: TRY301

                delete_payload = {
                    "uuid": version_uuid,
                    "media_uuid": media_uuid,
                    "last_modified": current_time,
                    "version": new_sync_version,
                    "client_id": client_id,
                    "deleted": 1,
                }
                db._log_sync_event(
                    conn,
                    "DocumentVersions",
                    version_uuid,
                    "delete",
                    new_sync_version,
                    delete_payload,
                )
                logger.info(
                    "Soft deleted DocVersion UUID {}. New ver: {}",
                    version_uuid,
                    new_sync_version,
                )
                return True
        except (InputError, ConflictError, DatabaseError, sqlite3.Error) as exc:
            logger.error("Error soft delete DocVersion UUID {}: {}", version_uuid, exc, exc_info=True)
            if isinstance(exc, (InputError, ConflictError, DatabaseError)):
                raise
            raise DatabaseError(f"Failed soft delete doc version: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error(
                "Unexpected soft delete DocVersion error UUID {}: {}",
                version_uuid,
                exc,
                exc_info=True,
            )
            raise DatabaseError(f"Unexpected version soft delete error: {exc}") from exc  # noqa: TRY003
