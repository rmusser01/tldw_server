from __future__ import annotations

import sqlite3
from contextlib import suppress
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import (
    ConflictError,
    DatabaseError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import MediaDbLike
from tldw_Server_API.app.core.Ingestion_Media_Processing.logging_safety import exception_type_for_log


class KeywordsRepository:
    """Repository for keyword rows and media-keyword links."""

    def __init__(self, session: MediaDbLike):
        self.session = session

    @classmethod
    def from_legacy_db(cls, db: MediaDbLike) -> KeywordsRepository:
        return cls(session=db)

    def fetch_for_media(self, media_id: int) -> list[str]:
        order_expr = self.session._keyword_order_expression("k.keyword")
        query = (
            f"SELECT k.keyword FROM Keywords k "  # nosec B608
            "JOIN MediaKeywords mk ON k.id = mk.keyword_id "
            "JOIN Media m ON mk.media_id = m.id "
            "WHERE mk.media_id = ? AND k.deleted = ? AND m.deleted = ? "
            "AND m.system_operation_id IS NULL "
            f"ORDER BY {order_expr}"
        )
        try:
            cursor = self.session.execute_query(query, (media_id, False, False))
            return [row["keyword"] for row in cursor.fetchall()]
        except (DatabaseError, sqlite3.Error) as exc:
            logger.error("Keyword lookup failed (error_type={})", exception_type_for_log(exc))
            raise DatabaseError(f"Failed fetch keywords {media_id}") from exc  # noqa: TRY003

    def add(self, keyword: str, conn: Any | None = None) -> tuple[int | None, str | None]:
        if not keyword or not keyword.strip():
            raise InputError("Keyword cannot be empty.")  # noqa: TRY003

        db = self.session
        keyword = keyword.strip().lower()
        current_time = db._get_current_utc_timestamp_str()
        client_id = db.client_id

        try:
            if conn is not None:
                existing = db._fetchone_with_connection(
                    conn,
                    "SELECT id, uuid, deleted, version FROM Keywords WHERE keyword = ?",
                    (keyword,),
                )

                if existing:
                    kw_id = existing["id"]
                    kw_uuid = existing["uuid"]
                    is_deleted = existing["deleted"]
                    current_version = existing["version"]
                    if is_deleted:
                        new_version = current_version + 1
                        logger.info("Keyword restored (keyword_id={}, version={})", kw_id, new_version)
                        update_cursor = db._execute_with_connection(
                            conn,
                            "UPDATE Keywords SET deleted=0, last_modified=?, version=?, client_id=? WHERE id=? AND version=?",
                            (current_time, new_version, client_id, kw_id, current_version),
                        )
                        if update_cursor.rowcount == 0:
                            raise ConflictError("Keywords", kw_id)  # noqa: TRY301

                        payload_data = db._fetchone_with_connection(
                            conn,
                            "SELECT * FROM Keywords WHERE id=?",
                            (kw_id,),
                        ) or {}
                        db._log_sync_event(conn, "Keywords", kw_uuid, "update", new_version, payload_data)
                        db._update_fts_keyword(conn, kw_id, keyword)
                        return kw_id, kw_uuid

                    logger.debug("Keyword '{}' already active.", keyword)
                    return kw_id, kw_uuid

                new_uuid = db._generate_uuid()
                new_version = 1
                logger.info("Adding keyword")
                insert_sql = (
                    "INSERT INTO Keywords (keyword, uuid, last_modified, version, client_id) "
                    "VALUES (?, ?, ?, ?, ?)"
                )
                if db.backend_type == BackendType.POSTGRESQL:
                    insert_sql += " RETURNING id"

                insert_cursor = db._execute_with_connection(
                    conn,
                    insert_sql,
                    (keyword, new_uuid, current_time, new_version, client_id),
                )

                if db.backend_type == BackendType.POSTGRESQL:
                    inserted_row = insert_cursor.fetchone()
                    kw_id = inserted_row["id"] if inserted_row else None
                else:
                    kw_id = insert_cursor.lastrowid

                if not kw_id:
                    raise DatabaseError("Failed to get last row ID for new keyword.")  # noqa: TRY003, TRY301

                payload_data = db._fetchone_with_connection(
                    conn,
                    "SELECT * FROM Keywords WHERE id=?",
                    (kw_id,),
                ) or {}
                db._log_sync_event(conn, "Keywords", new_uuid, "create", new_version, payload_data)
                db._update_fts_keyword(conn, kw_id, keyword)
                return kw_id, new_uuid

            with db.transaction() as tx_conn:
                return self.add(keyword, conn=tx_conn)
        except (InputError, ConflictError, DatabaseError, sqlite3.Error) as exc:
            logger.error("Keyword persistence failed (error_type={})", exception_type_for_log(exc))
            if isinstance(exc, (InputError, ConflictError, DatabaseError)):
                raise
            raise DatabaseError(f"Failed to add/update keyword: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error("Keyword persistence failed unexpectedly (error_type={})", exception_type_for_log(exc))
            raise DatabaseError(f"Unexpected error adding/updating keyword: {exc}") from exc  # noqa: TRY003


    def _resolve_keywords_batched(
        self,
        valid_keywords: list[str],
        connection: Any,
    ) -> dict[int, str]:
        """Resolve keyword texts to ids with batched queries (was one add() round-trip per keyword).

        Preserves add() side effects: soft-deleted keywords are restored with
        a version bump + 'update' sync event; new keywords get uuid/version 1
        + 'create' events; one FTS refresh covers every touched keyword.
        """
        if not valid_keywords:
            return {}
        db = self.session
        client_id = db.client_id
        placeholders = ",".join("?" * len(valid_keywords))
        existing_rows = db._fetchall_with_connection(
            connection,
            f"SELECT id, uuid, keyword, deleted, version FROM Keywords WHERE keyword IN ({placeholders})",  # nosec B608 - placeholders only; values bound
            tuple(valid_keywords),
        )
        by_keyword = {row["keyword"]: row for row in existing_rows}

        target: dict[int, str] = {}
        touched_fts: list[tuple[int, str]] = []
        current_time = db._get_current_utc_timestamp_str()
        missing = [kw for kw in valid_keywords if kw not in by_keyword]

        # Restore soft-deleted keywords (rare; per-row optimistic versioning).
        for kw, row in by_keyword.items():
            if row["deleted"]:
                new_version = int(row["version"]) + 1
                update_cursor = db._execute_with_connection(
                    connection,
                    "UPDATE Keywords SET deleted=0, last_modified=?, version=?, client_id=? WHERE id=? AND version=?",
                    (current_time, new_version, client_id, row["id"], row["version"]),
                )
                if update_cursor.rowcount == 0:
                    raise ConflictError("Keywords", row["id"])
                payload = db._fetchone_with_connection(
                    connection, "SELECT * FROM Keywords WHERE id=?", (row["id"],)
                ) or {}
                db._log_sync_event(connection, "Keywords", row["uuid"], "update", new_version, payload)
                touched_fts.append((int(row["id"]), kw))

        # Insert genuinely-new keywords: one multi-VALUES statement, then one
        # IN SELECT resolves ids + full payload rows for the create events.
        if missing:
            values_sql = ",".join("(?, ?, ?, ?, ?)" for _ in missing)
            params: list[Any] = []
            new_uuids: dict[str, str] = {}
            for kw in missing:
                kw_uuid = db._generate_uuid()
                new_uuids[kw] = kw_uuid
                params.extend((kw, kw_uuid, current_time, 1, client_id))
            db._execute_with_connection(
                connection,
                f"INSERT INTO Keywords (keyword, uuid, last_modified, version, client_id) VALUES {values_sql}",  # nosec B608 - placeholders only; values bound
                tuple(params),
            )
            fresh_placeholders = ",".join("?" * len(missing))
            fresh_rows = db._fetchall_with_connection(
                connection,
                f"SELECT * FROM Keywords WHERE keyword IN ({fresh_placeholders})",  # nosec B608 - placeholders only; values bound
                tuple(missing),
            )
            for row in fresh_rows:
                kw = row["keyword"]
                db._log_sync_event(connection, "Keywords", new_uuids[kw], "create", 1, dict(row))
                touched_fts.append((int(row["id"]), kw))
                by_keyword[kw] = row

        # Single FTS refresh for the whole batch (SQLite; PostgreSQL refreshes
        # per keyword like _update_fts_keyword's own backend branch).
        if touched_fts:
            if db.backend_type == BackendType.SQLITE:
                fts_values = ",".join("(?, ?)" for _ in touched_fts)
                fts_params: list[Any] = []
                for keyword_id, kw in touched_fts:
                    fts_params.extend((keyword_id, kw))
                connection.execute(
                    f"INSERT OR REPLACE INTO keyword_fts (rowid, keyword) VALUES {fts_values}",  # nosec B608 - placeholders only; values bound
                    tuple(fts_params),
                )
            else:
                for keyword_id, kw in touched_fts:
                    db._update_fts_keyword(connection, keyword_id, kw)

        for kw in valid_keywords:
            row = by_keyword.get(kw)
            if row is None:
                raise DatabaseError(f"Failed get/add keyword '{kw}'")  # noqa: TRY003, TRY301
            target[int(row["id"])] = str(row["uuid"])
        return target

    def replace_keywords(
        self,
        media_id: int,
        keywords: list[str],
        conn: Any | None = None,
    ) -> bool:
        db = self.session
        valid_keywords = sorted({k.strip().lower() for k in keywords if k and k.strip()})
        if conn is None:
            with db.transaction() as tx_conn:
                return self.replace_keywords(media_id, keywords, conn=tx_conn)
        connection = conn

        try:
            media_info = db._fetchone_with_connection(
                connection,
                "SELECT uuid FROM Media WHERE id = ? AND deleted = 0 "
                "AND system_operation_id IS NULL",
                (media_id,),
            )
            if not media_info:
                raise InputError(f"Cannot update keywords: Media ID {media_id} not found or deleted.")  # noqa: TRY003, TRY301
            media_uuid = media_info["uuid"]

            current_rows = db._fetchall_with_connection(
                connection,
                "SELECT mk.keyword_id, k.uuid AS keyword_uuid "
                "FROM MediaKeywords mk JOIN Keywords k ON k.id = mk.keyword_id "
                "WHERE mk.media_id = ? AND k.deleted = 0",
                (media_id,),
            )
            current_links = {row["keyword_id"]: row["keyword_uuid"] for row in current_rows}
            current_keyword_ids = set(current_links.keys())

            target_keyword_data = self._resolve_keywords_batched(valid_keywords, connection)

            target_keyword_ids = set(target_keyword_data.keys())
            ids_to_add = target_keyword_ids - current_keyword_ids
            ids_to_remove = current_keyword_ids - target_keyword_ids
            link_sync_version = 1

            if ids_to_remove:
                remove_placeholders = ",".join("?" * len(ids_to_remove))
                params = (media_id, *list(ids_to_remove))
                db._execute_with_connection(
                    connection,
                    f"DELETE FROM MediaKeywords WHERE media_id = ? AND keyword_id IN ({remove_placeholders})",  # nosec B608
                    params,
                )
                for removed_id in ids_to_remove:
                    keyword_uuid = current_links.get(removed_id)
                    if keyword_uuid:
                        link_uuid = f"{media_uuid}_{keyword_uuid}"
                        payload = {"media_uuid": media_uuid, "keyword_uuid": keyword_uuid}
                        db._log_sync_event(
                            connection,
                            "MediaKeywords",
                            link_uuid,
                            "unlink",
                            link_sync_version,
                            payload,
                        )

            if ids_to_add:
                insert_params = [(media_id, keyword_id) for keyword_id in ids_to_add]
                insert_sql = "INSERT INTO MediaKeywords (media_id, keyword_id) VALUES (?, ?)"
                # Conflict-tolerant on both backends: a keyword that was
                # soft-deleted and restored keeps its (still-present) link row,
                # which the k.deleted=0 current-links filter could not see.
                # Bare ON CONFLICT (no target) keeps the placeholder converter
                # happy on both SQLite (>=3.24) and PostgreSQL.
                insert_sql += " ON CONFLICT DO NOTHING"
                db._executemany_with_connection(connection, insert_sql, insert_params)
                for added_id in ids_to_add:
                    keyword_uuid = target_keyword_data.get(added_id)
                    if keyword_uuid:
                        link_uuid = f"{media_uuid}_{keyword_uuid}"
                        payload = {"media_uuid": media_uuid, "keyword_uuid": keyword_uuid}
                        db._log_sync_event(
                            connection,
                            "MediaKeywords",
                            link_uuid,
                            "link",
                            link_sync_version,
                            payload,
                        )

            if ids_to_add or ids_to_remove:
                logger.debug(
                    "Keywords updated media {}. Added: {}, Removed: {}.",
                    media_id,
                    len(ids_to_add),
                    len(ids_to_remove),
                )
            else:
                logger.debug("No keyword changes media {}.", media_id)
            return True
        except (InputError, ConflictError, DatabaseError, sqlite3.Error) as exc:
            logger.error("Media keyword update failed (error_type={})", exception_type_for_log(exc))
            if isinstance(exc, (InputError, ConflictError, DatabaseError)):
                raise
            raise DatabaseError(f"Keyword update failed: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error("Media keyword update failed unexpectedly (error_type={})", exception_type_for_log(exc))
            raise DatabaseError(f"Unexpected keyword update error: {exc}") from exc  # noqa: TRY003

    def soft_delete(self, keyword: str) -> bool:
        if not keyword or not keyword.strip():
            raise InputError("Keyword cannot be empty.")  # noqa: TRY003

        db = self.session
        keyword = keyword.strip().lower()
        current_time = db._get_current_utc_timestamp_str()
        client_id = db.client_id

        try:
            with db.transaction() as conn:
                keyword_info = db._fetchone_with_connection(
                    conn,
                    "SELECT id, uuid, version FROM Keywords WHERE keyword = ? AND deleted = 0",
                    (keyword,),
                )
                if not keyword_info:
                    logger.warning("Keyword deletion skipped: keyword unavailable")
                    return False

                keyword_id = keyword_info["id"]
                keyword_uuid = keyword_info["uuid"]
                current_version = keyword_info["version"]
                new_version = current_version + 1

                logger.info("Soft deleting keyword (keyword_id={}, version={})", keyword_id, new_version)
                update_cursor = db._execute_with_connection(
                    conn,
                    "UPDATE Keywords SET deleted=1, last_modified=?, version=?, client_id=? WHERE id=? AND version=?",
                    (current_time, new_version, client_id, keyword_id, current_version),
                )
                if getattr(update_cursor, "rowcount", 0) == 0:
                    raise ConflictError("Keywords", keyword_id)  # noqa: TRY301

                delete_payload = {
                    "uuid": keyword_uuid,
                    "last_modified": current_time,
                    "version": new_version,
                    "client_id": client_id,
                    "deleted": 1,
                }
                db._log_sync_event(conn, "Keywords", keyword_uuid, "delete", new_version, delete_payload)
                db._delete_fts_keyword(conn, keyword_id)

                linked_cursor = db._execute_with_connection(
                    conn,
                    "SELECT mk.media_id, m.uuid AS media_uuid FROM MediaKeywords mk "
                    "JOIN Media m ON mk.media_id = m.id WHERE mk.keyword_id = ? "
                    "AND m.deleted = 0 AND m.system_operation_id IS NULL",
                    (keyword_id,),
                )
                media_to_unlink = linked_cursor.fetchall()
                if media_to_unlink:
                    media_mappings: list[dict[str, Any]] = []
                    for record in media_to_unlink:
                        if isinstance(record, dict):
                            media_mappings.append(record)
                            continue
                        try:
                            media_mappings.append(dict(record))
                        except Exception:
                            try:
                                media_id_val = record[0]
                            except Exception:
                                media_id_val = None
                            media_uuid_val = None
                            with suppress(Exception):
                                media_uuid_val = record[1]
                            media_mappings.append(
                                {
                                    "media_id": media_id_val,
                                    "media_uuid": media_uuid_val,
                                }
                            )

                    media_ids = [
                        mapping["media_id"]
                        for mapping in media_mappings
                        if mapping.get("media_id") is not None
                    ]
                    if media_ids:
                        placeholders = ",".join("?" for _ in media_ids)
                        delete_cursor = db._execute_with_connection(
                            conn,
                            f"DELETE FROM MediaKeywords WHERE keyword_id = ? AND media_id IN ({placeholders})",  # nosec B608
                            (keyword_id, *media_ids),
                        )
                        deleted_link_count = getattr(delete_cursor, "rowcount", 0) or 0
                        unlink_version = 1
                        for mapping in media_mappings:
                            media_uuid_val = mapping.get("media_uuid")
                            link_uuid = f"{media_uuid_val}_{keyword_uuid}"
                            unlink_payload = {
                                "media_uuid": media_uuid_val,
                                "keyword_uuid": keyword_uuid,
                            }
                            db._log_sync_event(
                                conn,
                                "MediaKeywords",
                                link_uuid,
                                "unlink",
                                unlink_version,
                                unlink_payload,
                            )
                        logger.info("Keyword links removed (count={})", deleted_link_count)
                return True
        except (InputError, ConflictError, DatabaseError, sqlite3.Error) as exc:
            logger.error("Keyword soft deletion failed (error_type={})", exception_type_for_log(exc))
            if isinstance(exc, (InputError, ConflictError, DatabaseError)):
                raise
            raise DatabaseError(f"Failed soft delete keyword: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error("Keyword soft deletion failed unexpectedly (error_type={})", exception_type_for_log(exc))
            raise DatabaseError(f"Unexpected soft delete keyword error: {exc}") from exc  # noqa: TRY003
