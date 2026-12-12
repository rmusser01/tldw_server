from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from math import ceil
from typing import Any, NoReturn

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.dedupe_urls import (
    media_dedupe_url_candidates,
    media_owner_identity,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError, InputError
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import (
    MediaDbLike,
    require_media_database_like,
)


def _reject_non_json_constant(token: str) -> NoReturn:
    """Reject nonstandard numeric constants accepted by the Python JSON decoder."""
    message = f"Invalid JSON constant: {token}"
    raise ValueError(message)


MAX_MEDIA_LIST_PAGE_SIZE = 100


def bounded_media_page_size(requested: int) -> int:
    """Return the effective page size for both active and trashed media reads."""
    if requested < 1:
        raise ValueError("Results per page must be 1 or greater.")
    return min(requested, MAX_MEDIA_LIST_PAGE_SIZE)


def visible_trash_filter(db: MediaDbLike) -> tuple[str, tuple[str, ...]]:
    """Limit personal trash listings and empty-trash operations to the same rows."""
    where = "deleted = 0 AND is_trash = 1 AND system_operation_id IS NULL"
    if getattr(db, "backend_type", None) == BackendType.POSTGRESQL:
        where += " AND COALESCE(CAST(owner_user_id AS TEXT), client_id) = ?"
        return where, (media_owner_identity(db.client_id),)
    return where, ()


class MediaLookupRepository:
    """Repository for canonical media lookup reads."""

    def __init__(self, session: MediaDbLike):
        self.session = session

    @classmethod
    def from_legacy_db(cls, db: MediaDbLike) -> MediaLookupRepository:
        return cls(session=require_media_database_like(
            db,
            error_message="db_instance must be a Database object.",
        ))

    @staticmethod
    def _parse_safe_metadata(raw_value: Any) -> dict[str, Any] | None:
        """Normalize latest-version safe_metadata JSON for source-list consumers."""
        if isinstance(raw_value, dict):
            return dict(raw_value)
        if not isinstance(raw_value, str) or not raw_value.strip():
            return None
        try:
            parsed = json.loads(raw_value)
        except (TypeError, ValueError, RecursionError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def local_upload_id_by_source_hash(
        self,
        url: str,
        source_hash: str,
        *,
        source_hash_column_available: bool,
    ) -> int | None:
        """Find an active local upload, consulting version metadata only for legacy rows."""
        db = self.session
        media_filter = "m.url = ? AND m.is_trash = 0 AND m.deleted = 0"
        params = (url,)
        is_postgres = getattr(db, "backend_type", None) == BackendType.POSTGRESQL
        if is_postgres:
            media_filter += (
                " AND COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id) = ?"
                " AND m.system_operation_id IS NULL"
            )
            params += (media_owner_identity(db.client_id),)

        if source_hash_column_available:
            query = "SELECT m.id FROM Media m WHERE "
            query += media_filter
            query += " AND m.source_hash = ? LIMIT 1"
            row = db.execute_query(query, (*params, source_hash)).fetchone()
            if row is not None:
                return row["id"]
            media_filter += " AND m.source_hash IS NULL"

        query = "SELECT m.id, dv.id AS version_id, "
        if is_postgres:
            query += "dv.safe_metadata"
        else:
            query += (
                "CAST(dv.safe_metadata AS BLOB) AS safe_metadata, "
                "(SELECT encoding FROM pragma_encoding) AS metadata_encoding"
            )
            media_filter += " AND typeof(dv.safe_metadata) = 'text'"
        query += """
            FROM Media m
            JOIN DocumentVersions dv ON dv.media_id = m.id
            WHERE dv.deleted = 0 AND dv.safe_metadata IS NOT NULL AND
        """
        query += media_filter
        page_size = 64
        page_filter = ""
        page_params = params
        while True:
            page = db.execute_query(
                query + page_filter + " ORDER BY dv.id LIMIT ?",
                (*page_params, page_size),
            ).fetchall()
            for version in page:
                try:
                    raw_metadata = version["safe_metadata"]
                    if not is_postgres:
                        raw_metadata = raw_metadata.decode(version["metadata_encoding"])
                    metadata = json.loads(raw_metadata, parse_constant=_reject_non_json_constant)
                except (TypeError, ValueError, RecursionError):
                    metadata = None
                if isinstance(metadata, dict) and metadata.get("source_hash") == source_hash:
                    return version["id"]
            if len(page) < page_size:
                return None
            page_filter = " AND dv.id > ?"
            page_params = (*params, page[-1]["version_id"])

    def _reference_media_filter(self) -> tuple[str, tuple[str, ...]]:
        """Scope a connector lookup to active media in its owner's catalog."""
        where = "m.deleted = 0 AND m.is_trash = 0 AND m.system_operation_id IS NULL"
        if self.session.backend_type == BackendType.POSTGRESQL:
            where += " AND COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id) = ?"
            return where, (media_owner_identity(self.session.client_id),)
        return where, ()

    def reference_id_by_doi(self, doi: str) -> int | None:
        """Read one matching active media ID through the existing identifier index."""
        where, params = self._reference_media_filter()
        row = self.session.execute_query(
            f"""SELECT m.id FROM DocumentVersionIdentifiers ids
                JOIN DocumentVersions dv ON dv.id = ids.dv_id JOIN Media m ON m.id = dv.media_id
                WHERE ids.doi = ? AND dv.deleted = 0 AND {where}
                ORDER BY m.last_modified DESC, m.id DESC LIMIT 1""",  # nosec B608 - fixed visibility predicate
            (doi, *params),
        ).fetchone()
        return row["id"] if row else None

    def reference_metadata_candidates(self) -> Iterator[dict[str, Any]]:
        """Yield the latest active version per media item, newest ID first in bounded pages."""
        db = self.session
        is_postgres = db.backend_type == BackendType.POSTGRESQL
        metadata = "dv.safe_metadata" if is_postgres else "CAST(dv.safe_metadata AS BLOB)"
        where, params = self._reference_media_filter()
        query = f"""SELECT m.id AS media_id, m.title, {metadata} AS safe_metadata FROM Media m
            JOIN DocumentVersions dv ON dv.id = (
                SELECT v.id FROM DocumentVersions v WHERE v.media_id = m.id AND v.deleted = 0
                ORDER BY v.version_number DESC, v.id DESC LIMIT 1)
            WHERE dv.safe_metadata IS NOT NULL AND {where}"""  # nosec B608 - fixed projection and visibility

        page_size = 64
        page_filter = ""
        page_params = params
        while True:
            rows = db.execute_query(
                query + page_filter + " ORDER BY m.id DESC LIMIT ?", (*page_params, page_size)
            ).fetchall()
            for row in rows:
                yield dict(row)
            if len(rows) < page_size:
                return
            page_filter = " AND m.id < ?"
            page_params = (*params, rows[-1]["media_id"])

    def by_id(
        self,
        media_id: int,
        *,
        include_deleted: bool = False,
        include_trash: bool = False,
    ) -> dict[str, Any] | None:
        if not isinstance(media_id, int):
            raise InputError("media_id must be an integer.")  # noqa: TRY003

        query = "SELECT * FROM Media WHERE id = ? AND system_operation_id IS NULL"
        params = [media_id]
        if not include_deleted:
            query += " AND deleted = 0"
        if not include_trash:
            query += " AND is_trash = 0"

        db = self.session
        try:
            cursor = db.execute_query(query, tuple(params))
            result = cursor.fetchone()
            return dict(result) if result else None
        except sqlite3.Error as exc:
            logger.error("Error fetching media by ID {}: {}", media_id, exc, exc_info=True)
            raise DatabaseError(f"Failed to fetch media by ID: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error(
                "Unexpected error fetching media by ID {}: {}",
                media_id,
                exc,
                exc_info=True,
            )
            raise DatabaseError(f"Unexpected error fetching media by ID: {exc}") from exc  # noqa: TRY003

    def status_by_id(
        self,
        media_id: int,
        *,
        include_deleted: bool = False,
        include_trash: bool = False,
    ) -> dict[str, Any] | None:
        """Return lightweight media fields needed for source-readiness status."""
        if not isinstance(media_id, int):
            raise InputError("media_id must be an integer.")  # noqa: TRY003

        query = (
            "SELECT id, uuid, title, type, url, chunking_status, vector_processing, version, "
            "CASE WHEN content IS NOT NULL AND content <> '' THEN 1 ELSE 0 END AS has_content "
            "FROM Media WHERE id = ? AND system_operation_id IS NULL"
        )
        params = [media_id]
        if not include_deleted:
            query += " AND deleted = 0"
        if not include_trash:
            query += " AND is_trash = 0"

        db = self.session
        try:
            cursor = db.execute_query(query, tuple(params))
            result = cursor.fetchone()
            return dict(result) if result else None
        except sqlite3.Error as exc:
            logger.error("Error fetching media status by ID {}: {}", media_id, exc, exc_info=True)
            raise DatabaseError(f"Failed to fetch media status by ID: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error(
                "Unexpected error fetching media status by ID {}: {}",
                media_id,
                exc,
                exc_info=True,
            )
            raise DatabaseError(f"Unexpected error fetching media status by ID: {exc}") from exc  # noqa: TRY003

    @staticmethod
    def _selected_transcript_join(false_literal: str) -> str:
        """Select the pointed run, falling back to the latest active transcript."""
        return f"""
            LEFT JOIN Transcripts t
              ON t.id = COALESCE(
                    (
                        SELECT pointed_t.id
                        FROM Transcripts pointed_t
                        WHERE pointed_t.media_id = m.id
                          AND pointed_t.deleted = {false_literal}
                          AND pointed_t.transcription_run_id = m.latest_transcription_run_id
                        ORDER BY pointed_t.created_at DESC, pointed_t.id DESC
                        LIMIT 1
                    ),
                    (
                        SELECT fallback_t.id
                        FROM Transcripts fallback_t
                        WHERE fallback_t.media_id = m.id
                          AND fallback_t.deleted = {false_literal}
                        ORDER BY
                            CASE WHEN fallback_t.transcription_run_id IS NULL THEN 1 ELSE 0 END,
                            fallback_t.transcription_run_id DESC,
                            fallback_t.created_at DESC,
                            fallback_t.id DESC
                        LIMIT 1
                    )
                )
             AND t.deleted = {false_literal}
        """  # nosec B608 - internal backend-specific false literal

    def document_source_revision(self, media_id: int) -> dict[str, Any] | None:
        """Read active source identities without fetching either text body.

        Updating or deleting a transcript can change the selected text without
        incrementing the parent Media version. Resolve both in one statement.
        """
        false_literal = "FALSE" if self.session.backend_type == BackendType.POSTGRESQL else "0"
        query = f"""
            SELECT m.uuid, m.version, m.content_hash,
                   t.uuid AS transcript_uuid, t.version AS transcript_version
            FROM Media m
            {self._selected_transcript_join(false_literal)}
            WHERE m.id = ? AND m.system_operation_id IS NULL
              AND m.deleted = {false_literal} AND m.is_trash = {false_literal}
        """  # nosec B608 - fixed join and boolean literals, ID bound separately
        row = self.session.execute_query(query, (media_id,), log_errors=False).fetchone()
        return dict(row) if row else None

    def source_projection_by_id(
        self,
        media_id: int,
        *,
        max_chars: int,
        owner_user_id: str | None = None,
        current_content_only: bool = False,
        for_update: bool = False,
    ) -> dict[str, Any] | None:
        """Return bounded text and Media revision with the source precedence requested by the caller."""
        if isinstance(media_id, bool) or not isinstance(media_id, int) or not 1 <= media_id <= 2**63 - 1:
            raise InputError("media_id must be a positive 64-bit integer.")  # noqa: TRY003
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            raise InputError("max_chars must be a positive integer.")  # noqa: TRY003
        if owner_user_id is not None and (not isinstance(owner_user_id, str) or not owner_user_id.strip()):
            raise InputError("owner_user_id must be a non-empty string.")  # noqa: TRY003
        if for_update and not current_content_only:
            raise InputError("Only current media content can be locked by the source projection.")  # noqa: TRY003

        prefix_chars = max_chars + 1
        backend_name = getattr(getattr(self.session, "backend_type", None), "name", None)
        is_postgres = backend_name == "POSTGRESQL"
        if is_postgres and owner_user_id is None:
            raise InputError("owner_user_id is required for PostgreSQL source projections.")  # noqa: TRY003
        false_literal = "FALSE" if is_postgres else "0"
        owner_clause = ""
        owner_params: list[Any] = []
        if owner_user_id is not None:
            owner_params.append(owner_user_id.strip())
            if is_postgres:
                owner_clause = "AND COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id) = ?"
            else:
                owner_clause = "AND (m.owner_user_id IS NULL OR CAST(m.owner_user_id AS TEXT) = ?)"
        if is_postgres:
            transcript_text = """
                CASE
                    WHEN LEFT(LTRIM(t.transcription), 1) = '{' THEN
                        COALESCE(
                            public.tldw_try_extract_normalized_transcript_text(
                                t.transcription
                            ),
                            t.transcription
                        )
                    ELSE t.transcription
                END
            """
        else:
            transcript_text = """
                CASE
                    WHEN json_valid(t.transcription)
                         AND json_type(t.transcription) = 'object'
                    THEN
                        CASE
                            WHEN json_type(t.transcription, '$.text') IS NULL
                                 OR json_type(t.transcription, '$.text') = 'null'
                            THEN ''
                            WHEN json_type(t.transcription, '$.text') = 'text'
                            THEN json_extract(t.transcription, '$.text')
                            WHEN json_type(t.transcription, '$.text') = 'true'
                            THEN 'True'
                            WHEN json_type(t.transcription, '$.text') = 'false'
                            THEN 'False'
                            ELSE CAST(json_extract(t.transcription, '$.text') AS TEXT)
                        END
                    ELSE t.transcription
                END
            """
        resolved_text = f"""
            COALESCE(
                NULLIF(TRIM({transcript_text}), ''),
                NULLIF(TRIM(dv.content), ''),
                NULLIF(TRIM(m.content), '')
            )
        """
        source_type_column = ""
        if current_content_only:
            resolved_text = "m.content"
            source_type_column = "m.type AS media_type,"
        invalid_expression = "FALSE" if is_postgres else f"COALESCE(INSTR({resolved_text}, CHAR(0)), 0) > 0"

        source_joins = "" if current_content_only else f"""
            {self._selected_transcript_join(false_literal)}
            LEFT JOIN DocumentVersions dv
              ON dv.id = (
                    SELECT selected_dv.id
                    FROM DocumentVersions selected_dv
                    WHERE selected_dv.media_id = m.id
                      AND selected_dv.deleted = {false_literal}
                    ORDER BY selected_dv.version_number DESC, selected_dv.id DESC
                    LIMIT 1
                )
             AND dv.deleted = {false_literal}
        """  # nosec B608
        row_lock = "FOR NO KEY UPDATE OF m" if for_update and is_postgres else ""
        query = f"""
            SELECT
                m.id AS id,
                m.version AS version,
                {source_type_column}
                SUBSTR(
                    {resolved_text},
                    1,
                    ?
                ) AS source_text,
                {invalid_expression} AS source_invalid
            FROM Media m
            {source_joins}
            WHERE m.id = ?
              AND m.system_operation_id IS NULL
              AND m.deleted = {false_literal}
              AND m.is_trash = {false_literal}
              {owner_clause}
            LIMIT 1
            {row_lock}
        """  # nosec B608
        params = (
            prefix_chars,
            media_id,
            *owner_params,
        )

        failure_type: str | None = None
        try:
            result = self.session.execute_query(
                query,
                params,
                log_errors=False,
            ).fetchone()
            if not result:
                return None
            record = dict(result)
            invalid = record.get("source_invalid")
            if not isinstance(invalid, (bool, int)) or invalid not in (0, 1):
                raise DatabaseError("Invalid media source validation marker.")  # noqa: TRY003
            record["source_invalid"] = bool(invalid)
            return record
        except Exception as exc:  # noqa: BLE001 - source reads cross a redacted boundary
            failure_type = type(exc).__name__

        logger.error(
            "Media source projection failed for ID {} ({})",
            media_id,
            failure_type,
        )
        raise DatabaseError("Media source projection failed.")  # noqa: TRY003

    def by_uuid(
        self,
        media_uuid: str,
        *,
        include_deleted: bool = False,
        include_trash: bool = False,
    ) -> dict[str, Any] | None:
        if not media_uuid:
            raise InputError("media_uuid cannot be empty.")  # noqa: TRY003

        query = "SELECT * FROM Media WHERE uuid = ? AND system_operation_id IS NULL"
        params = [media_uuid]
        if not include_deleted:
            query += " AND deleted = 0"
        if not include_trash:
            query += " AND is_trash = 0"

        db = self.session
        try:
            cursor = db.execute_query(query, tuple(params))
            result = cursor.fetchone()
            return dict(result) if result else None
        except (DatabaseError, sqlite3.Error) as exc:
            logger.error("Error fetching media by UUID {}: {}", media_uuid, exc, exc_info=True)
            raise DatabaseError(f"Failed fetch media by UUID: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error(
                "Unexpected error fetching media by UUID {}: {}",
                media_uuid,
                exc,
                exc_info=True,
            )
            raise DatabaseError(f"Unexpected error fetching media by UUID: {exc}") from exc  # noqa: TRY003

    def by_url(
        self,
        url: str,
        *,
        include_deleted: bool = False,
        include_trash: bool = False,
    ) -> dict[str, Any] | None:
        if not url:
            raise InputError("url cannot be empty or None.")  # noqa: TRY003

        url_candidates = media_dedupe_url_candidates(url)
        if not url_candidates:
            raise InputError("url cannot be empty or None.")  # noqa: TRY003

        if len(url_candidates) == 1:
            query = "SELECT * FROM Media WHERE url = ? AND system_operation_id IS NULL"
            params = [url_candidates[0]]
        else:
            placeholders = ", ".join(["?"] * len(url_candidates))
            query = f"SELECT * FROM Media WHERE url IN ({placeholders}) AND system_operation_id IS NULL"  # nosec B608
            params = list(url_candidates)

        if not include_deleted:
            query += " AND deleted = 0"
        if not include_trash:
            query += " AND is_trash = 0"
        if getattr(getattr(self.session, "backend_type", None), "name", None) == "POSTGRESQL":
            query += " AND COALESCE(CAST(owner_user_id AS TEXT),client_id) = ?"
            params.append(media_owner_identity(self.session.client_id))
        query += " LIMIT 1"

        db = self.session
        try:
            cursor = db.execute_query(query, tuple(params))
            result = cursor.fetchone()
            return dict(result) if result else None
        except (DatabaseError, sqlite3.Error) as exc:
            logger.error("Error fetching media by URL {}: {}", url, exc, exc_info=True)
            raise DatabaseError(f"Failed fetch media by URL: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error(
                "Unexpected error fetching media by URL {}: {}",
                url,
                exc,
                exc_info=True,
            )
            raise DatabaseError(f"Unexpected error fetching media by URL: {exc}") from exc  # noqa: TRY003

    def by_hash(
        self,
        content_hash: str,
        *,
        include_deleted: bool = False,
        include_trash: bool = False,
    ) -> dict[str, Any] | None:
        if not content_hash:
            raise InputError("content_hash cannot be empty or None.")  # noqa: TRY003

        query = "SELECT * FROM Media WHERE content_hash = ? AND system_operation_id IS NULL"
        params = [content_hash]
        if not include_deleted:
            query += " AND deleted = 0"
        if not include_trash:
            query += " AND is_trash = 0"
        if getattr(getattr(self.session, "backend_type", None), "name", None) == "POSTGRESQL":
            query += " AND COALESCE(CAST(owner_user_id AS TEXT),client_id) = ?"
            params.append(media_owner_identity(self.session.client_id))
        query += " LIMIT 1"

        db = self.session
        try:
            cursor = db.execute_query(query, tuple(params))
            result = cursor.fetchone()
            return dict(result) if result else None
        except (DatabaseError, sqlite3.Error) as exc:
            logger.error("Error fetching media by hash {}: {}", content_hash, exc, exc_info=True)
            raise DatabaseError(f"Failed fetch media by hash: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error(
                "Unexpected error fetching media by hash {}: {}",
                content_hash,
                exc,
                exc_info=True,
            )
            raise DatabaseError(f"Unexpected error fetching media by hash: {exc}") from exc  # noqa: TRY003

    def by_title(
        self,
        title: str,
        *,
        include_deleted: bool = False,
        include_trash: bool = False,
    ) -> dict[str, Any] | None:
        if not title:
            raise InputError("title cannot be empty or None.")  # noqa: TRY003

        query = "SELECT * FROM Media WHERE title = ? AND system_operation_id IS NULL"
        params = [title]
        if not include_deleted:
            query += " AND deleted = 0"
        if not include_trash:
            query += " AND is_trash = 0"
        query += " ORDER BY last_modified DESC LIMIT 1"

        db = self.session
        try:
            cursor = db.execute_query(query, tuple(params))
            result = cursor.fetchone()
            return dict(result) if result else None
        except (DatabaseError, sqlite3.Error) as exc:
            logger.error("Error fetching media by title {}: {}", title, exc, exc_info=True)
            raise DatabaseError(f"Failed fetch media by title: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error(
                "Unexpected error fetching media by title {}: {}",
                title,
                exc,
                exc_info=True,
            )
            raise DatabaseError(f"Unexpected error fetching media by title: {exc}") from exc  # noqa: TRY003

    def distinct_media_types(
        self,
        *,
        include_deleted: bool = False,
        include_trash: bool = False,
        limit: int | None = None,
    ) -> list[str]:
        conditions = ["system_operation_id IS NULL", "type IS NOT NULL AND type != ''"]
        if not include_deleted:
            conditions.append("deleted = 0")
        if not include_trash:
            conditions.append("is_trash = 0")

        query = f"SELECT DISTINCT type FROM Media WHERE {' AND '.join(conditions)} ORDER BY type ASC"  # nosec B608
        if limit is not None:
            if limit < 1:
                raise InputError("Media type limit must be positive.")
            query += " LIMIT ?"

        db = self.session
        try:
            cursor = db.execute_query(query, (limit,) if limit is not None else ())
            return [row["type"] for row in cursor.fetchall() if row["type"]]
        except (DatabaseError, sqlite3.Error) as exc:
            logger.error("Error fetching distinct media types: {}", exc, exc_info=True)
            raise DatabaseError(f"Failed fetch distinct media types: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error(
                "Unexpected error fetching distinct media types: {}",
                exc,
                exc_info=True,
            )
            raise DatabaseError(f"Unexpected error fetching distinct media types: {exc}") from exc  # noqa: TRY003

    def paginated_files(
        self,
        *,
        page: int = 1,
        results_per_page: int = 50,
    ) -> tuple[list[dict[str, Any]], int, int, int]:
        if page < 1:
            raise ValueError("Page number must be 1 or greater.")  # noqa: TRY003
        results_per_page = bounded_media_page_size(results_per_page)

        offset = (page - 1) * results_per_page
        db = self.session
        try:
            count_cursor = db.execute_query(
                "SELECT COUNT(*) AS total_items FROM Media WHERE deleted = 0 AND is_trash = 0 "
                "AND system_operation_id IS NULL"
            )
            count_result = count_cursor.fetchone()
            total_items = count_result["total_items"] if count_result else 0

            results: list[dict[str, Any]] = []
            if total_items > 0:
                items_cursor = db.execute_query(
                    """
                    SELECT
                        m.id,
                        m.title,
                        m.type,
                        m.ingestion_date,
                        m.last_modified,
                        m.chunking_status,
                        latest_source_metadata.safe_metadata AS safe_metadata
                    FROM Media m
                    LEFT JOIN (
                        SELECT media_id, safe_metadata
                        FROM (
                            SELECT
                                dv.media_id,
                                dv.safe_metadata,
                                ROW_NUMBER() OVER (
                                    PARTITION BY dv.media_id
                                    ORDER BY dv.version_number DESC, dv.id DESC
                                ) AS row_number
                            FROM DocumentVersions dv
                            WHERE dv.deleted = 0
                        ) latest_document_versions
                        WHERE row_number = 1
                    ) latest_source_metadata ON latest_source_metadata.media_id = m.id
                    WHERE m.deleted = 0
                      AND m.is_trash = 0
                      AND m.system_operation_id IS NULL
                    ORDER BY m.last_modified DESC, m.id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (results_per_page, offset),
                )
                results = []
                for row in items_cursor.fetchall():
                    item = dict(row)
                    item["safe_metadata"] = self._parse_safe_metadata(item.get("safe_metadata"))
                    results.append(item)

            total_pages = ceil(total_items / results_per_page) if total_items > 0 else 0
            return results, total_pages, page, total_items
        except DatabaseError:
            raise
        except sqlite3.Error as exc:
            logger.error("Error fetching paginated files: {}", exc, exc_info=True)
            raise DatabaseError(f"Failed pagination query: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error("Unexpected error fetching paginated files: {}", exc, exc_info=True)
            raise DatabaseError(f"Unexpected error during pagination: {exc}") from exc  # noqa: TRY003

    def paginated_trash(
        self,
        *,
        page: int = 1,
        results_per_page: int = 10,
        search: str | None = None,
    ) -> tuple[list[dict[str, Any]], int, int, int]:
        if page < 1:
            raise ValueError("Page number must be 1 or greater.")  # noqa: TRY003
        results_per_page = bounded_media_page_size(results_per_page)

        offset = (page - 1) * results_per_page
        db = self.session
        where, params = visible_trash_filter(db)
        term = (search or "").strip()
        if term:
            is_postgres = getattr(db, "backend_type", None) == BackendType.POSTGRESQL
            lower = "lower" if is_postgres else "media_unicode_lower"
            position = "strpos" if is_postgres else "instr"
            columns = ("title", "type", "CAST(id AS TEXT)", "url")
            matches = " OR ".join(f"{position}({lower}({column}), {lower}(?)) > 0" for column in columns)
            where += f" AND ({matches})"
            params += (term,) * len(columns)
        try:
            count_cursor = db.execute_query(
                f"SELECT COUNT(*) AS total_items FROM Media WHERE {where}",  # nosec B608 -- Fixed predicates.
                params,
            )
            count_row = count_cursor.fetchone()
            total_items = count_row["total_items"] if count_row else 0

            results: list[dict[str, Any]] = []
            if total_items > 0:
                items_cursor = db.execute_query(
                    f"SELECT id, title, type, uuid, trash_date FROM Media WHERE {where} "  # nosec B608 -- Fixed predicates.
                    "ORDER BY trash_date DESC, last_modified DESC, id DESC LIMIT ? OFFSET ?",
                    (*params, results_per_page, offset),
                )
                results = [dict(row) for row in items_cursor.fetchall()]

            total_pages = ceil(total_items / results_per_page) if total_items > 0 else 0
            return results, total_pages, page, total_items
        except DatabaseError:
            raise
        except sqlite3.Error as exc:
            logger.error("Error fetching paginated trash files: {}", exc, exc_info=True)
            raise DatabaseError(f"Failed trash pagination query: {exc}") from exc  # noqa: TRY003
        except Exception as exc:
            logger.error("Unexpected error fetching paginated trash files: {}", exc, exc_info=True)
            raise DatabaseError(f"Unexpected error during trash pagination: {exc}") from exc  # noqa: TRY003


__all__ = ["MediaLookupRepository", "visible_trash_filter"]
