"""Persistence operations for Web Clipper note sidecars."""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendType,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import BackendConnectionWrapper


class NoteClipperStore:
    """Clipper documents: lookup, save, analysis updates and locking."""

    def __init__(self, ctx: ChaChaContext) -> None:
        self._ctx = ctx

    def lock_note_clipper_state(self, clip_id: str, *, conn: Any) -> tuple[dict, dict] | None:
        """Lock the live owner note before its sidecar, as note delete/restore also do."""
        postgres = self._ctx.backend_type == BackendType.POSTGRESQL
        owner = "client_id = ? AND " if postgres else ""
        params = (self._ctx.client_id,) if postgres else ()
        lock = " FOR UPDATE" if postgres else ""
        query = (
            f"SELECT * FROM notes WHERE {owner}deleted = ? AND id = "  # nosec B608 - fixed owner predicate and lock
            f"(SELECT note_id FROM note_clipper_documents WHERE {owner}clip_id = ? AND deleted = ?){lock}"
        )
        live = False if postgres else 0
        note = conn.execute(query, (*params, live, *params, clip_id, live)).fetchone()
        if note is None:
            return None
        document = self._fetch_note_clipper_document_row(column="clip_id", value=clip_id, conn=conn)
        if document is None or document["note_id"] != note["id"]:
            return None
        return dict(note), document

    @staticmethod
    def _serialize_note_clipper_json_field(value: Any, field_name: str) -> str:
        if value is None:
            return "{}"
        if isinstance(value, str):
            try:
                json.loads(value)
            except json.JSONDecodeError as exc:
                raise InputError(f"{field_name} must be valid JSON when provided as a string.") from exc
            return value
        if isinstance(value, (dict, list)):
            try:
                return json.dumps(value)
            except TypeError as exc:
                raise InputError(f"{field_name} must be JSON serializable.") from exc
        raise InputError(f"{field_name} must be a mapping, list, JSON string, or None.")

    @staticmethod
    def _is_canonical_uuid4(value: str) -> bool:
        try:
            parsed = uuid.UUID(value)
        except (AttributeError, ValueError):
            return False
        return parsed.version == 4 and str(parsed) == value

    def _fetch_note_clipper_document_row(
        self,
        *,
        column: str,
        value: str,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
        include_deleted: bool = False,
    ) -> dict[str, Any] | None:
        if column not in {"clip_id", "note_id"}:
            raise InputError("Unsupported note clipper document lookup column.")
        owner_clause = "client_id = ? AND " if self._ctx.backend_type == BackendType.POSTGRESQL else ""
        query = f"SELECT * FROM note_clipper_documents WHERE {owner_clause}{column} = ?"  # nosec B608
        params: list[Any] = []
        if owner_clause:
            params.append(self._ctx.client_id)
        params.append(value)
        if not include_deleted:
            query += " AND deleted = ?"
            params.append(False if self._ctx.backend_type == BackendType.POSTGRESQL else 0)
        if conn is None:
            cursor = self._ctx.execute_query(query, tuple(params), read_only=True)
        else:
            prepared_query, prepared_params = self._ctx.prepare_statement(query, tuple(params))
            cursor = conn.execute(prepared_query, prepared_params or ())
        row = cursor.fetchone()
        return self._ctx.deserialize_row_fields(
            row,
            ["capture_metadata_json", "analysis_json", "content_budget_json"],
        ) if row else None

    def get_note_clipper_document_by_clip_id(self, clip_id: str) -> dict[str, Any] | None:
        """Return the active clipper document for a clip id."""
        return self._fetch_note_clipper_document_row(column="clip_id", value=clip_id)

    def get_note_clipper_document_by_note_id(self, note_id: str) -> dict[str, Any] | None:
        """Return the active clipper document for a note id."""
        return self._fetch_note_clipper_document_row(column="note_id", value=note_id)

    def upsert_note_clipper_document(
        self,
        *,
        clip_id: str,
        note_id: str,
        clip_type: str,
        source_url: str | None = None,
        source_title: str | None = None,
        capture_metadata: dict[str, Any] | list[Any] | str | None = None,
        enrichments: dict[str, Any] | list[Any] | str | None = None,
        content_budget: dict[str, Any] | list[Any] | str | None = None,
        source_note_version: int | None = None,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
    ) -> dict[str, Any]:
        normalized_clip_id = str(clip_id).strip()
        normalized_note_id = str(note_id).strip()
        normalized_clip_type = str(clip_type).strip()
        if not normalized_clip_id or not normalized_note_id:
            raise InputError("clip_id and note_id are required.")
        if not self._is_canonical_uuid4(normalized_note_id):
            raise InputError("note_id must be a canonical UUIDv4 string.")
        if not normalized_clip_type:
            raise InputError("clip_type cannot be empty.")
        if source_note_version is not None and (not isinstance(source_note_version, int) or source_note_version < 1):
            raise InputError("source_note_version must be an integer >= 1 when provided.")

        now = self._ctx.utc_now_iso()
        capture_metadata_json = self._serialize_note_clipper_json_field(capture_metadata, "capture_metadata")
        analysis_json = self._serialize_note_clipper_json_field(enrichments, "enrichments")
        content_budget_json = self._serialize_note_clipper_json_field(content_budget, "content_budget")
        deleted_value = False if self._ctx.backend_type == BackendType.POSTGRESQL else 0
        postgres = self._ctx.backend_type == BackendType.POSTGRESQL
        if postgres:
            query = (
                "INSERT INTO note_clipper_documents ("
                "client_id, clip_id, note_id, clip_type, source_url, source_title, capture_metadata_json, "
                "analysis_json, content_budget_json, source_note_version, created_at, last_modified, deleted"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(client_id, clip_id) DO UPDATE SET "
                "clip_type = excluded.clip_type, "
                "source_url = excluded.source_url, "
                "source_title = excluded.source_title, "
                "capture_metadata_json = excluded.capture_metadata_json, "
                "analysis_json = excluded.analysis_json, "
                "content_budget_json = excluded.content_budget_json, "
                "source_note_version = excluded.source_note_version, "
                "last_modified = excluded.last_modified, "
                "deleted = excluded.deleted"
            )
        else:
            query = (
                "INSERT INTO note_clipper_documents ("
                "clip_id, note_id, clip_type, source_url, source_title, capture_metadata_json, "
                "analysis_json, content_budget_json, source_note_version, created_at, last_modified, deleted"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(clip_id) DO UPDATE SET "
                "clip_type = excluded.clip_type, "
                "source_url = excluded.source_url, "
                "source_title = excluded.source_title, "
                "capture_metadata_json = excluded.capture_metadata_json, "
                "analysis_json = excluded.analysis_json, "
                "content_budget_json = excluded.content_budget_json, "
                "source_note_version = excluded.source_note_version, "
                "last_modified = excluded.last_modified, "
                "deleted = excluded.deleted"
            )
        # A delayed save can finish its status write after a newer capture committed.
        query += (
            " WHERE note_clipper_documents.source_note_version IS NULL "
            "OR excluded.source_note_version IS NULL "
            "OR note_clipper_documents.source_note_version <= excluded.source_note_version"
        )
        params = (
            *((self._ctx.client_id,) if postgres else ()),
            normalized_clip_id,
            normalized_note_id,
            normalized_clip_type,
            source_url,
            source_title,
            capture_metadata_json,
            analysis_json,
            content_budget_json,
            source_note_version,
            now,
            now,
            deleted_value,
        )

        def _execute(inner_conn: sqlite3.Connection | BackendConnectionWrapper) -> dict[str, Any]:
            owner_clause = "client_id = ? AND " if postgres else ""
            owner_params: tuple[Any, ...] = (self._ctx.client_id,) if postgres else ()
            existing_mapping = inner_conn.execute(
                f"SELECT note_id FROM note_clipper_documents WHERE {owner_clause}clip_id = ?",  # nosec B608
                (*owner_params, normalized_clip_id),
            ).fetchone()
            if (
                existing_mapping is not None
                and str(existing_mapping["note_id"]) != normalized_note_id
            ):
                raise ConflictError(
                    "Clip ID is already mapped to a different canonical note.",
                    entity="note_clipper_documents",
                    entity_id=normalized_clip_id,
                )
            note_row = inner_conn.execute(
                f"SELECT id FROM notes WHERE {owner_clause}id = ? AND deleted = ?",  # nosec B608
                (
                    *owner_params,
                    normalized_note_id,
                    False if self._ctx.backend_type == BackendType.POSTGRESQL else 0,
                ),
            ).fetchone()
            if note_row is None:
                raise ConflictError(
                    "Canonical note not found or deleted.",
                    entity="notes",
                    entity_id=normalized_note_id,
                )
            prepared_query, prepared_params = self._ctx.prepare_statement(query, params)
            inner_conn.execute(prepared_query, prepared_params or ())
            document = self._fetch_note_clipper_document_row(
                column="clip_id",
                value=normalized_clip_id,
                conn=inner_conn,
            )
            if document is None:
                raise CharactersRAGDBError(
                    f"Failed to read web clipper document for clip ID '{normalized_clip_id}'."
                )
            return document

        if conn is None:
            with self._ctx.transaction() as transaction_conn:
                return _execute(transaction_conn)
        return _execute(conn)

    def record_note_clipper_save_outcome(
        self,
        *,
        clip_id: str,
        note_id: str,
        expected_pending_budget: dict[str, Any],
        content_budget: dict[str, Any],
    ) -> bool:
        """Replace the uniquely marked budget of the capture that produced the outcome."""
        postgres = self._ctx.backend_type == BackendType.POSTGRESQL
        owner_clause = " AND client_id = ?" if postgres else ""
        owner_params = (self._ctx.client_id,) if postgres else ()
        with self._ctx.transaction() as conn:
            result = conn.execute(
                "UPDATE note_clipper_documents SET content_budget_json = ?, last_modified = ? "
                "WHERE clip_id = ? AND note_id = ? AND content_budget_json = ? "
                f"AND deleted = ?{owner_clause}",  # nosec B608 - fixed owner clause.
                (
                    self._serialize_note_clipper_json_field(content_budget, "content_budget"),
                    self._ctx.utc_now_iso(),
                    clip_id,
                    note_id,
                    self._serialize_note_clipper_json_field(expected_pending_budget, "content_budget"),
                    False if postgres else 0,
                    *owner_params,
                ),
            )
            return bool(result.rowcount == 1)

    def update_note_clipper_analysis(
        self,
        *,
        clip_id: str,
        note_id: str,
        enrichments: dict[str, Any],
        source_note_version: int,
        conn: sqlite3.Connection | BackendConnectionWrapper,
    ) -> None:
        """Update a live clip's analysis on the note checkout, without replacing its capture budget."""
        postgres = self._ctx.backend_type == BackendType.POSTGRESQL
        owner_clause = " AND client_id = ?" if postgres else ""
        owner_params = (self._ctx.client_id,) if postgres else ()
        result = conn.execute(
            "UPDATE note_clipper_documents SET analysis_json = ?, source_note_version = ?, last_modified = ? "
            f"WHERE clip_id = ? AND note_id = ? AND deleted = ?{owner_clause}",  # nosec B608 - fixed owner clause.
            (
                self._serialize_note_clipper_json_field(enrichments, "enrichments"),
                source_note_version,
                self._ctx.utc_now_iso(),
                clip_id,
                note_id,
                False if postgres else 0,
                *owner_params,
            ),
        )
        if result.rowcount != 1:
            raise ConflictError("Clip document not found.", entity="note_clipper_documents", entity_id=clip_id)
