"""Synchronous persistence helpers for chat macro metadata and runs."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date, datetime
from json import JSONDecodeError
from typing import Any

from pydantic import ValidationError

from tldw_Server_API.app.core.Chat_Macros.exceptions import MacroStorageError
from tldw_Server_API.app.core.Chat_Macros.models import MacroBranchRecord, MacroRunRecord
from tldw_Server_API.app.core.config_sections.chat import chat_erasure_enabled
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.macro_admission_schema import (
    NULL_CONTENT_FIELDS,
    require_macro_admission_catalog,
)
from tldw_Server_API.app.core.DB_Management.chacha.native_fork_store import NativeForkStoreError
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import (
    NativeAdmission,
    decode_native_admission,
    encode_native_admission,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError

_TERMINAL_RUN_STATUSES = {"completed", "failed", "cancelled"}


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def _json_loads(value: Any, default: Any, *, field_name: str) -> Any:
    if value is None or value == "":
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value))
    except (JSONDecodeError, TypeError) as exc:
        raise MacroStorageError(f"Invalid JSON in {field_name}: {exc}") from exc


def _row_to_dict(row: Any) -> dict[str, Any]:
    return dict(row)


def _normalize_datetimes(payload: dict[str, Any]) -> dict[str, Any]:
    for key, value in list(payload.items()):
        if isinstance(value, (datetime, date)):
            payload[key] = value.isoformat()
    return payload


class ChatMacroRepository:
    """Repository for chat macro registry, settings, runs, and branch records."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self.db = db

    def ensure_ready(self) -> None:
        """Verify that the expected chat macro tables are available."""
        try:
            with self.db.transaction() as conn:
                self._qualify(conn)
                conn.execute("SELECT 1 FROM chat_macro_registry LIMIT 1")
                conn.execute("SELECT 1 FROM chat_macro_settings LIMIT 1")
                conn.execute("SELECT 1 FROM chat_macro_runs LIMIT 1")
                conn.execute("SELECT 1 FROM chat_macro_run_branches LIMIT 1")
        except sqlite3.Error as exc:
            raise MacroStorageError("Unable to verify chat macro tables.") from exc

    def upsert_registry_entry(
        self,
        *,
        user_id: str,
        name: str,
        command: str,
        description: str | None,
        enabled: bool,
        source: str,
        builtin_version: int | None,
        schema_version: int,
        digest: str,
        validation_status: str,
        validation_error: str | None,
        entry_id: str | None = None,
    ) -> dict[str, Any]:
        """Insert or update one macro registry entry for a user command."""
        registry_id = entry_id or uuid.uuid4().hex
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO chat_macro_registry (
                    id, user_id, name, command, description, enabled, source,
                    builtin_version, schema_version, digest, validation_status,
                    validation_error, updated_at, deleted_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, NULL)
                ON CONFLICT(user_id, command) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    enabled = excluded.enabled,
                    source = excluded.source,
                    builtin_version = excluded.builtin_version,
                    schema_version = excluded.schema_version,
                    digest = excluded.digest,
                    validation_status = excluded.validation_status,
                    validation_error = excluded.validation_error,
                    updated_at = CURRENT_TIMESTAMP,
                    deleted_at = NULL
                """,
                (
                    registry_id,
                    user_id,
                    name,
                    command,
                    description,
                    enabled,
                    source,
                    builtin_version,
                    schema_version,
                    digest,
                    validation_status,
                    validation_error,
                ),
            )
            row = conn.execute(
                """
                SELECT *
                FROM chat_macro_registry
                WHERE user_id = ? AND command = ?
                """,
                (user_id, command),
            ).fetchone()
        if row is None:
            raise MacroStorageError("macro registry upsert did not produce a row")
        return _row_to_dict(row)

    def list_registry_entries(self, user_id: str) -> list[dict[str, Any]]:
        """List active macro registry entries for a user."""
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM chat_macro_registry
                WHERE user_id = ? AND deleted_at IS NULL
                ORDER BY command ASC
                """,
                (user_id,),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def mark_registry_entries_deleted_except(self, user_id: str, active_commands: set[str]) -> None:
        """Soft-delete active registry entries that are no longer present."""
        with self.db.transaction() as conn:
            if not active_commands:
                conn.execute(
                    """
                    UPDATE chat_macro_registry
                       SET deleted_at = CURRENT_TIMESTAMP,
                           updated_at = CURRENT_TIMESTAMP
                     WHERE user_id = ?
                       AND deleted_at IS NULL
                    """,
                    (user_id,),
                )
                return

            placeholders = ", ".join("?" for _ in active_commands)
            conn.execute(
                f"""
                UPDATE chat_macro_registry
                   SET deleted_at = CURRENT_TIMESTAMP,
                       updated_at = CURRENT_TIMESTAMP
                 WHERE user_id = ?
                   AND deleted_at IS NULL
                   AND command NOT IN ({placeholders})
                """,  # nosec B608
                (user_id, *sorted(active_commands)),
            )

    def get_settings(self, user_id: str) -> dict[str, Any]:
        """Return stored macro settings for a user, or an empty dict."""
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT settings_json FROM chat_macro_settings WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if row is None:
            return {}
        settings = _json_loads(row["settings_json"], {}, field_name="settings_json")
        return settings if isinstance(settings, dict) else {}

    def save_settings(self, user_id: str, settings: dict[str, Any]) -> dict[str, Any]:
        """Persist macro settings for a user."""
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO chat_macro_settings (user_id, settings_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id) DO UPDATE SET
                    settings_json = excluded.settings_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (user_id, _json_dumps(settings)),
            )
        return self.get_settings(user_id)

    def update_settings(
        self,
        user_id: str,
        update: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        """Apply a settings mutation under a database write lock for this user."""
        with self.db.transaction() as conn:
            # The upsert locks existing rows on PostgreSQL and acquires SQLite's
            # write lock before reading; it also handles first-use races.
            conn.execute(
                """
                INSERT INTO chat_macro_settings (user_id, settings_json, updated_at)
                VALUES (?, '{}', CURRENT_TIMESTAMP)
                ON CONFLICT(user_id) DO UPDATE SET user_id = excluded.user_id
                """,
                (user_id,),
            )
            row = conn.execute(
                "SELECT settings_json FROM chat_macro_settings WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            current = _json_loads(row["settings_json"], {}, field_name="settings_json")
            updated = update(current if isinstance(current, dict) else {})
            conn.execute(
                """
                UPDATE chat_macro_settings SET settings_json = ?, updated_at = CURRENT_TIMESTAMP
                WHERE user_id = ?
                """,
                (_json_dumps(updated), user_id),
            )
        return updated

    def _qualify(self, conn: Any) -> None:
        """Verify authority on the actual operation connection, never repair it."""
        try:
            require_macro_admission_catalog(
                conn, postgres=self.db.backend_type == BackendType.POSTGRESQL, base_ddl=self.db._CHAT_MACROS_SCHEMA_SQL
            )
        except ValueError as exc:
            raise ConflictError("native_owner_macro_catalog_invalid", entity="chat_macro_runs") from exc

    def original_admission(self, run: MacroRunRecord) -> NativeAdmission:
        """Decode only the stored original and require the configured DB owner."""
        if run.user_id != self.db.client_id:
            raise ConflictError("native_owner_mismatch", entity="chat_macro_runs")
        if run.chat_admission_json is None:
            raise ConflictError("native_owner_admission_required", entity="chat_macro_runs")
        try:
            return decode_native_admission(run.chat_admission_json, expected_client_id=run.user_id)
        except ValueError as exc:
            raise ConflictError("native_owner_macro_admission_invalid", entity="chat_macro_runs") from exc

    @contextmanager
    def admitted_run(
        self, run_id: str, *, admission: NativeAdmission | None = None
    ) -> Iterator[tuple[Any, MacroRunRecord, NativeAdmission]]:
        """Complete identity preflight, then acquire owner before the exact run lock."""
        with self.db.transaction() as preflight:
            self._qualify(preflight)
            stored = self.get_run(run_id)
        if stored is None:
            raise MacroStorageError(f"macro run not found: {run_id}")
        original = self.original_admission(stored)
        if admission is not None and admission != original:
            raise ConflictError("native_owner_mismatch", entity="chat_macro_runs")
        with self.db.transaction() as conn:
            self._qualify(conn)
            self.db.require_chat_write_admission(original, conn=conn)
            query = (
                "SELECT * FROM chat_macro_runs WHERE run_id=? AND user_id=? FOR UPDATE"
                if self.db.backend_type == BackendType.POSTGRESQL
                else "SELECT * FROM chat_macro_runs WHERE run_id=? AND user_id=?"
            )
            row = conn.execute(
                query,
                (run_id, self.db.client_id),
            ).fetchone()
            if row is None:
                raise MacroStorageError(f"macro run not found: {run_id}")
            current = self._map_run(row)
            if current.chat_admission_json != stored.chat_admission_json:
                raise ConflictError("native_owner_mismatch", entity="chat_macro_runs")
            if current.erased_epoch is not None:
                raise ConflictError("native_owner_macro_run_erased", entity="chat_macro_runs")
            yield conn, current, original

    def get_publishable_run(self, run_id: str, *, admission: NativeAdmission | None = None) -> MacroRunRecord:
        """Linearize one content publication against the original owner fence."""
        with self.admitted_run(run_id, admission=admission) as (_, run, _original):
            return run

    def _read_branches(self, run_id: str, *, conn: Any) -> list[MacroBranchRecord]:
        rows = conn.execute(
            "SELECT * FROM chat_macro_run_branches WHERE run_id=? ORDER BY created_at,step_id", (run_id,),
        ).fetchall()
        return [self._map_branch(row) for row in rows]

    def get_publishable_detail(self, run_id: str) -> tuple[MacroRunRecord, list[MacroBranchRecord]]:
        """Read a run and its branches under a single publication fence."""
        with self.admitted_run(run_id) as (conn, run, _original):
            return run, self._read_branches(run_id, conn=conn)

    def get_pre_cutover_detail(self, run_id: str) -> tuple[MacroRunRecord, list[MacroBranchRecord]]:
        """Display a predecessor run while its owner is still before erasure cutover."""
        if chat_erasure_enabled():
            raise ConflictError("native_owner_admission_required", entity="chat_macro_runs")
        with self.db.transaction() as conn:
            self._qualify(conn)
            try:
                owner = self.db.native_owners.lock(self.db.client_id, conn=conn, create=False)
            except NativeForkStoreError as exc:
                if exc.code != "native_owner_namespace_missing":
                    raise ConflictError(exc.code, entity="chat_macro_runs") from exc
                owner = None
            row = conn.execute(
                "SELECT * FROM chat_macro_runs WHERE run_id=? AND user_id=? "
                "AND chat_admission_json IS NULL AND erased_epoch IS NULL",
                (run_id, self.db.client_id),
            ).fetchone()
            if row is None:
                raise ConflictError("native_owner_admission_required", entity="chat_macro_runs")
            branches = self._read_branches(run_id, conn=conn)
            if owner is None:
                # A first owner row may have appeared while the legacy detail was read.
                owner = conn.execute(
                    "SELECT state,admission_epoch,writer_protocol_version FROM native_chat_owner_lifecycle WHERE client_id=?",
                    (self.db.client_id,),
                ).fetchone()
            if owner is not None and (
                owner["state"] != "open" or owner["admission_epoch"] != 0 or owner["writer_protocol_version"] != 0
            ):
                raise ConflictError("native_owner_admission_required", entity="chat_macro_runs")
            return self._map_run(row), branches

    def mark_run_erased(self, run_id: str, *, closed_epoch: int, conn: Any) -> None:
        """Scrub one attributable run while the exact owner closure is held."""
        state = self.db._connection_state()
        raw = getattr(conn, "_connection", conn)
        valid = raw is getattr(state, "conn", None)
        if self.db.backend_type == BackendType.POSTGRESQL:
            valid = bool(
                valid
                and getattr(conn, "_db", None) is self.db
                and getattr(state, "tx_depth", 0) > 0
                and not raw.autocommit
                and raw.info.transaction_status.name == "INTRANS"
            )
        else:
            valid = valid and bool(getattr(raw, "in_transaction", False))
        if not valid or type(closed_epoch) is not int or closed_epoch <= 0:
            raise ConflictError("native_owner_macro_cleanup_invalid", entity="chat_macro_runs")
        self._qualify(conn)
        try:
            owner = self.db.native_owners.lock(self.db.client_id, conn=conn, create=False)
        except NativeForkStoreError as exc:
            raise ConflictError(exc.code, entity="chat_macro_runs") from exc
        if owner["state"] != "erasing" or owner["admission_epoch"] != closed_epoch:
            raise ConflictError("native_owner_epoch_stale", entity="chat_macro_runs")
        query = (
            "SELECT * FROM chat_macro_runs WHERE run_id=? AND user_id=? FOR UPDATE"
            if self.db.backend_type == BackendType.POSTGRESQL
            else "SELECT * FROM chat_macro_runs WHERE run_id=? AND user_id=?"
        )
        row = conn.execute(
            query,
            (run_id, self.db.client_id),
        ).fetchone()
        if row is None:
            raise MacroStorageError(f"macro run not found: {run_id}")
        run = self._map_run(row)
        if run.chat_admission_json is None:
            raise ConflictError("native_owner_macro_legacy_attribution_required", entity="chat_macro_runs")
        original = self.original_admission(run)
        if original.owner_namespace_id != owner["owner_namespace_id"]:
            raise ConflictError("native_owner_namespace_stale", entity="chat_macro_runs")
        if original.epoch >= closed_epoch:
            raise ConflictError("native_owner_epoch_stale", entity="chat_macro_runs")
        if run.erased_epoch is not None:
            if run.erased_epoch != closed_epoch:
                raise ConflictError("native_owner_epoch_stale", entity="chat_macro_runs")
            return
        conn.execute("DELETE FROM chat_macro_run_branches WHERE run_id=?", (run_id,))
        # Only the fixed internal content-column tuple contributes SQL identifiers.
        cleared = ", ".join(name + "=NULL" for name in NULL_CONTENT_FIELDS)
        conn.execute(
            "UPDATE chat_macro_runs SET erased_epoch=?, status='cancelled',macro_name='',macro_command='',normalized_args='{}',completed_at=CURRENT_TIMESTAMP,"  # nosec B608 - fixed scrubbed column list.
            + cleared
            + " WHERE run_id=? AND user_id=?",
            (closed_epoch, run_id, self.db.client_id),
        )

    def create_run(
        self,
        *,
        user_id: str,
        macro_name: str,
        macro_command: str,
        normalized_args: dict[str, Any],
        admission: NativeAdmission,
        run_id: str | None = None,
        macro_source: str | None = None,
        macro_version: int | None = None,
        macro_digest: str | None = None,
        status: str = "pending",
        surface: str | None = None,
        conversation_id: str | None = None,
        workspace_id: str | None = None,
        acp_session_id: str | None = None,
        output_profile: str | None = None,
        context_snapshot: dict[str, Any] | None = None,
        model_selection: dict[str, Any] | None = None,
        status_message_id: str | None = None,
    ) -> MacroRunRecord:
        """Create a macro run record."""
        saved_run_id = run_id or uuid.uuid4().hex
        if not isinstance(admission, NativeAdmission):
            raise ConflictError("native_owner_admission_required", entity="chat_macro_runs")
        if user_id != self.db.client_id or admission.client_id != user_id:
            raise ConflictError("native_owner_mismatch", entity="chat_macro_runs")
        with self.db.transaction() as conn:
            self._qualify(conn)
            self.db.require_chat_write_admission(admission, conn=conn)
            conn.execute(
                """
                INSERT INTO chat_macro_runs (
                    run_id, user_id, macro_name, macro_command, macro_source,
                    macro_version, macro_digest, status, surface, conversation_id,
                    workspace_id, acp_session_id, normalized_args, output_profile,
                    context_snapshot, model_selection, status_message_id, chat_admission_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    saved_run_id,
                    user_id,
                    macro_name,
                    macro_command,
                    macro_source,
                    macro_version,
                    macro_digest,
                    status,
                    surface,
                    conversation_id,
                    workspace_id,
                    acp_session_id,
                    _json_dumps(normalized_args),
                    output_profile,
                    _json_dumps(context_snapshot) if context_snapshot is not None else None,
                    _json_dumps(model_selection) if model_selection is not None else None,
                    status_message_id,
                    encode_native_admission(admission),
                ),
            )
        run = self.get_publishable_run(saved_run_id, admission=admission)
        if run is None:
            raise MacroStorageError("macro run insert did not produce a row")
        return run

    def get_run(self, run_id: str) -> MacroRunRecord | None:
        """Fetch one macro run by id."""
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM chat_macro_runs WHERE run_id = ? AND user_id = ?",
                (run_id, self.db.client_id),
            ).fetchone()
        return self._map_run(row) if row is not None else None

    def update_run_status(
        self,
        run_id: str,
        *,
        status: str,
        error_code: str | None = None,
        error_message: str | None = None,
        status_message_id: str | None = None,
    ) -> MacroRunRecord:
        """Update run status and return the saved row."""
        with self.admitted_run(run_id) as (conn, _run, _original):
            conn.execute(
                """
                UPDATE chat_macro_runs
                   SET status = ?,
                       status_message_id = COALESCE(?, status_message_id),
                       error_code = ?,
                       error_message = ?,
                       started_at = CASE
                           WHEN ? = 'running' AND started_at IS NULL THEN CURRENT_TIMESTAMP
                           ELSE started_at
                       END,
                       completed_at = CASE
                           WHEN ? IN ('completed', 'failed', 'cancelled') THEN CURRENT_TIMESTAMP
                           ELSE completed_at
                       END
                 WHERE run_id = ?
                   AND status NOT IN ('completed', 'failed', 'cancelled')
                   AND (status != 'cancel_requested' OR ? IN ('cancelled', 'failed'))
                """,
                (
                    status,
                    status_message_id,
                    error_code,
                    error_message,
                    status,
                    status,
                    run_id,
                    status,
                ),
            )
            row = conn.execute(
                "SELECT * FROM chat_macro_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise MacroStorageError(f"macro run not found: {run_id}")
        return self._map_run(row)

    def request_cancel(self, run_id: str) -> MacroRunRecord:
        """Mark a run as cancel-requested."""
        with self.admitted_run(run_id) as (conn, _run, _original):
            conn.execute(
                """
                UPDATE chat_macro_runs
                   SET status = 'cancel_requested',
                       cancel_requested_at = COALESCE(cancel_requested_at, CURRENT_TIMESTAMP)
                 WHERE run_id = ?
                   AND status NOT IN ('completed', 'failed', 'cancelled')
                """,
                (run_id,),
            )
            row = conn.execute(
                "SELECT * FROM chat_macro_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise MacroStorageError(f"macro run not found: {run_id}")
        return self._map_run(row)

    def upsert_branch(
        self,
        run_id: str,
        *,
        step_id: str,
        label: str | None = None,
        status: str = "pending",
        output_text: str | None = None,
        branch_id: str | None = None,
        attempt_count: int = 0,
        prompt_digest: str | None = None,
        citations: list[Any] | None = None,
        usage: dict[str, Any] | None = None,
        acp_child_session_id: str | None = None,
        retained: bool = False,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> MacroBranchRecord:
        """Insert or update a branch record for one run step."""
        saved_branch_id = branch_id or uuid.uuid4().hex
        with self.admitted_run(run_id) as (conn, _run, _original):
            conn.execute(
                """
                INSERT INTO chat_macro_run_branches (
                    branch_id, run_id, step_id, label, status, attempt_count,
                    prompt_digest, output_text, citations, usage,
                    acp_child_session_id, retained, error_code, error_message,
                    completed_at
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    CASE WHEN ? IN ('completed', 'failed', 'cancelled') THEN CURRENT_TIMESTAMP ELSE NULL END
                )
                ON CONFLICT(run_id, step_id) DO UPDATE SET
                    label = excluded.label,
                    status = excluded.status,
                    attempt_count = excluded.attempt_count,
                    prompt_digest = excluded.prompt_digest,
                    output_text = excluded.output_text,
                    citations = excluded.citations,
                    usage = excluded.usage,
                    acp_child_session_id = excluded.acp_child_session_id,
                    retained = excluded.retained,
                    error_code = excluded.error_code,
                    error_message = excluded.error_message,
                    completed_at = excluded.completed_at
                """,
                (
                    saved_branch_id,
                    run_id,
                    step_id,
                    label,
                    status,
                    attempt_count,
                    prompt_digest,
                    output_text,
                    _json_dumps(citations or []),
                    _json_dumps(usage or {}),
                    acp_child_session_id,
                    retained,
                    error_code,
                    error_message,
                    status,
                ),
            )
            row = conn.execute(
                """
                SELECT *
                FROM chat_macro_run_branches
                WHERE run_id = ? AND step_id = ?
                """,
                (run_id, step_id),
            ).fetchone()
        if row is None:
            raise MacroStorageError("macro branch upsert did not produce a row")
        return self._map_branch(row)

    def list_branches(self, run_id: str) -> list[MacroBranchRecord]:
        """List branch records for a run."""
        with self.admitted_run(run_id) as (conn, _run, _original):
            return self._read_branches(run_id, conn=conn)

    def store_final_output(
        self,
        run_id: str,
        *,
        final_output: str,
        final_output_format: str,
    ) -> MacroRunRecord:
        """Store the final output generated by a macro run."""
        with self.admitted_run(run_id) as (conn, _run, _original):
            cursor = conn.execute(
                """
                UPDATE chat_macro_runs
                   SET final_output = ?,
                       final_output_format = ?
                 WHERE run_id = ?
                """,
                (final_output, final_output_format, run_id),
            )
        if cursor.rowcount == 0:
            raise MacroStorageError(f"macro run not found: {run_id}")
        return self.get_publishable_run(run_id, admission=_original)

    def mark_final_posted(
        self,
        run_id: str,
        *,
        final_message_id: str,
        post_idempotency_key: str,
    ) -> MacroRunRecord:
        """Record the final chat message created for a macro run."""
        with self.admitted_run(run_id) as (conn, _run, _original):
            cursor = conn.execute(
                """
                UPDATE chat_macro_runs
                   SET final_message_id = ?,
                       final_post_status = 'posted',
                       post_idempotency_key = ?
                 WHERE run_id = ?
                   AND final_message_id IS NULL
                   AND post_idempotency_key IS NULL
                """,
                (final_message_id, post_idempotency_key, run_id),
            )
            row = conn.execute(
                "SELECT * FROM chat_macro_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise MacroStorageError(f"macro run not found: {run_id}")
        if cursor.rowcount == 0:
            existing_message_id = row["final_message_id"]
            existing_key = row["post_idempotency_key"]
            if existing_key == post_idempotency_key and existing_message_id == final_message_id:
                return self._map_run(row)
            if existing_key == post_idempotency_key:
                raise MacroStorageError(
                    "post idempotency key is already linked to a different final_message_id"
                )
            raise MacroStorageError("macro run already posted with a different idempotency key")
        return self._map_run(row)

    @staticmethod
    def _map_run(row: Any) -> MacroRunRecord:
        try:
            payload = _normalize_datetimes(_row_to_dict(row))
            payload["normalized_args"] = _json_loads(
                payload.get("normalized_args"), {}, field_name="normalized_args"
            )
            payload["context_snapshot"] = _json_loads(
                payload.get("context_snapshot"), None, field_name="context_snapshot"
            )
            payload["model_selection"] = _json_loads(
                payload.get("model_selection"), None, field_name="model_selection"
            )
            payload["source_surface"] = payload.get("surface")
            return MacroRunRecord(**payload)
        except MacroStorageError:
            raise
        except (TypeError, ValueError, ValidationError) as exc:
            raise MacroStorageError(f"Invalid macro run row: {exc}") from exc

    @staticmethod
    def _map_branch(row: Any) -> MacroBranchRecord:
        try:
            payload = _normalize_datetimes(_row_to_dict(row))
            payload["citations"] = _json_loads(payload.get("citations"), [], field_name="citations")
            payload["usage"] = _json_loads(payload.get("usage"), {}, field_name="usage")
            return MacroBranchRecord(**payload)
        except MacroStorageError:
            raise
        except (TypeError, ValueError, ValidationError) as exc:
            raise MacroStorageError(f"Invalid macro branch row: {exc}") from exc
