"""Synchronous persistence helpers for chat macro metadata and runs."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable
from datetime import date, datetime
from json import JSONDecodeError
from typing import Any

from pydantic import ValidationError

from tldw_Server_API.app.core.Chat_Macros.exceptions import MacroStorageError
from tldw_Server_API.app.core.Chat_Macros.models import MacroBranchRecord, MacroRunRecord
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

_TERMINAL_RUN_STATUSES = {"completed", "failed", "cancelled"}
_VALID_ACP_HISTORY_STATUSES = {"none", "saved", "expired", "unavailable"}
_VALID_ACP_RUNTIME_STATUSES = {"not_created", "creating", "active", "stopping", "stopped", "unknown"}
_ACP_RUNTIME_STATUS_RANK = {
    "not_created": 0,
    "creating": 1,
    "active": 2,
    "stopping": 3,
    "unknown": 4,
    "stopped": 5,
}
_ACP_RUNTIME_RANK_CASE = (
    "CASE acp_runtime_status "
    "WHEN 'not_created' THEN 0 "
    "WHEN 'creating' THEN 1 "
    "WHEN 'active' THEN 2 "
    "WHEN 'stopping' THEN 3 "
    "WHEN 'unknown' THEN 4 "
    "WHEN 'stopped' THEN 5 "
    "ELSE 0 END"
)
_UNSET: Any = object()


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

    def create_run(
        self,
        *,
        user_id: str,
        macro_name: str,
        macro_command: str,
        normalized_args: dict[str, Any],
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
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO chat_macro_runs (
                    run_id, user_id, macro_name, macro_command, macro_source,
                    macro_version, macro_digest, status, surface, conversation_id,
                    workspace_id, acp_session_id, normalized_args, output_profile,
                    context_snapshot, model_selection, status_message_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                ),
            )
        run = self.get_run(saved_run_id)
        if run is None:
            raise MacroStorageError("macro run insert did not produce a row")
        return run

    def get_run(self, run_id: str) -> MacroRunRecord | None:
        """Fetch one macro run by id."""
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM chat_macro_runs WHERE run_id = ?",
                (run_id,),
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
        with self.db.transaction() as conn:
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
        with self.db.transaction() as conn:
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
        execution_strategy: str | None = None,
        fallback_reason: str | None = None,
        retention_intent: bool | None = None,
        retention_source: str | None = None,
        acp_root_session_id: str | None = None,
        acp_latest_session_id: str | None = None,
        acp_generation: int | None = None,
        acp_history_revision: int | None = None,
        acp_history_status: str | None = None,
        acp_runtime_status: str | None = None,
        acp_active_receipt_id: str | None = None,
        acp_cleanup_receipt_id: str | None = None,
        acp_history_expires_at: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        min_acp_generation: int | None = None,
    ) -> MacroBranchRecord:
        """Insert or update a branch record for one run step without clobbering linked refs."""
        if min_acp_generation is not None and (
            isinstance(min_acp_generation, bool)
            or not isinstance(min_acp_generation, int)
            or min_acp_generation < 0
        ):
            raise ValueError("min_acp_generation must be a non-negative integer")
        saved_branch_id = branch_id or uuid.uuid4().hex
        is_explicit_generation = 1 if acp_generation is not None else 0
        insert_generation = 0 if acp_generation is None else acp_generation
        insert_history_revision = 0 if acp_history_revision is None else acp_history_revision
        insert_history_status = "none" if acp_history_status is None else acp_history_status
        insert_runtime_status = "not_created" if acp_runtime_status is None else acp_runtime_status
        base_sql = """
                INSERT INTO chat_macro_run_branches (
                    branch_id, run_id, step_id, label, status, attempt_count,
                    prompt_digest, output_text, citations, usage,
                    acp_child_session_id, retained,
                    execution_strategy, fallback_reason, retention_intent, retention_source,
                    acp_root_session_id, acp_latest_session_id,
                    acp_generation, acp_history_revision,
                    acp_history_status, acp_runtime_status,
                    acp_active_receipt_id, acp_cleanup_receipt_id, acp_history_expires_at,
                    error_code, error_message, completed_at
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?,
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
                    acp_child_session_id = COALESCE(
                        chat_macro_run_branches.acp_child_session_id, excluded.acp_child_session_id
                    ),
                    retained = excluded.retained,
                    execution_strategy = COALESCE(
                        excluded.execution_strategy, chat_macro_run_branches.execution_strategy
                    ),
                    fallback_reason = COALESCE(
                        excluded.fallback_reason, chat_macro_run_branches.fallback_reason
                    ),
                    retention_intent = COALESCE(
                        excluded.retention_intent, chat_macro_run_branches.retention_intent
                    ),
                    retention_source = COALESCE(
                        excluded.retention_source, chat_macro_run_branches.retention_source
                    ),
                    acp_root_session_id = COALESCE(
                        chat_macro_run_branches.acp_root_session_id, excluded.acp_root_session_id
                    ),
                    acp_latest_session_id = CASE
                        WHEN ? = 1 AND excluded.acp_generation < chat_macro_run_branches.acp_generation
                            THEN chat_macro_run_branches.acp_latest_session_id
                        ELSE COALESCE(excluded.acp_latest_session_id, chat_macro_run_branches.acp_latest_session_id)
                    END,
                    acp_generation = CASE
                        WHEN excluded.acp_generation > chat_macro_run_branches.acp_generation
                            THEN excluded.acp_generation
                        ELSE chat_macro_run_branches.acp_generation
                    END,
                    acp_history_revision = CASE
                        WHEN excluded.acp_generation < chat_macro_run_branches.acp_generation AND ? = 1
                            THEN chat_macro_run_branches.acp_history_revision
                        WHEN excluded.acp_history_revision > chat_macro_run_branches.acp_history_revision
                            THEN excluded.acp_history_revision
                        ELSE chat_macro_run_branches.acp_history_revision
                    END,
                    acp_history_status = CASE
                        WHEN ? = 1 AND excluded.acp_generation < chat_macro_run_branches.acp_generation
                            THEN chat_macro_run_branches.acp_history_status
                        ELSE COALESCE(?, chat_macro_run_branches.acp_history_status)
                    END,
                    acp_runtime_status = CASE
                        WHEN ? = 1 AND excluded.acp_generation < chat_macro_run_branches.acp_generation
                            THEN chat_macro_run_branches.acp_runtime_status
                        ELSE COALESCE(?, chat_macro_run_branches.acp_runtime_status)
                    END,
                    acp_active_receipt_id = CASE
                        WHEN ? = 1 AND excluded.acp_generation < chat_macro_run_branches.acp_generation
                            THEN chat_macro_run_branches.acp_active_receipt_id
                        ELSE COALESCE(excluded.acp_active_receipt_id, chat_macro_run_branches.acp_active_receipt_id)
                    END,
                    acp_cleanup_receipt_id = CASE
                        WHEN ? = 1 AND excluded.acp_generation < chat_macro_run_branches.acp_generation
                            THEN chat_macro_run_branches.acp_cleanup_receipt_id
                        ELSE COALESCE(excluded.acp_cleanup_receipt_id, chat_macro_run_branches.acp_cleanup_receipt_id)
                    END,
                    acp_history_expires_at = CASE
                        WHEN ? = 1 AND excluded.acp_generation < chat_macro_run_branches.acp_generation
                            THEN chat_macro_run_branches.acp_history_expires_at
                        ELSE COALESCE(excluded.acp_history_expires_at, chat_macro_run_branches.acp_history_expires_at)
                    END,
                    error_code = excluded.error_code,
                    error_message = excluded.error_message,
                    completed_at = excluded.completed_at
                """
        guarded_sql = base_sql + "\nWHERE chat_macro_run_branches.acp_generation <= ?"
        params: tuple[Any, ...] = (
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
            execution_strategy,
            fallback_reason,
            retention_intent,
            retention_source,
            acp_root_session_id,
            acp_latest_session_id,
            insert_generation,
            insert_history_revision,
            insert_history_status,
            insert_runtime_status,
            acp_active_receipt_id,
            acp_cleanup_receipt_id,
            acp_history_expires_at,
            error_code,
            error_message,
            status,
            is_explicit_generation,
            is_explicit_generation,
            is_explicit_generation,
            acp_history_status,
            is_explicit_generation,
            acp_runtime_status,
            is_explicit_generation,
            is_explicit_generation,
            is_explicit_generation,
        )
        with self.db.transaction() as conn:
            if min_acp_generation is not None:
                conn.execute(guarded_sql, (*params, min_acp_generation))
            else:
                conn.execute(base_sql, params)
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

    def advance_acp_head(
        self,
        run_id: str,
        branch_id: str,
        expected_generation: int,
        expected_history_revision: int,
        session_id: str,
        receipt_id: str,
        *,
        new_generation: int | None = None,
        new_history_revision: int | None = None,
        root_session_id: str | None = None,
        user_id: str | None = None,
        acp_history_status: str = _UNSET,
        acp_runtime_status: str = _UNSET,
        acp_history_expires_at: str | None = _UNSET,
        clear_cleanup_receipt_id: bool = False,
    ) -> bool:
        """Atomically advance a branch's linked ACP head while preserving its original session refs."""
        if (
            isinstance(expected_generation, bool)
            or not isinstance(expected_generation, int)
            or isinstance(expected_history_revision, bool)
            or not isinstance(expected_history_revision, int)
            or (
                new_generation is not None and (isinstance(new_generation, bool) or not isinstance(new_generation, int))
            )
            or (
                new_history_revision is not None
                and (isinstance(new_history_revision, bool) or not isinstance(new_history_revision, int))
            )
            or expected_generation < 0
            or expected_history_revision < 0
            or not session_id.strip()
            or not receipt_id.strip()
            or (
                root_session_id is not None
                and (not isinstance(root_session_id, str) or not root_session_id.strip())
            )
            or (user_id is not None and (not isinstance(user_id, str) or not user_id.strip()))
        ):
            raise ValueError("invalid ACP head advance arguments")
        if acp_history_status is not _UNSET and acp_history_status not in _VALID_ACP_HISTORY_STATUSES:
            raise ValueError("invalid acp_history_status")
        if acp_runtime_status is not _UNSET and acp_runtime_status not in _VALID_ACP_RUNTIME_STATUSES:
            raise ValueError("invalid acp_runtime_status")
        target_generation = expected_generation + 1 if new_generation is None else new_generation
        if target_generation < expected_generation or target_generation < 1:
            raise ValueError("new_generation must not regress acp_generation")
        target_history_revision = (
            expected_history_revision + 1 if new_history_revision is None else new_history_revision
        )
        if target_history_revision < expected_history_revision:
            raise ValueError("new_history_revision must not regress acp_history_revision")
        assignments = [
            "acp_child_session_id = COALESCE(acp_child_session_id, ?)",
            "acp_root_session_id = COALESCE(acp_root_session_id, ?)",
            "acp_latest_session_id = ?",
            "acp_generation = ?",
            "acp_history_revision = ?",
            "acp_active_receipt_id = ?",
        ]
        params: list[Any] = [
            session_id,
            root_session_id or session_id,
            session_id,
            target_generation,
            target_history_revision,
            receipt_id,
        ]
        if acp_history_status is not _UNSET:
            assignments.append("acp_history_status = ?")
            params.append(acp_history_status)
        if acp_runtime_status is not _UNSET:
            assignments.append("acp_runtime_status = ?")
            params.append(acp_runtime_status)
        if acp_history_expires_at is not _UNSET:
            assignments.append("acp_history_expires_at = ?")
            params.append(acp_history_expires_at)
        if clear_cleanup_receipt_id:
            assignments.append("acp_cleanup_receipt_id = NULL")
        params.extend([run_id, branch_id, expected_generation, expected_history_revision])
        user_clause = ""
        if user_id is not None:
            user_clause = (
                " AND EXISTS (SELECT 1 FROM chat_macro_runs r"
                " WHERE r.run_id = chat_macro_run_branches.run_id AND r.user_id = ?)"
            )
            params.append(user_id)
        set_sql = ", ".join(assignments)
        with self.db.transaction() as conn:
            cursor = conn.execute(
                f"""
                UPDATE chat_macro_run_branches
                   SET {set_sql}
                 WHERE run_id = ?
                   AND branch_id = ?
                   AND acp_generation = ?
                   AND acp_history_revision = ?{user_clause}
                """,  # nosec B608  # static column names with bound parameters
                tuple(params),
            )
        return cursor.rowcount == 1

    def sync_acp_branch_projection(
        self,
        run_id: str,
        branch_id: str,
        *,
        acp_generation: int,
        acp_history_revision: int,
        acp_latest_session_id: str | None = _UNSET,
        acp_root_session_id: str | None = _UNSET,
        acp_history_status: str = _UNSET,
        acp_runtime_status: str = _UNSET,
        acp_active_receipt_id: str | None = _UNSET,
        acp_cleanup_receipt_id: str | None = _UNSET,
        clear_cleanup_receipt_id: bool = False,
        acp_history_expires_at: str | None = _UNSET,
        user_id: str | None = None,
    ) -> bool:
        """Monotonically sync sanitized ACP lifecycle metadata without altering macro output or status."""
        if (
            isinstance(acp_generation, bool)
            or not isinstance(acp_generation, int)
            or isinstance(acp_history_revision, bool)
            or not isinstance(acp_history_revision, int)
            or acp_generation < 0
            or acp_history_revision < 0
            or (user_id is not None and (not isinstance(user_id, str) or not user_id.strip()))
        ):
            raise ValueError("invalid ACP projection arguments")
        if acp_history_status is not _UNSET and acp_history_status not in _VALID_ACP_HISTORY_STATUSES:
            raise ValueError("invalid acp_history_status")
        if acp_runtime_status is not _UNSET and acp_runtime_status not in _VALID_ACP_RUNTIME_STATUSES:
            raise ValueError("invalid acp_runtime_status")

        assignments: list[str] = [
            "acp_generation = CASE WHEN ? > acp_generation THEN ? ELSE acp_generation END",
            "acp_history_revision = CASE WHEN ? > acp_history_revision THEN ? ELSE acp_history_revision END",
        ]
        params: list[Any] = [acp_generation, acp_generation, acp_history_revision, acp_history_revision]

        if acp_latest_session_id is not _UNSET:
            assignments.append("acp_latest_session_id = COALESCE(?, acp_latest_session_id)")
            params.append(acp_latest_session_id)
        if acp_root_session_id is not _UNSET and acp_root_session_id is not None:
            assignments.append("acp_root_session_id = COALESCE(acp_root_session_id, ?)")
            params.append(acp_root_session_id)
        if acp_history_status is not _UNSET:
            assignments.append("acp_history_status = ?")
            params.append(acp_history_status)
        if acp_runtime_status is not _UNSET:
            assignments.append("acp_runtime_status = ?")
            params.append(acp_runtime_status)
        if acp_active_receipt_id is not _UNSET:
            assignments.append("acp_active_receipt_id = ?")
            params.append(acp_active_receipt_id)
        if clear_cleanup_receipt_id:
            assignments.append("acp_cleanup_receipt_id = NULL")
        elif acp_cleanup_receipt_id is not _UNSET:
            assignments.append("acp_cleanup_receipt_id = ?")
            params.append(acp_cleanup_receipt_id)
        if acp_history_expires_at is not _UNSET:
            assignments.append("acp_history_expires_at = ?")
            params.append(acp_history_expires_at)

        params.extend([run_id, branch_id, acp_generation, acp_generation, acp_history_revision])
        if acp_runtime_status is not _UNSET:
            target_rank = _ACP_RUNTIME_STATUS_RANK[acp_runtime_status]
            equal_gen_rev_clause = (
                f"acp_generation = ? AND acp_history_revision = ? AND {_ACP_RUNTIME_RANK_CASE} <= ?"
            )
            params.extend([acp_generation, acp_history_revision, target_rank])
        else:
            equal_gen_rev_clause = "acp_generation = ? AND acp_history_revision = ?"
            params.extend([acp_generation, acp_history_revision])

        user_clause = ""
        if user_id is not None:
            user_clause = (
                " AND EXISTS (SELECT 1 FROM chat_macro_runs r"
                " WHERE r.run_id = chat_macro_run_branches.run_id AND r.user_id = ?)"
            )
            params.append(user_id)

        set_sql = ", ".join(assignments)
        with self.db.transaction() as conn:
            cursor = conn.execute(
                f"""
                UPDATE chat_macro_run_branches
                   SET {set_sql}
                 WHERE run_id = ?
                   AND branch_id = ?
                   AND (
                       acp_generation < ?
                       OR (acp_generation = ? AND acp_history_revision < ?)
                       OR ({equal_gen_rev_clause})
                   ){user_clause}
                """,  # nosec B608  # static column names with bound parameters
                tuple(params),
            )
        return cursor.rowcount == 1

    def get_branch(self, run_id: str, branch_id: str) -> MacroBranchRecord | None:
        """Fetch one branch record by run and branch id."""
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM chat_macro_run_branches
                WHERE run_id = ? AND branch_id = ?
                """,
                (run_id, branch_id),
            ).fetchone()
        return self._map_branch(row) if row is not None else None

    def list_branches(self, run_id: str) -> list[MacroBranchRecord]:
        """List branch records for a run."""
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM chat_macro_run_branches
                WHERE run_id = ?
                ORDER BY created_at ASC, step_id ASC
                """,
                (run_id,),
            ).fetchall()
        return [self._map_branch(row) for row in rows]

    def store_final_output(
        self,
        run_id: str,
        *,
        final_output: str,
        final_output_format: str,
    ) -> MacroRunRecord:
        """Store the final output generated by a macro run."""
        with self.db.transaction() as conn:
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
        run = self.get_run(run_id)
        if run is None:
            raise MacroStorageError(f"macro run not found: {run_id}")
        return run

    def mark_final_posted(
        self,
        run_id: str,
        *,
        final_message_id: str,
        post_idempotency_key: str,
    ) -> MacroRunRecord:
        """Record the final chat message created for a macro run."""
        with self.db.transaction() as conn:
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
