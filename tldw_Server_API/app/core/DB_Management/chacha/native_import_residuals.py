"""Bounded redaction of managed Chatbook import copies in the owner ChaCha store."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject, execution_json
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

from .native_ownership_types import decode_native_admission

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


_UNQUALIFIED = "native_erasure_import_copy_unqualified"
_EXTERNAL_UNQUALIFIED = "native_erasure_import_external_copy_unqualified"
_ACTIVE_STATES = frozenset({"pending", "validating", "in_progress"})
_TERMINAL_STATES = frozenset({"cancelled", "completed", "failed"})
_RESIDUALS_SQL = (
    "FROM import_jobs WHERE user_id=? AND (metadata IS NULL OR metadata<>? OR error_message IS NOT NULL "
    "OR COALESCE(conflicts, '[]') <> '[]' OR COALESCE(warnings, '[]') <> '[]' "
    "OR status IS NULL OR status NOT IN ('cancelled','completed','failed') "
    "OR substr(chatbook_path,1,5)='temp/' OR substr(chatbook_path,1,7)='import/')"
)


def _import_table(db: CharactersRAGDB, subject: FrozenChatSubject, *, conn: Any) -> bool:
    """Qualify the lazily created import relation on the owner's scoped connection."""
    if not isinstance(subject, FrozenChatSubject) or db.client_id != subject.client_id or db.owner_user_id != subject.client_id:
        raise ValueError(_UNQUALIFIED)
    if db.backend_type == BackendType.POSTGRESQL:
        row = conn.execute(
            "SELECT c.relkind='r' AND n.nspname=pg_catalog.current_schema() AS valid "
            "FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace "
            "WHERE c.oid=pg_catalog.to_regclass('import_jobs')"
        ).fetchone()
    else:
        if conn.execute(
            "SELECT 1 FROM temp.sqlite_master WHERE name COLLATE NOCASE='import_jobs' LIMIT 1"
        ).fetchone() is not None:
            raise ValueError(_UNQUALIFIED)
        row = conn.execute(
            "SELECT type='table' AS valid FROM main.sqlite_master WHERE name COLLATE NOCASE='import_jobs'"
        ).fetchone()
    if row is None:
        return False
    if not row["valid"]:
        raise ValueError(_UNQUALIFIED)
    return True


def _require_local_copy_scope(row: Any, metadata: dict[str, Any]) -> None:
    """Qualify active local work without counting unproved external copies as erased."""
    status = row["status"]
    kind = metadata.get("acceptance_kind")
    if kind is None and "import_parameters" in metadata:
        kind = "import"
    if kind is None and "hydration_parameters" in metadata:
        kind = "openwebui_attachment_hydration"
    unstarted = status == "pending" and row["started_at"] is None
    if kind == "import":
        parameters = metadata.get("import_parameters")
        if not isinstance(parameters, dict) or parameters.get("source_format") not in (
            "chatbook", "openwebui_json", "openwebui_db",
        ):
            raise ValueError(_UNQUALIFIED)
        source = row["chatbook_path"]
        if parameters.get("file_token") != source:
            raise ValueError(_UNQUALIFIED)
        if not unstarted and parameters["source_format"] == "chatbook" and parameters.get("import_media") is not False:
            raise ValueError(_EXTERNAL_UNQUALIFIED)
    elif kind == "openwebui_attachment_hydration":
        if not unstarted:
            raise ValueError(_EXTERNAL_UNQUALIFIED)
    elif kind is not None or status not in _TERMINAL_STATES:
        raise ValueError(_UNQUALIFIED)


def redact_import_chat_payloads(
    db: CharactersRAGDB, subject: FrozenChatSubject, *, closed_epoch: int, limit: int, conn: Any,
) -> int:
    """Retire qualified local import copies under the caller's closed owner lock."""
    if type(limit) is not int or not 1 <= limit <= 1000 or type(closed_epoch) is not int or closed_epoch < 1:
        raise ValueError(_UNQUALIFIED)
    if not _import_table(db, subject, conn=conn):
        return 0
    terminal = execution_json({"chat_erasure_terminal": subject.owner_namespace_id})
    rows = conn.execute(
        "SELECT job_id,status,started_at,chatbook_path,metadata " + _RESIDUALS_SQL + " ORDER BY job_id LIMIT ?",  # nosec B608
        (subject.client_id, terminal, limit),
    ).fetchall()
    keys = []
    for row in rows:
        source = row["chatbook_path"]
        if isinstance(source, str) and source.startswith(("temp/", "import/")):
            raise ValueError(_EXTERNAL_UNQUALIFIED)
        try:
            raw = row["metadata"]
            if row["status"] not in _ACTIVE_STATES | _TERMINAL_STATES or type(raw) is not str or len(raw) > 65536:
                raise ValueError
            metadata = json.loads(raw)
            original = decode_native_admission(
                metadata["chat_write_admission"], expected_client_id=subject.client_id,
            )
            if original.owner_namespace_id != subject.owner_namespace_id or original.epoch >= closed_epoch:
                raise ValueError
        except (ValueError, TypeError, KeyError, RecursionError):
            raise ValueError(_UNQUALIFIED) from None
        _require_local_copy_scope(row, metadata)
        status = "cancelled" if row["status"] in _ACTIVE_STATES else row["status"]
        keys.append((status, terminal, subject.client_id, row["job_id"], raw, row["status"]))
    for key in keys:
        changed = conn.execute(
            "UPDATE import_jobs SET completed_at=CASE WHEN status IN ('pending','validating','in_progress') "
            "THEN COALESCE(completed_at,CURRENT_TIMESTAMP) ELSE completed_at END, status=?, metadata=?, "
            "error_message=NULL, conflicts='[]', warnings='[]' "
            "WHERE user_id=? AND job_id=? AND metadata=? AND status=?", key,
        ).rowcount
        if changed != 1:
            raise ValueError(_UNQUALIFIED)
    return len(keys)


def verify_import_chat_payloads_erased(db: CharactersRAGDB, subject: FrozenChatSubject, *, conn: Any) -> None:
    """Reject residual import copies or unreadable authority before publishing completion."""
    if _import_table(db, subject, conn=conn) and conn.execute(
        "SELECT 1 " + _RESIDUALS_SQL + " LIMIT 1",  # nosec B608
        (subject.client_id, execution_json({"chat_erasure_terminal": subject.owner_namespace_id})),
    ).fetchone() is not None:
        raise ValueError("native_erasure_import_copy_incomplete")
