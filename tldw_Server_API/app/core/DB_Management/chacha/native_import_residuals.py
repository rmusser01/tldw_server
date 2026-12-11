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
_TERMINAL_STATES = frozenset({"cancelled", "completed", "failed"})
_RESIDUALS_SQL = (
    "FROM import_jobs WHERE user_id=? AND (metadata IS NULL OR metadata<>? OR error_message IS NOT NULL "
    "OR COALESCE(conflicts, '[]') <> '[]' OR COALESCE(warnings, '[]') <> '[]')"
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


def redact_import_chat_payloads(
    db: CharactersRAGDB, subject: FrozenChatSubject, *, closed_epoch: int, limit: int, conn: Any,
) -> int:
    """Erase only verified terminal import copies under the caller's closed owner lock."""
    if type(limit) is not int or not 1 <= limit <= 1000 or type(closed_epoch) is not int or closed_epoch < 1:
        raise ValueError(_UNQUALIFIED)
    if not _import_table(db, subject, conn=conn):
        return 0
    terminal = execution_json({"chat_erasure_terminal": subject.owner_namespace_id})
    rows = conn.execute(
        "SELECT job_id,status,metadata " + _RESIDUALS_SQL + " ORDER BY job_id LIMIT ?",  # nosec B608
        (subject.client_id, terminal, limit),
    ).fetchall()
    keys = []
    for row in rows:
        try:
            metadata = row["metadata"]
            if row["status"] not in _TERMINAL_STATES or type(metadata) is not str or len(metadata) > 65536:
                raise ValueError
            original = decode_native_admission(
                json.loads(metadata)["chat_write_admission"], expected_client_id=subject.client_id,
            )
            if original.owner_namespace_id != subject.owner_namespace_id or original.epoch >= closed_epoch:
                raise ValueError
        except (ValueError, TypeError, KeyError, RecursionError):
            raise ValueError(_UNQUALIFIED) from None
        keys.append((terminal, subject.client_id, row["job_id"], metadata))
    for key in keys:
        changed = conn.execute(
            "UPDATE import_jobs SET metadata=?, error_message=NULL, conflicts='[]', warnings='[]' "
            "WHERE user_id=? AND job_id=? AND metadata=? AND status IN ('cancelled','completed','failed')", key,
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
