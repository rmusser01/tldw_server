"""Receipt-aware SQLite privacy operations without schema bootstrap or key erasure."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.DB_Management.chacha.study_dsr import json_safe_value
from tldw_Server_API.app.core.DB_Management.sqlite_policy import configure_sqlite_connection
from tldw_Server_API.app.core.DB_Management.subject_replay import stage_snapshot_cleanup


class AmbiguousChatOwnership(RuntimeError):
    """Startup receipts identify different owners for the same conversation."""


CONFLICTING_RECEIPTS_SQL = """
    SELECT 1 FROM workspace_chat_startup_receipts mine
    JOIN workspace_chat_startup_receipts other
      ON other.conversation_id = mine.conversation_id
     AND other.owner_user_id <> mine.owner_user_id
    WHERE mine.owner_user_id = ? LIMIT 1
"""


def _check_receipt_owners(conn: sqlite3.Connection, owner_id: str) -> None:
    """Refuse partial results without treating a changed writer label as a conflict."""
    if conn.execute(CONFLICTING_RECEIPTS_SQL, (owner_id,)).fetchone():
        raise AmbiguousChatOwnership("Ambiguous chat ownership")


def has_workspace_chat_startup_receipts(path: Path) -> bool:
    """Probe an existing file; missing files return false and storage errors propagate."""
    if not path.exists():
        return False
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'workspace_chat_startup_receipts'",
        ).fetchone()
    return bool(row[0] if row else 0)


def count_workspace_chat_startup_messages(path: Path, owner_id: str) -> int:
    """A startup receipt takes precedence over the last writer, which Sync can replace."""
    if not path.exists():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        _check_receipt_owners(conn, owner_id)
        row = conn.execute(
            """
            SELECT COUNT(1)
            FROM messages m
            JOIN conversations c ON m.conversation_id = c.id
            WHERE (c.client_id = ? OR EXISTS (
                SELECT 1 FROM workspace_chat_startup_receipts r
                WHERE r.conversation_id = c.id AND r.owner_user_id = ?
            )) AND NOT EXISTS (
                SELECT 1 FROM workspace_chat_startup_receipts r
                WHERE r.conversation_id=c.id AND r.owner_user_id<>?
            ) AND c.deleted = 0 AND m.deleted = 0
            """,
            (owner_id, owner_id, owner_id),
        ).fetchone()
    return int(row[0] if row else 0)


def erase_workspace_chat_startup_chats(
    path: Path, owner_id: str, *, require_existing: bool = False,
) -> int:
    """Atomically delete owned chats/messages, retaining FK-nullified receipt tombstones."""
    try:
        path.stat()
    except FileNotFoundError:
        if require_existing:
            raise RuntimeError("Chat storage unavailable") from None
        return 0
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=rw", uri=True)) as conn, conn:
        configure_sqlite_connection(conn, use_wal=False, synchronous=None)
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("CREATE TEMP TABLE dsr_chats(id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO dsr_chats SELECT id FROM conversations WHERE client_id=?", (owner_id,))
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='workspace_chat_startup_receipts'"
        ).fetchone():
            _check_receipt_owners(conn, owner_id)
            conn.execute(
                "INSERT OR IGNORE INTO dsr_chats SELECT conversation_id FROM workspace_chat_startup_receipts "
                "WHERE conversation_id IS NOT NULL AND owner_user_id=?", (owner_id,),
            )
            conn.execute(
                "DELETE FROM dsr_chats WHERE id IN "
                "(SELECT conversation_id FROM workspace_chat_startup_receipts WHERE owner_user_id<>?)", (owner_id,),
            )
        clear_snapshots = stage_snapshot_cleanup(conn.execute, "chat")
        messages = conn.execute(
            "DELETE FROM messages WHERE conversation_id IN (SELECT id FROM dsr_chats)"
        ).rowcount
        conversations = conn.execute(
            "DELETE FROM conversations WHERE id IN (SELECT id FROM dsr_chats)"
        ).rowcount
        clear_snapshots()
        if conn.execute(
            "SELECT 1 FROM conversations WHERE id IN (SELECT id FROM dsr_chats) UNION ALL "
            "SELECT 1 FROM messages WHERE conversation_id IN (SELECT id FROM dsr_chats) LIMIT 1"
        ).fetchone():
            raise RuntimeError("Incomplete chat erasure")
    return messages + conversations


def export_workspace_chat_startup_chats(path: Path, owner_id: str) -> dict[str, list[dict[str, Any]]]:
    """Export live chats/messages where an immutable startup receipt takes precedence over Sync."""
    if not path.exists():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        _check_receipt_owners(conn, owner_id)
        conv_rows = conn.execute(
            """
            SELECT c.*
            FROM conversations c
            WHERE (c.client_id = ? OR EXISTS (
                SELECT 1 FROM workspace_chat_startup_receipts r
                WHERE r.conversation_id = c.id AND r.owner_user_id = ?
            )) AND NOT EXISTS (
                SELECT 1 FROM workspace_chat_startup_receipts r
                WHERE r.conversation_id = c.id AND r.owner_user_id <> ?
            ) AND c.deleted = 0
            """,
            (owner_id, owner_id, owner_id),
        ).fetchall()
        msg_rows = conn.execute(
            """
            SELECT m.*
            FROM messages m
            JOIN conversations c ON m.conversation_id = c.id
            WHERE (c.client_id = ? OR EXISTS (
                SELECT 1 FROM workspace_chat_startup_receipts r
                WHERE r.conversation_id = c.id AND r.owner_user_id = ?
            )) AND NOT EXISTS (
                SELECT 1 FROM workspace_chat_startup_receipts r
                WHERE r.conversation_id = c.id AND r.owner_user_id <> ?
            ) AND c.deleted = 0 AND m.deleted = 0
            """,
            (owner_id, owner_id, owner_id),
        ).fetchall()
    return {
        "conversations": [{k: json_safe_value(v) for k, v in dict(row).items()} for row in conv_rows],
        "messages": [{k: json_safe_value(v) for k, v in dict(row).items()} for row in msg_rows],
    }
