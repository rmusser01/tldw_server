"""Existing-store DSR reads and verified category erasure.

Use per-owner SQLite files without bootstrapping absent stores. PostgreSQL
requires both the subject's checkout scope and explicit owner predicates.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import Any

from tldw_Server_API.app.core.DB_Management import content_backend
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.workspace_chat_startup_privacy import (
    CONFLICTING_RECEIPTS_SQL,
    AmbiguousChatOwnership,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.core.DB_Management.sqlite_policy import configure_sqlite_connection

from .subject_replay import stage_snapshot_cleanup


def _sqlite_media(user_id: int, *, erase: bool) -> int:
    path = DatabasePaths.get_media_db_path(user_id)
    mode = "rw" if erase else "ro"
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode={mode}", uri=True)) as conn, conn:
        configure_sqlite_connection(conn, use_wal=False, synchronous=None)
        conn.execute("BEGIN IMMEDIATE" if erase else "BEGIN")
        columns = {row[1].lower() for row in conn.execute("PRAGMA table_info(Media)")}
        # Historical SQLite files predate the optional explicit owner column.
        scoped = "owner_user_id" in columns
        if not erase:
            if scoped:
                return int(
                    conn.execute(
                        "SELECT COUNT(*) FROM Media WHERE NOT deleted AND NOT is_trash "
                        "AND (owner_user_id IS NULL OR owner_user_id=?)",
                        (user_id,),
                    ).fetchone()[0]
                )
            return int(conn.execute("SELECT COUNT(*) FROM Media WHERE NOT deleted AND NOT is_trash").fetchone()[0])

        conn.execute("CREATE TEMP TABLE dsr_media(id INTEGER PRIMARY KEY)")
        if scoped:
            conn.execute(
                "INSERT INTO dsr_media SELECT id FROM Media WHERE owner_user_id IS NULL OR owner_user_id=?",
                (user_id,),
            )
        else:
            conn.execute("INSERT INTO dsr_media SELECT id FROM Media")
        tables = {row[0].lower() for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        clear_snapshots = stage_snapshot_cleanup(conn.execute, "media")
        if "media_fts" in tables:
            # Stored-content FTS has no FK and contains a copy of the source.
            conn.execute("DELETE FROM media_fts WHERE rowid IN (SELECT id FROM dsr_media)")
        count = conn.execute("DELETE FROM Media WHERE id IN (SELECT id FROM dsr_media)").rowcount
        if "unvectorized_chunks_fts" in tables:
            # This external-content FTS table has no delete trigger.
            conn.execute("INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts) VALUES ('rebuild')")
        clear_snapshots()
        checks = {
            "media": "SELECT 1 FROM Media WHERE id IN (SELECT id FROM dsr_media) LIMIT 1",
            "media_fts": "SELECT 1 FROM media_fts WHERE rowid IN (SELECT id FROM dsr_media) LIMIT 1",
            "mediachunks": "SELECT 1 FROM MediaChunks WHERE media_id IN (SELECT id FROM dsr_media) LIMIT 1",
            "unvectorizedmediachunks": "SELECT 1 FROM UnvectorizedMediaChunks WHERE media_id IN (SELECT id FROM dsr_media) LIMIT 1",
            "transcripts": "SELECT 1 FROM Transcripts WHERE media_id IN (SELECT id FROM dsr_media) LIMIT 1",
            "documentversions": "SELECT 1 FROM DocumentVersions WHERE media_id IN (SELECT id FROM dsr_media) LIMIT 1",
        }
        if any(conn.execute(query).fetchone() for name, query in checks.items() if name in tables):
            raise RuntimeError("Incomplete media erasure")
        return count


def _postgres_media(execute: Any, owner: str, *, erase: bool) -> int:
    if not erase:
        return int(
            execute(
                "SELECT COUNT(*) AS n FROM Media WHERE COALESCE(owner_user_id::text,client_id)=? "
                "AND NOT deleted AND NOT is_trash",
                (owner,),
            ).one["n"]
        )

    # PostgreSQL search vectors are source columns. Delete in bounded batches
    # and verify the FK descendants before committing the entire category.
    count = 0
    while True:
        targets = execute(
            "SELECT id FROM Media WHERE COALESCE(owner_user_id::text,client_id)=? ORDER BY id LIMIT 500 FOR UPDATE",
            (owner,),
        ).rows
        if not targets:
            return count
        ids = [row["id"] for row in targets]
        clear_snapshots = stage_snapshot_cleanup(execute, "media", pg_owner=owner, ids=ids)
        removed = execute(
            "DELETE FROM Media WHERE id=ANY(?) AND COALESCE(owner_user_id::text,client_id)=?",
            (ids, owner),
        ).rowcount
        if (
            removed != len(ids)
            or execute(
                "SELECT 1 FROM MediaChunks WHERE media_id=ANY(?) UNION ALL "
                "SELECT 1 FROM UnvectorizedMediaChunks WHERE media_id=ANY(?) UNION ALL "
                "SELECT 1 FROM Transcripts WHERE media_id=ANY(?) UNION ALL "
                "SELECT 1 FROM DocumentVersions WHERE media_id=ANY(?) LIMIT 1",
                (ids, ids, ids, ids),
            ).rows
        ):
            raise RuntimeError("Incomplete media erasure")
        clear_snapshots()
        count += removed


def _postgres_chat(execute: Any, owner: str, *, erase: bool) -> int:
    if execute(CONFLICTING_RECEIPTS_SQL, (owner,)).rows:
        raise AmbiguousChatOwnership("Ambiguous chat ownership")
    # Sync can replace a writer label. Startup receipts retain the
    # authoritative owner even after a device changes that label.
    if execute(
        "SELECT 1 FROM workspace_chat_startup_receipts r LEFT JOIN conversations c ON c.id=r.conversation_id "
        "WHERE r.owner_user_id=? AND r.conversation_id IS NOT NULL AND c.id IS NULL LIMIT 1",
        (owner,),
    ).rows:
        raise RuntimeError("An owned conversation is unavailable")
    if not erase:
        return int(
            execute(
                "SELECT COUNT(*) AS n FROM messages m JOIN conversations c ON m.conversation_id=c.id "
                "WHERE NOT m.deleted AND NOT c.deleted AND "
                "(c.client_id=? OR EXISTS (SELECT 1 FROM workspace_chat_startup_receipts r "
                "WHERE r.conversation_id=c.id AND r.owner_user_id=?)) "
                "AND NOT EXISTS (SELECT 1 FROM workspace_chat_startup_receipts r "
                "WHERE r.conversation_id=c.id AND r.owner_user_id<>?)",
                (owner, owner, owner),
            ).one["n"]
        )

    count = 0
    while True:
        targets = execute(
            "SELECT c.id FROM conversations c WHERE (c.client_id=? OR EXISTS "
            "(SELECT 1 FROM workspace_chat_startup_receipts r WHERE r.conversation_id=c.id AND r.owner_user_id=?) "
            ") AND NOT EXISTS (SELECT 1 FROM workspace_chat_startup_receipts r "
            "WHERE r.conversation_id=c.id AND r.owner_user_id<>?) "
            "ORDER BY c.id LIMIT 500 FOR UPDATE",
            (owner, owner, owner),
        ).rows
        if not targets:
            return count
        ids = [row["id"] for row in targets]
        clear_snapshots = stage_snapshot_cleanup(execute, "chat", pg_owner=owner, ids=ids)
        count += execute("DELETE FROM messages WHERE conversation_id=ANY(?)", (ids,)).rowcount
        removed = execute("DELETE FROM conversations WHERE id=ANY(?)", (ids,)).rowcount
        if removed != len(ids) or execute("SELECT 1 FROM messages WHERE conversation_id=ANY(?) LIMIT 1", (ids,)).rows:
            raise RuntimeError("Incomplete chat erasure")
        clear_snapshots()
        count += removed


def subject_records(user_id: int, category: str, *, erase: bool = False) -> int:
    """Run one content operation on one owner-bound checkout."""
    from tldw_Server_API.app.core.config import load_comprehensive_config

    config = load_comprehensive_config()
    settings = content_backend.load_content_db_settings(config)
    if settings.backend_type == BackendType.SQLITE and category == "media_records":
        return _sqlite_media(user_id, erase=erase)
    backend = content_backend.get_content_backend(config)
    if backend is None:
        raise RuntimeError("PostgreSQL content store unavailable")

    role = getattr(get_scope(), "session_role", None)
    # Media and chat erasure run under explicit owner predicates while needing
    # admin visibility for soft-deleted/team/org Media rows and cross-writer
    # sync_log conflict checks under PostgreSQL FORCE ROW LEVEL SECURITY.
    is_admin = category in ("media_records", "chat_messages")
    with scoped_context(user_id=user_id, is_admin=is_admin, session_role=role), backend.transaction() as conn:

        def execute(query: str, params: tuple[Any, ...]) -> Any:
            return backend.execute(query, params, connection=conn)

        if category == "media_records":
            return _postgres_media(execute, str(user_id), erase=erase)
        if category == "chat_messages":
            return _postgres_chat(execute, str(user_id), erase=erase)
        if category == "notes" and not erase:
            return int(
                execute(
                    "SELECT COUNT(*) AS n FROM notes WHERE client_id=? AND NOT deleted",
                    (str(user_id),),
                ).one["n"]
            )
        raise ValueError("Unsupported content operation")
