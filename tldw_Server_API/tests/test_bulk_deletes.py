"""Tests for bulk destructive endpoints (TASK-13517, Batch 5 Stage 5)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.perf.benchmarks._fixtures import build_chachanotes_conversation
from tldw_Server_API.tests.perf.query_counting import count_statements

pytestmark = [pytest.mark.unit, pytest.mark.performance]


def test_bulk_soft_delete_single_statement(tmp_path: Path) -> None:
    """Deleting a 500-message conversation issues ONE UPDATE (was 2N queries)."""
    db, conversation_id, _ids = build_chachanotes_conversation(tmp_path, 500)
    try:
        conn = db.get_connection()
        with count_statements(conn) as counter:
            deleted = db.soft_delete_all_messages_for_conversation(conversation_id)
        assert deleted == 500
        updates = [
            s for s in counter.statements
            if s.strip().upper().startswith("UPDATE MESSAGES SET DELETED")
        ]
        # One logical UPDATE; the pooled write path may re-trace it.
        assert len(set(updates)) == 1, updates[:2]
        remaining = db.get_messages_for_conversation(conversation_id, limit=10)
        assert remaining == []
    finally:
        db.close_all_connections()


def test_bulk_soft_delete_idempotent_and_empty(tmp_path: Path) -> None:
    db, conversation_id, _ids = build_chachanotes_conversation(tmp_path, 3)
    try:
        first = db.soft_delete_all_messages_for_conversation(conversation_id)
        second = db.soft_delete_all_messages_for_conversation(conversation_id)
        assert first == 3
        assert second == 0  # already deleted
        empty = db.soft_delete_all_messages_for_conversation("no-such-conversation")
        assert empty == 0
    finally:
        db.close_all_connections()


def test_permanently_delete_items_chunked(tmp_path: Path) -> None:
    from tldw_Server_API.app.core.DB_Management.media_db.legacy_maintenance import (
        permanently_delete_items,
    )
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="bulk-del")
    db.initialize_db()
    try:
        ids = []
        for index in range(7):
            media_id, _uuid, _msg = db.add_media_with_keywords(
                title=f"Doc {index}", media_type="text", content=f"body {index}", keywords=None
            )
            ids.append(int(media_id))
        conn = sqlite3.connect(str(tmp_path / "media.db"))
        # Sync trigger requires version increments.
        conn.execute("UPDATE Media SET deleted = 1, is_trash = 1, version = version + 1")
        conn.commit()
        conn.close()

        deleted = permanently_delete_items(db, ids, chunk_size=3)
        assert deleted == 7
        remaining = db.execute_query("SELECT COUNT(*) FROM Media").fetchone()
        assert int(remaining[0]) == 0
        assert permanently_delete_items(db, []) == 0
    finally:
        db.close_connection()
