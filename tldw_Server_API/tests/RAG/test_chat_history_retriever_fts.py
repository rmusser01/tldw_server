"""Tests for the FTS5 chat-history retriever (TASK-13516, Batch 4 Stage 1).

``search_chat_history`` must match message content via ``messages_fts``
(indexed) instead of a leading-wildcard LIKE over every message row, keep
timestamp ordering and the knowledge-QA exclusion, and fall back to the
legacy LIKE only when the FTS match errors.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.chacha.chat_history_queries import (
    search_chat_history,
)

pytestmark = [pytest.mark.unit, pytest.mark.performance]


def _executor_for(db: CharactersRAGDB):
    conn = db.get_connection()

    def execute(sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        cursor = conn.execute(sql, params)
        columns = [d[0] for d in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    return execute, conn


def _seed(db: CharactersRAGDB) -> dict[str, str]:
    """Three conversations; distinctive message content per conversation."""
    ids: dict[str, str] = {}
    specs = {
        "alpha": ["the quarterly budget review met its target",
                  "unrelated filler about weather"],
        "beta": ["quarterly budget review appeared again here"],
        "qa": ["quarterly budget review inside saved knowledge QA"],
    }
    for name, contents in specs.items():
        conv_id = db.add_conversation(
            {
                "title": f"Conv {name}",
                "root_id": None,
            }
        )
        ids[name] = conv_id
        for content in contents:
            db.add_message(
                {
                    "conversation_id": conv_id,
                    "sender": "user",
                    "content": content,
                }
            )
        if name == "qa":
            conn = db.get_connection()
            conn.execute(
                "UPDATE conversations SET source = 'knowledge_qa' WHERE id = ?", (conv_id,)
            )
            conn.commit()
    return ids


@pytest.fixture
def db(tmp_path: Path):
    db = CharactersRAGDB(db_path=str(tmp_path / "fts.db"), client_id="1", owner_user_id="1")
    try:
        yield db
    finally:
        db.close_all_connections()


def test_fts_match_returns_containing_messages_ordered(db) -> None:
    _seed(db)
    execute, _conn = _executor_for(db)

    rows = search_chat_history(execute, "quarterly budget review", db_adapter=db, limit=10)

    # knowledge_qa conversation excluded; both matching messages returned,
    # newest-first by timestamp.
    matched_conversations = {row["conversation_id"] for row in rows}
    assert len(rows) == 2
    assert all("quarterly budget review" in row["content"] for row in rows)
    assert rows[0]["timestamp"] >= rows[1]["timestamp"]


def test_fts_query_uses_the_index_not_a_full_scan(db) -> None:
    _seed(db)
    execute, conn = _executor_for(db)

    plan = conn.execute(
        "EXPLAIN QUERY PLAN "
        "SELECT m.id FROM messages_fts, messages m "
        "WHERE messages_fts.rowid = m.rowid AND messages_fts MATCH ? "
        "AND m.deleted = 0",
        ('"quarterly budget"',),
    ).fetchall()
    plan_text = " ".join(" ".join(str(value) for value in tuple(row)) for row in plan).lower()
    assert "messages_fts" in plan_text
    assert "scan messages m" not in plan_text.replace("scan messages_fts", "")


def test_fts_error_falls_back_to_like(db, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed(db)
    execute, conn = _executor_for(db)

    calls: list[str] = []

    def failing_execute(sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        calls.append(sql)
        if "MATCH" in sql:
            raise sqlite3.OperationalError("fts5: syntax error")
        cursor = conn.execute(sql, params)
        columns = [d[0] for d in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    rows = search_chat_history(failing_execute, "quarterly budget review", db_adapter=db, limit=10)

    assert any("MATCH" in sql for sql in calls), "FTS path attempted first"
    assert any("LIKE" in sql for sql in calls), "fallback executed"
    assert len(rows) == 2


def test_postgres_branch_normalizes_query(db) -> None:
    class _PgAdapter:
        backend_type = "not-postgres-real-check-below"
        client_id = "1"

    # The PG branch is exercised via the adapter's backend_type attribute; use
    # the enum value the function checks.
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

    adapter = _PgAdapter()
    adapter.backend_type = BackendType.POSTGRESQL
    execute, _ = _executor_for(db)

    calls: list[str] = []

    def capturing_execute(sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        calls.append(sql)
        return []

    search_chat_history(capturing_execute, "quarterly budget", db_adapter=adapter, limit=5)
    assert any("to_tsquery" in sql for sql in calls)
