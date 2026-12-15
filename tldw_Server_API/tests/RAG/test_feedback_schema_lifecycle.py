"""Feedback storage is prepared on ChaCha initialization, including current-version legacy files."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.RAG.rag_service import analytics_system
from tldw_Server_API.app.core.RAG.rag_service.analytics_system import UserFeedbackStore
from tldw_Server_API.tests.RAG.test_feedback_explicit_endpoint import feedback_setup as feedback_setup


def test_mounted_submissions_and_duplicate_do_no_schema_ddl(feedback_setup, monkeypatch, tmp_path):
    client, db, conversation_id, _ = feedback_setup
    sql = []
    get_connection = CharactersRAGDB.get_connection

    def traced(handle):
        conn = get_connection(handle)
        conn.set_trace_callback(sql.append)
        return conn

    monkeypatch.setattr(CharactersRAGDB, "get_connection", traced)
    # Record the lifecycle on an independent cold DB, then record only actual route traffic.
    fresh = CharactersRAGDB(tmp_path / "cold.db", client_id="1")
    fresh.close_connection()
    assert any("CREATE TABLE IF NOT EXISTS conversation_feedback" in query for query in sql)
    assert any("CREATE TABLE IF NOT EXISTS feedback_idempotency" in query for query in sql)

    stores = []
    initialize = UserFeedbackStore.__init__

    def count_constructions(store, handle):
        stores.append(store)
        initialize(store, handle)

    monkeypatch.setattr(UserFeedbackStore, "__init__", count_constructions)

    def reject_collector(*args, **kwargs):
        raise AssertionError("An exact duplicate must not open server-side analytics")

    for index, query in enumerate(("first", "second", "second")):
        if index == 2:
            monkeypatch.setattr(analytics_system, "UnifiedFeedbackSystem", reject_collector)
        sql.clear()
        stores.clear()
        response = client.post(
            "/api/v1/feedback/explicit",
            json={
                "conversation_id": conversation_id,
                "query": query,
                "feedback_type": "helpful",
                "helpful": True,
            },
        )
        assert response.status_code == 200, response.text
        assert any("feedback_idempotency" in statement for statement in sql)
        if index < 2:
            assert any("UPDATE feedback_idempotency" in statement for statement in sql)
        assert not any(statement.lstrip().upper().startswith(("CREATE ", "ALTER ", "DROP ")) for statement in sql)
        assert len(stores) == 1


def test_parallel_current_sqlite_handles_preserve_legacy_feedback(tmp_path):
    path = tmp_path / "legacy.db"
    original = CharactersRAGDB(path, client_id="1")
    original.close_connection()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DROP TABLE IF EXISTS conversation_feedback")
        conn.execute("DROP TABLE IF EXISTS feedback_idempotency")
        conn.execute(
            "CREATE TABLE conversation_feedback (id TEXT PRIMARY KEY, conversation_id TEXT, "
            "helpful INTEGER, user_notes TEXT, created_at TEXT)"
        )
        conn.execute("INSERT INTO conversation_feedback(id,user_notes) VALUES('old','retained')")

    barrier = Barrier(2)

    def open_handle():
        barrier.wait(timeout=10)
        handle = CharactersRAGDB(path, client_id="1")
        try:
            return tuple(
                handle.get_connection()
                .execute("SELECT user_notes, issues FROM conversation_feedback WHERE id='old'")
                .fetchone()
            )
        finally:
            handle.close_connection()

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(lambda _: open_handle(), range(2))) == [("retained", None)] * 2
    with closing(sqlite3.connect(path)) as conn:
        assert {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_schema WHERE name IN ('idx_feedback_conv','idx_feedback_created',"
                "'idx_feedback_idempotency_created','feedback_idempotency')"
            )
        } == {"idx_feedback_conv", "idx_feedback_created", "idx_feedback_idempotency_created", "feedback_idempotency"}


@pytest.mark.parametrize(
    ("initial", "locked", "expected"),
    [
        ((5, True, True, False), None, "ready"),
        ((4, True, False, False), None, "requires_owner"),
        ((3, True, False, True), (5, True, True, True), "already_repaired"),
        ((3, True, False, True), (3, True, False, False), "requires_owner"),
        ((3, True, False, True), (3, True, False, True), "backfill"),
        ((0, False, False, True), (0, False, False, True), "create"),
    ],
)
def test_postgres_feedback_lifecycle_observes_catalog_and_owner_lock(initial, locked, expected):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from tldw_Server_API.app.core.DB_Management.chacha import feedback_schema, schema_bootstrap
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

    backend = MagicMock()
    backend.transaction.return_value = nullcontext("read-connection")
    snapshots = iter([initial, locked])
    ddl = []

    def execute(query, args=None, *, connection):
        if query.lstrip().startswith("SELECT"):
            columns = ["object_count", "has_feedback", "has_issues", "can_migrate"]
            return SimpleNamespace(rows=[dict(zip(columns, next(snapshots), strict=True))])
        assert connection == "schema-owner-connection"
        ddl.append(query)

    backend.execute.side_effect = execute
    with patch.object(
        schema_bootstrap, "postgres_schema_migration", return_value=nullcontext("schema-owner-connection")
    ) as lock:
        if expected == "requires_owner":
            with pytest.raises(SchemaError, match="schema owner"):
                feedback_schema.ensure_postgres(backend)
        else:
            feedback_schema.ensure_postgres(backend)
        assert lock.call_count == (locked is not None)

    if expected in {"backfill", "create"}:
        assert any("helpful BOOLEAN" in statement and "TIMESTAMPTZ" in statement for statement in ddl)
        assert any("pending BOOLEAN NOT NULL DEFAULT TRUE" in statement for statement in ddl)
        assert any(statement.startswith("ALTER TABLE") for statement in ddl) == (expected == "backfill")
    else:
        assert ddl == []
