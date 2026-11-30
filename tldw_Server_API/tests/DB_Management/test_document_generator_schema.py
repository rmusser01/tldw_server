"""One-time adoption of historical Chatbook document storage."""

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from tldw_Server_API.app.core.Chat.document_generator import DocumentGeneratorService, DocumentType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError

SCHEMA = "chat_document_generator"


def test_concurrent_sqlite_upgrade_keeps_prompt_history_and_repairs_active_rows_once(tmp_path):
    path = tmp_path / "legacy.sqlite"
    db = CharactersRAGDB(path, "101")
    service = DocumentGeneratorService(db)
    historical_id = service.create_manual_document(title="historical", content="kept", metadata={"source": "old"})
    db.close_all_connections()
    with sqlite3.connect(path) as conn:
        conn.execute("DELETE FROM db_schema_version WHERE schema_name=?", (SCHEMA,))
        conn.execute("DROP TABLE user_prompts")
        conn.execute("""CREATE TABLE user_prompts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, document_type TEXT NOT NULL, system_prompt TEXT NOT NULL,
            user_prompt TEXT NOT NULL, temperature REAL DEFAULT 0.7, max_tokens INTEGER DEFAULT 2000,
            is_active BOOLEAN DEFAULT 1, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
        conn.executemany(
            "INSERT INTO user_prompts(id,document_type,system_prompt,user_prompt,is_active) VALUES (?, ?, ?, ?, ?)",
            [
                (9, "summary", "sys", "previous", 1),
                (32, "summary", "sys", "current", 1),
                (45, "summary", "sys", "inactive", 0),
            ],
        )
        conn.execute("CREATE TABLE repair_observations (id INTEGER)")
        conn.execute(
            "CREATE TRIGGER observe_prompt_repair AFTER UPDATE ON user_prompts BEGIN INSERT INTO repair_observations VALUES(NEW.id); END"
        )
    together = threading.Barrier(2)

    def open_database():
        together.wait(timeout=10)
        handle = CharactersRAGDB(path, "101")
        try:
            return DocumentGeneratorService(handle).get_user_prompt_config(DocumentType.SUMMARY)["user"]
        finally:
            handle.close_all_connections()

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = [workers.submit(open_database) for _ in range(2)]
        assert [f.result(timeout=35) for f in results] == ["current", "current"]  # nosec B101
    opened = CharactersRAGDB(path, "101")
    try:
        assert DocumentGeneratorService(opened).get_generated_document_by_id(historical_id)["metadata"] == {
            "source": "old"
        }  # nosec B101
        with sqlite3.connect(path) as conn:
            assert conn.execute("SELECT version FROM db_schema_version WHERE schema_name=?", (SCHEMA,)).fetchone() == (
                1,
            )  # nosec B101
            assert conn.execute("SELECT id,is_active FROM user_prompts ORDER BY id").fetchall() == [
                (9, 0),
                (32, 1),
                (45, 0),
            ]  # nosec B101
            assert conn.execute("SELECT id FROM repair_observations").fetchall() == [(9,)]  # nosec B101
    finally:
        opened.close_all_connections()


def test_failed_sqlite_upgrade_keeps_rows_and_schema_version_then_retries(tmp_path):
    path = tmp_path / "retry.sqlite"
    db = CharactersRAGDB(path, "101")
    db.close_all_connections()
    with sqlite3.connect(path) as conn:
        conn.execute("DELETE FROM db_schema_version WHERE schema_name=?", (SCHEMA,))
        conn.execute("DROP INDEX idx_user_prompts_active_document_type")
        conn.execute("DROP TABLE generation_jobs")
        conn.executemany(
            "INSERT INTO user_prompts(document_type,system_prompt,user_prompt,is_active) VALUES ('summary','sys',?,1)",
            [("old",), ("new",)],
        )
        conn.execute(
            "CREATE TRIGGER stop_upgrade BEFORE UPDATE ON user_prompts BEGIN SELECT RAISE(ABORT,'fixture prompt repair'); END"
        )
    with pytest.raises(CharactersRAGDBError, match="fixture prompt repair"):
        CharactersRAGDB(path, "101")
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT version FROM db_schema_version WHERE schema_name=?", (SCHEMA,)).fetchone() is None  # nosec B101
        assert conn.execute("SELECT count(*) FROM user_prompts WHERE is_active=1").fetchone()[0] == 2  # nosec B101
        assert conn.execute("SELECT name FROM sqlite_master WHERE name='generation_jobs'").fetchone() is None  # nosec B101
        conn.execute("DROP TRIGGER stop_upgrade")
    retried = CharactersRAGDB(path, "101")
    try:
        assert DocumentGeneratorService(retried).get_user_prompt_config(DocumentType.SUMMARY)["user"] == "new"  # nosec B101
    finally:
        retried.close_all_connections()


def test_newer_document_schema_does_not_replay_the_legacy_migration(tmp_path):
    path = tmp_path / "future.sqlite"
    db = CharactersRAGDB(path, "101")
    db.close_all_connections()
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE db_schema_version SET version=2 WHERE schema_name=?", (SCHEMA,))
    with pytest.raises(CharactersRAGDBError, match="Unsupported chat_document_generator storage version 2"):
        CharactersRAGDB(path, "101")
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT version FROM db_schema_version WHERE schema_name=?", (SCHEMA,)).fetchone() == (2,)  # nosec B101


def test_postgres_unassigned_rows_survive_a_rejected_install_and_concurrent_retry(pg_restricted_backend, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import document_generator_schema
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation

    backend = pg_restricted_backend
    with monkeypatch.context() as m:
        m.setattr(document_generator_schema, "ensure_document_schema", lambda db: None)
        old = CharactersRAGDB(":memory:", "101", backend=backend)
        old.close_connection()
    with backend.transaction() as conn:
        conn.execute("CREATE TABLE generated_documents (id INTEGER PRIMARY KEY, content TEXT)")
        conn.execute("INSERT INTO generated_documents VALUES (44,'unknown owner')")
    with pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(":memory:", "101", backend=backend)
    with backend.transaction() as conn:
        assert (
            conn.execute("SELECT content FROM generated_documents WHERE id=44").fetchone()["content"] == "unknown owner"
        )  # nosec B101
        assert conn.execute("SELECT version FROM db_schema_version WHERE schema_name=%s", (SCHEMA,)).fetchone() is None  # nosec B101
        assert conn.execute("SELECT to_regclass('generation_jobs') AS name").fetchone()["name"] is None  # nosec B101
        conn.execute("ALTER TABLE generated_documents RENAME TO unassigned_documents")

    together = threading.Barrier(2)

    def open_database(owner):
        with chacha_operation(independent=True):
            together.wait(timeout=10)
            db = CharactersRAGDB(":memory:", owner, backend=backend)
            try:
                return DocumentGeneratorService(db).get_generated_documents()
            finally:
                db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as workers:
        outcomes = [workers.submit(open_database, owner) for owner in ("101", "202")]
        assert [f.result(timeout=40) for f in outcomes] == [[], []]  # nosec B101
    with backend.transaction() as conn:
        assert conn.execute("SELECT version FROM db_schema_version WHERE schema_name=%s", (SCHEMA,)).fetchall() == [
            {"version": 1}
        ]  # nosec B101
        assert (
            conn.execute("SELECT content FROM unassigned_documents WHERE id=44").fetchone()["content"]
            == "unknown owner"
        )  # nosec B101
