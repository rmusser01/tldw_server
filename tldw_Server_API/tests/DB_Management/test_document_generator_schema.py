"""One-time adoption of historical Chatbook document storage."""

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Chat.document_generator import DocumentGeneratorService, DocumentType
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseError
from tldw_Server_API.app.core.DB_Management.chacha import document_generator_schema
from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, SchemaError

SCHEMA = "chat_document_generator"
_DOC_TABLES = ("generation_jobs", "user_prompts", "user_prompt_configs", "generated_documents")
_PG_OWNER_DEFAULT = "NULLIF(current_setting('app.current_user_id'::text, true), ''::text)"
_PG_OWNER_PREDICATE = f"(client_id = {_PG_OWNER_DEFAULT})"


class _FakePgCatalogBackend:
    """In-memory stub returning PostgreSQL catalog rows for document_generator_schema tests."""

    def __init__(self, *, version: int | None = 1, predicate: str = "(is_active = true)") -> None:
        self.version = version
        self.lock_error: Exception | None = None
        self.executed: list[str] = []
        self.tables = [
            {"relname": table, "relrowsecurity": True, "relforcerowsecurity": True} for table in _DOC_TABLES
        ]
        self.columns = [
            {
                "table_name": table,
                "data_type": "text",
                "is_nullable": "NO",
                "column_default": _PG_OWNER_DEFAULT,
            }
            for table in _DOC_TABLES
        ]
        self.policies = [
            {
                "tablename": table,
                "policyname": "document_owner",
                "permissive": "PERMISSIVE",
                "roles": "{public}",
                "cmd": "ALL",
                "qual": _PG_OWNER_PREDICATE,
                "with_check": _PG_OWNER_PREDICATE,
            }
            for table in _DOC_TABLES
        ]
        self.indexes = [
            {
                "indisunique": True,
                "indisvalid": True,
                "indisready": True,
                "indimmediate": True,
                "expression_free": True,
                "key_count": 2,
                "predicate": predicate,
                "columns": ["client_id", "document_type"],
            }
        ]

    @contextmanager
    def transaction(self, connection=None):
        yield connection or object()

    def execute(self, query: str, params=None, connection=None):
        self.executed.append(" ".join(query.split()))
        if "FROM db_schema_version" in query:
            row = {"version": self.version} if self.version is not None else None
            return SimpleNamespace(first=row, rows=[row] if row else [])
        if query.startswith("LOCK TABLE "):
            if self.lock_error is not None:
                raise self.lock_error
            return SimpleNamespace(first=None, rows=[])
        if "FROM pg_class c " in query:
            return SimpleNamespace(first=self.tables[0] if self.tables else None, rows=list(self.tables))
        if "FROM information_schema.columns" in query:
            return SimpleNamespace(first=self.columns[0] if self.columns else None, rows=list(self.columns))
        if "FROM pg_policies" in query:
            return SimpleNamespace(first=self.policies[0] if self.policies else None, rows=list(self.policies))
        if "FROM pg_index i " in query:
            return SimpleNamespace(first=self.indexes[0] if self.indexes else None, rows=list(self.indexes))
        if query.startswith("INSERT INTO db_schema_version"):
            self.version = params[1]
        return SimpleNamespace(first=None, rows=[])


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
        m.setattr(document_generator_schema, "ensure_postgres_in_transaction", lambda *args: None)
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


@pytest.mark.parametrize("predicate", ["(is_active = true)", "is_active"])
def test_verify_postgres_document_schema_accepts_intact_catalog_variants(predicate):
    backend = _FakePgCatalogBackend(predicate=predicate)
    backend.policies[0]["qual"] = f"(generation_jobs.client_id = {_PG_OWNER_DEFAULT})"
    backend.policies[0]["with_check"] = f"(generation_jobs.client_id = {_PG_OWNER_DEFAULT})"

    document_generator_schema.verify_postgres_document_schema(
        backend, object(), ChaChaContext.normalize_postgres_catalog_expression
    )

    assert backend.executed[0] == (
        "LOCK TABLE generation_jobs, user_prompts, user_prompt_configs, generated_documents IN ACCESS SHARE MODE"
    )  # nosec B101
    assert not [
        stmt for stmt in backend.executed if stmt.startswith(("CREATE ", "ALTER ", "INSERT ", "UPDATE ", "DELETE "))
    ]  # nosec B101


@pytest.mark.parametrize(
    ("drift_case", "expected_message"),
    [
        ("lock-missing-table", "missing or unsafe"),
        ("missing-table", "missing or unsafe"),
        ("rls-disabled", "missing or unsafe"),
        ("rls-not-forced", "missing or unsafe"),
        ("missing-client-id-column", "owner column drifted"),
        ("client-id-nullable", "owner column drifted"),
        ("client-id-wrong-type", "owner column drifted"),
        ("client-id-default-dropped", "owner column drifted"),
        ("client-id-default-omits-nullif", "owner column drifted"),
        ("missing-policy", "policy inventory drifted"),
        ("extra-policy", "policy inventory drifted"),
        ("wrong-policy-name", "policy authority drifted"),
        ("wrong-policy-permissive", "policy authority drifted"),
        ("wrong-policy-roles", "policy authority drifted"),
        ("wrong-policy-cmd", "policy authority drifted"),
        ("policy-qual-omits-nullif", "policy authority drifted"),
        ("policy-with-check-omits-nullif", "policy authority drifted"),
        ("policy-qual-weakened", "policy authority drifted"),
        ("policy-with-check-weakened", "policy authority drifted"),
        ("missing-active-prompt-index", "active-prompt index drifted"),
        ("nonunique-active-prompt-index", "active-prompt index drifted"),
        ("invalid-active-prompt-index", "active-prompt index drifted"),
        ("not-ready-active-prompt-index", "active-prompt index drifted"),
        ("deferred-active-prompt-index", "active-prompt index drifted"),
        ("expression-active-prompt-index", "active-prompt index drifted"),
        ("wrong-key-count-active-prompt-index", "active-prompt index drifted"),
        ("wrong-columns-active-prompt-index", "active-prompt index drifted"),
        ("unfiltered-active-prompt-index", "active-prompt index drifted"),
        ("wrong-predicate-active-prompt-index", "active-prompt index drifted"),
    ],
)
def test_verify_postgres_document_schema_rejects_catalog_drift(drift_case, expected_message):
    backend = _FakePgCatalogBackend()
    if drift_case == "lock-missing-table":
        backend.lock_error = DatabaseError('relation "generated_documents" does not exist')
    elif drift_case == "missing-table":
        backend.tables.pop()
    elif drift_case == "rls-disabled":
        backend.tables[1]["relrowsecurity"] = False
    elif drift_case == "rls-not-forced":
        backend.tables[0]["relforcerowsecurity"] = False
    elif drift_case == "missing-client-id-column":
        backend.columns.pop()
    elif drift_case == "client-id-nullable":
        backend.columns[3]["is_nullable"] = "YES"
    elif drift_case == "client-id-wrong-type":
        backend.columns[2]["data_type"] = "character varying"
    elif drift_case == "client-id-default-dropped":
        backend.columns[1]["column_default"] = None
    elif drift_case == "client-id-default-omits-nullif":
        backend.columns[0]["column_default"] = "current_setting('app.current_user_id'::text, true)"
    elif drift_case == "missing-policy":
        backend.policies.pop()
    elif drift_case == "extra-policy":
        backend.policies.append({**backend.policies[0], "policyname": "document_open", "qual": "true"})
    elif drift_case == "wrong-policy-name":
        backend.policies[3]["policyname"] = "wrong_owner"
    elif drift_case == "wrong-policy-permissive":
        backend.policies[3]["permissive"] = "RESTRICTIVE"
    elif drift_case == "wrong-policy-roles":
        backend.policies[3]["roles"] = "{authenticated}"
    elif drift_case == "wrong-policy-cmd":
        backend.policies[3]["cmd"] = "SELECT"
    elif drift_case == "policy-qual-omits-nullif":
        backend.policies[3]["qual"] = "(client_id = current_setting('app.current_user_id'::text, true))"
    elif drift_case == "policy-with-check-omits-nullif":
        backend.policies[3]["with_check"] = "(client_id = current_setting('app.current_user_id'::text, true))"
    elif drift_case == "policy-qual-weakened":
        backend.policies[3]["qual"] = "true"
    elif drift_case == "policy-with-check-weakened":
        backend.policies[3]["with_check"] = "true"
    elif drift_case == "missing-active-prompt-index":
        backend.indexes.clear()
    elif drift_case == "nonunique-active-prompt-index":
        backend.indexes[0]["indisunique"] = False
    elif drift_case == "invalid-active-prompt-index":
        backend.indexes[0]["indisvalid"] = False
    elif drift_case == "not-ready-active-prompt-index":
        backend.indexes[0]["indisready"] = False
    elif drift_case == "deferred-active-prompt-index":
        backend.indexes[0]["indimmediate"] = False
    elif drift_case == "expression-active-prompt-index":
        backend.indexes[0]["expression_free"] = False
    elif drift_case == "wrong-key-count-active-prompt-index":
        backend.indexes[0]["key_count"] = 1
    elif drift_case == "wrong-columns-active-prompt-index":
        backend.indexes[0]["columns"] = ["document_type"]
    elif drift_case == "unfiltered-active-prompt-index":
        backend.indexes[0]["predicate"] = None
    elif drift_case == "wrong-predicate-active-prompt-index":
        backend.indexes[0]["predicate"] = "(is_active = false)"

    with pytest.raises(SchemaError, match=expected_message):
        document_generator_schema.verify_postgres_document_schema(
            backend, object(), ChaChaContext.normalize_postgres_catalog_expression
        )


def test_ensure_document_schema_postgres_warm_fast_path_verifies_catalog_without_ddl():
    backend = _FakePgCatalogBackend(version=1)
    fake_db = SimpleNamespace(backend_type=BackendType.POSTGRESQL, backend=backend)

    document_generator_schema.ensure_document_schema(fake_db)
    assert any(stmt.startswith("LOCK TABLE ") and "IN ACCESS SHARE MODE" in stmt for stmt in backend.executed)  # nosec B101
    assert not [
        stmt for stmt in backend.executed if stmt.startswith(("CREATE ", "ALTER ", "INSERT ", "UPDATE ", "DELETE "))
    ]  # nosec B101

    backend.policies[0]["qual"] = "(client_id = current_setting('app.current_user_id'::text, true))"
    with pytest.raises(SchemaError, match="policy authority drifted"):
        document_generator_schema.ensure_document_schema(fake_db)


def test_ensure_document_schema_postgres_install_uses_nullif_rls_and_verifies_catalog(monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import schema_bootstrap

    backend = _FakePgCatalogBackend(version=None)

    @contextmanager
    def fake_migration(active_backend, _timeout):
        yield object()

    monkeypatch.setattr(schema_bootstrap, "postgres_schema_migration", fake_migration)
    fake_db = SimpleNamespace(backend_type=BackendType.POSTGRESQL, backend=backend)

    document_generator_schema.ensure_document_schema(fake_db)

    policy_stmts = [stmt for stmt in backend.executed if stmt.startswith("CREATE POLICY document_owner ON ")]
    assert len(policy_stmts) == len(_DOC_TABLES)  # nosec B101
    expected_clause = "client_id = NULLIF(current_setting('app.current_user_id', true), '')"
    assert all(f"USING ({expected_clause})" in stmt and f"WITH CHECK ({expected_clause})" in stmt for stmt in policy_stmts)  # nosec B101
    lock_pos = next(i for i, stmt in enumerate(backend.executed) if stmt.startswith("LOCK TABLE "))
    insert_pos = next(i for i, stmt in enumerate(backend.executed) if stmt.startswith("INSERT INTO db_schema_version"))
    assert lock_pos < insert_pos and backend.version == 1  # nosec B101
