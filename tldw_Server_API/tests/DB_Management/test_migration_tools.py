from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, List, Tuple

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management import migration_tools


class _StubPool:
    def close_all(self) -> None:
        pass


class _StubBackend:
    def __init__(self) -> None:
        self.executed: List[Tuple[str, Any]] = []
        self.executed_many: List[Tuple[str, List[Tuple[Any, ...]]]] = []

    def transaction(self):

        class _Ctx:
            def __init__(self, backend: "_StubBackend") -> None:
                self.backend = backend

            def __enter__(self):

                return self.backend

            def __exit__(self, exc_type, exc, tb) -> None:

                return False

        return _Ctx(self)

    def execute(self, sql: str, params: Any = None, connection: Any = None):
        self.executed.append((sql, params))
        return None

    def execute_many(self, sql: str, params_list: List[Tuple[Any, ...]], connection: Any = None):
        self.executed_many.append((sql, params_list))
        return None

    @staticmethod
    def escape_identifier(identifier: str) -> str:
        escaped = str(identifier).replace('"', '""')
        return f'"{escaped}"'

    def get_pool(self) -> _StubPool:

        return _StubPool()


@pytest.fixture
def sqlite_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "source.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL)")
    conn.execute(
        "CREATE TABLE child (id INTEGER PRIMARY KEY AUTOINCREMENT, parent_id INTEGER NOT NULL, "
        "FOREIGN KEY(parent_id) REFERENCES parent(id))"
    )
    conn.executemany("INSERT INTO parent (name) VALUES (?)", [("p1",), ("p2",)])
    conn.executemany("INSERT INTO child (parent_id) VALUES (?)", [(1,), (2,)])
    conn.commit()
    conn.close()
    return db_path


@pytest.mark.parametrize("runtime", [(3, 35, 5), sqlite3.sqlite_version_info])
def test_external_fts_content_table_remains_application_data(monkeypatch, runtime):
    monkeypatch.setattr(sqlite3, "sqlite_version_info", runtime)
    conn = sqlite3.connect(":memory:")
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE Articles_FTS_Content(id INTEGER PRIMARY KEY, body)")
        conn.execute("CREATE VIRTUAL TABLE articles_fts USING fts5(body, content='articles_fts_content')")
        conn.execute("CREATE VIRTUAL TABLE managed_fts USING fts5(body)")
        tables = migration_tools._introspect_sqlite_schema(conn)
        assert set(tables) == {"articles_fts_content"}
    finally:
        conn.close()


def test_pre_337_catalog_keeps_ordinary_fts_lookalikes(monkeypatch):
    class LegacySQLite(sqlite3.Connection):
        def execute(self, sql, parameters=(), /):
            if "table_list" in sql.lower():
                raise sqlite3.OperationalError("no such table: pragma_table_list")
            return super().execute(sql, parameters)

    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 35, 5))
    conn = sqlite3.connect(":memory:", factory=LegacySQLite)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute('CREATE VIRTUAL TABLE "lookup USING rtree" /* search */ USING "fts5"(body)')
        conn.execute('CREATE TABLE "lookup USING rtree_node"(payload TEXT)')
        conn.execute("CREATE TABLE editorial_fts_content(payload TEXT)")
        conn.execute("CREATE TABLE editorial_fts_data(payload TEXT)")
        tables = migration_tools._introspect_sqlite_schema(conn, skip_tables=["editorial_fts_data"])
        assert set(tables) == {"lookup using rtree_node", "editorial_fts_content"}
    finally:
        conn.close()


@pytest.mark.parametrize("runtime", [(3, 35, 5), sqlite3.sqlite_version_info])
@pytest.mark.parametrize(
    "ddl",
    [
        "CREATE VIRTUAL TABLE lookup USING fts5(body, columnsize=0, content='lookup_docsize')",
        'CREATE VIRTUAL TABLE lookup USING fts5(body, columnsize = "0")',
        "CREATE VIRTUAL TABLE lookup USING fts4(body, matchinfo=fts3, content='lookup_docsize')",
        "CREATE VIRTUAL TABLE lookup USING fts3(body)",
    ],
)
def test_disabled_docsize_keeps_application_table(monkeypatch, runtime, ddl: str) -> None:
    """SQLite can tag user data as a shadow even if the index never owns it."""
    monkeypatch.setattr(sqlite3, "sqlite_version_info", runtime)
    conn = sqlite3.connect(":memory:")
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE Lookup_Docsize(id INTEGER PRIMARY KEY, body)")
        conn.execute("INSERT INTO Lookup_Docsize VALUES (1, 'keep this row')")
        conn.execute(ddl)
        conn.execute("CREATE VIRTUAL TABLE managed USING fts5(body /* columnsize=0 */)")
        tables = migration_tools._introspect_sqlite_schema(conn)
        assert set(tables) == {"lookup_docsize"}
    finally:
        conn.close()


def test_migrate_sqlite_to_postgres_uses_backend(monkeypatch: pytest.MonkeyPatch, sqlite_db: Path) -> None:
    stub_backend = _StubBackend()

    def fake_create_backend(config: DatabaseConfig) -> _StubBackend:
        return stub_backend

    monkeypatch.setattr(migration_tools.DatabaseBackendFactory, "create_backend", fake_create_backend)

    config = DatabaseConfig(backend_type=BackendType.POSTGRESQL)
    migration_tools.migrate_sqlite_to_postgres(sqlite_db, config, batch_size=10, label="test")

    delete_statements = [sql for sql, _params in stub_backend.executed if sql.startswith("DELETE FROM")]
    assert delete_statements == ['DELETE FROM "child"', 'DELETE FROM "parent"']

    inserted_tables = [call[0].split()[2].strip('"') for call in stub_backend.executed_many]
    assert inserted_tables == ["parent", "child"]

    parent_rows = stub_backend.executed_many[0][1]
    assert parent_rows == [(1, "p1"), (2, "p2")]
    child_rows = stub_backend.executed_many[1][1]
    assert child_rows == [(1, 1), (2, 2)]

    sequence_updates = [sql for sql, _params in stub_backend.executed if sql.startswith("SELECT setval")]
    assert any("parent" in sql for sql in sequence_updates)
    assert any("child" in sql for sql in sequence_updates)


def test_migrate_sqlite_to_postgres_user_scoped_truncate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    db_path = tmp_path / "source_user.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, name TEXT NOT NULL)")
    conn.execute("CREATE TABLE child (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, parent_id INTEGER NOT NULL)")
    conn.executemany("INSERT INTO parent (user_id, name) VALUES (?, ?)", [("u1", "p1"), ("u2", "p2")])
    conn.executemany("INSERT INTO child (user_id, parent_id) VALUES (?, ?)", [("u1", 1), ("u2", 2)])
    conn.commit()
    conn.close()

    stub_backend = _StubBackend()

    def fake_create_backend(config: DatabaseConfig) -> _StubBackend:
        return stub_backend

    monkeypatch.setattr(migration_tools.DatabaseBackendFactory, "create_backend", fake_create_backend)

    config = DatabaseConfig(backend_type=BackendType.POSTGRESQL)
    migration_tools.migrate_sqlite_to_postgres(
        db_path,
        config,
        batch_size=10,
        label="test",
        user_id="u1",
    )

    delete_statements = [(sql, params) for sql, params in stub_backend.executed if sql.startswith("DELETE FROM")]
    assert delete_statements == [
        ('DELETE FROM "child" WHERE "user_id" = %s', ("u1",)),
        ('DELETE FROM "parent" WHERE "user_id" = %s', ("u1",)),
    ]

    inserted_tables = [call[0].split()[2].strip('"') for call in stub_backend.executed_many]
    assert inserted_tables == ["parent", "child"]
    parent_rows = stub_backend.executed_many[0][1]
    assert parent_rows == [(1, "u1", "p1")]
    child_rows = stub_backend.executed_many[1][1]
    assert child_rows == [(1, "u1", 1)]


@pytest.mark.parametrize("requested_owner", ["owner-7", ""])
def test_cli_rejects_scoped_workflows_before_writing_any_target(
    requested_owner: str, sqlite_db: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unexpected_backend(_config: DatabaseConfig) -> None:
        pytest.fail("The CLI contacted PostgreSQL for an unsupported workflow scope")

    monkeypatch.setattr(migration_tools.DatabaseBackendFactory, "create_backend", unexpected_backend)
    with pytest.raises(SystemExit) as error:
        migration_tools.main([
            "--content-sqlite", str(sqlite_db),
            "--workflows-sqlite", str(sqlite_db),
            f"--user-id={requested_owner}",
        ])

    assert error.value.code == 2  # nosec B101 -- CLI usage error contract.
    diagnostic = capsys.readouterr().err.splitlines()[-1]
    assert "--user-id" in diagnostic and "--workflows-sqlite" in diagnostic  # nosec B101 -- CLI diagnostic.


@pytest.mark.parametrize("batch_size", [0, -1])
def test_workflow_import_requires_positive_batches_before_connecting(
    batch_size: int, sqlite_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_backend(_config: DatabaseConfig) -> None:
        pytest.fail("Invalid batch size reached the destination")

    monkeypatch.setattr(migration_tools.DatabaseBackendFactory, "create_backend", unexpected_backend)
    with pytest.raises(ValueError, match="batch size must be positive"):
        migration_tools.migrate_workflows_sqlite_to_postgres(
            sqlite_db, DatabaseConfig(backend_type=BackendType.POSTGRESQL), batch_size=batch_size
        )


def test_workflow_import_rejects_sqlite_destination_before_opening_a_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "workflows.db"
    migration_tools.WorkflowsDatabase(db_path=str(source)).close()

    def unexpected_backend(_config: DatabaseConfig) -> None:
        pytest.fail("A workflow import with a SQLite destination opened a backend")

    monkeypatch.setattr(migration_tools.DatabaseBackendFactory, "create_backend", unexpected_backend)
    with pytest.raises(ValueError, match="PostgreSQL destination"):
        migration_tools.migrate_workflows_sqlite_to_postgres(source, DatabaseConfig(backend_type=BackendType.SQLITE))


def test_copy_table_escapes_double_quote_identifiers(tmp_path: Path) -> None:
    table_name = 'odd"name'
    col_name = 'col"name'
    db_path = tmp_path / "source_identifiers.db"

    conn = sqlite3.connect(str(db_path))
    conn.execute(
        'CREATE TABLE "odd""name" ("id" INTEGER PRIMARY KEY AUTOINCREMENT, "col""name" TEXT NOT NULL)'
    )
    conn.execute(
        'INSERT INTO "odd""name" ("col""name") VALUES (?)',
        ("value",),
    )
    conn.commit()
    conn.close()

    sqlite_conn = sqlite3.connect(str(db_path))
    sqlite_conn.row_factory = sqlite3.Row

    meta = migration_tools.TableMeta(
        name=table_name,
        source_name=table_name,
        columns=["id", col_name],
        pg_columns=["id", col_name],
        pk_columns=["id"],
        sequence_columns=["id"],
    )

    stub_backend = _StubBackend()
    migration_tools._copy_table(sqlite_conn, stub_backend, object(), meta, batch_size=50)
    sqlite_conn.close()

    assert len(stub_backend.executed_many) == 1
    insert_sql, inserted_rows = stub_backend.executed_many[0]
    assert insert_sql.startswith('INSERT INTO "odd""name" ("id", "col""name") VALUES')
    assert inserted_rows == [(1, "value")]


def test_sync_sequences_escapes_single_quote_literals() -> None:
    stub_backend = _StubBackend()
    meta = migration_tools.TableMeta(
        name="odd'name",
        source_name="odd'name",
        columns=["id'name"],
        pg_columns=["id'name"],
        pk_columns=["id'name"],
        sequence_columns=["id'name"],
    )

    migration_tools._sync_sequences(stub_backend, object(), {meta.name: meta})

    sequence_sql = [sql for sql, _params in stub_backend.executed if sql.startswith("SELECT setval")]
    assert len(sequence_sql) == 1
    sql = sequence_sql[0]
    assert "pg_get_serial_sequence('odd''name', 'id''name')" in sql
    assert 'MAX("id\'name") FROM "odd\'name"' in sql


def test_migrate_sqlite_to_postgres_does_not_log_sensitive_label(
    monkeypatch: pytest.MonkeyPatch,
    sqlite_db: Path,
) -> None:
    stub_backend = _StubBackend()

    def fake_create_backend(config: DatabaseConfig) -> _StubBackend:
        return stub_backend

    monkeypatch.setattr(migration_tools.DatabaseBackendFactory, "create_backend", fake_create_backend)

    config = DatabaseConfig(backend_type=BackendType.POSTGRESQL)
    sensitive_label = "postgresql://alice:super-secret@example.test/app"

    messages: list[str] = []
    sink_id = migration_tools.logger.add(
        lambda message: messages.append(str(message.record.get("message", ""))),
        level="DEBUG",
        format="{message}",
    )
    try:
        migration_tools.migrate_sqlite_to_postgres(
            sqlite_db,
            config,
            batch_size=10,
            label=sensitive_label,
        )
    finally:
        migration_tools.logger.remove(sink_id)

    log_text = "\n".join(messages)
    assert sensitive_label not in log_text
    assert "super-secret" not in log_text


def test_migration_excludes_fts_storage_and_keeps_ordinary_content(tmp_path, monkeypatch):
    source = tmp_path / "searchable-content.sqlite"
    conn = sqlite3.connect(source)
    try:
        conn.executescript("""
            CREATE VIRTUAL TABLE keyword_fts USING fts5(keyword);
            INSERT INTO keyword_fts VALUES ('title');
            CREATE VIRTUAL TABLE alternate_search USING fts5(keyword);
            INSERT INTO alternate_search VALUES ('note');
            CREATE TABLE notes_fts_content (id INTEGER PRIMARY KEY, body TEXT);
            INSERT INTO notes_fts_content VALUES (2, 'Preserve this ordinary table');
            CREATE TABLE intentionally_skipped (id INTEGER PRIMARY KEY);
        """)
    finally:
        conn.close()

    target = _StubBackend()
    monkeypatch.setattr(migration_tools.DatabaseBackendFactory, "create_backend", lambda _config: target)
    config = DatabaseConfig(backend_type=BackendType.POSTGRESQL, pg_database="migration-test")
    migration_tools.migrate_sqlite_to_postgres(source, config, skip_tables=["intentionally_skipped"])
    (insert, rows), = target.executed_many
    assert 'INSERT INTO "notes_fts_content"' in insert
    assert rows == [(2, "Preserve this ordinary table")]
    assert [sql for sql, _ in target.executed if sql.startswith("DELETE FROM")] == [
        'DELETE FROM "notes_fts_content"'
    ]
