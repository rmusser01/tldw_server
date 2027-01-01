"""Sync v2 outbox schema: SQLite v92->v93 and PostgreSQL v98->v99 (#3182, Wave 12 lane 12A).

One migration adds the empty ``sync_outbox`` table that records, in the
transaction that saves a row, that the row still has to be published to Sync
v2. The table has no foreign keys, so a row outlives a hard delete of its
object. PostgreSQL forces owner row-level security on it, as for
``document_chat_links``. There is no backfill: rows saved before the upgrade
are enrollment (sync doc section 4.3).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseBackend
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.migrations import postgres_steps, sqlite_steps
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration

_OUTBOX_COLUMNS = {
    "seq",
    "owner_id",
    "object_domain",
    "object_id",
    "conversation_id",
    "kind",
    "tombstone_payload_json",
    "state",
    "attempts",
    "last_attempt_at",
    "last_error_code",
    "error_since",
    "created_at",
}
_INSERT_ROW = (
    "INSERT INTO sync_outbox (owner_id, object_domain, object_id, kind, created_at) "
    "VALUES (?, 'chat.conversation', ?, 'create', '2026-12-11T00:00:00.000Z')"
)


@pytest.fixture(params=["sqlite", "postgres"])
def db_factory(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Callable[[], CharactersRAGDB]]:
    """Open isolated databases through the real initializer and close every handle and pool."""
    config = request.getfixturevalue("pg_database_config") if request.param == "postgres" else None
    opened: list[CharactersRAGDB] = []
    backends: list[DatabaseBackend] = []

    def create() -> CharactersRAGDB:
        backend = DatabaseBackendFactory.create_backend(config) if config else None
        if backend is not None:
            backends.append(backend)
        database = CharactersRAGDB(tmp_path / "outbox.db", client_id="user-1", backend=backend)
        opened.append(database)
        return database

    try:
        yield create
    finally:
        for database in opened:
            database.close_all_connections()
        for backend in backends:
            backend.get_pool().close_all()


def _is_postgres(db: CharactersRAGDB) -> bool:
    return db.backend_type.value == "postgresql"


def _current_version(postgres: bool) -> int:
    return CharactersRAGDB._POSTGRES_SCHEMA_VERSION if postgres else CharactersRAGDB._CURRENT_SCHEMA_VERSION


def _schema_version(db: CharactersRAGDB) -> int:
    row = db.execute_query(
        "SELECT version FROM db_schema_version WHERE schema_name = ?", (CharactersRAGDB._SCHEMA_NAME,)
    ).fetchone()
    return int(row["version"])


def _outbox_count(db: CharactersRAGDB) -> int:
    return int(db.execute_query("SELECT COUNT(*) AS n FROM sync_outbox").fetchone()["n"])


def _pin_previous_versions(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 92)
    patch.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", 98)


def _open_previous(db_factory: Callable[[], CharactersRAGDB], monkeypatch: pytest.MonkeyPatch) -> tuple[int, bool]:
    """Build a database at v92/v98; return its version and whether it is PostgreSQL."""
    with monkeypatch.context() as previous:
        _pin_previous_versions(previous)
        old = db_factory()
        version = _schema_version(old)
        postgres = _is_postgres(old)
        assert not old.backend.table_exists("sync_outbox")
        old.close_all_connections()
    return version, postgres


def test_current_versions_add_the_outbox_migration() -> None:
    assert CharactersRAGDB._CURRENT_SCHEMA_VERSION >= 93  # nosec B101
    assert CharactersRAGDB._POSTGRES_SCHEMA_VERSION >= 99  # nosec B101


def test_upgrade_creates_an_empty_outbox_and_bumps_the_version(
    db_factory: Callable[[], CharactersRAGDB], monkeypatch: pytest.MonkeyPatch
) -> None:
    previous_version, postgres = _open_previous(db_factory, monkeypatch)
    assert previous_version == (98 if postgres else 92)

    db = db_factory()
    assert _schema_version(db) == _current_version(postgres)
    assert {column["name"] for column in db.backend.get_table_info("sync_outbox")} == _OUTBOX_COLUMNS | {
        "update_generation"
    }
    assert _outbox_count(db) == 0


def test_an_interrupted_upgrade_rolls_back_the_table_and_the_version(
    db_factory: Callable[[], CharactersRAGDB], monkeypatch: pytest.MonkeyPatch
) -> None:
    previous_version, postgres = _open_previous(db_factory, monkeypatch)
    module: Any = postgres_steps if postgres else sqlite_steps
    step_name = "_migrate_from_v107_to_v108_postgres" if postgres else "_migrate_from_v101_to_v102_sqlite"
    step = getattr(module, step_name)

    def interrupted(ctx: Any, conn: Any) -> None:
        step(ctx, conn)
        raise RuntimeError("outbox migration interrupted")

    with monkeypatch.context() as failing:
        failing.setattr(module, step_name, interrupted)
        with pytest.raises(Exception, match="outbox migration interrupted"):
            db_factory()

    with monkeypatch.context() as previous:
        _pin_previous_versions(previous)
        probe = db_factory()
        assert _schema_version(probe) == previous_version
        assert not probe.backend.table_exists("sync_outbox")
        probe.close_all_connections()

    db = db_factory()
    assert _schema_version(db) == _current_version(postgres)
    assert _outbox_count(db) == 0


def test_reopening_a_current_database_keeps_the_outbox_and_its_rows(
    db_factory: Callable[[], CharactersRAGDB],
) -> None:
    db = db_factory()
    expected = _schema_version(db)
    db.execute_query(_INSERT_ROW, ("user-1", "conversation-1"), commit=True)
    db.close_all_connections()

    again = db_factory()
    assert _schema_version(again) == expected
    rows = again.execute_query("SELECT owner_id, object_id, state, attempts FROM sync_outbox").fetchall()
    assert [dict(row) for row in rows] == [
        {"owner_id": "user-1", "object_id": "conversation-1", "state": "pending", "attempts": 0}
    ]


def test_postgres_outbox_columns_and_constraints(pg_database_config: Any) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(":memory:", client_id="user-1", backend=backend)
    try:
        with backend.transaction() as conn:
            identity = backend.execute(
                "SELECT is_identity, identity_generation FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = 'sync_outbox' AND column_name = 'seq'",
                connection=conn,
            ).rows
            foreign_keys = backend.execute(
                "SELECT COUNT(*) AS n FROM pg_constraint "
                "WHERE conrelid = 'sync_outbox'::regclass AND contype = 'f'",
                connection=conn,
            ).scalar
            indexes = {
                row["indexdef"]
                for row in backend.execute(
                    "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() AND tablename = 'sync_outbox'",
                    connection=conn,
                ).rows
            }
        assert [dict(row) for row in identity] == [{"is_identity": "YES", "identity_generation": "ALWAYS"}]
        assert foreign_keys == 0
        assert any("(owner_id, state, seq)" in definition for definition in indexes)
        assert any("UNIQUE" in definition and "(owner_id, object_domain, object_id)" in definition for definition in indexes)
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_sqlite_outbox_has_no_foreign_keys_and_an_owner_state_index(tmp_path: Path) -> None:
    db = CharactersRAGDB(tmp_path / "outbox.db", client_id="user-1")
    try:
        conn = db.get_connection()
        assert conn.execute("PRAGMA foreign_key_list(sync_outbox)").fetchall() == []
        table_sql = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'sync_outbox'").fetchone()[0]
        assert "AUTOINCREMENT" in table_sql
        index_columns = {
            row["name"]: [column["name"] for column in conn.execute(f"PRAGMA index_info('{row['name']}')")]
            for row in conn.execute("PRAGMA index_list(sync_outbox)")
        }
        assert ["owner_id", "state", "seq"] in index_columns.values()
        assert ["owner_id", "object_domain", "object_id"] in index_columns.values()
    finally:
        db.close_all_connections()


@pytest.mark.postgres
@pytest.mark.owner_isolation
def test_postgres_outbox_rows_are_owner_only_under_forced_rls(pg_restricted_backend: DatabaseBackend) -> None:
    owner = CharactersRAGDB(":memory:", client_id="930001", owner_user_id="930001", backend=pg_restricted_backend)
    other = CharactersRAGDB(":memory:", client_id="930002", owner_user_id="930002", backend=pg_restricted_backend)
    try:
        with owner.transaction() as conn:
            flags = conn.execute(
                "SELECT relrowsecurity, relforcerowsecurity FROM pg_class "
                "WHERE relname = 'sync_outbox' AND relnamespace = current_schema()::regnamespace"
            ).fetchone()
            policies = conn.execute(
                "SELECT policyname, cmd, qual, with_check FROM pg_policies "
                "WHERE schemaname = current_schema() AND tablename = 'sync_outbox'"
            ).fetchall()
        assert flags["relrowsecurity"] is True
        assert flags["relforcerowsecurity"] is True
        assert [(row["policyname"], row["cmd"]) for row in policies] == [("sync_outbox_owner", "ALL")]
        for row in policies:
            assert "app.current_user_id" in row["qual"]
            assert "app.current_user_id" in row["with_check"]

        with owner.transaction() as conn:
            conn.execute(_INSERT_ROW, ("930001", "conversation-1"))
        with owner.transaction() as conn:
            assert conn.execute("SELECT COUNT(*) AS n FROM sync_outbox").fetchone()["n"] == 1
        with other.transaction() as conn:
            assert conn.execute("SELECT COUNT(*) AS n FROM sync_outbox").fetchone()["n"] == 0
            assert conn.execute("DELETE FROM sync_outbox").rowcount == 0

        with pytest.raises(Exception, match="row-level security"):
            with other.transaction() as conn:
                conn.execute(_INSERT_ROW, ("930001", "conversation-2"))

        with owner.transaction() as conn:
            rows = conn.execute("SELECT owner_id, object_id FROM sync_outbox").fetchall()
        assert [dict(row) for row in rows] == [{"owner_id": "930001", "object_id": "conversation-1"}]
    finally:
        owner.close_all_connections()
        other.close_all_connections()
