"""Ownership and release of a single skill registry checkout."""

import hashlib
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
from loguru import logger

from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB as chacha
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLConnectionPool
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteConnectionPool
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.chacha.skill_execution import skill_execution_database
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

pytestmark = pytest.mark.unit


@pytest.fixture
def path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path.resolve()))
    monkeypatch.setattr(chacha, "get_content_backend", lambda config: None)
    return DatabasePaths.resolve_user_base_directory(7) / DatabasePaths.CHACHA_DB_NAME


def provision(path: Path) -> None:
    db = chacha.CharactersRAGDB(path, client_id="7")
    db.close_connection()


@pytest.mark.parametrize("owner", [True, 0, -1, "7", 8, 7])
def test_invalid_or_missing_never_provisions(path, owner):
    with pytest.raises((ValueError, chacha.CharactersRAGDBError)):
        with skill_execution_database(owner, path):
            pytest.fail("unexpected checkout")
    assert not path.parent.exists()  # nosec B101 - pytest assertion


def test_reject_existing_wrong_owner(path):
    provision(path)
    with pytest.raises(ValueError), skill_execution_database(8, path):
        pytest.fail("wrong owner")


def test_reject_existing_alias(path):
    provision(path)
    other = path.rename(path.with_suffix(".other"))
    try:
        path.symlink_to(other)
    except (OSError, NotImplementedError):
        pytest.skip("filesystem does not support symlinks")
    with pytest.raises(ValueError), skill_execution_database(7, path):
        pytest.fail("alias")


def test_no_schema_bootstrap(path):
    path.parent.mkdir()
    path.touch()
    with pytest.raises(chacha.CharactersRAGDBError), skill_execution_database(7, path):
        pytest.fail("uninitialized database")
    assert path.stat().st_size == 0  # nosec B101 - pytest assertion


def test_atomic_identity_rollback_release_and_logs(path):
    caller = chacha.CharactersRAGDB(path, client_id="7")
    existing = caller.get_connection()
    messages = []
    sink = logger.add(messages.append, level="DEBUG")
    name = "private-skill"
    data = {"name": name, "directory_path": "private-directory"}
    try:
        with skill_execution_database(7, path) as db:
            assert db.client_id == db.owner_user_id == "7"  # nosec B101 - pytest assertion
            conn = db.get_connection()
            statements = []
            conn.set_trace_callback(statements.append)
            with pytest.raises(RuntimeError), db.transaction():
                old = db.insert_skill_registry(data)
                raise RuntimeError("private-failure")
            with db.transaction():
                assert db.get_skill_registry(name) is None  # nosec B101 - pytest assertion
                current = db.insert_skill_registry(data)
            with pytest.raises(chacha.ConflictError), db.transaction():
                db.update_skill_registry(name, {"file_hash": "wrong"}, 1, expected_uuid=old)
            with db.transaction():
                db.update_skill_registry(name, {"file_hash": "private-hash"}, 1, expected_uuid=current)
                assert db.get_skill_registry(name)["version"] == 2  # nosec B101 - pytest assertion
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")
        with pytest.raises(chacha.CharactersRAGDBError):
            db.get_connection()
        assert existing.execute("SELECT 1").fetchone()[0] == 1  # nosec B101 - pytest assertion
        assert not any("CREATE " in sql.upper() for sql in statements)  # nosec B101 - pytest assertion
    finally:
        logger.remove(sink)
        caller.close_connection()
    assert not any(token in "".join(messages) for token in (str(path), "private-"))  # nosec B101 - pytest assertion


def test_replaced_sqlite_target_blocks_result(path):
    provision(path)
    with pytest.raises(chacha.CharactersRAGDBError, match="Owner database changed"):
        with skill_execution_database(7, path):
            path.rename(path.with_suffix(".previous"))
            path.touch()


def test_sqlite_close_failure_blocks_result(path, monkeypatch):
    provision(path)
    create = SQLiteConnectionPool._create_connection

    def broken(pool):
        conn = create(pool)
        proxy = Mock(wraps=conn)

        def close():
            conn.close()
            raise sqlite3.Error("private-close")

        proxy.close.side_effect = close
        return proxy

    monkeypatch.setattr(SQLiteConnectionPool, "_create_connection", broken)
    with pytest.raises((sqlite3.Error, chacha.CharactersRAGDBError)), skill_execution_database(7, path):
        pass


def test_sqlite_close_failure_preserves_body_error(path, monkeypatch):
    provision(path)
    messages = []
    sink = logger.add(messages.append)
    try:
        with pytest.raises(ValueError, match="primary"), skill_execution_database(7, path):
            original = SQLiteConnectionPool.clear_thread_local_connection

            def fail_after_close(pool, **kwargs):
                original(pool, **kwargs)
                raise sqlite3.Error("private-close")

            monkeypatch.setattr(SQLiteConnectionPool, "clear_thread_local_connection", fail_after_close)
            raise ValueError("primary")
    finally:
        logger.remove(sink)
    assert "SQLite checkout cleanup failed" in "".join(messages)
    assert "private-close" not in "".join(messages)


def test_sqlite_rejects_incompatible_pool_before_checkout(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A generic pool cannot guarantee a bounded SQLite checkout and strict release."""
    provision(path)
    pool = Mock()
    monkeypatch.setattr(chacha.SQLiteBackend, "get_pool", lambda self: pool)

    with pytest.raises(chacha.CharactersRAGDBError, match="Unsupported SQLite connection pool"):
        with skill_execution_database(7, path, remaining=lambda: 0.25):
            pytest.fail("unexpected checkout")
    pool.get_connection.assert_not_called()


def test_budgeted_sqlite_checkout_keeps_pool_functions(path):
    provision(path)
    with skill_execution_database(7, path, remaining=lambda: 0.25) as db:
        row = (
            db.get_connection()
            .execute("SELECT h1_sha256('abc'), tldw_unicode_lower('ABC'), tldw_utc_timestamp('2026-01-01T00:00:00Z')")
            .fetchone()
        )
        assert row[0] == hashlib.sha256(b"abc").hexdigest()  # nosec B101 - pytest assertion
        assert row[1] == "abc"  # nosec B101 - pytest assertion
        assert row[2] == "2026-01-01T00:00:00.000000+00:00"  # nosec B101 - pytest assertion


def test_sqlite_budget_applies_before_exclusive_lock_and_closes_checkout(path, monkeypatch):
    provision(path)
    writer = sqlite3.connect(path)
    connect = sqlite3.connect
    opened = []

    def bounded_connect(*args, **kwargs):
        if kwargs.get("timeout", 5) > 0.01:
            pytest.fail("Unbounded SQLite setup under an exclusive lock")
        conn = connect(*args, **kwargs)
        opened.append(conn)
        return conn

    try:
        writer.execute("PRAGMA journal_mode=DELETE")
        writer.execute("BEGIN EXCLUSIVE")
        monkeypatch.setattr(sqlite3, "connect", bounded_connect)
        with pytest.raises(chacha.CharactersRAGDBError, match="Skill registry unavailable"):
            with skill_execution_database(7, path, remaining=lambda: 0.01):
                pytest.fail("Exclusive lock should block schema verification")
    finally:
        writer.close()
    (checkout,) = opened
    with pytest.raises(sqlite3.ProgrammingError):
        checkout.execute("SELECT 1")


@pytest.fixture
def postgres(monkeypatch):
    backend = MagicMock(backend_type=chacha.BackendType.POSTGRESQL)
    pool = backend.get_pool.return_value = MagicMock(spec=PostgreSQLConnectionPool)
    conn = pool.get_connection.return_value
    conn.closed = False
    conn.cursor.return_value.__enter__.return_value.fetchone.return_value = ("7", True)
    monkeypatch.setattr(chacha, "get_content_backend", lambda config: backend)
    return pool, conn


def test_bounded_postgres_checkout_clears_deadline_on_reuse(monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends import postgresql_backend as pg

    clock = Mock(return_value=1.0)
    monkeypatch.setattr(pg, "time", Mock(monotonic=clock))
    conn = MagicMock(spec=pg._PooledConnection)
    pool = Mock(_closed=False)
    pool._pool.getconn.return_value = conn
    checkout = PostgreSQLConnectionPool.get_connection(pool, timeout=0.5, bound_operation=True)
    assert checkout.operation_deadline == 1.5
    PostgreSQLConnectionPool.return_connection(pool, checkout, strict=True)
    clock.return_value = 2.0
    ordinary = PostgreSQLConnectionPool.get_connection(pool)
    assert ordinary is conn and ordinary.operation_deadline is None
    pool._pool.putconn.assert_called_once_with(conn)


def test_postgres_independent_scope_and_failed_return(path, postgres):
    pool, conn = postgres
    pool.return_connection.side_effect = RuntimeError("private-return")
    with chacha_operation():
        with pytest.raises(RuntimeError, match="operation cleanup failed"):
            with skill_execution_database(7, path) as db:
                assert db.client_id == "7"  # nosec B101 - pytest assertion
                assert db.get_connection()._connection is conn  # nosec B101 - pytest assertion
        pool.return_connection.assert_called_once_with(conn, strict=True)
        pool.close_all.assert_not_called()


def test_postgres_rejects_bypass_role_and_releases(path, postgres):
    pool, conn = postgres
    conn.cursor.return_value.__enter__.return_value.fetchone.return_value = ("7", False)
    with pytest.raises(chacha.CharactersRAGDBError), skill_execution_database(7, path):
        pytest.fail("RLS is inactive")
    pool.return_connection.assert_called_once_with(conn, strict=True)


@pytest.mark.parametrize("failure", ["rollback", "putconn"])
def test_strict_postgres_return_propagates_driver_errors(failure):
    pool = Mock(_closed=False)
    conn = MagicMock()
    target = conn.rollback if failure == "rollback" else pool._pool.putconn
    target.side_effect = RuntimeError("return failed")
    with pytest.raises(RuntimeError, match="return failed"):
        PostgreSQLConnectionPool.return_connection(pool, conn, strict=True)
    if failure == "rollback":
        pool.discard_connection.assert_called_once_with(conn)
    else:
        conn.close.assert_called_once()


def test_postgres_insert_respects_outer_transaction_and_redacts_failure(path, postgres, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import skill_registry_schema

    monkeypatch.setattr(skill_registry_schema, "verify_postgres_skill_registry", Mock())
    pool, conn = postgres
    messages = []
    sink = logger.add(messages.append, level="DEBUG")
    try:
        with skill_execution_database(7, path) as db:
            assert conn.cursor.return_value.__enter__.return_value.execute.call_args.args[1] == ("7",)  # nosec B101 - pytest assertion
            conn.commit.reset_mock()
            with pytest.raises(chacha.CharactersRAGDBError), db.transaction():
                db.insert_skill_registry({"name": "private-name", "directory_path": "private-path"})
                conn.commit.assert_not_called()
                conn.commit.side_effect = RuntimeError("private-error")
            conn.commit.assert_called_once_with()
            conn.rollback.assert_called_once()
        pool.return_connection.assert_called_once_with(conn, strict=True)
    finally:
        logger.remove(sink)
    assert not any(token in "".join(messages) for token in (str(path), "private-"))  # nosec B101 - pytest assertion
