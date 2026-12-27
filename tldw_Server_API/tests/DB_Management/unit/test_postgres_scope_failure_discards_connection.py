"""A connection whose tenant scope cannot be set must never be handed out.

Tenant GUCs are session-scoped, so a pooled checkout keeps the previous
borrower's ``app.current_user_id`` until something overwrites it. When
re-scoping at checkout failed, the failure used to be logged at debug and the
connection returned anyway -- still carrying the last request's identity.
"""

from __future__ import annotations

from types import SimpleNamespace

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict

import tldw_Server_API.app.core.DB_Management.backends.postgresql_backend as pg_backend
from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
    DatabaseConfig,
    DatabaseError,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime import connection_lifecycle
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.unit


class _Cursor:
    def __init__(self, conn: _Conn) -> None:
        self.conn = conn

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def execute(self, sql: str, params: tuple | None = None) -> None:
        if self.conn.fail_set_config and "set_config" in sql:
            raise psycopg.OperationalError("injected set_config failure")
        self.conn.executed.append((sql, params))


class _Conn:
    def __init__(self) -> None:
        self.fail_set_config = False
        self.closed = False
        self.row_factory = None
        self.executed: list[tuple[str, tuple | None]] = []

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def rollback(self) -> None:
        return None

    def commit(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class _Delegate:
    """Stands in for psycopg_pool.ConnectionPool: one checkout, returns recorded."""

    def __init__(self, conn: _Conn) -> None:
        self.conn = conn
        self.returned: list[_Conn] = []

    def getconn(self) -> _Conn:
        return self.conn

    def putconn(self, conn: _Conn) -> None:
        self.returned.append(conn)

    def close(self) -> None:
        return None


@pytest.fixture()
def wired(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    conn = _Conn()
    delegate = _Delegate(conn)
    monkeypatch.setattr(pg_backend, "PSYCOPG2_AVAILABLE", True)
    monkeypatch.setattr(
        pg_backend, "psycopg_pool", SimpleNamespace(ConnectionPool=lambda *_a, **_k: delegate)
    )
    backend = pg_backend.PostgreSQLBackend(
        DatabaseConfig(
            backend_type=BackendType.POSTGRESQL,
            connection_string="postgresql://unit/scope",
            pool_size=1,
        )
    )
    return SimpleNamespace(backend=backend, pool=backend.get_pool(), conn=conn, delegate=delegate)


def _assert_discarded(wired: SimpleNamespace) -> None:
    assert wired.conn.closed is True
    assert wired.delegate.returned == [wired.conn]


def test_checkout_scope_failure_discards_and_raises(wired: SimpleNamespace) -> None:
    wired.conn.fail_set_config = True

    with pytest.raises(DatabaseError):
        wired.pool.get_connection()

    _assert_discarded(wired)


def test_apply_scope_failure_discards_and_raises(wired: SimpleNamespace) -> None:
    conn = wired.pool.get_connection()
    conn.fail_set_config = True

    with pytest.raises(DatabaseError):
        wired.backend.apply_scope(conn)

    _assert_discarded(wired)


def test_media_connection_lifecycle_scope_failure_discards_and_raises(
    wired: SimpleNamespace,
) -> None:
    host = SimpleNamespace(
        backend=wired.backend,
        backend_type=BackendType.POSTGRESQL,
        persistent=None,
        _get_txn_conn=lambda: None,
    )
    host._get_persistent_conn = lambda: host.persistent
    host._set_persistent_conn = lambda conn: setattr(host, "persistent", conn)
    assert connection_lifecycle.get_connection(host) is wired.conn
    wired.conn.fail_set_config = True

    with pytest.raises(DatabaseError):
        connection_lifecycle.get_connection(host)

    _assert_discarded(wired)
    assert host.persistent is None


def test_direct_connect_scope_failure_closes_and_raises(
    wired: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _Conn()
    raw.fail_set_config = True
    monkeypatch.setattr(pg_backend._PublicationPostgreSQLConnection, "connect", lambda *_a, **_k: raw)

    with pytest.raises(DatabaseError):
        wired.backend.connect()

    assert raw.closed is True


def test_no_scope_background_checkout_is_still_usable(wired: SimpleNamespace) -> None:
    """Background work runs with no request scope and must still get a connection."""
    conn = wired.pool.get_connection()

    assert conn is wired.conn
    assert conn.closed is False
    assert wired.delegate.returned == []
    assert any(
        "set_config('app.current_user_id'" in sql and params == ("", "", "", "", "0") for sql, params in conn.executed
    )


@pytest.mark.parametrize("failure", ["set", "commit"])
def test_chacha_failed_owner_binding_discards_checkout(failure):
    """Never return a connection that might still have another user's scope."""
    from unittest.mock import Mock

    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError

    conn, pool = Mock(), Mock()
    operation = conn.commit if failure == "commit" else conn.cursor.return_value.execute
    operation.side_effect = RuntimeError("scope unavailable")
    with pytest.raises(CharactersRAGDBError):
        CharactersRAGDB._apply_postgres_client_scope(SimpleNamespace(client_id="42"), conn, pool)
    pool.discard_connection.assert_called_once_with(conn)
    pool.get_connection.assert_not_called()


@pytest.mark.parametrize(
    "failure,transient", [(psycopg.errors.AdminShutdown, True), (psycopg.errors.InsufficientPrivilege, False)]
)
def test_scope_failure_keeps_only_the_error_code_for_retries(
    wired: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, failure: type[psycopg.Error], transient: bool
) -> None:
    """Claims jobs retry after a database restart, so the code must survive the redaction."""
    from tldw_Server_API.app.core.Claims_Extraction.claims_job_handlers import _is_transient_claims_storage_error

    def fail(*_args: object) -> None:
        raise failure("private driver text")

    monkeypatch.setattr(_Cursor, "execute", fail)
    with pytest.raises(DatabaseError, match="scope") as caught:
        wired.pool.get_connection()
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert "private driver text" not in str(caught.value)
    assert _is_transient_claims_storage_error(caught.value) is transient


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize(
    "failure,transient",
    [
        (psycopg.errors.AdminShutdown, True),
        (psycopg.errors.DeadlockDetected, True),
        (psycopg.errors.UndefinedTable, False),
    ],
)
def test_query_failure_keeps_only_the_error_code_for_retries(
    wired: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, batch: bool, failure: type[psycopg.Error], transient: bool
) -> None:
    """A restart during a running query is as temporary as one before the checkout."""
    from tldw_Server_API.app.core.Claims_Extraction.claims_job_handlers import _is_transient_claims_storage_error

    connection = wired.pool.get_connection()

    def fail(*_args: object) -> None:
        raise failure("private driver text")

    monkeypatch.setattr(_Cursor, "execute", fail)
    monkeypatch.setattr(_Cursor, "executemany", fail, raising=False)
    with pytest.raises(DatabaseError, match="execution failed") as caught:
        if batch:
            wired.backend.execute_many("SELECT 1", [()], connection=connection)
        else:
            wired.backend.execute("SELECT 1", connection=connection)
    assert "private driver text" not in str(caught.value)
    assert _is_transient_claims_storage_error(caught.value) is transient


@pytest.mark.parametrize("component", ["reset", "row_security", "gucs", "scope_context"])
def test_scope_fault_never_rolls_back_and_retries_the_callers_work(
    wired: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, component: str
) -> None:
    """A one-time fault must reject the session even if a retry could succeed."""
    connection = wired.pool.get_connection()
    rollbacks = []
    monkeypatch.setattr(connection, "rollback", lambda: rollbacks.append("rollback"))
    original = _Cursor.execute
    failures = []

    def fail_once(*args: object) -> None:
        if not failures:
            failures.append("fault")
            raise RuntimeError("private scope values")

    def execute(self: _Cursor, sql: str, params: tuple | None = None) -> None:
        guard = {"reset": "RESET SESSION", "row_security": "SET row_security", "gucs": "set_config"}
        if guard.get(component, "unmatched") in sql:
            fail_once()
        original(self, sql, params)

    monkeypatch.setattr(_Cursor, "execute", execute)
    if component == "scope_context":
        monkeypatch.setattr(pg_backend, "get_scope", fail_once)
    with pytest.raises(DatabaseError, match="scope") as caught:
        wired.backend.apply_scope(connection)
    _assert_discarded(wired)
    assert not rollbacks
    assert "private scope values" not in str(caught.value)


def test_media_replaces_all_settings_once_per_borrow(wired: SimpleNamespace) -> None:
    """The first Media acquisition goes through the real pool wrapper."""
    host = SimpleNamespace(
        backend=wired.backend,
        backend_type=BackendType.POSTGRESQL,
        persistent=None,
        _get_txn_conn=lambda: None,
    )
    host._get_persistent_conn = lambda: host.persistent
    host._set_persistent_conn = lambda conn: setattr(host, "persistent", conn)

    with scoped_context(user_id=3, org_ids=[4, 5], team_ids=[6], is_admin=True):
        first = connection_lifecycle.get_connection(host)
    with scoped_context(user_id=7, org_ids=[], team_ids=[]):
        second = connection_lifecycle.get_connection(host)
    assert first is second is wired.conn
    assert [params for sql, params in first.executed if "set_config(" in sql] == [
        ("3", "3", "4,5", "6", "1"),
        ("7", "7", "", "", "0"),
    ]


@pytest.mark.parametrize("explicit", [None, "postgresql://reader@localhost:15432/content?sslmode=require"])
def test_direct_and_pooled_conninfo_round_trip(monkeypatch: pytest.MonkeyPatch, explicit: str | None) -> None:
    """Use libpq's parser at both driver boundaries, including quoted values."""
    suffix = " value'with\\quotes"
    cfg = DatabaseConfig(
        backend_type=BackendType.POSTGRESQL,
        connection_string=explicit,
        pg_host="host" + suffix,
        pg_user="reader" + suffix,
        pg_database="content" + suffix,
        pg_password="fixture" + suffix,
    )
    seen = []

    def connect(dsn: str, **_kwargs: object) -> _Conn:
        seen.append(dsn)
        return _Conn()

    monkeypatch.setattr(pg_backend.psycopg_pool, "ConnectionPool", connect)
    monkeypatch.setattr(pg_backend._PublicationPostgreSQLConnection, "connect", connect)
    backend = pg_backend.PostgreSQLBackend(cfg)
    backend.get_pool()
    backend.connect()
    assert len(seen) == 2
    if explicit:
        assert seen == [explicit, explicit]
    else:
        for dsn in seen:
            assert conninfo_to_dict(dsn) == {
                "host": cfg.pg_host,
                "port": "5432",
                "user": cfg.pg_user,
                "password": cfg.pg_password,
                "dbname": cfg.pg_database,
                "connect_timeout": "10",
                "sslmode": "prefer",
            }


def test_default_postgres_conninfo_does_not_consume_sslmode_as_password() -> None:
    config = DatabaseConfig(backend_type=BackendType.POSTGRESQL)
    parsed = conninfo_to_dict(config.postgres_connection_string())
    assert parsed.pop("password") == ""
    assert parsed == {
        "host": "localhost",
        "user": "tldw_user",
        "port": "5432",
        "dbname": "tldw",
        "sslmode": "prefer",
        "connect_timeout": "10",
    }


def test_invalid_component_cannot_be_truncated_or_leak_in_error() -> None:
    cfg = DatabaseConfig(backend_type=BackendType.POSTGRESQL, pg_password="unprintable" + chr(0))
    with pytest.raises(DatabaseError) as caught:
        cfg.postgres_connection_string()
    assert "unprintable" not in str(caught.value)
