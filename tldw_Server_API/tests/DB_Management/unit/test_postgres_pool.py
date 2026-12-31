"""Regression tests for PostgreSQL pool checkout cleanup and scoping."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import cast

import pytest

import tldw_Server_API.app.core.DB_Management.backends.postgresql_backend as pg_backend
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, ConnectionUnavailableError, DatabaseConfig


class _DummyConn:
    def __init__(self) -> None:
        self.closed = False
        self.close_calls = 0
        self.rollback_calls = 0
        self.row_factory = None
        self.info = SimpleNamespace(
            transaction_status=SimpleNamespace(name="IDLE")
        )

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True

    def rollback(self) -> None:
        self.rollback_calls += 1
        self.info.transaction_status.name = "IDLE"

    def cursor(self):
        return nullcontext(SimpleNamespace(execute=lambda _statement: None))

    def commit(self) -> None:
        self.info.transaction_status.name = "IDLE"


def _configure_fake_psycopg(monkeypatch) -> None:
    def _connect(_dsn: str, *, row_factory):
        connection = _DummyConn()
        connection.row_factory = row_factory
        return connection

    monkeypatch.setattr(pg_backend, "PSYCOPG2_AVAILABLE", True, raising=True)
    monkeypatch.setattr(pg_backend, "psycopg_pool", None, raising=False)
    monkeypatch.setattr(pg_backend, "psycopg", SimpleNamespace(connect=_connect), raising=False)
    monkeypatch.setattr(pg_backend, "dict_row", object(), raising=False)


def test_psycopg_pool_constructor_opens_primary_and_compatibility_paths(
    monkeypatch,
) -> None:
    """Both supported constructor paths must explicitly open the delegate."""

    calls: list[dict[str, object]] = []
    delegate = SimpleNamespace()

    def _pool_factory(_dsn: str, **kwargs: object) -> object:
        calls.append(kwargs)
        if len(calls) == 1:
            raise TypeError("simulate unsupported tuning arguments")
        return delegate

    monkeypatch.setattr(pg_backend, "PSYCOPG2_AVAILABLE", True, raising=False)
    monkeypatch.setattr(
        pg_backend,
        "psycopg_pool",
        SimpleNamespace(ConnectionPool=_pool_factory),
        raising=False,
    )
    cfg = DatabaseConfig(backend_type=BackendType.POSTGRESQL, pool_size=2, pool_timeout=7.5)

    pool = pg_backend.PostgreSQLConnectionPool(cfg)

    assert cast(object, pool._pool) is delegate
    assert [call.get("open") for call in calls] == [True, True]
    assert [(call.get("min_size"), call.get("max_size"), call.get("timeout")) for call in calls] == [
        (1, 2, 7.5), (1, 2, 7.5),
    ]


@pytest.mark.unit
@pytest.mark.parametrize("operation", ["discard_connection", "invalidate_connection"], ids=[
    "discard-poisoned-checkout", "invalidate-poisoned-checkout",
])
def test_psycopg_pool_discard_closes_and_returns_checkout_for_bookkeeping(
    monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    """A poisoned delegate checkout must still be paired with putconn()."""

    returned: list[_DummyConn] = []

    class _Delegate:
        """Record checkouts returned to the psycopg pool for replacement."""

        def putconn(self, connection: _DummyConn) -> None:
            """Retain the returned checkout as observable pool bookkeeping."""
            returned.append(connection)

    delegate = _Delegate()
    monkeypatch.setattr(pg_backend, "PSYCOPG2_AVAILABLE", True, raising=False)
    monkeypatch.setattr(
        pg_backend,
        "psycopg_pool",
        SimpleNamespace(ConnectionPool=lambda *_args, **_kwargs: delegate),
        raising=False,
    )
    cfg = DatabaseConfig(backend_type=BackendType.POSTGRESQL, pool_size=1)
    pool = pg_backend.PostgreSQLConnectionPool(cfg)
    poisoned = _DummyConn()

    getattr(pool, operation)(poisoned)

    assert poisoned.closed is True
    assert poisoned.close_calls == 1
    assert returned == [poisoned]


@pytest.mark.unit
@pytest.mark.parametrize("operation", ["return_connection", "discard_connection"])
@pytest.mark.parametrize("failure_type", [RuntimeError, Exception], ids=["classified", "unclassified"])
def test_pool_cleanup_preserves_exception_classification_and_return_ownership(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    failure_type: type[Exception],
) -> None:
    """Known close failures are suppressed; unknown ones preserve cleanup ownership."""
    events: list[tuple[str, _DummyConn]] = []
    failure = failure_type("private cleanup detail")
    poisoned = _DummyConn()

    def _close() -> None:
        events.append(("close", poisoned))
        raise failure

    def _putconn(connection: _DummyConn) -> None:
        events.append(("putconn", connection))
        if operation == "return_connection":
            raise RuntimeError("delegate return failed")

    monkeypatch.setattr(poisoned, "close", _close)
    monkeypatch.setattr(pg_backend, "PSYCOPG2_AVAILABLE", True, raising=False)
    monkeypatch.setattr(
        pg_backend,
        "psycopg_pool",
        SimpleNamespace(ConnectionPool=lambda *_args, **_kwargs: SimpleNamespace(putconn=_putconn)),
        raising=False,
    )
    pool = pg_backend.PostgreSQLConnectionPool(DatabaseConfig(backend_type=BackendType.POSTGRESQL, pool_size=1))

    if failure_type is RuntimeError:
        getattr(pool, operation)(poisoned)
    else:
        with pytest.raises(Exception) as raised:
            getattr(pool, operation)(poisoned)
        assert raised.value is failure

    expected = ["putconn", "close"] if operation == "return_connection" else ["close", "putconn"]
    assert events == [(event, poisoned) for event in expected]


@pytest.mark.parametrize(
    "failure_type",
    [None, RuntimeError, Exception],
    ids=["success", "classified", "unclassified"],
)
def test_checkout_scope_failure_discards_the_checkout(monkeypatch, failure_type):
    """No scope, no connection: a checkout that cannot be scoped is never handed out."""
    _configure_fake_psycopg(monkeypatch)
    raw = _DummyConn()
    returned: list[_DummyConn] = []
    monkeypatch.setattr(
        pg_backend,
        "psycopg_pool",
        SimpleNamespace(
            ConnectionPool=lambda *_args, **_kwargs: SimpleNamespace(
                getconn=lambda: raw, putconn=returned.append, close=lambda: None
            )
        ),
    )
    pool = pg_backend.PostgreSQLConnectionPool(DatabaseConfig(backend_type=BackendType.POSTGRESQL))

    def apply_scope(connection):
        if failure_type is not None:
            raise failure_type("private scope detail")

    pool._apply_scope_settings = apply_scope
    try:
        if failure_type is None:
            assert pool.get_connection() is raw
            assert (raw.closed, returned) == (False, [])
        else:
            with pytest.raises(failure_type, match="private scope detail"):
                pool.get_connection()
            assert (raw.closed, returned) == (True, [raw])
    finally:
        pool.close_all()


@pytest.mark.unit
@pytest.mark.parametrize("timeout", [None, 0.1], ids=["pool-default", "explicit"])
@pytest.mark.parametrize("error_name", ["PoolTimeout", "PoolClosed"])
def test_checkout_failure_is_the_backend_error_without_driver_text(monkeypatch, timeout, error_name):
    """Callers catch DatabaseError, and its text can reach users: no driver class or message."""
    psycopg_pool = pytest.importorskip("psycopg_pool")

    def getconn(**_kwargs):
        raise getattr(psycopg_pool, error_name)("private driver detail")

    monkeypatch.setattr(
        pg_backend,
        "psycopg_pool",
        SimpleNamespace(ConnectionPool=lambda *_args, **_kwargs: SimpleNamespace(getconn=getconn)),
    )
    pool = pg_backend.PostgreSQLConnectionPool(DatabaseConfig(backend_type=BackendType.POSTGRESQL))

    logged = []
    sink = pg_backend.logger.add(
        lambda message: logged.append((message.record["level"].name, message.record["message"])),
        level="DEBUG",
        filter=lambda record: record["function"] == "_checkout",
    )
    try:
        with pytest.raises(ConnectionUnavailableError) as raised:
            pool.get_connection(timeout=timeout)
    finally:
        pg_backend.logger.remove(sink)

    assert str(raised.value) == "PostgreSQL checkout unavailable"
    assert raised.value.__suppress_context__
    # A caller that sets a timeout expects it to run out; the pool's own limit is worth a warning.
    assert logged == [("WARNING" if timeout is None else "DEBUG", f"PostgreSQL checkout failed ({error_name})")]


def _pool_handing_out(monkeypatch, connections, error=RuntimeError("no more connections")):
    """A pool of two whose native pool hands out these connections, then raises; and what came back."""
    _configure_fake_psycopg(monkeypatch)
    waiting, returned = list(connections), []

    def getconn(**_kwargs):
        if waiting:
            return waiting.pop(0)
        raise error

    native = SimpleNamespace(getconn=getconn, putconn=returned.append, close=lambda: None)
    monkeypatch.setattr(pg_backend, "psycopg_pool", SimpleNamespace(ConnectionPool=lambda *_a, **_k: native))
    return pg_backend.PostgreSQLConnectionPool(
        DatabaseConfig(backend_type=BackendType.POSTGRESQL, pool_size=2)
    ), returned


def _lose(connection):
    connection.closed = True
    raise pg_backend.DatabaseError("private scope detail")


@pytest.mark.unit
def test_a_pooled_connection_lost_while_idle_is_replaced(monkeypatch):
    """Only the first use shows the loss, and nothing has run by then: the caller must not see it."""
    lost, good = _DummyConn(), _DummyConn()
    pool, returned = _pool_handing_out(monkeypatch, [lost, good])
    pool._apply_scope_settings = lambda connection: _lose(connection) if connection is lost else None

    assert pool.get_connection() is good
    assert (good.closed, returned) == (False, [lost])
    pool.close_all()


@pytest.mark.unit
def test_lost_connections_without_a_replacement_are_a_checkout_failure(monkeypatch):
    psycopg_pool = pytest.importorskip("psycopg_pool")
    lost = _DummyConn()
    pool, returned = _pool_handing_out(monkeypatch, [lost], psycopg_pool.PoolTimeout("private driver detail"))
    pool._apply_scope_settings = _lose

    with pytest.raises(ConnectionUnavailableError, match="^PostgreSQL checkout unavailable$"):
        pool.get_connection()
    assert returned == [lost]
    pool.close_all()


@pytest.mark.unit
def test_a_server_that_drops_every_new_connection_is_a_checkout_failure(monkeypatch):
    connections = [_DummyConn() for _ in range(10)]
    pool, returned = _pool_handing_out(monkeypatch, connections)
    pool._apply_scope_settings = _lose

    with pytest.raises(ConnectionUnavailableError, match="^PostgreSQL checkout unavailable$"):
        pool.get_connection()
    assert returned == connections[:3]  # every connection a pool of two can hold, and one new one
    pool.close_all()


@pytest.mark.unit
@pytest.mark.parametrize("timeout", [None, 1.0], ids=["pool-default", "explicit"])
def test_replacing_lost_connections_stops_when_the_time_is_up(monkeypatch, timeout):
    """A silently cut connection can take minutes to fail: a request must not go through all of them."""
    connections = [_DummyConn() for _ in range(3)]
    pool, returned = _pool_handing_out(monkeypatch, connections)
    asked = []
    native_getconn = pool._pool.getconn
    pool._pool.getconn = lambda **kwargs: asked.append(kwargs) or native_getconn()
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(pg_backend, "time", SimpleNamespace(monotonic=lambda: clock.now))
    limit = 30.0 if timeout is None else timeout

    def lose_slowly(connection):
        clock.now += limit * 0.6
        _lose(connection)

    pool._apply_scope_settings = lose_slowly
    with pytest.raises(ConnectionUnavailableError, match="^PostgreSQL checkout unavailable$"):
        pool.get_connection(timeout=timeout)
    assert returned == connections[:2]
    assert asked == [{} if timeout is None else {"timeout": timeout}] * 2
    pool.close_all()


@pytest.mark.unit
@pytest.mark.parametrize("lost", [True, False])
def test_the_scope_warning_says_when_the_connection_was_lost(monkeypatch, lost):
    """After a restart the replaced connections are no scope problem, and the log should not say so."""
    _configure_fake_psycopg(monkeypatch)
    connection = _DummyConn()

    def cursor():
        connection.closed = lost
        raise RuntimeError("private driver detail")

    connection.cursor = cursor
    logged = []
    sink = pg_backend.logger.add(
        lambda message: logged.append(message.record["message"]),
        level="WARNING",
        filter=lambda record: record["function"] == "_apply_scope_settings",
    )
    try:
        with pytest.raises(pg_backend.DatabaseError) as raised:
            pg_backend.PostgreSQLBackend._apply_scope_settings(connection)
    finally:
        pg_backend.logger.remove(sink)
    assert str(raised.value) == "PostgreSQL session scope could not be applied"
    assert logged == [
        "PostgreSQL connection was lost before its session scope was set" if lost
        else "Failed to configure PostgreSQL session scope settings"
    ]


@pytest.mark.unit
def test_a_scope_error_on_a_live_connection_is_raised_as_it_is(monkeypatch):
    live, unused = _DummyConn(), _DummyConn()
    pool, returned = _pool_handing_out(monkeypatch, [live, unused])

    def refuse(_connection):
        raise pg_backend.DatabaseError("scope refused")

    pool._apply_scope_settings = refuse
    with pytest.raises(pg_backend.DatabaseError, match="^scope refused$") as raised:
        pool.get_connection()
    assert not isinstance(raised.value, ConnectionUnavailableError)
    assert (live.closed, returned) == (True, [live])
    pool.close_all()


def test_pool_refuses_to_start_without_psycopg_pool(monkeypatch):
    """There is no hand-rolled fallback pool: it never reset tenant state on return."""
    _configure_fake_psycopg(monkeypatch)

    with pytest.raises(pg_backend.DatabaseError, match="psycopg-pool is not installed"):
        pg_backend.PostgreSQLConnectionPool(DatabaseConfig(backend_type=BackendType.POSTGRESQL))


@pytest.mark.parametrize("failure_step", ["rollback", "reset"])
def test_pool_return_discards_failed_cleanup_and_preserves_capacity(monkeypatch, failure_step):
    """Failed cleanup must never leave an open checkout available for reuse."""
    returned: list[_DummyConn] = []
    monkeypatch.setattr(
        pg_backend,
        "psycopg_pool",
        SimpleNamespace(ConnectionPool=lambda *_args, **_kwargs: SimpleNamespace(putconn=returned.append)),
    )
    pool = pg_backend.PostgreSQLConnectionPool(DatabaseConfig(backend_type=BackendType.POSTGRESQL))
    connection = _DummyConn()

    def fail(*_args):
        raise RuntimeError("cleanup failed")

    if failure_step == "rollback":
        monkeypatch.setattr(connection, "rollback", fail)
    else:
        monkeypatch.setattr(connection, "cursor", fail)

    pool.return_connection(connection)

    assert connection.closed
    assert returned == [connection]


def test_pool_return_unclassified_cleanup_failure_discards_before_propagating(monkeypatch):
    returned: list[_DummyConn] = []
    monkeypatch.setattr(
        pg_backend,
        "psycopg_pool",
        SimpleNamespace(ConnectionPool=lambda *_args, **_kwargs: SimpleNamespace(putconn=returned.append)),
    )
    pool = pg_backend.PostgreSQLConnectionPool(DatabaseConfig(backend_type=BackendType.POSTGRESQL))
    connection = _DummyConn()
    failure = Exception("unclassified rollback failure")

    def fail():
        raise failure

    monkeypatch.setattr(connection, "rollback", fail)
    with pytest.raises(Exception) as raised:
        pool.return_connection(connection)

    assert raised.value is failure
    assert connection.closed
    assert returned == [connection]


def test_native_connect_retains_dsn_factory_identity_and_scope(monkeypatch):
    _configure_fake_psycopg(monkeypatch)
    raw = _DummyConn()
    calls = []
    scoped = []

    def _connect(dsn, *, row_factory):
        calls.append((dsn, row_factory))
        raw.row_factory = row_factory
        return raw

    def _apply_scope(self, connection):
        scoped.append(connection)

    monkeypatch.setattr(pg_backend.psycopg, "connect", _connect)
    monkeypatch.setattr(pg_backend.PostgreSQLBackend, "_apply_scope_settings", _apply_scope)
    cfg = DatabaseConfig(
        backend_type=BackendType.POSTGRESQL,
        connection_string="postgresql://contract/owned",
        pool_size=1,
    )
    backend = pg_backend.PostgreSQLBackend(cfg)
    connection = backend.connect()
    try:
        assert connection is raw
        assert calls == [(cfg.connection_string, pg_backend.dict_row)]
        assert raw.row_factory is pg_backend.dict_row
        assert scoped == [raw]
    finally:
        backend.disconnect(raw)
