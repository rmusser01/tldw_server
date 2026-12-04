"""Ownership and retirement of PostgreSQL content pools."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from configparser import ConfigParser
from contextlib import nullcontext
from threading import Event, Lock
from unittest.mock import MagicMock, Mock

import pytest

from tldw_Server_API.app.core.DB_Management import content_backend
from tldw_Server_API.app.core.DB_Management.backends import factory
from tldw_Server_API.app.core.DB_Management.backends import postgresql_backend as pg
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig


@pytest.fixture
def content_config(monkeypatch):
    """Exercise cache rotation independently of the deployment's content config."""
    monkeypatch.setattr(content_backend, "_cached_backend", None)
    monkeypatch.setattr(content_backend, "_cached_backend_signature", None)
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.delenv("TLDW_CONTENT_PG_DSN", raising=False)
    monkeypatch.delenv("POSTGRES_TEST_DSN", raising=False)
    config = ConfigParser()
    config.add_section("Database")
    return config


@pytest.mark.parametrize("checkout_before_rotation", [True, False], ids=["active", "late-first-use"])
def test_content_rotation_closes_only_after_last_borrower(
    monkeypatch, content_config, checkout_before_rotation,
):
    delegate = MagicMock()
    create = Mock(return_value=delegate)
    monkeypatch.setattr(pg.psycopg_pool, "ConnectionPool", create)
    backend = content_backend.get_content_backend(content_config)
    reference = weakref.ref(backend)

    if checkout_before_rotation:
        pool = backend.get_pool()
        checkout = pool.get_connection()

    for target in ("second", "third"):
        content_config.set("Database", "pg_connection_string", f"postgresql:///{target}")
        replacement = content_backend.get_content_backend(content_config)
        assert replacement is not backend
    content_backend.clear_cached_backend()
    assert create.call_count == int(checkout_before_rotation)

    if not checkout_before_rotation:
        pool = backend.get_pool()
        checkout = pool.get_connection()
    del backend
    gc.collect()
    delegate.close.assert_not_called()
    pool.return_connection(checkout)
    delegate.putconn.assert_called_once_with(checkout)
    del pool
    gc.collect()
    assert reference() is None
    delegate.close.assert_called_once()
    create.assert_called_once()


@pytest.mark.parametrize("override_pool", [False, True], ids=["inherits-native-pool", "supplies-custom-pool"])
def test_registered_backend_preserves_its_pool_lifetime(monkeypatch, content_config, override_pool):
    delegate = Mock()
    create = Mock(return_value=delegate)
    monkeypatch.setattr(pg.psycopg_pool, "ConnectionPool", create)

    class RegisteredBackend(pg.PostgreSQLBackend):
        """A factory-registered extension of the native backend."""

    if override_pool:
        monkeypatch.setattr(RegisteredBackend, "get_pool", lambda self: delegate)
    monkeypatch.setattr(factory, "_BACKEND_REGISTRY", factory._BACKEND_REGISTRY.copy())
    factory.register_backend(BackendType.POSTGRESQL, RegisteredBackend)

    backend = content_backend.get_content_backend(content_config)
    content_backend.clear_cached_backend()
    create.assert_not_called()
    pool = backend.get_pool()
    closer = delegate.close_all if override_pool else delegate.close
    closer.assert_not_called()
    del backend, pool
    gc.collect()
    closer.assert_called_once()


def test_explicit_shutdown_and_collection_close_native_pool_once(monkeypatch):
    delegate = Mock()
    monkeypatch.setattr(pg.psycopg_pool, "ConnectionPool", Mock(return_value=delegate))
    backend = pg.PostgreSQLBackend(DatabaseConfig(backend_type=BackendType.POSTGRESQL))
    pool = backend.get_pool()
    pool.close_all()
    pool.close_all()
    with pytest.raises(pg.DatabaseError, match="closed"):
        pool.get_connection()
    del backend, pool
    gc.collect()
    delegate.close.assert_called_once()


def test_concurrent_first_use_publishes_one_pool(monkeypatch):
    backend = pg.PostgreSQLBackend(DatabaseConfig(backend_type=BackendType.POSTGRESQL))
    first_constructing = Event()
    contender_arrived = Event()
    delegates = []
    lock = getattr(backend, "_pool_lock", Lock())

    class ObservedLock:
        """Report actual contention before letting the first constructor finish."""

        def __enter__(self):
            if not lock.acquire(blocking=False):
                contender_arrived.set()
                lock.acquire()

        def __exit__(self, *_exc):
            lock.release()

    monkeypatch.setattr(backend, "_pool_lock", ObservedLock(), raising=False)

    def create(*_args, **_kwargs):
        delegate = Mock()
        delegates.append(delegate)
        if first_constructing.is_set():
            # A duplicate constructor also releases the first worker, so a
            # missing lock fails the pool identity assertion without deadlock.
            contender_arrived.set()
        else:
            first_constructing.set()
            assert contender_arrived.wait(5)
        return delegate

    monkeypatch.setattr(pg.psycopg_pool, "ConnectionPool", create)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(backend.get_pool)
        assert first_constructing.wait(5)
        second = workers.submit(backend.get_pool)
        assert first.result(timeout=5) is second.result(timeout=5)
    assert len(delegates) == 1


def test_pool_initialization_can_retry_after_failure(monkeypatch):
    delegate = Mock()
    create = Mock(side_effect=[RuntimeError("offline"), RuntimeError("offline"), delegate])
    monkeypatch.setattr(pg.psycopg_pool, "ConnectionPool", create)
    backend = pg.PostgreSQLBackend(DatabaseConfig(backend_type=BackendType.POSTGRESQL))

    with pytest.raises(RuntimeError, match="offline"):
        backend.get_pool()
    pool = backend.get_pool()
    assert backend.get_pool() is pool
    assert create.call_count == 3
    pool.close_all()
    delegate.close.assert_called_once()


@pytest.mark.parametrize("failure", [False, True], ids=["success", "error"])
def test_execute_returns_checkout_to_originating_pool(monkeypatch, failure):
    backend = pg.PostgreSQLBackend(DatabaseConfig(backend_type=BackendType.POSTGRESQL))
    original, replacement = Mock(), Mock()
    monkeypatch.setattr(backend, "get_pool", Mock(side_effect=[original, replacement]))
    connection = original.get_connection.return_value
    cursor = connection.cursor.return_value
    cursor.description = None
    cursor.statusmessage = "SELECT 1"
    cursor.rowcount = 1
    if failure:
        cursor.execute.side_effect = RuntimeError("driver failure")
    with pytest.raises(pg.DatabaseError) if failure else nullcontext():
        backend.execute("SELECT 1")
    original.return_connection.assert_called_once_with(connection)
    replacement.return_connection.assert_not_called()


@pytest.mark.integration
@pytest.mark.postgres
def test_retired_pool_preserves_checkout_then_closes_its_socket(
    pg_database_config, content_config, monkeypatch,
):
    monkeypatch.setenv("TLDW_CONTENT_PG_DSN", pg_database_config.postgres_connection_string())
    backend = content_backend.get_content_backend(content_config)
    pool = backend.get_pool()
    with pool.connection() as connection:
        content_backend.clear_cached_backend()
        del backend
        gc.collect()
        assert connection.execute("SELECT 1 AS n").fetchone()["n"] == 1
    del pool
    gc.collect()
    assert connection.closed
