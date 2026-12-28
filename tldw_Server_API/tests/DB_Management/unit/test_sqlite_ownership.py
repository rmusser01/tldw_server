"""Regression tests for bounded SQLite checkout and wrapper release."""

import sqlite3
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.backends import factory
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend, SQLiteConnectionPool
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbFactory

pytestmark = pytest.mark.unit


@pytest.fixture
def pool(tmp_path, monkeypatch):
    class TrackedConnection(sqlite3.Connection):
        close_count = 0

        def close(self):
            self.close_count += 1
            super().close()

    path = str(tmp_path / "pool.db")
    instance = SQLiteConnectionPool(path, DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=path))
    monkeypatch.setattr(
        instance,
        "_create_connection",
        lambda: sqlite3.connect(path, check_same_thread=False, factory=TrackedConnection),
    )
    try:
        yield instance
    finally:
        instance.close_all()


def test_warm_checkouts_do_not_probe_every_owner(pool, monkeypatch):
    ready = threading.Barrier(9, timeout=5)
    release = threading.Event()

    def worker():
        connection = pool.get_connection()
        ready.wait()
        assert release.wait(5)
        return connection

    with ThreadPoolExecutor(max_workers=8) as executor:
        pending = [executor.submit(worker) for _ in range(8)]
        try:
            ready.wait()
            current = pool.get_connection()
            probes = 0
            lock_acquires = 0
            ref_scans = 0
            original = threading.Thread.is_alive
            real_lock = pool._lock

            def count_probes(thread):
                nonlocal probes
                probes += 1
                return original(thread)

            class CountedLock:
                def __enter__(self):
                    nonlocal lock_acquires
                    lock_acquires += 1
                    return real_lock.__enter__()

                def __exit__(self, *args):
                    return real_lock.__exit__(*args)

            class CountedRefs(dict):
                def __iter__(self):
                    nonlocal ref_scans
                    ref_scans += 1
                    return super().__iter__()

                def items(self):
                    nonlocal ref_scans
                    ref_scans += 1
                    return super().items()

                def values(self):
                    nonlocal ref_scans
                    ref_scans += 1
                    return super().values()

                def get(self, *args, **kwargs):
                    nonlocal ref_scans
                    ref_scans += 1
                    return super().get(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(threading.Thread, "is_alive", count_probes)
                patch.setattr(pool, "_lock", CountedLock())
                patch.setattr(pool, "_thread_refs", CountedRefs(pool._thread_refs))
                for _ in range(64):
                    assert pool.get_connection() is current
            assert probes == 0
            assert lock_acquires == 0
            assert ref_scans == 0
        finally:
            release.set()
    assert all(future.result().close_count == 1 for future in pending)
    assert current.execute("SELECT 1").fetchone() == (1,)


def test_reused_thread_id_does_not_adopt_a_stale_connection(pool):
    stale = pool._create_connection()
    previous = threading.Thread()
    tid = threading.get_ident()
    pool._connections[tid] = stale
    pool._thread_refs[tid] = weakref.ref(previous)
    fresh = pool.get_connection()
    assert fresh is not stale
    assert stale.close_count == 1
    pool.close_all()
    assert fresh.close_count == 1


def test_shutdown_defers_active_connection_close_until_thread_exit(pool):
    ready = threading.Event()
    release = threading.Event()

    def worker():
        borrowed = pool.get_connection()
        ready.set()
        assert release.wait(5)
        assert borrowed.execute("SELECT 2").fetchone() == (2,)
        with pytest.raises(DatabaseError):
            pool.get_connection()
        return borrowed

    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(worker)
        try:
            assert ready.wait(5)
            pool.close_all()
            pool.close_all()
        finally:
            release.set()
    assert pending.result().close_count == 1


def test_cold_checkout_cannot_open_a_connection_after_shutdown(pool, monkeypatch):
    waiting = threading.Event()
    lock = pool._lock

    class ObservedLock:
        def __enter__(self):
            waiting.set()
            lock.acquire()

        def __exit__(self, *args):
            lock.release()

    monkeypatch.setattr(pool, "_lock", ObservedLock())
    with ThreadPoolExecutor(max_workers=1) as executor:
        with lock:
            pending = executor.submit(pool.get_connection)
            assert waiting.wait(5)
            pool.close_all()
        with pytest.raises(DatabaseError):
            pending.result(timeout=5)
    assert pool.get_stats()["total_connections"] == 0


def test_wrapper_release_uses_one_indexed_lookup_and_keeps_borrower_alive(tmp_path, monkeypatch):
    class Registry(dict):
        scans = 0
        lookups = 0

        def values(self):
            self.scans += 1
            return super().values()

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

        def items(self):
            self.scans += 1
            return super().items()

        def get(self, *args):
            self.lookups += 1
            return super().get(*args)

    wrappers = [MediaDbFactory.for_sqlite_path(str(tmp_path / f"{i}.db"), client_id=str(i)) for i in range(32)]
    managed = [wrapper.backend for wrapper in wrappers]
    try:
        existing = managed[-1].get_pool().get_connection()
        registry = Registry(factory._sqlite_backend_registry)
        with monkeypatch.context() as patch:
            patch.setattr(factory, "_sqlite_backend_registry", registry)
            wrappers[-1].close()
        assert registry.scans == 0
        assert registry.lookups == 1
        assert existing.execute("SELECT 1").fetchone()[0] == 1
    finally:
        factory.reset_managed_sqlite_backends(backends=managed)


def test_identity_index_tracks_targeted_and_full_resets_without_adopting_private_handles(tmp_path):
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "shared.db"))
    managed = factory.DatabaseBackendFactory.create_backend(config)
    wrapped = SimpleNamespace(_authnz_wrapped_backend=managed)
    clone = SQLiteBackend(config)
    private = factory.DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=":memory:")
    )
    try:
        assert factory.release_managed_backend(wrapped)
        assert not factory.release_managed_backend(clone)
        assert not factory.release_managed_backend(private)
        factory.reset_managed_sqlite_backends(backends=[wrapped])
        replacement = factory.DatabaseBackendFactory.create_backend(config)
        assert not factory.is_factory_managed_backend(wrapped)
        assert factory.is_factory_managed_backend(replacement)
        factory.reset_backend_registry()
        assert not factory.is_factory_managed_backend(replacement)
    finally:
        factory.reset_managed_sqlite_backends(sqlite_targets=[config.sqlite_path])
