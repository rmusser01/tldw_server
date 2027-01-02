"""Tests for SQLite pool cleanup and connection ownership."""

import sqlite3
import subprocess  # nosec B404 - isolate process-wide SQLite state in a test interpreter.
import sys
import threading
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteConnectionPool

if TYPE_CHECKING:
    from loguru import Message


@pytest.fixture
def sqlite_pool(tmp_path: Path) -> Iterator[SQLiteConnectionPool]:
    """Provide an isolated SQLite pool and close all its connections after each test."""
    db_path = tmp_path / "invalidation.db"
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(db_path))
    pool = SQLiteConnectionPool(str(db_path), config)
    try:
        yield pool
    finally:
        pool.close_all()


@pytest.mark.unit
@pytest.mark.parametrize("connection_kind", ["current", "stale", "external"], ids=[
    "invalidate-current-handle", "preserve-replacement-handle", "preserve-unrelated-handle",
])
def test_sqlite_pool_invalidation_closes_only_the_supplied_connection(
    sqlite_pool: SQLiteConnectionPool, connection_kind: str,
) -> None:
    """Invalidation clears the matching cache entry without closing a different live handle."""
    current = sqlite_pool.get_connection()
    supplied = current
    if connection_kind == "stale":
        sqlite_pool.clear_thread_local_connection()
        current = sqlite_pool.get_connection()
    elif connection_kind == "external":
        supplied = sqlite3.connect(sqlite_pool.db_path)
    try:
        sqlite_pool.invalidate_connection(supplied)
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            supplied.execute("SELECT 1")
        if connection_kind == "current":
            assert sqlite_pool.get_stats()["active_connections"] == 0
            replacement = sqlite_pool.get_connection()
            assert replacement is not supplied
            assert replacement.execute("SELECT 1").fetchone()[0] == 1
        else:
            assert sqlite_pool.get_connection() is current
            assert current.execute("SELECT 1").fetchone()[0] == 1
    finally:
        supplied.close()


@pytest.mark.unit
@pytest.mark.parametrize("close_error", [
    sqlite3.OperationalError, OSError, RuntimeError, TypeError, ValueError, KeyboardInterrupt, SystemExit,
], ids=[
    "sqlite-close-error", "os-close-error", "runtime-close-error", "type-close-error", "value-close-error",
    "keyboard-interrupt-propagates-without-log", "system-exit-propagates-without-log",
])
@pytest.mark.parametrize("operation", ["invalidate_connection", "clear_thread_local_connection"], ids=[
    "invalidate-checkout", "clear-current-checkout",
])
def test_sqlite_pool_detaches_rejected_handle_after_close_failure(
    sqlite_pool: SQLiteConnectionPool,
    monkeypatch: pytest.MonkeyPatch,
    close_error: type[BaseException],
    operation: str,
) -> None:
    """Close failures never permit reuse; ordinary errors log and interruptions propagate."""
    close_attempted = False

    class CloseFailureConnection(sqlite3.Connection):
        """Simulate a driver close failure while keeping real SQLite queries."""

        def close(self) -> None:
            """Fail the first close and allow later test teardown to release resources."""
            nonlocal close_attempted
            if not close_attempted:
                close_attempted = True
                raise close_error("close unavailable")
            super().close()

    failed = sqlite3.connect(sqlite_pool.db_path, factory=CloseFailureConnection)
    messages: list[Message] = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        with monkeypatch.context() as patch:
            patch.setattr(sqlite_pool, "_create_connection", lambda: failed)
            checkout = sqlite_pool.get_connection()
        ordinary_error = issubclass(close_error, Exception)
        expected = nullcontext() if ordinary_error else pytest.raises(close_error, match="close unavailable")
        with expected:
            if operation == "invalidate_connection":
                sqlite_pool.invalidate_connection(checkout)
            else:
                sqlite_pool.clear_thread_local_connection()
        assert sqlite_pool.get_stats()["active_connections"] == 0
        replacement = sqlite_pool.get_connection()
        assert replacement is not failed
        assert replacement.execute("SELECT 1").fetchone()[0] == 1
        records = [message.record for message in messages if "Failed to close" in message.record["message"]]
        if ordinary_error:
            assert len(records) == 1
            assert records[0]["extra"]["connection_id"] == id(failed)
            assert records[0]["extra"]["thread_id"] == threading.get_ident()
            assert records[0]["extra"]["error_type"] == close_error.__name__
            assert records[0]["exception"] is None
        else:
            assert records == []
    finally:
        logger.remove(sink)
        sqlite3.Connection.close(failed)


def test_sqlite_pool_prunes_dead_threads(tmp_path):
    db_path = tmp_path / "pool_test.db"
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(db_path))
    pool = SQLiteConnectionPool(str(db_path), config)

    def worker():
        conn = pool.get_connection()
        conn.execute("SELECT 1")

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()

    pool.get_connection()
    stats = pool.get_stats()
    assert stats["total_connections"] == 1
    pool.close_all()


def test_sqlite_checkout_retains_same_thread_native_identity(sqlite_pool):
    connection = sqlite_pool.get_connection()
    assert sqlite_pool.get_connection() is connection
    assert sqlite_pool._connections[threading.get_ident()] is connection
    sqlite_pool.invalidate_connection(connection)
    assert sqlite_pool.get_connection() is not connection


def test_simultaneous_sqlite_threads_keep_distinct_native_handles(sqlite_pool):
    from concurrent.futures import ThreadPoolExecutor

    ready = threading.Barrier(3, timeout=5)
    release = threading.Event()
    connections = []

    def checkout():
        connection = sqlite_pool.get_connection()
        connections.append(connection)
        assert sqlite_pool.get_connection() is connection
        ready.wait()
        assert release.wait(timeout=5)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(checkout) for _ in range(2)]
        try:
            ready.wait()
            assert len(connections) == 2
            assert connections[0] is not connections[1]
        finally:
            release.set()
        for future in futures:
            future.result(timeout=5)


def _partial_output(exc: subprocess.TimeoutExpired) -> str:
    """Join what a timed-out child printed; it is bytes on POSIX and text on Windows, even with text=True."""
    parts = (exc.stdout or "", exc.stderr or "")
    return "".join(part.decode(errors="replace") if isinstance(part, bytes) else part for part in parts)


@pytest.mark.parametrize("managed", [False, True])
def test_sqlite_inactive_database_close_all_finishes(tmp_path, managed):
    """Ordinary managed and unmanaged database teardown must complete."""
    code = """
import faulthandler
import sqlite3
import sys
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory, reset_backend_registry
managed = sys.argv[2] == 'True'
backend = None
if managed:
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=sys.argv[1]))
db = CharactersRAGDB(sys.argv[1], client_id='ordinary-owner', backend=backend)
raw = db.get_connection()
pool = db.backend.get_pool()
# Bound teardown independently of importing the application and opening the DB.
faulthandler.dump_traceback_later(15, exit=True)
try:
    with db.transaction():
        db.add_keyword('Must roll back')
        raise ValueError('primary body failure')
except ValueError:
    pass
db._get_thread_connection().rollback()
db.close_all_connections()
assert pool.get_stats()['closed'] is not managed
assert getattr(db._connection_state(), 'conn', None) is None
try:
    raw.execute('SELECT 1')
except sqlite3.ProgrammingError:
    pass
else:
    raise AssertionError('ordinary checkout was not closed')
if managed:
    fresh = db.get_connection()
    assert fresh is not raw
    assert fresh.execute('SELECT 1').fetchone()[0] == 1
    db.close_all_connections()
    pool.close_all()
    reset_backend_registry()
    db.close_connection()
    db.close_all_connections()
"""
    subprocess.run(  # nosec B603 - fixed Python probe, test-only argv, no shell.
        [sys.executable, "-c", code, str(tmp_path / "ordinary-teardown.db"), str(managed)],
        check=True,
        capture_output=True,
        text=True,
        timeout=45,  # Also cap startup; the child enforces the 15s teardown budget.
    )


@pytest.mark.parametrize(
    "operation",
    [
        "reset-hard",
        "reset-graceful",
        "target-hard",
        "target-graceful",
        "close",
        "clear",
        "invalidate",
        "prune",
        "db-close",
        "db-close-all",
        "db-unmanaged-close-all",
    ],
)
@pytest.mark.parametrize("competing_release", [False, True], ids=["same-thread", "competing-release"])
def test_sqlite_native_cleanup_finalizer_can_release_managed_backend(
    tmp_path: Path,
    operation: str,
    competing_release: bool,
) -> None:
    """Real native finalization may reenter managed release without a lock cycle."""
    code = """
import faulthandler
import sys
import threading
import time
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import (
    DatabaseBackendFactory, release_managed_backend, reset_backend_registry,
    reset_managed_sqlite_backends,
)
operation = sys.argv[2]
config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=sys.argv[1])
if operation == 'db-unmanaged-close-all':
    from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
    backend = SQLiteBackend(config)
else:
    backend = DatabaseBackendFactory.create_backend(config)
if operation.startswith('db-'):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    db = CharactersRAGDB(sys.argv[1], client_id='native-finalizer', backend=backend)
pool = backend.get_pool()
competing_release = sys.argv[3] == 'True'
finished = threading.Event()
entered = threading.Event()
contender_finished = threading.Event()
released = []
contender_results = []

def contend():
    assert entered.wait(8)
    contender_results.append(release_managed_backend(backend))
    contender_finished.set()

class NativeFinalizer:
    def __call__(self):
        return 1

    def __del__(self):
        print('FINALIZER_ENTERED', flush=True)
        entered.set()
        if competing_release:
            deadline = time.monotonic() + 3
            while not contender_finished.is_set() and not backend._pool_lock.locked():
                assert time.monotonic() < deadline, 'contender did not reach lifecycle preflight'
                time.sleep(0.001)
        released.append(release_managed_backend(backend))
        print('RELEASE_RETURNED', flush=True)
        finished.set()

def register():
    conn = pool.get_connection()
    conn.create_function('retained_finalizer', 0, NativeFinalizer())
    assert conn.execute('SELECT retained_finalizer()').fetchone()[0] == 1
    return conn

# Bound native work independently of importing the application and opening the DB.
faulthandler.dump_traceback_later(15, exit=True)
# Deferred reset can close a foreign checkout only after its owner exits.
if operation == 'prune' or operation.endswith('-graceful'):
    worker = threading.Thread(target=register)
    worker.start()
    worker.join(5)
    assert not worker.is_alive()
else:
    conn = register()
assert not finished.is_set()
if competing_release:
    contender = threading.Thread(target=contend)
    contender.start()
if operation.startswith('reset-'):
    reset_backend_registry(mode=operation.split('-')[1])
elif operation.startswith('target-'):
    reset_managed_sqlite_backends(mode=operation.split('-')[1], backends=[backend])
elif operation == 'close':
    pool.close_all()
elif operation == 'clear':
    pool.clear_thread_local_connection()
elif operation == 'invalidate':
    pool.invalidate_connection(conn)
elif operation == 'db-close':
    db.close_connection()
elif operation.endswith('close-all'):
    db.close_all_connections()
else:
    pool._prune_dead_threads()
assert finished.wait(8), 'native finalizer entered but managed release did not return'
if competing_release:
    contender.join(5)
    assert not contender.is_alive()
    assert contender_results == released
faulthandler.cancel_dump_traceback_later()
assert released == [not operation.startswith(('reset-', 'target-', 'db-unmanaged-'))]
print('CLEANUP_FINISHED', flush=True)
"""
    try:
        result = subprocess.run(  # nosec B603 - fixed Python probe, test-only argv, no shell.
            [sys.executable, "-c", code, str(tmp_path / "native-finalizer.db"), operation, str(competing_release)],
            check=True,
            capture_output=True,
            text=True,
            timeout=45,  # Also cap startup; the child enforces the 15s native budget.
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"Native cleanup timed out:\n{_partial_output(exc)}")
    except subprocess.CalledProcessError as exc:
        pytest.fail(f"Native cleanup failed:\n{exc.stdout}\n{exc.stderr}")
    assert "FINALIZER_ENTERED\nRELEASE_RETURNED\nCLEANUP_FINISHED" in result.stdout


@pytest.mark.parametrize(
    "operation",
    [
        "reset-hard",
        "reset-graceful",
        "target-hard",
        "target-graceful",
        "close",
        "clear",
        "invalidate",
        "prune",
        "db-close",
        "db-close-all",
        "db-unmanaged-close-all",
        "owner-dispose",
    ],
)
@pytest.mark.parametrize("acquisition", ["pool", "database"])
def test_sqlite_native_cleanup_finalizer_acquisition_and_sql(tmp_path: Path, operation: str, acquisition: str) -> None:
    """Native finalizers either refuse acquisition or retain a usable checkout."""
    code = """
import faulthandler
import sqlite3
import sys
import threading
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import (
    DatabaseBackendFactory, reset_backend_registry, reset_managed_sqlite_backends,
)
from tldw_Server_API.app.core.DB_Management.backends.publication_control import PublicationControlError
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
operation, acquisition = sys.argv[2:4]
config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=sys.argv[1])
backend = SQLiteBackend(config) if operation == 'db-unmanaged-close-all' else DatabaseBackendFactory.create_backend(config)
db = CharactersRAGDB(sys.argv[1], client_id='native-acquisition', backend=backend)
pool = backend.get_pool()
db.get_connection().execute('CREATE TABLE cleanup_observer (id TEXT PRIMARY KEY)')
finished = threading.Event()
acquired, refused, faults, guarded = [], [], [], []
source = []

class NativeFinalizer:
    def __call__(self):
        return 1

    def __del__(self):
        print('ACQUISITION_FINALIZER_ENTERED', flush=True)
        try:
            if operation == 'owner-dispose':
                raw = source[0]
                state = db._connection_state()
                admission = raw._publication_control
                before = (state.conn, state.publication_admission, dict(pool._connections), pool._closed)
            try:
                replacement = db.get_connection() if acquisition == 'database' else pool.get_connection()
            except (DatabaseError, CharactersRAGDBError, PublicationControlError) as exc:
                refused.append(type(exc).__name__)
                print('ACQUISITION_REFUSED', flush=True)
            else:
                acquired.append(replacement)
                replacement.execute("INSERT INTO cleanup_observer VALUES ('callback')")
                print('CALLBACK_SQL_EXECUTED', flush=True)
            if operation == 'owner-dispose':
                try:
                    raw.execute("INSERT INTO cleanup_observer VALUES ('late')")
                except PublicationControlError:
                    guarded.append(True)
                else:
                    raise AssertionError('retained admitted handle ran late SQL')
                assert raw._publication_control is admission
                assert before == (state.conn, state.publication_admission, dict(pool._connections), pool._closed)
        except BaseException as exc:
            faults.append(repr(exc))
        finally:
            finished.set()

def register():
    conn = db.get_connection() if acquisition == 'database' else pool.get_connection()
    source.append(conn)
    conn.create_function('retained_acquisition', 0, NativeFinalizer())
    assert conn.execute('SELECT retained_acquisition()').fetchone()[0] == 1

# Bound native work independently of importing the application and opening the DB.
faulthandler.dump_traceback_later(15, exit=True)
# Deferred reset can close a foreign checkout only after its owner exits.
if operation == 'prune' or operation.endswith('-graceful'):
    worker = threading.Thread(target=register)
    worker.start()
    worker.join(5)
    assert not worker.is_alive()
elif operation != 'owner-dispose':
    register()
assert not finished.is_set()
if operation.startswith('reset-'):
    reset_backend_registry(mode=operation.split('-')[1])
elif operation.startswith('target-'):
    reset_managed_sqlite_backends(mode=operation.split('-')[1], backends=[backend])
elif operation == 'close':
    pool.close_all()
elif operation == 'clear':
    pool.clear_thread_local_connection()
elif operation == 'invalidate':
    pool.invalidate_connection(source[0])
elif operation == 'prune':
    pool._prune_dead_threads()
elif operation == 'db-close':
    db.close_connection()
elif operation.endswith('close-all'):
    db.close_all_connections()
else:
    raw = db.get_connection()
    def deny_settlement(action, arg1, *args):
        if action == sqlite3.SQLITE_TRANSACTION and arg1 in {'COMMIT', 'ROLLBACK'}:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    raw.set_authorizer(deny_settlement)
    try:
        with db._keyword_publication():
            admission = raw._publication_control
            source.append(raw)
            # Unsafe native-state fault injection: covered active registration stays forbidden.
            sqlite3.Connection.create_function(raw, 'retained_acquisition', 0, NativeFinalizer())
            assert raw.execute('SELECT retained_acquisition()').fetchone()[0] == 1
            assert not finished.is_set()
            raw.execute("INSERT INTO cleanup_observer VALUES ('pending')")
    except CharactersRAGDBError as exc:
        assert 'unknown' in str(exc)
    else:
        raise AssertionError('denied native settlement unexpectedly succeeded')
    assert admission.native_outcome == 'unknown'
    assert raw._publication_control is None
    assert db._connection_state().publication_admission is None
    assert guarded == [True]
assert finished.wait(8), 'native finalizer did not execute during cleanup'
assert faults == [], faults
expect_refusal = operation.startswith(('reset-', 'target-')) or operation in {'close', 'db-unmanaged-close-all', 'owner-dispose'}
assert bool(refused) is expect_refusal, (operation, refused, acquired)
assert len(refused) + len(acquired) == 1
observer = sqlite3.connect(sys.argv[1])
try:
    assert observer.execute('SELECT id FROM cleanup_observer').fetchall() == ([] if expect_refusal else [('callback',)])
finally:
    observer.close()
if acquired:
    survivor = acquired[0]
    assert survivor is not source[0]
    assert pool.get_connection() is survivor
    assert survivor.execute('SELECT id FROM cleanup_observer').fetchone()[0] == 'callback'
    if acquisition == 'database':
        assert getattr(db._connection_state(), 'conn', None) is survivor, 'cleanup discarded the callback-acquired database state'
        assert db.get_connection() is survivor
    survivor.execute("INSERT INTO cleanup_observer VALUES ('survived')")
if operation == 'owner-dispose':
    fresh = db.get_connection()
    assert fresh is not source[0]
    fresh.execute("INSERT INTO cleanup_observer VALUES ('fresh')")
reset_managed_sqlite_backends(backends=[backend])
faulthandler.cancel_dump_traceback_later()
print('ACQUISITION_CLEANUP_FINISHED', flush=True)
"""
    try:
        result = subprocess.run(  # nosec B603 - fixed Python probe, test-only argv, no shell.
            [sys.executable, "-c", code, str(tmp_path / "native-acquisition.db"), operation, acquisition],
            check=True,
            capture_output=True,
            text=True,
            timeout=45,  # Also cap startup; the child enforces the 15s native budget.
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"Native finalizer acquisition timed out:\n{_partial_output(exc)}")
    except subprocess.CalledProcessError as exc:
        pytest.fail(f"Native finalizer acquisition failed:\n{exc.stdout}\n{exc.stderr}")
    assert "ACQUISITION_FINALIZER_ENTERED" in result.stdout
    assert "ACQUISITION_CLEANUP_FINISHED" in result.stdout
