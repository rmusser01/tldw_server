"""Opt-in SQLite schema checks must identify the file the current thread will use."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.sqlite_file_identity import sqlite_file_identity

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("use_uri", [False, True])
def test_file_identity_tracks_new_reused_and_replaced_handles(tmp_path: Path, use_uri: bool) -> None:
    """Identify an absent file on the first open and retire a moved handle."""
    path = tmp_path / "test file.db"
    target = path.as_uri() + "?mode=rwc" if use_uri else str(path)
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=target))
    pool = backend.get_pool()
    try:
        identity = sqlite_file_identity(backend)
        assert identity == (str(path.resolve()), path.stat().st_dev, path.stat().st_ino)
        previous = pool.get_connection()
        assert sqlite_file_identity(backend) == identity
        assert pool.get_connection() is previous
        replacement = tmp_path / "replacement.db"
        replacement.touch()
        replacement.replace(path)
        assert sqlite_file_identity(backend) != identity
        assert pool.get_connection() is not previous
        path.unlink()
        assert sqlite_file_identity(backend) is not None
        assert path.is_file()
    finally:
        pool.close_all()


def test_regular_pool_reuse_does_not_repeat_file_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "shared.db"
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
    pool = backend.get_pool()
    checks = []
    stat = Path.stat

    def record_stat(target, *args, **kwargs):
        if target == path:
            checks.append(target)
        return stat(target, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", record_stat)
    try:
        connection = pool.get_connection()
        assert pool.get_connection() is connection
        assert checks == [path]
        assert sqlite_file_identity(backend) is not None
        assert pool.get_connection() is connection
    finally:
        pool.close_all()


def test_first_check_reopens_a_deleted_file_already_in_use_by_media(tmp_path: Path) -> None:
    path = tmp_path / "shared.db"
    backend = SQLiteBackend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path), sqlite_wal_mode=False)
    )
    pool = backend.get_pool()
    try:
        previous = pool.get_connection()
        path.unlink()
        identity = sqlite_file_identity(backend)
        assert identity == (str(path.resolve()), path.stat().st_dev, path.stat().st_ino)
        assert pool.get_connection() is not previous
    finally:
        pool.close_all()


@pytest.mark.parametrize("in_transaction", [False, True])
def test_first_check_identifies_replacement_behind_media_handle(tmp_path: Path, in_transaction: bool) -> None:
    path = tmp_path / "shared.db"
    replacement = tmp_path / "new.db"
    backend = SQLiteBackend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path), sqlite_wal_mode=False)
    )
    pool = backend.get_pool()
    try:
        original = pool.get_connection()
        original.execute("CREATE TABLE marker AS SELECT 'original' AS value")
        with closing(sqlite3.connect(replacement)) as fresh:
            fresh.execute("CREATE TABLE marker AS SELECT 'replacement' AS value")
        if in_transaction:
            original.execute("BEGIN")
        replacement.replace(path)
        if in_transaction:
            with pytest.raises(DatabaseError, match="transaction"):
                sqlite_file_identity(backend)
            assert original.in_transaction
            assert original.execute("SELECT value FROM marker").fetchone()[0] == "original"
            original.rollback()
        sqlite_file_identity(backend)
        assert pool.get_connection().execute("SELECT value FROM marker").fetchone()[0] == "replacement"
    finally:
        pool.close_all()


def test_replaced_file_does_not_interrupt_transaction(tmp_path: Path) -> None:
    """A caller retains ownership of any transaction it started before replacement."""
    path = tmp_path / "transaction.db"
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
    try:
        sqlite_file_identity(backend)
        with backend.transaction() as conn:
            path.rename(tmp_path / "previous.db")
            with pytest.raises(DatabaseError, match="transaction"):
                sqlite_file_identity(backend)
            assert conn.in_transaction
        assert sqlite_file_identity(backend) is not None
    finally:
        backend.get_pool().close_all()


@pytest.mark.parametrize("target", [":memory:", "file:ephemeral?mode=memory&cache=shared", "file:?mode=rwc"])
def test_private_and_named_memory_have_no_file_identity(target: str) -> None:
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=target))
    try:
        assert sqlite_file_identity(backend) is None
    finally:
        backend.get_pool().close_all()


def test_clear_thread_local_connection_clears_opened_file_identity(tmp_path: Path) -> None:
    path = tmp_path / "clear-opened.db"
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
    pool = backend.get_pool()
    try:
        assert sqlite_file_identity(backend) is not None
        assert getattr(pool._local, "opened_file", None) is not None
        pool.clear_thread_local_connection()
        assert getattr(pool._local, "opened_file", None) is None
    finally:
        pool.close_all()
