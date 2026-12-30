"""Opt-in SQLite schema checks must identify the file the current thread will use."""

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


@pytest.mark.parametrize("target", [":memory:", "file:ephemeral?mode=memory&cache=shared"])
def test_private_and_named_memory_have_no_file_identity(target: str) -> None:
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=target))
    try:
        assert sqlite_file_identity(backend) is None
    finally:
        backend.get_pool().close_all()


def test_stale_handle_opened_before_first_identity_check_is_detached(tmp_path: Path) -> None:
    """A pooled connection opened prior to the first sqlite_file_identity call is retired if replaced."""
    path = tmp_path / "preopened.db"
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
    pool = backend.get_pool()
    try:
        stale = pool.get_connection()
        original_ino = path.stat().st_ino
        replacement = tmp_path / "replacement.db"
        replacement.touch()
        replacement.replace(path)
        identity = sqlite_file_identity(backend)
        assert identity is not None
        assert identity[2] == path.stat().st_ino
        assert identity[2] != original_ino
        assert pool.get_connection() is not stale
    finally:
        pool.close_all()
