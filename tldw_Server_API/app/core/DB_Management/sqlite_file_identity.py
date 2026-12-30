"""Identify file-backed SQLite catalogs before opt-in schema checks."""

from __future__ import annotations

import threading
from pathlib import Path
from weakref import WeakKeyDictionary

from .backends.base import DatabaseBackend, DatabaseError
from .backends.sqlite_backend import (
    SQLiteBackend,
    SQLiteConnectionPool,
    _classify_sqlite_path,
    _sqlite_file_path_from_uri,
)

_seen = threading.local()


def sqlite_file_identity(backend: DatabaseBackend) -> tuple[str, int, int] | None:
    """Open a fresh file before schema_once and detach previously observed stale handles.

    Pools survive request adapters. Each thread owns its connection, so replacing
    a file must retire that thread's old handle before attributing any setup to
    the new inode. Never interrupt a transaction owned by the caller. Memory
    databases and non-native backends have no reusable file identity.
    """
    if not isinstance(backend, SQLiteBackend):
        return None
    pool = backend.get_pool()
    if not isinstance(pool, SQLiteConnectionPool):
        return None
    memory, uri = _classify_sqlite_path(pool.db_path)
    if memory:
        return None
    path = _sqlite_file_path_from_uri(pool.db_path) if uri else Path(pool.db_path)
    if path is None:
        return None
    if not hasattr(_seen, "handles"):
        _seen.handles = WeakKeyDictionary()
    previous: tuple[int, tuple[str, int, int]] | None = _seen.handles.get(pool) or pool.opened_file_identity()
    connection = pool.get_connection()
    if previous and previous[0] == id(connection):
        try:
            stat = path.stat()
        except FileNotFoundError:
            pass  # Reopen through the pool, which enforces the URI's creation mode.
        else:
            if (stat.st_dev, stat.st_ino) == previous[1][1:]:
                return previous[1]
        if connection.in_transaction:
            raise DatabaseError("SQLite database was replaced during an active transaction")
        pool.clear_thread_local_connection()
        connection = pool.get_connection()
    stat = path.stat()
    identity = (str(path.resolve()), stat.st_dev, stat.st_ino)
    _seen.handles[pool] = (id(connection), identity)
    return identity
