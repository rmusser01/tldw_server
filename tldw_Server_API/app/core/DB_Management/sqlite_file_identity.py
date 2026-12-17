"""Identify file-backed SQLite catalogs before opt-in schema checks."""

from __future__ import annotations

from .backends.base import DatabaseBackend
from .backends.sqlite_backend import SQLiteBackend, SQLiteConnectionPool


def sqlite_file_identity(backend: DatabaseBackend) -> tuple[str, int, int] | None:
    """Only native SQLite pools can verify the file behind a cached connection."""
    if not isinstance(backend, SQLiteBackend):
        return None
    pool = backend.get_pool()
    return pool.verify_file_identity() if isinstance(pool, SQLiteConnectionPool) else None
