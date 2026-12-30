"""Apply signed Sandbox usage changes without losing decrements on conflict."""

from __future__ import annotations

import sqlite3
from typing import Any

try:
    import psycopg

    DRIVER_ERRORS: tuple[type[Exception], ...] = (sqlite3.Error, psycopg.Error)
except ImportError:
    DRIVER_ERRORS = (sqlite3.Error,)


def adjust_sqlite_usage(connection: sqlite3.Connection, owner: str, delta: int) -> None:
    """Apply one delta atomically across independent SQLite connections."""
    connection.execute(
        """
        INSERT INTO sandbox_usage(user_id, artifact_bytes) VALUES (?, MAX(0, ?))
        ON CONFLICT (user_id) DO UPDATE
        SET artifact_bytes = MAX(0, COALESCE(sandbox_usage.artifact_bytes, 0) + ?)
        """,
        (owner, delta, delta),
    )


def adjust_postgres_usage(connection: Any, owner: str, delta: int) -> None:
    """Clamp the resulting balance while keeping the adjustment signed."""
    connection.execute(
        """
        INSERT INTO sandbox_usage(user_id, artifact_bytes) VALUES (%s, GREATEST(0, %s))
        ON CONFLICT (user_id) DO UPDATE
        SET artifact_bytes = GREATEST(0, COALESCE(sandbox_usage.artifact_bytes, 0) + %s)
        """,
        (owner, delta, delta),
    )
