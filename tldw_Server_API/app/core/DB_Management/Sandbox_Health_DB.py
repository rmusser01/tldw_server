"""Read-only Sandbox readiness probes that never fetch or count runs."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

# Verify schema visibility and SELECT privileges without scanning any rows.
_PROBE = "SELECT id FROM sandbox_runs LIMIT 0"


def check_sqlite(db_path: str) -> None:
    """Avoid creating a vanished database or changing its journal settings."""
    uri = Path(db_path).absolute().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=1.0)) as connection:
        connection.execute(_PROBE)


def check_postgres(dsn: str) -> None:
    """Limit connection and query waits without changing worker connections."""
    import psycopg

    with psycopg.connect(dsn, connect_timeout=3) as connection, connection.cursor() as cursor:
        cursor.execute("SET LOCAL statement_timeout = '2s'")
        cursor.execute(_PROBE)
