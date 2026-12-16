"""Read-only provider-secret inspection before Docker generates a BYOK key."""

from __future__ import annotations

import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from urllib.parse import unquote, urlparse

from tldw_Server_API.app.core.DB_Management.authnz_sqlite_paths import resolve_sqlite_paths
from tldw_Server_API.app.core.DB_Management.sqlite_policy import configure_sqlite_connection

_COUNTS = {
    "user_provider_secrets": "SELECT COUNT(*) FROM user_provider_secrets",
    "org_provider_secrets": "SELECT COUNT(*) FROM org_provider_secrets",
}


def _count_sqlite(database_url: str, initialized: bool) -> int:
    """Allow fresh storage, but never mask a failed read or a missing initialized volume."""
    target, uri, filename = resolve_sqlite_paths(database_url)
    if filename == ":memory:":
        return 0
    if not filename:
        raise ValueError("Invalid SQLite target")

    if uri:
        # A decoded delimiter (e.g. %23 with SQLite URI options) can make
        # SQLite open a different file than the wrapper's filesystem path.
        parsed = urlparse(target)
        if parsed.netloc not in ("", "localhost") or unquote(parsed.path) != filename:
            raise ValueError("Ambiguous SQLite URI")

    path = Path(filename)
    try:
        path.stat()
    except FileNotFoundError:
        if initialized or path.is_symlink():
            raise
        return 0

    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)) as conn:
        configure_sqlite_connection(conn, use_wal=False, synchronous=None, foreign_keys=False)
        conn.execute("BEGIN")
        names = {row[0] for row in conn.execute("SELECT lower(name) FROM sqlite_master")}
        return sum(conn.execute(query).fetchone()[0] for name, query in _COUNTS.items() if name in names)


def _count_postgres(database_url: str) -> int:
    """Skip only genuinely absent tables on a newly provisioned PostgreSQL database."""
    import psycopg

    total = 0
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            for name, query in _COUNTS.items():
                cur.execute("SELECT to_regclass(%s)", (name,))
                table = cur.fetchone()
                if table is None:
                    raise RuntimeError("PostgreSQL inspection returned no row for table lookup")
                if table[0] is None:
                    continue
                cur.execute(query)
                count = cur.fetchone()
                if count is None:
                    raise RuntimeError("PostgreSQL inspection returned no row for payload count")
                total += count[0]
    return total


def count_existing_payloads(database_url: str, auth_mode: str, backend: str, initialized: bool) -> int:
    """Mirror production AuthNZ backend selection, including single-user SQLite fallback."""
    database_url = database_url.strip()
    scheme = urlparse(database_url).scheme.lower()
    if scheme.startswith("postgres") and (auth_mode == "multi_user" or backend.lower() in {"postgres", "postgresql"}):
        return _count_postgres(database_url)
    if auth_mode == "single_user" and scheme and not scheme.startswith(("sqlite", "file")):
        database_url = "sqlite:///./Databases/users.db"
    return _count_sqlite(database_url, initialized)


if __name__ == "__main__":
    print(count_existing_payloads(sys.stdin.read(), sys.argv[1], sys.argv[2], sys.argv[3] == "1"))
