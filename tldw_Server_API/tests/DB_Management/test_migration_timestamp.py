"""Check UTC timestamps written by the shared SQLite migration runner."""

import sqlite3
import warnings
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.migrations import Migration, MigrationManager


@pytest.mark.unit
def test_migration_timestamp_preserves_sqlite_utc_format(tmp_path: Path) -> None:
    """Existing readers expect a space-separated UTC timestamp without an offset."""
    path = tmp_path / "migrations.sqlite"
    manager = MigrationManager(path)
    manager.add_migration(Migration(1, "first", lambda conn: None))
    before = datetime.now(timezone.utc)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        manager.migrate()
    after = datetime.now(timezone.utc)

    with closing(sqlite3.connect(path)) as conn:
        (stamp,) = conn.execute("SELECT applied_at FROM schema_migrations WHERE version = 1").fetchone()
    parsed = datetime.fromisoformat(stamp)
    assert parsed.tzinfo is None
    assert stamp == parsed.isoformat(sep=" ")
    assert before <= parsed.replace(tzinfo=timezone.utc) <= after
