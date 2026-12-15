"""Exercise compatibility-client lock initialization on real SQLite and PostgreSQL stores."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory, release_managed_backend
from tldw_Server_API.app.core.DB_Management.UserDatabase_v2 import UserDatabase

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def user_store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[DatabaseBackend]:
    """Create isolated, populated user databases through the production initializer."""
    config = (
        request.getfixturevalue("pg_database_config")
        if request.param == "postgres"
        else DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "users.db"))
    )
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        db = UserDatabase(backend=backend)
        for username in ("ready", "waiting", "other"):
            db.create_user(username, f"{username}@example.test", "unused")
        yield backend
    finally:
        if not release_managed_backend(backend):
            backend.get_pool().close_all()


def _row_versions(backend: DatabaseBackend) -> dict[int, str]:
    """Detect row rewrites, including assignments that preserve the stored value."""
    if backend.backend_type == BackendType.SQLITE:
        rows = backend.execute(
            """SELECT id, (SELECT count(*) FROM lock_updates WHERE user_id=users.id) AS revision FROM users"""
        ).rows
    else:
        # Compatibility startup rejects custom triggers on PostgreSQL users.
        # A new tuple changes its location even if both writes share a transaction.
        rows = backend.execute("SELECT id, xmin::text || '/' || ctid::text AS revision FROM users").rows
    return {int(row["id"]): str(row["revision"]) for row in rows}


def test_reopening_preserves_locks_without_rewriting_unlocked_rows(user_store: DatabaseBackend) -> None:
    if user_store.backend_type == BackendType.SQLITE:
        user_store.execute("CREATE TABLE lock_updates (user_id BIGINT NOT NULL)")
        user_store.execute(
            """CREATE TRIGGER log_lock_update AFTER UPDATE OF locked_until ON users
               BEGIN INSERT INTO lock_updates VALUES (NEW.id); END"""
        )
    unlocked = _row_versions(user_store)
    user_store.execute("UPDATE users SET locked_until='2099-01-01 00:00:00' WHERE username='waiting'")
    versions = _row_versions(user_store)
    assert sum(versions[key] != revision for key, revision in unlocked.items()) == 1
    snapshot = "SELECT id, username, uuid, failed_login_attempts, locked_until FROM users ORDER BY id"
    before = user_store.execute(snapshot).rows

    db = UserDatabase(backend=user_store)

    assert user_store.execute(snapshot).rows == before
    for row in before:
        assert db.is_account_locked(row["id"]) == (row["username"] == "waiting")
    assert _row_versions(user_store) == versions


def test_legacy_lock_column_and_required_backfill_are_preserved(user_store: DatabaseBackend) -> None:
    user_store.execute("ALTER TABLE users DROP COLUMN locked_until")
    user_store.execute("ALTER TABLE users DROP COLUMN failed_login_attempts")
    user_store.execute("ALTER TABLE users ADD COLUMN failed_login_attempts INTEGER")
    user_store.execute("UPDATE users SET failed_login_attempts=2 WHERE username='other'")

    db = UserDatabase(backend=user_store)

    rows = user_store.execute("SELECT id, username, uuid, failed_login_attempts, locked_until FROM users").rows
    assert rows
    for row in rows:
        assert row["uuid"]
        assert row["failed_login_attempts"] == (2 if row["username"] == "other" else 0)
        assert row["locked_until"] is None
        assert not db.is_account_locked(row["id"])
    user_store.execute("UPDATE users SET locked_until='2099-01-01 00:00:00' WHERE username='waiting'")
    waiting = user_store.execute("SELECT id FROM users WHERE username='waiting'").rows[0]
    assert db.is_account_locked(waiting["id"])
