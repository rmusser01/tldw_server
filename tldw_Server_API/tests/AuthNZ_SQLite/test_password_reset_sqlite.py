"""TASK-15678: the password-reset token table on SQLite: packaged schema, migration 110, forgot and reset."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ import migrations
from tldw_Server_API.app.core.AuthNZ.account_lock import clear_lock
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.migrations import (
    _PASSWORD_RESET_TOKENS_TABLE_SQL,
    migration_110_rebuild_password_reset_tokens,
)
from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import (  # noqa: F401 - lockable is a fixture
    lockable,
    unlock_token_from,
)
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import login
from tldw_Server_API.tests.AuthNZ_SQLite.test_account_unlock_sqlite import INTRUDER, OWNER, _set_email

pytestmark = pytest.mark.asyncio

SCHEMA_FILE = Path(migrations.__file__).parents[3] / "Databases" / "SQLite" / "Schema" / "sqlite_users.sql"
COLUMNS = {"id", "user_id", "token_hash", "expires_at", "used_at", "ip_address", "created_at"}
INDEXES = {"idx_reset_tokens_hash", "idx_reset_tokens_user", "idx_password_reset_tokens_expires_at"}
PACKAGED_BEFORE = (  # the table and indexes sqlite_users.sql created before TASK-15678
    "CREATE TABLE password_reset_tokens (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, "
    "token TEXT NOT NULL UNIQUE, created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, "
    "expires_at DATETIME NOT NULL, used_at DATETIME);"
    "CREATE INDEX idx_password_reset_tokens_token ON password_reset_tokens(token);"
    "CREATE INDEX idx_password_reset_tokens_expires_at ON password_reset_tokens(expires_at);"
)
FORGOT, RESET = "/api/v1/auth/forgot-password", "/api/v1/auth/reset-password"
NEW_PASSWORD = "N3w-Str0ng-Pass!2026"
WEAK_PASSWORD_DETAIL = (  # the answer to "all-lowercase": the schema's length check passes, the policy refuses it
    "Password does not meet security requirements: Password must contain at least one uppercase letter; "
    "Password must contain at least one number"
)


def _columns(conn) -> set[str]:
    return {row[1] for row in conn.execute("PRAGMA table_info(password_reset_tokens)")}


def _indexes(conn) -> set[str]:
    return {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND "
            "tbl_name = 'password_reset_tokens' AND name NOT LIKE 'sqlite_autoindex%'"
        )
    }


def test_packaged_schema_creates_the_reset_table_with_token_hash(tmp_path):
    with sqlite3.connect(tmp_path / "packaged.db") as conn:
        conn.executescript(SCHEMA_FILE.read_text())
        assert (_columns(conn), _indexes(conn)) == (COLUMNS, INDEXES)


def test_migration_110_rebuilds_the_packaged_table_and_drops_its_unredeemable_rows(tmp_path):
    conn = sqlite3.connect(tmp_path / "old.db")
    conn.executescript(PACKAGED_BEFORE)
    conn.execute("INSERT INTO password_reset_tokens (user_id, token, expires_at) VALUES (1, 'old', '2026-01-01')")
    migration_110_rebuild_password_reset_tokens(conn)
    assert (_columns(conn), _indexes(conn)) == (COLUMNS, INDEXES)
    assert conn.execute("SELECT COUNT(*) FROM password_reset_tokens").fetchone()[0] == 0
    conn.execute(
        "INSERT INTO password_reset_tokens (user_id, token_hash, expires_at, ip_address) "
        "VALUES (1, 'h', '2026-01-01', '127.0.0.1')"
    )
    conn.close()


def test_migration_110_keeps_a_table_that_already_has_token_hash(tmp_path):
    conn = sqlite3.connect(tmp_path / "current.db")
    conn.execute(_PASSWORD_RESET_TOKENS_TABLE_SQL)
    conn.execute("INSERT INTO password_reset_tokens (user_id, token_hash, expires_at) VALUES (1, 'h', '2026-01-01')")
    migration_110_rebuild_password_reset_tokens(conn)
    assert conn.execute("SELECT token_hash FROM password_reset_tokens").fetchall() == [("h",)]
    assert _indexes(conn) == INDEXES
    conn.close()


def test_migration_110_skips_a_database_without_the_table(tmp_path):
    with sqlite3.connect(tmp_path / "empty.db") as conn:
        migration_110_rebuild_password_reset_tokens(conn)
        assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'password_reset_tokens'").fetchall() == []


def test_migration_110_is_registered():
    assert 110 in [m.version for m in migrations.get_authnz_migrations()]


async def test_forgot_and_reset_password_work_on_a_fresh_sqlite_install(two_user_client, lockable):
    ctx = two_user_client  # built through get_db_pool(): the packaged schema, then every migration; no repair
    forgot = ctx.client.post(FORGOT, json={"email": "bob@example.com"})
    assert forgot.json() == {"message": "If the email exists, a reset link has been sent"}
    token = unlock_token_from(lockable, "bob@example.com")
    pool = await get_db_pool()
    weak = ctx.client.post(RESET, json={"token": token, "new_password": "all-lowercase"})
    assert (weak.status_code, weak.json()) == (400, {"detail": WEAK_PASSWORD_DETAIL})
    assert await pool.fetchval("SELECT COUNT(*) FROM password_reset_tokens WHERE used_at IS NOT NULL") == 0
    reset = ctx.client.post(RESET, json={"token": token, "new_password": NEW_PASSWORD})
    assert reset.json() == {"message": "Password has been reset successfully"}
    assert login(ctx.client, "bob", NEW_PASSWORD)["access_token"]
    assert await pool.fetchval("SELECT COUNT(*) FROM password_reset_tokens WHERE used_at IS NOT NULL") == 1
    again = ctx.client.post(RESET, json={"token": token, "new_password": NEW_PASSWORD})
    assert (again.status_code, again.json()) == (400, {"detail": "This reset token has already been used"})
    assert await pool.fetchval(
        "SELECT COUNT(*) FROM password_history h JOIN users u ON h.user_id = u.id "
        "WHERE u.username = 'bob' AND h.password_hash = u.password_hash"
    ) == 1
    lockable.clear()
    ctx.client.post(FORGOT, json={"email": "bob@example.com"})
    fresh_token = unlock_token_from(lockable, "bob@example.com")
    reused = ctx.client.post(RESET, json={"token": fresh_token, "new_password": NEW_PASSWORD})
    assert reused.status_code == 400
    assert "recent" in reused.json()["detail"].lower()


async def test_owner_sets_a_new_password_through_forgot_password_after_a_take_back(two_user_client, lockable):
    ctx = two_user_client
    await _set_email(ctx.alice_id, INTRUDER, previous=OWNER)
    assert await clear_lock(ctx.alice_id, take_back=OWNER) is not None  # the password is void now
    ctx.client.post(FORGOT, json={"email": OWNER})
    token = unlock_token_from(lockable, OWNER)
    assert ctx.client.post(RESET, json={"token": token, "new_password": NEW_PASSWORD}).status_code == 200
    assert login(ctx.client, "alice", NEW_PASSWORD)["access_token"]
