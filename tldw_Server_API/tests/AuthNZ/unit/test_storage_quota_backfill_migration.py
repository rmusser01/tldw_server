"""Migration 100 copies non-default storage quotas into limits.storage_quota_mb overrides (spec 2 §8)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.AuthNZ import settings as authnz_settings
from tldw_Server_API.app.core.AuthNZ import storage_quota_backfill
from tldw_Server_API.app.core.AuthNZ.migrations import (
    apply_authnz_migrations,
    get_authnz_migrations,
    migration_012_create_rbac_tables,
    migration_015_create_llm_usage_tables,
    migration_056_create_mcp_hub_policy_tables,
    migration_061_add_mcp_path_scope_objects_and_assignment_workspaces,
    migration_077_create_sharing_tables,
)

pytestmark = pytest.mark.unit
KEY = "limits.storage_quota_mb"


def _add_user(conn: sqlite3.Connection, name: str, quota_mb: int) -> int:
    """Insert a user row with the given legacy column value; return its id."""
    cur = conn.execute(
        "INSERT INTO users (username, email, password_hash, storage_quota_mb) VALUES (?, ?, 'x', ?)",
        (name, f"{name}@example.com", quota_mb),
    )
    return int(cur.lastrowid)


def _overrides(db_path: Path) -> dict[int, object]:
    """user_id -> decoded value of every limits.storage_quota_mb override."""
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT user_id, value_json FROM user_config_overrides WHERE key = ?", (KEY,)).fetchall()
    return {int(uid): json.loads(val) for uid, val in rows}


def test_skip_values_include_the_configured_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """5120 and the DEFAULT_STORAGE_QUOTA_MB configured now are both treated as 'never set'."""
    monkeypatch.setattr(authnz_settings, "get_settings", lambda: SimpleNamespace(DEFAULT_STORAGE_QUOTA_MB=10240))
    assert storage_quota_backfill.skip_values() == [5120, 10240]


def test_skip_values_fall_back_to_legacy_default_when_settings_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """A settings failure still yields the legacy 5120 skip value (and logs a warning)."""

    def _boom():
        """Fail like an unreadable settings source."""
        raise RuntimeError("settings unavailable")

    monkeypatch.setattr(authnz_settings, "get_settings", _boom)
    assert storage_quota_backfill.skip_values() == [5120]


def test_copies_only_non_default_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """2048 is copied; 5120 and the configured default (10240) are dropped; an existing override is kept."""
    monkeypatch.setattr(storage_quota_backfill, "skip_values", lambda: [5120, 10240])
    db_path = tmp_path / "authnz.db"
    apply_authnz_migrations(db_path, target_version=99)
    with sqlite3.connect(db_path) as conn:
        u_default = _add_user(conn, "dflt", 5120)
        u_custom = _add_user(conn, "custom", 2048)
        u_configured = _add_user(conn, "configured", 10240)
        u_existing = _add_user(conn, "existing", 3000)
        conn.execute(
            "INSERT INTO user_config_overrides (user_id, key, value_json, created_at, updated_at) "
            "VALUES (?, ?, '999', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)",
            (u_existing, KEY),
        )
    apply_authnz_migrations(db_path)
    assert _overrides(db_path) == {u_custom: 2048, u_existing: 999}
    assert u_default not in _overrides(db_path) and u_configured not in _overrides(db_path)


def test_skips_when_users_table_absent(tmp_path: Path) -> None:
    """A synthetic version-99 DB without a users table migrates to 100 without error."""
    db_path = tmp_path / "synthetic.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TIMESTAMP NOT NULL)"
        )
        conn.execute("INSERT INTO schema_migrations VALUES (99, 'synthetic', CURRENT_TIMESTAMP)")
        migration_012_create_rbac_tables(conn)
        migration_015_create_llm_usage_tables(conn)
        migration_056_create_mcp_hub_policy_tables(conn)
        migration_061_add_mcp_path_scope_objects_and_assignment_workspaces(conn)
        migration_077_create_sharing_tables(conn)
    apply_authnz_migrations(db_path, target_version=100)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 100
    apply_authnz_migrations(db_path)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == max(
            migration.version for migration in get_authnz_migrations()
        )
        assert (
            conn.execute("SELECT name FROM sqlite_master WHERE name = 'native_chat_quota_reservations'").fetchone()
            is not None
        )


def test_skips_when_users_table_has_no_quota_column(tmp_path: Path) -> None:
    """A version-99 DB whose users table lacks storage_quota_mb migrates to 100 and writes no override."""
    db_path = tmp_path / "nocolumn.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TIMESTAMP NOT NULL)"
        )
        conn.execute("INSERT INTO schema_migrations VALUES (99, 'synthetic', CURRENT_TIMESTAMP)")
        migration_012_create_rbac_tables(conn)
        migration_015_create_llm_usage_tables(conn)
        migration_056_create_mcp_hub_policy_tables(conn)
        migration_061_add_mcp_path_scope_objects_and_assignment_workspaces(conn)
        migration_077_create_sharing_tables(conn)
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT)")
        conn.execute("INSERT INTO users (username) VALUES ('nocol')")
    apply_authnz_migrations(db_path, target_version=100)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 100
    apply_authnz_migrations(db_path)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == max(
            migration.version for migration in get_authnz_migrations()
        )
        assert (
            conn.execute("SELECT name FROM sqlite_master WHERE name = 'native_chat_quota_reservations'").fetchone()
            is not None
        )
        # The skip returns before the overrides table is even created, so nothing was written.
        assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'user_config_overrides'").fetchone() is None
