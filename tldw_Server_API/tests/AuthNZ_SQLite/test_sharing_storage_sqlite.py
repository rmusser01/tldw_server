"""Upgrade real SQLite databases with existing grants and global settings."""

from __future__ import annotations

import secrets
import sqlite3
from pathlib import Path

import aiosqlite
import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, _GuardedSQLiteConnection, get_db_pool
from tldw_Server_API.app.core.AuthNZ.migrations import apply_authnz_migrations, ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
from tldw_Server_API.app.core.AuthNZ.repos.shared_workspace_repo import SharedWorkspaceRepo
from tldw_Server_API.tests.helpers import sharing_storage

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


class TestSQLiteSharing(sharing_storage.TestSharingStorage):
    @pytest.fixture
    async def sharing_pool(self, two_user_client) -> DatabasePool:
        return await get_db_pool()

    async def test_readiness_detects_drift(self, sharing_pool: DatabasePool) -> None:
        with sqlite3.connect(sharing_pool.db_path) as conn:
            conn.execute("DROP INDEX IF EXISTS uq_sharing_config_global_key")
            conn.execute("CREATE INDEX uq_sharing_config_global_key ON sharing_config(config_key)")
        with pytest.raises(RuntimeError, match="uq_sharing_config_global_key"):
            await SharedWorkspaceRepo(sharing_pool).ensure_tables()
        with pytest.raises(RuntimeError, match="uq_sharing_config_global_key"):
            ensure_authnz_tables(Path(sharing_pool.db_path))

    async def test_upgrade_keeps_ids_foreign_keys_indexes_and_sequence(self, tmp_path: Path) -> None:
        path = tmp_path / "old.sqlite"
        apply_authnz_migrations(path, target_version=113)
        async with aiosqlite.connect(path) as connection:
            result = await VersionedUserWriteGateway("sqlite").insert_user(
                _GuardedSQLiteConnection(connection),
                values={"username": "old-owner", "email": "owner@example.test", "password_hash": secrets.token_hex(24)},
            )
            await connection.commit()
        owner, = result.affected_user_ids
        with sqlite3.connect(path) as conn:
            conn.execute("""
                INSERT INTO sharing_config (config_key, config_value, updated_at)
                VALUES ('policy', 'old', '2026-01-02 00:00Z'), ('policy', 'latest', '2026-01-02 00:00Z'),
                       ('policy', 'earlier', '2026-01-02 04:00+05:00'), ('policy', 'unknown', NULL)
            """)
            conn.execute("CREATE INDEX local_ws ON shared_workspaces(workspace_id)")
            conn.execute("CREATE TABLE local_history(share_id INTEGER REFERENCES shared_workspaces(id))")
            conn.execute(
                "INSERT INTO shared_workspaces(id,workspace_id,owner_user_id,share_scope_id,created_by) VALUES(33,'old',?,3,?)",
                (owner, owner),
            )
            conn.execute("INSERT INTO local_history VALUES (33)")
            conn.execute("UPDATE sqlite_sequence SET seq=74 WHERE name='shared_workspaces'")
        ensure_authnz_tables(path)
        ensure_authnz_tables(path)
        with sqlite3.connect(path) as conn:
            assert conn.execute("SELECT config_value FROM sharing_config").fetchall() == [("latest",)]
            assert conn.execute("SELECT seq FROM sqlite_sequence WHERE name='shared_workspaces'").fetchone() == (74,)
            assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='local_ws'").fetchone() == (1,)
            assert conn.execute("SELECT id FROM shared_workspaces JOIN local_history ON share_id=id").fetchone() == (33,)
            assert conn.execute("PRAGMA foreign_key_list(local_history)").fetchone()[2] == "shared_workspaces"
            assert len(conn.execute("PRAGMA foreign_key_list(shared_workspaces)").fetchall()) == 2
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
