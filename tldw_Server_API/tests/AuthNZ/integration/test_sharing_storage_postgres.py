"""Upgrade earlier sharing scopes and duplicated global settings on PostgreSQL."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_sharing_tables_pg
from tldw_Server_API.app.core.AuthNZ.repos.shared_workspace_repo import SharedWorkspaceRepo
from tldw_Server_API.tests.helpers import sharing_storage
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user, unmanaged_authnz_pg_connection

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


class TestPostgresSharing(sharing_storage.TestSharingStorage):
    @pytest.fixture
    async def sharing_pool(self, isolated_test_environment) -> DatabasePool:
        return await get_db_pool()

    async def test_upgrade_deduplicates_and_retains_grants(self, sharing_pool: DatabasePool, isolated_test_environment) -> None:
        owner = await ensure_test_user(sharing_pool, "legacy-sharing-owner")
        repo = SharedWorkspaceRepo(sharing_pool)
        key = {
            "workspace_id": "source", "owner_user_id": owner, "share_scope_type": "org",
            "share_scope_id": 8, "created_by": owner,
        }
        existing = await repo.create_share(**key)
        async with unmanaged_authnz_pg_connection(isolated_test_environment[1]) as conn:
            if not await conn.fetchval(
                "SELECT 1 FROM pg_constraint WHERE conrelid='shared_workspaces'::regclass AND conname='uq_shared_workspaces_scope'"
            ):
                await conn.execute("DROP INDEX uq_shared_workspaces_scope")
                await conn.execute(
                    "ALTER TABLE shared_workspaces ADD CONSTRAINT uq_shared_workspaces_scope "
                    "UNIQUE (workspace_id, owner_user_id, share_scope_type, share_scope_id)"
                )
            await conn.execute("DROP INDEX uq_sharing_config_global_key")
            await conn.execute("""
                INSERT INTO sharing_config (config_key, config_value, updated_at)
                VALUES ('policy', 'old', '2026-01-02 00:00Z'), ('policy', 'latest', '2026-01-02 00:00Z'),
                       ('policy', 'earlier', '2026-01-01 23:00Z'), ('policy', 'unknown', NULL)
            """)
        with pytest.raises(RuntimeError, match="uq_sharing_config_global_key"):
            await repo.ensure_tables()
        assert await ensure_sharing_tables_pg(sharing_pool)
        assert await ensure_sharing_tables_pg(sharing_pool)
        await repo.ensure_tables()
        assert await repo.get_config() == {"policy": "latest"}
        assert await repo.get_share(existing["id"]) == existing
        assert await repo.revoke_share(existing["id"])
        assert (await repo.create_share(**key))["id"] != existing["id"]

    async def test_readiness_rejects_a_different_token_predicate(
        self, sharing_pool: DatabasePool, isolated_test_environment
    ) -> None:
        async with unmanaged_authnz_pg_connection(isolated_test_environment[1]) as conn:
            await conn.execute("DROP INDEX uq_shared_workspaces_scope")
            await conn.execute("""
                CREATE UNIQUE INDEX uq_shared_workspaces_scope
                ON shared_workspaces(workspace_id, owner_user_id, share_scope_type, share_scope_id)
                WHERE revoked_at IS NULL OR share_scope_type = 'TOKEN'
            """)
        with pytest.raises(RuntimeError, match="uq_shared_workspaces_scope"):
            await SharedWorkspaceRepo(sharing_pool).ensure_tables()
