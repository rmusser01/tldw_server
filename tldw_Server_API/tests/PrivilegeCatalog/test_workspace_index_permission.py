"""Workspace source indexing requires a distinct, deliberately seeded grant."""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import aiosqlite
import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ import permissions
from tldw_Server_API.app.core.AuthNZ.migrations import apply_authnz_migrations
from tldw_Server_API.app.core.AuthNZ.privilege_catalog import load_catalog
from tldw_Server_API.app.core.AuthNZ.rbac_seed import ensure_baseline_rbac_seed
from tldw_Server_API.app.core.AuthNZ.repos import rbac_admin_repo as admin
from tldw_Server_API.app.core.AuthNZ.settings import Settings

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]

INDEX = "workspaces.sources.index"


@pytest.mark.unit
def test_index_catalog_is_admin_only() -> None:
    """Sharing and ordinary workspace access must not imply indexing."""
    scopes = {scope.id: scope for scope in load_catalog().scopes}
    assert INDEX in scopes
    assert scopes[INDEX].default_roles == ["admin"]
    assert permissions.WORKSPACES_SOURCES_INDEX == INDEX


@pytest.mark.unit
def test_index_single_user_default_respects_custom_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit lists, including an empty one, replace the default."""
    monkeypatch.delenv("SINGLE_USER_DEFAULT_PERMISSIONS", raising=False)
    assert INDEX in Settings().SINGLE_USER_DEFAULT_PERMISSIONS
    for custom in ([], ["media.read"], [INDEX]):
        settings = Settings(SINGLE_USER_DEFAULT_PERMISSIONS=custom)
        assert custom == settings.SINGLE_USER_DEFAULT_PERMISSIONS


async def _check_grants_and_reseed(conn: aiosqlite.Connection | asyncpg.Connection, *, pg: bool) -> None:
    """Exercise explicit role edits through the same repository as RBAC administration."""
    permission = await admin.permission_id_by_name(conn, is_postgres=pg, name=INDEX)
    assert permission is not None
    _, rows = await admin.roles_page(conn, is_postgres=pg, role_search=None, role_names=None, limit=100, offset=0)
    roles = {row["name"]: row["id"] for row in rows}

    async def granted() -> set[int]:
        grants = await admin.role_permission_grants(conn, is_postgres=pg)
        return {role_id for role_id, permission_id in grants if permission_id == permission}

    assert await granted() == {roles["admin"]}
    await admin.revoke_permission(conn, is_postgres=pg, role_id=roles["admin"], permission_id=permission)
    await admin.grant_permission(conn, is_postgres=pg, role_id=roles["user"], permission_id=permission)
    await ensure_baseline_rbac_seed(conn, is_postgres=pg, include_mcp_permissions=True)
    assert await granted() == {roles["user"]}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("bootstrap_first", [False, True])
async def test_sqlite_existing_installation_upgrade(tmp_path: Path, bootstrap_first: bool) -> None:
    """The migration can run before bootstrap or after an operator customized grants."""
    path = tmp_path / "authnz.db"
    apply_authnz_migrations(path, target_version=113)
    async with aiosqlite.connect(path) as conn:
        assert await admin.permission_id_by_name(conn, is_postgres=False, name=INDEX) is None
        if bootstrap_first:
            await ensure_baseline_rbac_seed(conn)
            await _check_grants_and_reseed(conn, pg=False)
            await conn.commit()
    apply_authnz_migrations(path)
    async with aiosqlite.connect(path) as conn:
        if bootstrap_first:
            async with conn.execute(
                "SELECT r.name FROM roles r JOIN role_permissions rp ON rp.role_id = r.id "
                "JOIN permissions p ON rp.permission_id = p.id WHERE p.name = ?",
                (INDEX,),
            ) as cursor:
                assert await cursor.fetchall() == [("user",)]
        else:
            await _check_grants_and_reseed(conn, pg=False)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_postgres_existing_installation_upgrade(isolated_test_environment) -> None:
    """Exercise PostgreSQL backfill and replay as a restricted, non-owner role."""
    _, database = isolated_test_environment
    # Test role DDL belongs on the fixture connection, not the application pool.
    async with (
        asyncpg.create_pool(os.environ["TEST_DATABASE_URL"], min_size=1, max_size=1) as pool,
        pool.acquire() as conn,
    ):
        if await conn.fetchval("SELECT current_database()") != database:
            pytest.fail("Expected the isolated AuthNZ test database")
        transaction = conn.transaction()
        await transaction.start()
        try:
            await conn.execute("DELETE FROM permissions WHERE name = $1", INDEX)
            role = f"index_seed_{uuid4().hex}"
            await conn.execute(f"CREATE ROLE {role} NOLOGIN NOSUPERUSER NOBYPASSRLS")
            await conn.execute(f"GRANT SELECT, INSERT ON roles, permissions TO {role}")
            await conn.execute(f"GRANT SELECT, INSERT, DELETE ON role_permissions TO {role}")
            await conn.execute(f"GRANT USAGE ON SEQUENCE roles_id_seq, permissions_id_seq TO {role}")
            await conn.execute(f"SET LOCAL ROLE {role}")
            await ensure_baseline_rbac_seed(conn, is_postgres=True)
            await _check_grants_and_reseed(conn, pg=True)
        finally:
            await transaction.rollback()
