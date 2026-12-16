"""Exact catalog scopes, migration preflight, owner deletion and concurrent HTTP conflicts."""

from __future__ import annotations

import asyncio
import secrets
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import asyncpg
import httpx
import pytest
from fastapi import FastAPI, HTTPException

from tldw_Server_API.app.api.v1.endpoints import mcp_catalogs_manage as api
from tldw_Server_API.app.api.v1.endpoints import orgs
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.migrations import apply_authnz_migrations
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
    ensure_org_provider_secrets_pg,
    ensure_tool_catalogs_tables_pg,
)
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.exceptions import SchemaReadinessError, ToolCatalogConflictError
from tldw_Server_API.app.services import admin_tool_catalog_service as svc
from tldw_Server_API.tests.AuthNZ_Postgres.test_membership_scope_delete_concurrency_pg import _create_org_fixture
from tldw_Server_API.tests.AuthNZ_SQLite.test_membership_scope_delete_sqlite import _create_sqlite_fixture

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
async def sqlite(tmp_path, monkeypatch):
    pool, _, ids = await _create_sqlite_fixture(tmp_path, monkeypatch)
    yield pool, ids


@pytest.fixture
async def pg(pg_temp_db):
    pool = DatabasePool(
        Settings(AUTH_MODE="multi_user", DATABASE_URL=pg_temp_db["dsn"], JWT_SECRET_KEY=secrets.token_urlsafe(32))
    )
    await pool.initialize()
    try:
        assert await ensure_tool_catalogs_tables_pg(pool)
        assert await ensure_org_provider_secrets_pg(pool)
        yield pool, await _create_org_fixture(pool, "catalog")
    finally:
        await pool.close()


async def _parallel(pool, ids, monkeypatch):
    org, team = ids["org"], ids["team"]
    created = []
    for pair in ((None, None), (org, None), (None, team), (org, team)):
        barrier = asyncio.Barrier(2)

        async def create(name, pair, barrier):
            async with pool.acquire_statement_autocommit() as db:
                await asyncio.wait_for(barrier.wait(), timeout=10)
                try:
                    return await svc.create_tool_catalog(
                        db, name=name, description=name, org_id=pair[0], team_id=pair[1], is_active=False
                    )
                except ToolCatalogConflictError:
                    return None

        rows = await asyncio.gather(create("Docs", pair, barrier), create("dOCS", pair, barrier))
        assert rows.count(None) == 1
        winner = next(row for row in rows if row)
        assert (winner["org_id"], winner["team_id"]) == pair
        assert winner["description"] == winner["name"]
        assert winner["is_active"] is False
        async with pool.acquire_statement_autocommit() as db:
            assert await svc.get_tool_catalog(db, winner["id"]) == winner
            with pytest.raises(ToolCatalogConflictError):
                await svc.create_tool_catalog(
                    db, name=winner["name"], description=None, org_id=pair[0], team_id=pair[1], is_active=True
                )
        created.append(winner["id"])
    assert len(set(created)) == 4
    assert await pool.fetchval("SELECT COUNT(*) FROM tool_catalogs") == 4
    app = FastAPI()
    app.include_router(api.router)
    app.dependency_overrides[api.get_auth_principal] = lambda: SimpleNamespace(user_id=ids["owner"], roles=["admin"])
    monkeypatch.setattr(api, "emit_mcp_hub_audit", AsyncMock())
    async with pool.acquire_statement_autocommit() as db:
        app.dependency_overrides[api.get_db_transaction] = lambda: db
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for scope in (f"orgs/{org}", f"teams/{team}"):
                response = await client.post(f"/{scope}/mcp/tool_catalogs", json={"name": "DOCS"})
                assert response.status_code == 409, response.text
                assert response.json()["detail"] == "Catalog already exists"
    api.emit_mcp_hub_audit.assert_not_awaited()


async def test_sqlite_parallel_exact_scope_and_mcp_conflict(sqlite, monkeypatch):
    await _parallel(*sqlite, monkeypatch)


@pytest.mark.postgres
async def test_postgres_parallel_exact_scope_and_mcp_conflict(pg, monkeypatch):
    await _parallel(*pg, monkeypatch)


async def _scope_deletion(pool, ids, monkeypatch):
    org, team = ids["org"], ids["team"]
    monkeypatch.setattr(orgs, "get_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(
        orgs._subscription_service,
        "get_subscription_service",
        AsyncMock(return_value=SimpleNamespace(get_subscription=AsyncMock(return_value=None))),
    )
    params = {
        "ctx": SimpleNamespace(org_id=org, is_platform_admin=False),
        "principal": SimpleNamespace(user_id=ids["owner"]),
    }
    for org_id, team_id in ((None, team), (org, None)):
        async with pool.acquire_statement_autocommit() as db:
            catalog = await svc.create_tool_catalog(
                db, name="Scoped", description="keep", org_id=org_id, team_id=team_id, is_active=True
            )
            await svc.add_tool_catalog_entry(db, catalog["id"], "media.search", None)
        for delete, extra in ([(orgs.delete_team, {"team_id": team})] if team_id else []) + [(orgs.delete_org, {})]:
            with pytest.raises(HTTPException) as conflict:
                await delete(**params, **extra)
            assert conflict.value.status_code == 409
            assert "catalog" in conflict.value.detail.lower()
        async with pool.acquire_statement_autocommit() as db:
            assert await svc.get_tool_catalog(db, catalog["id"]) == catalog
            assert [entry["tool_name"] for entry in await svc.list_tool_catalog_entries(db, catalog["id"])] == [
                "media.search"
            ]
            await svc.delete_tool_catalog(db, catalog["id"])
        if team_id:
            assert (await orgs.delete_team(team_id=team, **params)).status_code == 204
    assert (await orgs.delete_org(**params)).status_code == 204


async def test_sqlite_delete_requires_catalog_resolution(sqlite, monkeypatch):
    await _scope_deletion(*sqlite, monkeypatch)


@pytest.mark.postgres
async def test_postgres_delete_requires_catalog_resolution(pg, monkeypatch):
    await _scope_deletion(*pg, monkeypatch)


async def test_sqlite_duplicate_upgrade_preserves_catalogs_and_entries(tmp_path):
    path = tmp_path / "upgrade.db"
    apply_authnz_migrations(path, target_version=113)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO tool_catalogs(id,name) VALUES (51,'Docs'), (52,'DOCS')")
        db.execute("INSERT INTO tool_catalog_entries(catalog_id,tool_name) VALUES (52,'media.search')")
    with pytest.raises(RuntimeError, match="51.*52"):
        apply_authnz_migrations(path)
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 113
        assert db.execute("SELECT id,name FROM tool_catalogs ORDER BY id").fetchall() == [(51, "Docs"), (52, "DOCS")]
        db.execute("UPDATE tool_catalogs SET name='Reference' WHERE id=52")
    apply_authnz_migrations(path)
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT catalog_id FROM tool_catalog_entries").fetchone() == (52,)
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("INSERT INTO tool_catalogs(name) VALUES ('rEFERENCE')")


@pytest.mark.postgres
async def test_postgres_duplicate_upgrade_retries_without_data_loss(pg, pg_temp_db):
    pool, _ = pg
    # Restore the original deployment schema on a fixture-owned migration connection.
    db = await asyncpg.connect(pg_temp_db["dsn"])
    try:
        await db.execute("DROP INDEX IF EXISTS uq_tool_catalogs_exact_name")
        await db.execute("""ALTER TABLE tool_catalogs DROP CONSTRAINT tool_catalogs_team_id_fkey,
        ADD FOREIGN KEY (team_id) REFERENCES teams(id) ON DELETE SET NULL""")
        await db.execute("INSERT INTO tool_catalogs(id,name) VALUES (51,'Docs'), (52,'DOCS')")
        await db.execute("INSERT INTO tool_catalog_entries(catalog_id, tool_name) VALUES (52,'media.search')")
    finally:
        await db.close()
    with pytest.raises(SchemaReadinessError, match="51.*52"):
        await ensure_tool_catalogs_tables_pg(pool)
    assert await pool.fetchval("SELECT count(*) FROM tool_catalogs") == 2
    assert await pool.fetchval("SELECT catalog_id FROM tool_catalog_entries") == 52
    await pool.execute("UPDATE tool_catalogs SET name='Reference' WHERE id=52")
    assert await ensure_tool_catalogs_tables_pg(pool)
    assert await ensure_tool_catalogs_tables_pg(pool)
    async with pool.acquire() as db:
        with pytest.raises(ToolCatalogConflictError):
            await svc.create_tool_catalog(
                db, name="rEFERENCE", description=None, org_id=None, team_id=None, is_active=True
            )
        assert await db.fetchval("SELECT catalog_id FROM tool_catalog_entries") == 52
        assert await db.fetchval("SELECT confdeltype='r' FROM pg_constraint WHERE conname='tool_catalogs_team_id_fkey'")


@pytest.mark.postgres
async def test_postgres_deployment_sql_matches_runtime_upgrade(pg_temp_db):
    """Existing installs retain rows and entries and get the same constraints as startup."""
    from pathlib import Path

    from tldw_Server_API.app.core.DB_Management.tool_catalog_schema import postgres_catalogs_ready

    sql = (Path(__file__).parents[2] / "Databases/Postgres/Schema/tool_catalogs.sql").read_text()
    db = await asyncpg.connect(pg_temp_db["dsn"])
    try:
        await db.execute("CREATE TABLE organizations(id INTEGER PRIMARY KEY)")
        await db.execute("CREATE TABLE teams(id INTEGER PRIMARY KEY)")
        assert await postgres_catalogs_ready(db) is None
        await db.execute(sql)
        assert await postgres_catalogs_ready(db)
        await db.execute("DROP INDEX uq_tool_catalogs_exact_name")
        await db.execute("""ALTER TABLE tool_catalogs DROP CONSTRAINT tool_catalogs_org_id_fkey,
            ADD FOREIGN KEY (org_id) REFERENCES organizations(id) ON DELETE SET NULL""")
        await db.execute("INSERT INTO tool_catalogs(id,name) VALUES (51, 'Docs'), (52, 'DOCS')")
        await db.execute("INSERT INTO tool_catalog_entries(catalog_id,tool_name) VALUES (52,'media.search')")
        assert await postgres_catalogs_ready(db) is False
        with pytest.raises(asyncpg.RaiseError, match="51.*52"):
            await db.execute(sql)
        await db.execute("ROLLBACK")
        assert await db.fetchval("SELECT count(*) FROM tool_catalogs") == 2
        await db.execute("UPDATE tool_catalogs SET name='Reference' WHERE id=52")
        await db.execute(sql)
        assert await postgres_catalogs_ready(db)
        assert await db.fetchval("SELECT catalog_id FROM tool_catalog_entries") == 52
        with pytest.raises(ToolCatalogConflictError):
            await svc.create_tool_catalog(db, name="docs", description=None, org_id=None, team_id=None, is_active=True)
    finally:
        await db.close()


@pytest.mark.postgres
async def test_postgres_parent_delete_waits_for_new_team_catalog(pg):
    """An insert admitted while a delete is starting must not become global."""
    from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
    from tldw_Server_API.app.core.exceptions import ToolCatalogScopeInUse
    from tldw_Server_API.tests.AuthNZ_Postgres.test_membership_scope_delete_concurrency_pg import _owner_context

    pool, ids = pg
    async with pool.transaction() as conn:
        catalog = await svc.create_tool_catalog(
            conn, name="Racing", description=None, org_id=None, team_id=ids["team"], is_active=True
        )
        deletion = asyncio.create_task(
            AuthnzOrgsTeamsRepo(pool).delete_team_with_provider_secrets(
                team_id=ids["team"], context=_owner_context(ids["owner"])
            )
        )
        async with asyncio.timeout(10):
            while not await conn.fetchval(
                "SELECT EXISTS(SELECT 1 FROM pg_stat_activity WHERE pg_backend_pid() = ANY(pg_blocking_pids(pid)))"
            ):
                if deletion.done():
                    await deletion
                    pytest.fail("Deletion bypassed the pending catalog FK")
                await asyncio.sleep(0.01)
    with pytest.raises(ToolCatalogScopeInUse):
        await asyncio.wait_for(deletion, timeout=10)
    async with pool.acquire() as db:
        assert await svc.get_tool_catalog(db, catalog["id"]) == catalog


async def test_sqlite_partial_authnz_upgrade_preserves_existing_data():
    from tldw_Server_API.app.core.AuthNZ.migrations import get_authnz_migrations

    upgrade = next(migration for migration in get_authnz_migrations() if migration.version == 114)
    with closing(sqlite3.connect(":memory:")) as db, db:
        # A core-only fixture has neither catalogs nor the organizations hierarchy.
        upgrade.apply(db)
        db.execute("CREATE TABLE organizations(id INTEGER PRIMARY KEY)")
        db.execute("CREATE TABLE teams(id INTEGER PRIMARY KEY, org_id INTEGER)")
        db.execute("INSERT INTO organizations VALUES (13)")
        upgrade.apply(db)
        db.execute("INSERT INTO tool_catalogs (name,org_id) VALUES ('Docs',13)")
        db.execute("DROP TABLE tool_catalog_entries")
        upgrade.apply(db)
        assert db.execute("SELECT name, org_id FROM tool_catalogs").fetchone() == ("Docs", 13)
        assert db.execute("SELECT count(*) FROM tool_catalog_entries").fetchone() == (0,)
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("INSERT INTO tool_catalogs(name,org_id) VALUES ('DOCS',13)")
