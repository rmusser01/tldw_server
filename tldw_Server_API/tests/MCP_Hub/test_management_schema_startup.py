"""Exercise actual AuthNZ pool startup and management calls on both backends."""

import asyncio
import secrets
from unittest.mock import AsyncMock

import asyncpg
import pytest
import pytest_asyncio

from tldw_Server_API.app.api.v1.endpoints import mcp_hub_management as management
from tldw_Server_API.app.core.AuthNZ import database, initialize, pg_migrations_extra
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.services import (
    mcp_credential_broker_service,
    mcp_hub_approval_service,
    mcp_hub_external_access_resolver,
    mcp_hub_external_registry_service,
    mcp_hub_path_enforcement_service,
    mcp_hub_policy_resolver,
    startup_auth,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def _pool(url: str) -> database.DatabasePool:
    return database.DatabasePool(
        Settings(
            _env_file=None,
            AUTH_MODE="single_user",
            DATABASE_URL=url,
            JWT_SECRET_KEY=secrets.token_urlsafe(32),
            DATABASE_POOL_MIN_SIZE=1,
            DATABASE_POOL_MAX_SIZE=5,
        )
    )


@pytest_asyncio.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def pool(tmp_path, request, monkeypatch):
    monkeypatch.setenv("TLDW_USER_DB_BACKEND", request.param)
    path = tmp_path / "auth.db"
    url = request.getfixturevalue("pg_temp_db")["dsn"] if request.param == "postgres" else f"sqlite:///{path}"
    db = _pool(url)
    try:
        await db.initialize()
        if request.param == "sqlite":
            await asyncio.to_thread(ensure_authnz_tables, path)
        yield db
    finally:
        await db.close()


def _observe(monkeypatch, pool):
    queries = []

    def monitor(cls, name):
        original = getattr(cls, name)

        async def record(self, query, *args, **kwargs):
            queries.append(" ".join(str(query).lower().split()))
            return await original(self, query, *args, **kwargs)

        monkeypatch.setattr(cls, name, record)

    if pool.pool is None:
        monitor(database._GuardedSQLiteConnection, "execute")
    else:
        for name in ("execute", "fetch", "fetchval"):
            monitor(database._GuardedAsyncpgConnection, name)
    return queries


async def test_simultaneous_startup_and_warm_management(pool, monkeypatch):
    # Leave just the MCP checks live, without changing the registered application pool.
    monkeypatch.setattr(startup_auth, "_get_startup_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(startup_auth, "_ensure_pg_extras", AsyncMock())
    monkeypatch.setattr(startup_auth, "refresh_provider_override_snapshot", AsyncMock(return_value=None))
    monkeypatch.setattr(initialize, "ensure_authnz_schema_ready_once", AsyncMock())
    monkeypatch.setattr(initialize, "ensure_single_user_rbac_seed_if_needed", AsyncMock())
    for module in (
        management,
        mcp_credential_broker_service,
        mcp_hub_policy_resolver,
        mcp_hub_path_enforcement_service,
        mcp_hub_external_registry_service,
        mcp_hub_approval_service,
        mcp_hub_external_access_resolver,
    ):
        monkeypatch.setattr(module, "get_db_pool", AsyncMock(return_value=pool))
    queries = _observe(monkeypatch, pool)
    await asyncio.gather(*(startup_auth.init_auth_services() for _ in range(5)))
    marker = "create table if not exists mcp_acp_profiles" if pool.pool is not None else "sqlite_master"
    assert sum(marker in query for query in queries) == 1
    repo = McpHubRepo(pool)
    for scope in (11, 22):
        await repo.create_acp_profile(
            name=f"profile-{scope}", owner_scope_type="org", owner_scope_id=scope, profile_json="{}", actor_id=1
        )
    queries.clear()
    for _ in range(20):
        svc = await management.get_mcp_hub_service()
        rows = await svc.repo.list_acp_profiles(owner_scope_type="org", owner_scope_id=11)
        assert [row["name"] for row in rows] == ["profile-11"]
    for factory in (
        management.get_mcp_hub_governance_pack_service,
        management.get_mcp_hub_governance_pack_trust_service,
        management.get_mcp_hub_governance_pack_distribution_service,
        management.get_mcp_hub_capability_adapter_service,
        management.get_mcp_credential_broker_service,
        management.get_mcp_hub_policy_resolver_dep,
        management.get_mcp_hub_path_enforcement_service_dep,
        mcp_credential_broker_service.get_mcp_credential_broker_service,
        mcp_hub_external_registry_service.get_mcp_hub_external_registry_service,
        mcp_hub_approval_service.get_mcp_hub_approval_service,
        mcp_hub_external_access_resolver.get_mcp_hub_external_access_resolver,
    ):
        await factory()
    assert sum("from mcp_acp_profiles" in query for query in queries) == 20
    assert not [
        q
        for q in queries
        if "sqlite_master" in q
        or "information_schema" in q
        or "pg_catalog" in q
        or q.startswith(("create ", "alter ", "drop "))
    ]


async def test_sqlite_missing_schema_then_retry_and_reopen(tmp_path, monkeypatch):
    monkeypatch.setenv("TLDW_USER_DB_BACKEND", "sqlite")
    first = tmp_path / "first.db"
    second = tmp_path / "second.db"
    for path in (first, second):
        db = _pool(f"sqlite:///{path}")
        try:
            await db.initialize()
            await McpHubRepo(db).ensure_ready()
            with monkeypatch.context() as patch:
                patch.setattr(db, "fetchall", AsyncMock(return_value=[]))
                with pytest.raises(RuntimeError, match="Run AuthNZ migrations/bootstrap"):
                    await McpHubRepo(db).ensure_tables()
                with pytest.raises(RuntimeError, match="Run AuthNZ migrations/bootstrap"):
                    await McpHubRepo(db).ensure_ready()
            with monkeypatch.context() as patch:
                queries = _observe(patch, db)
                await asyncio.gather(*(McpHubRepo(db).ensure_ready() for _ in range(8)))
                assert sum("sqlite_master" in q for q in queries) == 1
                await db.close()
                await db.initialize()
                queries.clear()
                await McpHubRepo(db).ensure_ready()
                assert sum("sqlite_master" in q for q in queries) == 1
        finally:
            await db.close()


async def test_startup_survives_sqlite_error_during_optional_mcp_hub_check(tmp_path, monkeypatch):
    import sqlite3

    monkeypatch.setenv("TLDW_USER_DB_BACKEND", "sqlite")
    path = tmp_path / "startup_sqlite_err.db"
    db = _pool(f"sqlite:///{path}")
    try:
        await db.initialize()
        await asyncio.to_thread(ensure_authnz_tables, path)
        monkeypatch.setattr(startup_auth, "_get_startup_db_pool", AsyncMock(return_value=db))
        monkeypatch.setattr(startup_auth, "_ensure_pg_extras", AsyncMock())
        monkeypatch.setattr(startup_auth, "refresh_provider_override_snapshot", AsyncMock(return_value=None))
        monkeypatch.setattr(initialize, "ensure_authnz_schema_ready_once", AsyncMock())
        monkeypatch.setattr(initialize, "ensure_single_user_rbac_seed_if_needed", AsyncMock())
        with monkeypatch.context() as patch:
            patch.setattr(db, "fetchall", AsyncMock(side_effect=sqlite3.OperationalError("database is locked")))
            returned = await startup_auth.init_auth_services()
            assert returned is db
        # Subsequent Hub call retries and succeeds cleanly.
        await McpHubRepo(db).ensure_ready()
    finally:
        await db.close()


@pytest.mark.postgres
@pytest.mark.parametrize("fault", ["core", "ddl", "incomplete"])
async def test_incomplete_pg_ensure_never_marks_pool_ready(pg_temp_db, monkeypatch, fault):
    monkeypatch.setenv("TLDW_USER_DB_BACKEND", "postgres")
    db = _pool(pg_temp_db["dsn"])
    try:
        await db.initialize()
        with monkeypatch.context() as patch:
            if fault == "core":
                patch.setattr(pg_migrations_extra, "ensure_authnz_core_tables_pg", AsyncMock(return_value=False))
            else:
                steps = pg_migrations_extra._CREATE_MCP_HUB_TABLES[:1]
                if fault == "ddl":
                    steps.append(("CREATE INDEX missing ON nonexistent_hub_table (id)", ()))
                patch.setattr(pg_migrations_extra, "_CREATE_MCP_HUB_TABLES", steps)
            with pytest.raises(RuntimeError, match="PostgreSQL MCP Hub schema"):
                await McpHubRepo(db).ensure_ready()
        assert not await db.fetchval("SELECT to_regclass('public.mcp_acp_profiles') IS NOT NULL")
        await McpHubRepo(db).ensure_ready()
        assert await McpHubRepo(db).list_acp_profiles() == []
    finally:
        await db.close()


@pytest.mark.postgres
async def test_legacy_binding_index_requires_owner_migration_and_retries(pg_temp_db, monkeypatch):
    monkeypatch.setenv("TLDW_USER_DB_BACKEND", "postgres")
    db = _pool(pg_temp_db["dsn"])
    try:
        await db.initialize()
        assert await pg_migrations_extra.ensure_mcp_hub_tables_pg(db)
        await db.execute(
            "CREATE UNIQUE INDEX uq_mcp_credential_bindings_target_server "
            "ON mcp_credential_bindings(binding_target_type, binding_target_id, external_server_id)"
        )
        with pytest.raises(RuntimeError, match="PostgreSQL MCP Hub schema"):
            await McpHubRepo(db).ensure_ready()
        owner = await asyncpg.connect(pg_temp_db["dsn"])
        try:
            await owner.execute("DROP INDEX public.uq_mcp_credential_bindings_target_server")
        finally:
            await owner.close()
        await McpHubRepo(db).ensure_ready()
        assert await db.fetchval(
            "SELECT to_regclass('public.uq_mcp_credential_bindings_target_server_slot') IS NOT NULL"
        )
    finally:
        await db.close()


@pytest.mark.postgres
async def test_pg_serving_role_requires_readable_tables_and_skips_ddl(pg_temp_db, monkeypatch):
    monkeypatch.setenv("TLDW_USER_DB_BACKEND", "postgres")
    db = _pool(pg_temp_db["dsn"])
    try:
        await db.initialize()
        assert await pg_migrations_extra.ensure_mcp_hub_tables_pg(db)
        queries = _observe(monkeypatch, db)
        for role in ("pg_write_all_data", "pg_read_all_data"):
            async with asyncpg.create_pool(
                pg_temp_db["dsn"],
                min_size=1,
                max_size=1,
                connection_class=database._GuardedAsyncpgConnection,
                server_settings={"role": role},
            ) as serving_pool:
                with monkeypatch.context() as patch:
                    patch.setattr(db, "pool", serving_pool)
                    if role == "pg_write_all_data":
                        with pytest.raises(RuntimeError, match="PostgreSQL MCP Hub schema"):
                            await McpHubRepo(db).ensure_ready()
                        continue
                    await McpHubRepo(db).ensure_ready()
                    assert not [q for q in queries if q.startswith(("create ", "alter ", "drop "))]
                    queries.clear()
                    await McpHubRepo(db).ensure_ready()
                    assert not queries
                    assert await McpHubRepo(db).list_acp_profiles() == []
    finally:
        await db.close()
