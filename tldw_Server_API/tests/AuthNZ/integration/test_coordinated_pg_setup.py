"""Count core migration work on the actual PostgreSQL bootstrap paths."""

import asyncio
from collections import Counter

import asyncpg
import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ import pg_migrations_extra as migrations
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.initialize import setup_database
from tldw_Server_API.app.core.AuthNZ.pg_setup_scope import coordinated_pg_setup
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.DB_Management.Users_DB import reset_users_db
from tldw_Server_API.app.services.startup_auth import _ensure_pg_extras

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest_asyncio.fixture
async def fresh_pool(pg_temp_db, monkeypatch):
    """Use the application pool with the users bootstrap only."""
    for variable in ("DATABASE_URL", "TEST_DATABASE_URL"):
        monkeypatch.setenv(variable, str(pg_temp_db["dsn"]))
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    await reset_users_db()
    await reset_db_pool()
    reset_settings()
    try:
        pool = await get_db_pool()
        assert await pool.fetchval("SELECT current_database()") == pg_temp_db["database"]
        assert await pool.fetchval("SELECT to_regclass('public.roles')") is None
        yield pool
    finally:
        await reset_users_db()
        await reset_db_pool()
        reset_settings()


_EXPECTED = Counter(sql for sql, _ in migrations._CREATE_AUTHNZ_CORE_TABLES)


@pytest.fixture
def statements(monkeypatch):
    """Count real statements, including repetitions, independently of helper calls."""
    counts = Counter()
    execute = asyncpg.Connection.execute

    async def record(conn, query, *args, **kwargs):
        if query in _EXPECTED:
            counts[query] += 1
        return await execute(conn, query, *args, **kwargs)

    monkeypatch.setattr(asyncpg.Connection, "execute", record)
    return counts


async def test_coordinated_postgres_setup(fresh_pool, statements):
    assert await setup_database()
    assert sum(statements.values()) == sum(_EXPECTED.values())
    assert statements == _EXPECTED
    tables = await fresh_pool.fetch("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
    assert {
        "org_stt_settings",
        "org_budgets",
        "api_keys",
        "user_provider_secrets",
        "org_provider_secrets",
        "byok_oauth_state",
        "generated_files",
        "usage_log",
        "vk_api_key_counters",
        "password_history",
        "password_reset_tokens",
        "admin_webhook_events",
        "llm_usage_daily",
    } <= {r["tablename"] for r in tables}
    grants = await fresh_pool.fetch(
        "SELECT r.name AS role, p.name AS permission FROM role_permissions rp "
        "JOIN roles r ON r.id = rp.role_id JOIN permissions p ON p.id = rp.permission_id"
    )
    assert {("admin", "users.manage_roles"), ("user", "prompts.read")} <= {
        (row["role"], row["permission"]) for row in grants
    }
    statements.clear()
    await _ensure_pg_extras(fresh_pool)
    assert statements == _EXPECTED


async def test_standalone_secrets_ensure_on_empty_schema(fresh_pool, statements):
    assert await migrations.ensure_org_provider_secrets_pg(fresh_pool)
    assert statements == _EXPECTED
    assert await fresh_pool.fetchval("SELECT to_regclass('public.org_provider_secrets')") is not None


async def test_failed_setup_retries_all_prerequisites(fresh_pool, statements, monkeypatch):
    # Force the final permission seed to fail after all core statements ran.
    async def fail_seed(pool):
        return False

    with monkeypatch.context() as patch:
        patch.setattr(migrations, "ensure_mcp_prompt_read_permission_pg", fail_seed)
        assert not await setup_database()
    assert statements == _EXPECTED
    statements.clear()
    assert await setup_database()
    assert statements == _EXPECTED


async def test_concurrent_tasks_do_not_share_readiness(fresh_pool, statements):
    # Start another task during setup. It inherits the context but not permission
    # to skip its standalone prerequisites, even with the same pool.

    async with coordinated_pg_setup():
        assert await migrations.ensure_authnz_core_tables_pg(fresh_pool)
        assert await asyncio.create_task(migrations.ensure_org_provider_secrets_pg(fresh_pool))
        assert await migrations.ensure_org_provider_secrets_pg(fresh_pool)
        assert statements == _EXPECTED + _EXPECTED
    assert await migrations.ensure_authnz_core_tables_pg(fresh_pool)
    assert statements == _EXPECTED + _EXPECTED + _EXPECTED


async def test_reopened_pool_reruns_core_in_same_setup(fresh_pool, statements):
    async with coordinated_pg_setup():
        assert await migrations.ensure_authnz_core_tables_pg(fresh_pool)
        old_pool = fresh_pool.pool
        await fresh_pool.close()
        await fresh_pool.initialize()
        assert fresh_pool.pool is not old_pool
        # Opening a pool also repairs two users-schema indexes. Measure the
        # core prerequisite independently of that lower-level bootstrap.
        statements.clear()
        assert await migrations.ensure_authnz_core_tables_pg(fresh_pool)
        assert statements == _EXPECTED
