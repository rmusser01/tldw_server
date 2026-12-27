"""Data subject request schema ownership and readiness on PostgreSQL."""

import asyncio

import pytest

from tldw_Server_API.app.core.AuthNZ import pg_migrations_extra
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import AuthnzDataSubjectRequestsRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.exceptions import SchemaReadinessError
from tldw_Server_API.tests.AuthNZ.integration.test_postgres_runtime_schema import migrated_runtime as migrated_runtime
from tldw_Server_API.tests.helpers.authnz_seed import unmanaged_authnz_pg_connection
from tldw_Server_API.tests.helpers.dsr_readiness import assert_warm_service_access

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def test_warm_dsr_service_requests(isolated_test_environment, monkeypatch):
    pool = await get_db_pool()
    assert pool.pool is not None
    await assert_warm_service_access(pool, monkeypatch)


async def test_failed_pg_setup_retries_once_and_rechecks_replacement(isolated_test_environment, monkeypatch):
    _, name = isolated_test_environment
    pool = await get_db_pool()
    original = pg_migrations_extra.ensure_data_subject_requests_table_pg
    starts = 0

    async def bootstrap(db_pool):
        nonlocal starts
        starts += 1
        if starts == 1:
            return False
        await asyncio.sleep(0)
        return await original(db_pool)

    monkeypatch.setattr(pg_migrations_extra, "ensure_data_subject_requests_table_pg", bootstrap)
    repo = AuthnzDataSubjectRequestsRepo(pool)
    with pytest.raises(SchemaReadinessError, match="data_subject_requests"):
        await repo.ensure_schema()
    await asyncio.gather(*(AuthnzDataSubjectRequestsRepo(pool).ensure_schema() for _ in range(6)))
    assert starts == 2
    await pool.close()
    async with unmanaged_authnz_pg_connection(name) as owner:
        await owner.execute("DROP INDEX public.idx_data_subject_requests_status")
    await pool.initialize()
    await repo.ensure_schema()
    assert starts == 3
    assert await pool.fetchval("SELECT to_regclass('public.idx_data_subject_requests_status') IS NOT NULL")


async def test_cancelled_initializer_releases_waiters_for_retry(isolated_test_environment, monkeypatch):
    pool = await get_db_pool()
    original = pg_migrations_extra.ensure_data_subject_requests_table_pg
    blocked = asyncio.Event()

    async def interruptible(db_pool):
        if not blocked.is_set():
            blocked.set()
            await asyncio.Event().wait()
        return await original(db_pool)

    monkeypatch.setattr(pg_migrations_extra, "ensure_data_subject_requests_table_pg", interruptible)
    initializer = asyncio.create_task(AuthnzDataSubjectRequestsRepo(pool).ensure_schema())
    await asyncio.wait_for(blocked.wait(), timeout=5)
    waiter = asyncio.create_task(AuthnzDataSubjectRequestsRepo(pool).ensure_schema())
    await asyncio.sleep(0)
    try:
        assert not waiter.done()
    finally:
        initializer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await initializer
    await asyncio.wait_for(waiter, timeout=10)
    assert await pool.fetchval("SELECT count(*) FROM public.data_subject_requests") == 0


async def test_partial_schema_blocks_readiness_and_rolls_back(isolated_test_environment):
    _, name = isolated_test_environment
    pool = await get_db_pool()
    repo = AuthnzDataSubjectRequestsRepo(pool)
    async with unmanaged_authnz_pg_connection(name) as owner:
        await owner.execute("CREATE TABLE public.data_subject_requests (requester_identifier TEXT)")
        with pytest.raises(SchemaReadinessError, match="data_subject_requests"):
            await repo.ensure_schema()
        assert await owner.fetchval("SELECT to_regclass('public.idx_data_subject_requests_requester') IS NULL")
        await owner.execute("DROP TABLE public.data_subject_requests")
    await repo.ensure_schema()
    assert await repo.list_requests(limit=5, offset=0) == ([], 0)


async def test_owner_bootstrap_provisions_dsr_before_serving(isolated_test_environment):
    from tldw_Server_API.app.core.AuthNZ.initialize import setup_database

    assert await setup_database()
    pool = await get_db_pool()
    assert await pool.fetchval("SELECT to_regclass('public.data_subject_requests') IS NOT NULL")
    assert await pool.fetchval("SELECT count(*) FROM public.data_subject_requests") == 0


async def test_dml_only_runtime_uses_owner_provisioned_dsr(migrated_runtime):
    """The serving role cannot create the table or its indexes."""
    owner, _, env, ids = migrated_runtime
    settings = Settings(AUTH_MODE="multi_user", DATABASE_URL=env["DATABASE_URL"], JWT_SECRET_KEY=env["JWT_SECRET_KEY"])
    pool = DatabasePool(settings)
    try:
        repo = AuthnzDataSubjectRequestsRepo(pool)
        async with unmanaged_authnz_pg_connection(owner.config.pg_database) as connection:
            await connection.execute(
                "ALTER TABLE public.data_subject_requests DROP CONSTRAINT data_subject_requests_client_request_id_key"
            )
            with pytest.raises(SchemaReadinessError, match="data_subject_requests"):
                await repo.ensure_schema()
            await connection.execute("ALTER TABLE public.data_subject_requests ADD UNIQUE (client_request_id)")
        await repo.ensure_schema()
        created = await repo.create_or_get_request(
            client_request_id="dsr-serving",
            requester_identifier="runtime-user",
            resolved_user_id=ids["user"],
            request_type="access",
            status="recorded",
            selected_categories=["media_records"],
            preview_summary=[],
            coverage_metadata={},
            requested_by_user_id=ids["admin"],
            notes=None,
        )
        assert await repo.list_requests(limit=10, offset=0) == ([created], 1)
    finally:
        await pool.close()
