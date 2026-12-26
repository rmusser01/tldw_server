"""Shared staging quota against the official per-test PostgreSQL fixture."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
from tldw_Server_API.app.core.DB_Management.image_search_staging import (
    StagingDAL,
    StagingQuotaExceeded,
    create_postgres_staging_schema,
)


@pytest.fixture
async def staging_pg_pool(isolated_test_environment):
    """Close this test's loop-owned pool before the official fixture's teardown."""
    pool = await get_db_pool()
    try:
        await ensure_authnz_core_tables_pg(pool)
        yield pool
    finally:
        await pool.close()


@pytest.mark.integration
async def test_postgres_staging_atomic_reservations(staging_pg_pool):
    pool = staging_pg_pool
    a, b = StagingDAL(pool), StagingDAL(pool)
    expiry = datetime.now(timezone.utc) + timedelta(minutes=10)
    results = await asyncio.gather(
        *(
            dal.reserve_record(str(index), "owner", "request", f"key-{index}", "image/png", 5, expiry, 10)
            for index, dal in enumerate((a, b, a, b))
        ),
        return_exceptions=True,
    )
    assert sum(result is None for result in results) == 2
    assert sum(isinstance(result, StagingQuotaExceeded) for result in results) == 2
    rows = await a.expired_records(expiry)
    first = rows[0]
    await a.create_record(first["token_digest"], "owner", "request", first["storage_path"], "image/png", 5, expiry)
    assert await b.get_live_record(first["token_digest"], datetime.now(timezone.utc)) is not None
    await a.revoke_record(first["token_digest"])
    assert await b.get_live_record(first["token_digest"], datetime.now(timezone.utc)) is None
    await a.retire_record(first["token_digest"])
    await b.reserve_record("new", "owner", "request", "new-key", "image/png", 5, expiry, 10)


@pytest.mark.integration
async def test_postgres_staging_readiness_requires_write_grants(pg_database_config, pg_restricted_backend):
    async def connect(config):
        return await asyncpg.connect(
            host=config.pg_host, port=config.pg_port, database=config.pg_database,
            user=config.pg_user, password=config.pg_password,
        )

    owner = await connect(pg_database_config)
    try:
        await create_postgres_staging_schema(owner)
        restricted = pg_restricted_backend.config
        role = await owner.fetchval("SELECT quote_ident($1)", restricted.pg_user)
        await owner.execute(f"GRANT SELECT ON image_search_staging, image_search_staging_quota_lock TO {role}")
        serving = await connect(restricted)
        try:
            @asynccontextmanager
            async def serving_transaction(*, read_only=False):
                async with serving.transaction(readonly=read_only):
                    yield serving

            dal = StagingDAL(SimpleNamespace(pool=serving, transaction=serving_transaction))
            with pytest.raises(ValueError, match="staging grants are incomplete"):
                await dal.validate_schema()
            await owner.execute(f"GRANT INSERT, UPDATE, DELETE ON image_search_staging TO {role}")
            await owner.execute(f"GRANT UPDATE ON image_search_staging_quota_lock TO {role}")
            await dal.validate_schema()
        finally:
            await serving.close()
    finally:
        try:
            await owner.execute("DROP TABLE IF EXISTS image_search_staging, image_search_staging_quota_lock")
        finally:
            await owner.close()
