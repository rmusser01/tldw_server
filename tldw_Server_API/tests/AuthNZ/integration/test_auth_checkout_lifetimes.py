"""Run the mounted AuthNZ routes with exactly one PostgreSQL checkout available."""

from contextlib import AsyncExitStack

import pytest

from tldw_Server_API.tests.helpers.auth_checkout_cases import AuthCheckoutCases

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


class TestPostgresCheckouts(AuthCheckoutCases):
    @pytest.fixture
    async def checkout_pool(self, isolated_test_environment):
        from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
        from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg

        pool = await get_db_pool()
        assert await ensure_authnz_core_tables_pg(pool)
        async with AsyncExitStack() as leases:
            # Production settings require a minimum pool capacity of five.
            for _ in range(pool.pool.get_max_size() - 1):
                await leases.enter_async_context(pool.acquire())
            yield pool
