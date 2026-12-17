"""Exercise provider fallback using the isolated PostgreSQL application pool."""

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.tests.helpers import provider_membership

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


class TestPostgresProviderMembership(provider_membership.TestProviderMembership):
    @pytest.fixture
    async def provider_pool(self, isolated_test_environment, monkeypatch) -> DatabasePool:
        provider_membership.enable_keys(monkeypatch)
        pool = await get_db_pool()
        await provider_membership.AuthnzUserProviderSecretsRepo(pool).ensure_tables()
        await provider_membership.AuthnzOrgProviderSecretsRepo(pool).ensure_tables()
        return pool
