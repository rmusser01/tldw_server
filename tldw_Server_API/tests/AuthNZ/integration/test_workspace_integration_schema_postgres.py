"""PostgreSQL integration-store lifecycle on isolated AuthNZ databases."""

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.tests.helpers import workspace_integration_schema as schema

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


class TestPostgresWorkspaceSchema(schema.TestWorkspaceIntegrationSchema):
    @pytest.fixture
    async def integration_pool(self, isolated_test_environment) -> DatabasePool:
        pool = await get_db_pool()
        assert pool.pool is not None
        return pool
