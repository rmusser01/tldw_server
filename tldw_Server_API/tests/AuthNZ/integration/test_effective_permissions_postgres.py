"""Verify PostgreSQL role grants and direct denials at the authentication boundary."""

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.tests.helpers.effective_permissions import check_permission_resolution

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
@pytest.mark.parametrize("auth_kind", ["jwt", "api-key"])
async def test_effective_permission_resolution_postgres(isolated_test_environment, monkeypatch, auth_kind):
    """Use a fresh PostgreSQL database for each authentication path."""
    pool = await get_db_pool()
    assert pool.pool is not None
    await check_permission_resolution(pool, auth_kind, monkeypatch)
