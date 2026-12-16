"""PostgreSQL parity for validation-only BYOK reads."""

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_provider_scope_resolution_postgres import (
    scope_postgres_pool as scope_postgres_pool,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_byok_validation_paging_sqlite import (
    exercise_validation_scope,
)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_validation_scope_postgres(scope_postgres_pool, monkeypatch):
    await exercise_validation_scope(scope_postgres_pool, monkeypatch)
