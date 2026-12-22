"""Verify prototype workspace provisioning on the supported PostgreSQL initialization path."""

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_admin_step_up_token_postgres import (  # noqa: F401 - fixture
    two_user_client,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_prototype_bootstrap_sqlite import (  # noqa: F401 - collected here
    test_prototype_lifecycle_after_bootstrap,
)
from tldw_Server_API.tests.helpers.authnz_seed import unmanaged_authnz_pg_connection

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
async def missing_lookup_index(isolated_test_environment):
    """Emulate an older installation and verify setup_database restores the missing index."""
    _, database = isolated_test_environment
    async with unmanaged_authnz_pg_connection(database) as conn:
        await conn.execute("DROP INDEX IF EXISTS public.idx_prototype_sessions_active_lookup")
