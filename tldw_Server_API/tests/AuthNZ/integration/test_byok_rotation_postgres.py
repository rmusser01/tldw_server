"""Exercise BYOK rotation on the isolated AuthNZ PostgreSQL fixture."""

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.Provider_Credentials.repos.org_provider_secrets_repo import (
    AuthnzOrgProviderSecretsRepo,
)
from tldw_Server_API.app.core.Provider_Credentials.repos.user_provider_secrets_repo import (
    AuthnzUserProviderSecretsRepo,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_byok_rotation_concurrency import exercise_rotation


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.concurrent
@pytest.mark.parametrize("scope", ["user", "org"])
async def test_rotation_preserves_concurrent_changes_postgres(isolated_test_environment, monkeypatch, scope):
    """Keep operations on the test loop separate from the app lifespan pool."""
    pool = DatabasePool()
    await pool.initialize()
    try:
        assert pool.pool is not None
        await AuthnzUserProviderSecretsRepo(pool).ensure_tables()
        await AuthnzOrgProviderSecretsRepo(pool).ensure_tables()
        await exercise_rotation(pool, scope, monkeypatch)
    finally:
        await pool.close()
        reset_settings()
