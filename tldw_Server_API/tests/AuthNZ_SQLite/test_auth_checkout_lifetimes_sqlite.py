"""Run the same mounted routes under the SQLite second-writer guard."""

from pathlib import Path

import pytest

from tldw_Server_API.tests.helpers.auth_checkout_cases import AuthCheckoutCases

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


class TestSQLiteCheckouts(AuthCheckoutCases):
    @pytest.fixture
    async def checkout_pool(self, fresh_services, tmp_path, monkeypatch):
        from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
        from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
        from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

        monkeypatch.setenv("AUTH_MODE", "multi_user")
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
        monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-jwt-key-please-change-1234567890")
        monkeypatch.delenv("REDIS_URL", raising=False)
        reset_settings()
        try:
            pool = await get_db_pool()
            ensure_authnz_tables(Path(pool.db_path))
            yield pool
        finally:
            reset_settings()
