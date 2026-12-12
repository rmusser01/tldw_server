"""SQLite integration-store lifecycle on newly provisioned AuthNZ databases."""

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.tests.helpers import workspace_integration_schema as schema

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


class TestSQLiteWorkspaceSchema(schema.TestWorkspaceIntegrationSchema):
    @pytest.fixture
    async def integration_pool(self, tmp_path, monkeypatch, fresh_services) -> DatabasePool:
        monkeypatch.setenv("AUTH_MODE", "multi_user")
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'workspace.db'}")
        reset_settings()
        return await get_db_pool()

    async def test_replacing_sqlite_target(self, integration_pool, tmp_path, monkeypatch) -> None:
        original = await schema.get_workspace_provider_installations_repo()
        await original.upsert_installation(org_id=11, provider="discord", external_id="server")
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'replacement.db'}")
        reset_settings()
        new = await get_db_pool()
        assert new is not integration_pool
        assert await schema.WorkspaceProviderInstallationsRepo(new).list_installations(org_id=11) == []
        for table in schema.TABLES:
            assert await new.sqlite_has_table(table)
