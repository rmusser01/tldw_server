"""Verify quota errors at the actual generated-file and export boundaries."""

from contextlib import closing
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import QuotaExceededError
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.exceptions import FileArtifactsError
from tldw_Server_API.app.core.File_Artifacts.file_artifacts_schemas import (
    FileCreateOptions,
    FileCreateRequest,
    FileExportRequest,
)
from tldw_Server_API.app.core.File_Artifacts.file_artifacts_service import FileArtifactsService
from tldw_Server_API.app.core.Storage import generated_file_helpers
from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService
from tldw_Server_API.tests.UserProfile._storage_quota_helpers import new_quota_user

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def _check_native_denial(pool, level, tmp_path, monkeypatch):
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "1")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=pool))
    service = StorageQuotaService(pool)
    user_id = await new_quota_user(pool, used_mb=100 if level == "user" else 0)
    await service.set_user_quota(user_id, 100)
    organizations = AuthnzOrgsTeamsRepo(pool)
    org = await organizations.create_organization(name="export organization")
    team = await organizations.create_team(org_id=org["id"], name="export team")
    scopes = {"org_id": org["id"], "team_id": team["id"]}
    quotas = await service.get_storage_quotas_repo()
    await quotas.upsert_team_quota(team["id"], quota_mb=200)
    await quotas.upsert_org_quota(org["id"], quota_mb=300)
    if level == "team":
        await quotas.update_team_used_mb(team["id"], 200)
    elif level == "org":
        await quotas.update_org_used_mb(org["id"], 300)

    allowed, info = await service.check_combined_quota(user_id, 1, **scopes)
    assert not allowed and info["blocking_level"] == level
    with pytest.raises(QuotaExceededError) as denied:
        await service.register_generated_file(
            user_id=user_id,
            filename="sample.md",
            storage_path="exports/sample.md",
            file_category="exports",
            source_feature="file_artifact",
            file_size_bytes=1,
            **scopes,
        )
    limit = {"user": 100, "team": 200, "org": 300}[level]
    assert denied.value.quota_mb == limit
    assert denied.value.used_mb == limit + 1 / (1024 * 1024)
    assert await pool.fetchval("SELECT count(*) FROM generated_files WHERE user_id=?", user_id) == 0

    if level == "user":
        monkeypatch.setattr(generated_file_helpers, "get_storage_service", AsyncMock(return_value=service))
        request = FileCreateRequest(
            file_type="data_table",
            payload={"columns": ["Name"], "rows": [["Example"]]},
            export=FileExportRequest(format="csv", mode="url", async_mode="sync"),
            options=FileCreateOptions(persist=True),
        )
        with closing(CollectionsDatabase.for_user(user_id)) as cdb:
            with pytest.raises(FileArtifactsError) as exc:
                await FileArtifactsService(cdb, user_id=user_id).create_artifact(request)
            assert exc.value.code == "storage_quota_exceeded"
        assert not list(DatabasePaths.get_user_temp_outputs_dir(user_id).glob("*.csv"))
        assert await pool.fetchval("SELECT count(*) FROM generated_files WHERE user_id=?", user_id) == 0


@pytest.mark.parametrize("level", ["user", "team", "org"])
async def test_sqlite_generated_file_quota_denial(level, tmp_path, monkeypatch):
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'auth.db'}"))
    await pool.initialize()
    try:
        await _check_native_denial(pool, level, tmp_path, monkeypatch)
    finally:
        await pool.close()


@pytest.mark.parametrize("level", ["user", "team", "org"])
async def test_postgres_generated_file_quota_denial(test_db_pool, level, tmp_path, monkeypatch):
    await _check_native_denial(test_db_pool, level, tmp_path, monkeypatch)
