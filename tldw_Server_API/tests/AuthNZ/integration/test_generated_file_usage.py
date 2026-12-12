"""Check generated-file usage snapshots on the live AuthNZ backends."""

from contextlib import asynccontextmanager
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import AuthnzGeneratedFilesRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService
from tldw_Server_API.tests.UserProfile._storage_quota_helpers import new_quota_user

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
MIB = 1024 * 1024


async def _check_usage(pool: DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each view should read one snapshot while preserving the independent usage ledger."""
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "0")
    repo = AuthnzGeneratedFilesRepo(pool)
    owner = await new_quota_user(pool, used_mb=37)
    other = await new_quota_user(pool)
    acquire = pool.acquire
    queries = []

    @asynccontextmanager
    async def trace_reads(*args, **kwargs):
        async with acquire(*args, **kwargs) as connection:
            traced = Mock(wraps=connection)
            yield traced
            for call in traced.method_calls:
                if call.args and "FROM GENERATED_FILES" in str(call.args[0]).upper():
                    queries.append(call.args[0])

    async def add(name: str, category: str, size: int, user_id: int = owner) -> int:
        record = await repo.create_file(
            user_id=user_id,
            filename=name,
            storage_path=name,
            file_category=category,
            source_feature="usage",
            file_size_bytes=size,
        )
        return record["id"]

    async def snapshot() -> dict:
        queries.clear()
        with monkeypatch.context() as tracking:
            tracking.setattr(pool, "acquire", trace_reads)
            result = await repo.get_user_storage_usage(owner)
        assert len(queries) == 1, queries
        assert queries[0].upper().count("SELECT") == 1
        return result

    await add("foreign", "image", 3 * MIB, other)
    await repo.soft_delete_file(await add("foreign-trash", "image", MIB, other))
    empty = {"total_bytes": 0, "total_mb": 0.0, "by_category": {}, "trash_bytes": 0, "trash_mb": 0.0}
    assert await snapshot() == empty

    await repo.soft_delete_file(await add("old-image", "image", MIB))
    await repo.soft_delete_file(await add("old-audio", "tts_audio", 20000))
    trash_only = {**empty, "trash_bytes": MIB + 20000, "trash_mb": 1.02}
    assert await snapshot() == trash_only

    await add("empty", "image", 0)
    await add("image", "image", MIB + 4000)
    await add("sheet", "spreadsheet", 4000)
    mixed = {
        **trash_only,
        "total_bytes": MIB + 8000,
        "total_mb": 1.01,
        "by_category": {
            "image": {"file_count": 2, "total_bytes": MIB + 4000},
            "spreadsheet": {"file_count": 1, "total_bytes": 4000},
        },
    }
    assert await snapshot() == mixed

    report = await StorageQuotaService(pool).get_user_generated_files_usage(owner)
    assert {key: report[key] for key in mixed} == mixed
    assert report["quota_used_mb"] == report["legacy_quota_used_mb"] == 37


async def test_sqlite_generated_file_usage(tmp_path, monkeypatch):
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'auth.db'}"))
    await pool.initialize()
    try:
        await _check_usage(pool, monkeypatch)
    finally:
        await pool.close()


@pytest.mark.postgres
async def test_postgres_generated_file_usage(test_db_pool, monkeypatch):
    await _check_usage(test_db_pool, monkeypatch)
