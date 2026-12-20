"""Writer serialization for daily provider calls on a real AuthNZ database."""

import asyncio

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.Usage import quota_checks, quota_resolver


@pytest.mark.integration
@pytest.mark.asyncio
async def test_postgres_daily_call_admission(isolated_test_environment, test_user, monkeypatch):
    """Only one worker receives the final slot on PostgreSQL."""
    pool = await get_db_pool()
    uid = int(test_user["id"])

    async def limits(user_id, **kwargs):
        return {"limits.llm_calls_per_day": 1}

    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "1")
    monkeypatch.setattr(quota_resolver, "_cache", {})
    monkeypatch.setattr(quota_resolver, "_load_limits", limits)
    results = await asyncio.gather(*(quota_checks.consume_daily_llm_call(uid, db_pool=pool) for _ in range(4)))
    assert results.count(None) == 1
    assert [result.current for result in results if result] == [1, 1, 1]
