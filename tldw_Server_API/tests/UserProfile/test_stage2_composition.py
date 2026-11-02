"""Passive production assembly: readiness verifies but never provisions."""

from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Evaluations.rate_limit_config_process import ConfigProcessError
from tldw_Server_API.app.core.UserProfiles.pipeline.composition import (
    ProfileCompositionNotReady,
    compose_profile_pipeline,
)
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileOutcome
from tldw_Server_API.tests.UserProfile import _stage2_executor_helpers as helpers
from tldw_Server_API.tests.UserProfile.test_stage2_command_service import command

stage2_storage = helpers.stage2_storage
pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_composition_is_passive_requires_readiness_and_reuses_service(stage2_storage, monkeypatch):
    pool, ids = stage2_storage
    original_acquire = pool.acquire
    monkeypatch.setattr(pool, "acquire", lambda: pytest.fail("Assembly acquired a connection"))
    root = compose_profile_pipeline(pool)
    assert root.service is root.service and not root.ready
    with pytest.raises(ProfileCompositionNotReady):
        await root.service.apply(command(ids))
    monkeypatch.setattr(pool, "acquire", original_acquire)
    await root.verify_ready()
    assert root.ready
    result = await root.service.apply(command(ids))
    assert result.outcome is ProfileOutcome.SUCCESS


@pytest.mark.asyncio
async def test_readiness_failure_blocks_serving_and_never_ensures(stage2_storage, monkeypatch):
    from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo

    pool, ids = stage2_storage
    monkeypatch.setattr(UserProfileOverridesRepo, "ensure_tables", AsyncMock(side_effect=AssertionError("ensure")))
    stores = AsyncMock()
    stores.verify_ready.side_effect = RuntimeError("private store path")
    root = compose_profile_pipeline(pool, evaluation_stores=stores)
    with pytest.raises(ProfileCompositionNotReady) as caught:
        await root.verify_ready()
    assert not root.ready and "private" not in str(caught.value)
    with pytest.raises(ProfileCompositionNotReady):
        await root.service.apply(command(ids))


@pytest.mark.asyncio
async def test_passive_store_routing_never_creates_missing_user_directory(tmp_path):
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_routing import ExistingEvaluationStores

    stores = ExistingEvaluationStores(base_directory=tmp_path / "users")
    await stores.verify_ready()
    gateway = stores.for_user(2)
    with pytest.raises(ConfigProcessError, match="Evaluations worker failed"):
        await gateway.verify_ready()
    assert not (tmp_path / "users").exists()


@pytest.mark.asyncio
async def test_readiness_rejects_existing_unmigrated_evaluation_store(tmp_path):
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_routing import ExistingEvaluationStores

    path = tmp_path / "2" / DatabasePaths.EVALUATIONS_SUBDIR
    path.mkdir(parents=True)
    (path / DatabasePaths.EVALUATIONS_DB_NAME).touch()
    stores = ExistingEvaluationStores(base_directory=tmp_path)
    with pytest.raises(ConfigProcessError, match="Evaluations worker failed"):
        await stores.verify_ready()
    assert (path / DatabasePaths.EVALUATIONS_DB_NAME).stat().st_size == 0


@pytest.mark.asyncio
async def test_real_routing_evicts_only_already_created_matching_limiter(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Evaluations import user_rate_limiter as active
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_models import (
        EvaluationLimitChange,
        RateLimitConfig,
        UserTier,
    )
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_routing import ExistingEvaluationStores

    stores = ExistingEvaluationStores(base_directory=tmp_path)
    gateway = stores.for_user(2)
    assert gateway is stores.for_user("2")
    from pathlib import Path

    Path(gateway.db_path).parent.mkdir(parents=True)
    limiter = active.UserRateLimiter(gateway.db_path)
    unrelated = active.UserRateLimiter(str(tmp_path / "unrelated.db"))
    monkeypatch.setitem(active._user_rate_limiter_instances, "2", limiter)
    monkeypatch.setitem(active._user_rate_limiter_instances, "3", unrelated)
    limiter._cache["config_2"] = {"generation": -1}
    unrelated._cache["config_2"] = {"generation": -1}
    monkeypatch.setattr(active, "get_user_rate_limiter_for_user", lambda _: pytest.fail("Cold limiter obtained"))
    await gateway.write(
        "2",
        intent="limits",
        config=RateLimitConfig(UserTier.FREE, 10, 2, 100, 100000, 5),
        changes=(EvaluationLimitChange(field="burst_size", value=3),),
    )
    assert "config_2" not in limiter._cache
    assert unrelated._cache["config_2"] == {"generation": -1}
    await stores.verify_ready()


@pytest.mark.asyncio
async def test_readiness_rejects_missing_lockout_schema_without_repair(stage2_storage):
    import sqlite3

    pool, _ = stage2_storage
    # Deliberately corrupt an owner-provisioned store outside the managed guard.
    with sqlite3.connect(pool._sqlite_fs_path) as conn:
        conn.execute("DROP TABLE failed_attempts")
    root = compose_profile_pipeline(pool)
    with pytest.raises(ProfileCompositionNotReady):
        await root.verify_ready()
    assert await pool.fetchval("SELECT COUNT(*) FROM sqlite_master WHERE name='failed_attempts'") == 0


@pytest.mark.asyncio
async def test_readiness_checks_postgres_anchor_metadata_without_schema_ensure(monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from tldw_Server_API.app.core.UserProfiles.pipeline import composition

    conn = AsyncMock()
    conn.fetchrow.return_value = {"data_type": "text", "is_nullable": "YES", "column_default": None}

    @asynccontextmanager
    async def acquire():
        yield conn

    # No PostgreSQL connection is created or contacted; this checks passive
    # readiness's read-only call handshake against invalid owner metadata.
    pool = SimpleNamespace(backend_type="postgres", pool=object(), _initialized=True, acquire=acquire)
    stores = AsyncMock()
    monkeypatch.setattr(composition, "validate_postgres_profile_candidate_schema", AsyncMock())
    root = compose_profile_pipeline(pool, evaluation_stores=stores)
    with pytest.raises(ProfileCompositionNotReady):
        await root.verify_ready()
    assert not root.ready
    assert conn.execute.await_count == 0
