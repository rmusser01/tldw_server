"""R18: the startup owner, not a request or fixture seed, ensures lockout tables."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.repos.rate_limits_repo import AuthnzRateLimitsRepo

pytestmark = pytest.mark.unit


@pytest.fixture
def startup_boundary(monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import database, initialize, llm_provider_overrides
    from tldw_Server_API.app.services import startup_auth, startup_auth_runtime

    events = []
    old_pool = object()
    pool = SimpleNamespace()

    async def get_pool():
        events.append("pool")
        return old_pool if events.count("pool") == 1 else pool

    async def seed():
        events.append("seed")

    monkeypatch.setattr(database, "get_db_pool", get_pool)
    monkeypatch.setattr(initialize, "ensure_authnz_schema_ready_once", AsyncMock())
    monkeypatch.setattr(initialize, "ensure_single_user_rbac_seed_if_needed", seed)
    monkeypatch.setattr(startup_auth, "_ensure_pg_extras", AsyncMock())
    refresh = AsyncMock()
    monkeypatch.setattr(llm_provider_overrides, "refresh_llm_provider_overrides", refresh)
    monkeypatch.setattr(llm_provider_overrides, "start_llm_provider_override_refresh_service", lambda: None)
    monkeypatch.setattr(startup_auth_runtime, "_init_auth_services", startup_auth.init_auth_services)
    # Existing orchestration tests reload startup_auth independently of runtime.
    monkeypatch.setattr(startup_auth_runtime, "AuthStartupError", startup_auth.AuthStartupError)
    return SimpleNamespace(
        owner=startup_auth, runtime=startup_auth_runtime, pool=pool, old_pool=old_pool, events=events, refresh=refresh
    )


@pytest.mark.asyncio
async def test_schema_owner_runs_on_post_seed_pool_before_return_and_refresh(startup_boundary, monkeypatch):
    boundary = startup_boundary

    async def ensure(repo):
        assert repo.db_pool is boundary.pool and repo.db_pool is not boundary.old_pool
        boundary.events.append("ensure")

    async def refresh(pool):
        assert pool is boundary.pool
        boundary.events.append("refresh")

    monkeypatch.setattr(AuthnzRateLimitsRepo, "ensure_schema", ensure)
    boundary.refresh.side_effect = refresh
    returned = await boundary.owner.init_auth_services()
    assert returned is boundary.pool
    assert boundary.events == ["pool", "seed", "pool", "ensure", "refresh"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_type", [RuntimeError, OSError, LookupError])
async def test_schema_owner_failure_is_fatal_detached_and_value_free(startup_boundary, failure_type):
    boundary = startup_boundary
    marker = "private-schema-value-at-private-host"

    @asynccontextmanager
    async def transaction():
        raise failure_type(marker) from ValueError(marker)
        yield

    boundary.pool.transaction = transaction
    app = FastAPI()
    records = []
    sink = logger.add(lambda message: records.append(message.record), format="{message} {extra}")
    try:
        with pytest.raises(boundary.owner.AuthStartupError, match="^AUTHNZ_RATE_LIMIT_SCHEMA_NOT_READY$") as caught:
            await boundary.runtime.initialize_auth_runtime_services(
                app=app, logger=logger, startup_guard_exceptions=(Exception,)
            )
    finally:
        logger.remove(sink)
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert not hasattr(app.state, "profile_pipeline")
    assert not hasattr(boundary.pool, "_profile_pipeline_root")
    boundary.refresh.assert_not_awaited()
    assert any(record["message"] == "AuthnzRateLimitsRepo schema initialization failed" for record in records)
    assert all(marker not in str((record["message"], record["extra"])) for record in records)
    assert all(record["exception"] is None for record in records)


@pytest.mark.asyncio
async def test_schema_owner_cancellation_propagates_without_publication(startup_boundary):
    boundary = startup_boundary
    entered = asyncio.Event()

    @asynccontextmanager
    async def transaction():
        entered.set()
        await asyncio.Event().wait()
        yield

    boundary.pool.transaction = transaction
    app = FastAPI()
    task = asyncio.create_task(
        boundary.runtime.initialize_auth_runtime_services(app=app, logger=logger, startup_guard_exceptions=(Exception,))
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        task.cancel("owner cancelled")
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert caught.value.args == ("owner cancelled",) and task.cancelled()
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert not hasattr(app.state, "profile_pipeline")
    assert not hasattr(boundary.pool, "_profile_pipeline_root")
    boundary.refresh.assert_not_awaited()
