"""Deterministic barriers around actual service transaction boundaries."""

import asyncio
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileOutcome
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway
from tldw_Server_API.tests.UserProfile import _stage2_executor_helpers as helpers
from tldw_Server_API.tests.UserProfile.test_stage2_command_service import command, service

stage2_storage = helpers.stage2_storage
pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_two_expected_commands_only_one_commits(stage2_storage):
    pool, ids = stage2_storage
    expected = await ProfileVersionGateway(pool).read(ids[1])
    ready, release = asyncio.Event(), asyncio.Event()
    subject = service(pool)
    original = subject._planner.plan
    entered = 0

    async def plan(*args, **kwargs):
        nonlocal entered
        planned = await original(*args, **kwargs)
        entered += 1
        if entered == 2:
            ready.set()
        await release.wait()
        return planned

    subject._planner.plan = plan
    tasks = [asyncio.create_task(subject.apply(command(ids, expected_version=expected))) for _ in range(2)]
    async with asyncio.timeout(5):
        await ready.wait()
        release.set()
        results = await asyncio.gather(*tasks)
    assert sorted(result.outcome.value for result in results) == ["success", "version_conflict"]
    loser = next(result for result in results if result.outcome is ProfileOutcome.VERSION_CONFLICT)
    assert loser.applied_keys == ()


@pytest.mark.asyncio
async def test_membership_preparation_precedes_preversion_and_uses_same_connection(stage2_storage):
    pool, ids = stage2_storage
    subject = service(pool)
    events = []
    prepare = subject._executors.prepare_memberships
    read = subject._versions.read_in_transaction
    execute = subject._executors.execute_non_touch
    prepared_conn = None

    async def preparation(conn, plan, **kwargs):
        nonlocal prepared_conn
        prepared_conn = conn
        events.append("prepare")
        return await prepare(conn, plan, **kwargs)

    async def version(conn, user_id, *, lock_user):
        assert conn is prepared_conn and not lock_user
        events.append("read")
        return await read(conn, user_id, lock_user=lock_user)

    async def execution(conn, plan, **kwargs):
        assert conn is prepared_conn and kwargs["operation_time"] == helpers.TIME
        assert kwargs["memberships"] is not None
        events.append("execute")
        return await execute(conn, plan, **kwargs)

    subject._executors.prepare_memberships = preparation
    subject._versions.read_in_transaction = version
    subject._executors.execute_non_touch = execution
    result = await subject.apply(
        replace(command(ids, (("memberships.orgs.role", "admin"),)), roles=("user", "org_admin", "team_admin"))
    )
    assert result.outcome is ProfileOutcome.SUCCESS
    assert events[:3] == ["prepare", "read", "execute"]


@pytest.mark.asyncio
async def test_target_locked_even_without_expected_version(stage2_storage):
    pool, ids = stage2_storage
    subject = service(pool)
    calls = []
    read = subject._versions.read_in_transaction

    async def version(conn, user_id, *, lock_user):
        calls.append(lock_user)
        return await read(conn, user_id, lock_user=lock_user)

    subject._versions.read_in_transaction = version
    assert (await subject.apply(command(ids))).outcome is ProfileOutcome.SUCCESS
    assert calls[0] is True and calls[-1] is False


@pytest.mark.asyncio
async def test_cancel_while_planning_never_enters_transaction(stage2_storage):
    pool, ids = stage2_storage
    entered = asyncio.Event()
    transactions = AsyncMock()
    subject = service(pool, transactions=transactions)

    async def plan(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    subject._planner.plan = plan
    task = asyncio.create_task(subject.apply(command(ids)))
    async with asyncio.timeout(5):
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert transactions.run.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_required_process_reaped_before_authnz_rollback_release(stage2_storage, tmp_path, cancel):
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_models import (
        EvaluationLimitChange,
        RateLimitConfig,
        UserTier,
    )
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_process import ConfigProcessRunner, ConfigWriteGateway
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import RateLimitConfigRepository
    from tldw_Server_API.app.core.Evaluations.user_rate_limiter import UserRateLimiter
    from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
    from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import SetEvaluationLimits
    from tldw_Server_API.app.core.UserProfiles.pipeline.effects import EvaluationLimitsHandler, ProfileEffectDispatcher

    pool, ids = stage2_storage
    path, ready = tmp_path / "evals.db", tmp_path / "child-ready"
    limiter = UserRateLimiter(str(path))
    config = RateLimitConfig(UserTier.FREE, 10, 2, 100, 100000, 5)
    await ConfigWriteGateway(str(path), evict=limiter._evict_config).write(str(ids[1]), intent="tier", config=config)
    script = """
import json, os, pathlib, sqlite3, sys, time
from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import run_config_operation
request = json.load(sys.stdin)
if request['operation'] == 'apply':
    conn = sqlite3.connect(request['payload']['db_path'])
    conn.execute('BEGIN IMMEDIATE')
    conn.execute('UPDATE user_rate_limits SET burst_size=222')
    pathlib.Path(os.environ['TASK13_READY']).touch()
    time.sleep(30)
    conn.commit()
value = run_config_operation(request['operation'], request['payload'])
json.dump({'ok': True, 'value': value}, sys.stdout)
"""
    children = []

    def start(*args, **kwargs):
        child = subprocess.Popen(
            [sys.executable, "-c", script], env={**os.environ, "TASK13_READY": str(ready)}, **kwargs
        )
        children.append(child)
        return child

    # Child ownership/cleanup is production code; only its program is replaced.
    runner = ConfigProcessRunner(timeout=3 if cancel else 0.5, process_factory=start)
    gateway = ConfigWriteGateway(str(path), runner=runner, evict=limiter._evict_config)
    subject = service(
        pool,
        effects=ProfileEffectDispatcher(
            handlers=((SetEvaluationLimits, EvaluationLimitsHandler(lambda _: gateway, config)),)
        ),
    )
    original_plan, original_transaction = subject._planner.plan, pool.transaction
    released = []

    async def plan(*args, **kwargs):
        return replace(
            await original_plan(*args, **kwargs),
            effects=(
                SetEvaluationLimits(
                    user_id=ids[1],
                    changes=(EvaluationLimitChange(field="burst_size", value=2),),
                ),
            ),
        )

    @asynccontextmanager
    async def transaction(**kwargs):
        try:
            async with original_transaction(**kwargs) as conn:
                yield conn
        finally:
            released.append([child.returncode for child in children])

    subject._planner.plan, pool.transaction = plan, transaction
    task = asyncio.create_task(subject.apply(command(ids)))
    async with asyncio.timeout(8):
        while not ready.exists() and not task.done():
            await asyncio.sleep(0.01)
        assert ready.exists()
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert (await task).outcome is ProfileOutcome.REQUIRED_EFFECT_FAILED
    assert len(children) == 2 and all(code is not None for code in released[0])
    assert RateLimitConfigRepository(str(path)).read(str(ids[1])).config.burst_size == 5
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1]) == []
