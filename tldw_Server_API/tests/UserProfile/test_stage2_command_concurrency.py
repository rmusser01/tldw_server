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


async def assert_removed_membership_conflicts(pool, ids, monkeypatch, scope):
    """Shared native SQLite/official-PG barrier with the real admin response owner."""
    import json

    from tldw_Server_API.app.api.v1.schemas.user_profile_schemas import UserProfileUpdateRequest
    from tldw_Server_API.app.core.AuthNZ.membership_writer import (
        ActorMembershipWriteContext,
        MembershipAuthority,
    )
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB
    from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
    from tldw_Server_API.app.core.UserProfiles.pipeline.composition import initialize_profile_pipeline
    from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileFailureCode
    from tldw_Server_API.app.services import admin_profiles_service as admin

    actor, target, org, team = ids
    assert actor < target
    users = UsersDB(pool)
    await users.initialize(ensure_schema=False)
    await users.update_user(actor, role="admin")
    root = await initialize_profile_pipeline(pool)
    expected = await ProfileVersionGateway(pool).read(target)
    planned, release = asyncio.Event(), asyncio.Event()
    results = []
    original_plan, original_apply = root.service._planner.plan, root.service.apply

    async def planning(*args, **kwargs):
        accepted = await original_plan(*args, **kwargs)
        from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import PlanAccepted

        assert type(accepted) is PlanAccepted
        planned.set()
        await release.wait()
        return accepted

    async def apply(cmd):
        result = await original_apply(cmd)
        results.append(result)
        return result

    monkeypatch.setattr(root.service._planner, "plan", planning)
    monkeypatch.setattr(root.service, "apply", apply)
    monkeypatch.setattr(admin, "get_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(AuthnzUsersRepo, "from_pool", AsyncMock(return_value=AuthnzUsersRepo(pool)))
    # The owner/writer below still performs real stored authorization. Transport
    # scope filtering is orthogonal to the post-planning interleaving.
    monkeypatch.setattr(admin.admin_scope_service, "enforce_admin_user_scope", AsyncMock())
    principal = AuthPrincipal(
        kind="user",
        user_id=actor,
        roles=["admin", "user", "org_admin", "team_admin"],
        active_org_id=org,
        active_team_id=team,
    )
    key = "memberships.teams.role" if scope == "team" else "memberships.orgs.role"
    payload = UserProfileUpdateRequest(
        updates=[
            {"key": "preferences.ui.theme", "value": "must-not-write"},
            {"key": key, "value": {f"{scope}_id": team if scope == "team" else org, "role": "admin"}},
        ],
        profile_version=expected,
    )
    task = asyncio.create_task(admin.update_user_profile(user_id=target, payload=payload, principal=principal))
    try:
        async with asyncio.timeout(5):
            await planned.wait()
            repo = AuthnzOrgsTeamsRepo(pool)
            context = ActorMembershipWriteContext(
                actor_user_id=actor, required_authority=MembershipAuthority.SCOPED_MEMBERSHIP
            )
            if scope == "team":
                await repo.remove_team_member(team_id=team, user_id=target, context=context)
            else:
                await repo.remove_org_member(org_id=org, user_id=target, context=context)
            current = await ProfileVersionGateway(pool).read(target)
            assert current > expected
            release.set()
            response, audit = await task
        assert len(results) == 1
        result = results[0]
        assert result.outcome is ProfileOutcome.VERSION_CONFLICT
        assert result.failure_code is ProfileFailureCode.VERSION_MISMATCH
        assert result.profile_version == current and result.applied_keys == ()
        assert response.status_code == 409 and audit is None
        assert json.loads(response.body)["error_code"] == "profile_version_mismatch"
        assert await UserProfileOverridesRepo(pool).list_overrides_for_user(target) == []
        assert await ProfileVersionGateway(pool).read(target) == current
        memberships = (
            await repo.list_memberships_for_user(target)
            if scope == "team"
            else await repo.list_org_memberships_for_user(target)
        )
        assert not any(row[f"{scope}_id"] == (team if scope == "team" else org) for row in memberships)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["team", "org"])
async def test_direct_writer_removal_after_planning_cannot_mask_inner_version_conflict(
    stage2_storage, monkeypatch, scope
):
    await assert_removed_membership_conflicts(*stage2_storage, monkeypatch, scope)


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
async def test_membership_user_locks_precede_preversion_and_preparation_uses_same_connection(stage2_storage):
    pool, ids = stage2_storage
    subject = service(pool)
    events = []
    lock = subject._executors.lock_membership_users
    prepare = subject._executors.prepare_memberships
    read = subject._versions.read_in_transaction
    execute = subject._executors.execute_non_touch
    prepared_conn = None

    async def locking(conn, plan):
        nonlocal prepared_conn
        prepared_conn = conn
        events.append("lock_users")
        return await lock(conn, plan)

    async def preparation(conn, plan, **kwargs):
        assert conn is prepared_conn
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

    subject._executors.lock_membership_users = locking
    subject._executors.prepare_memberships = preparation
    subject._versions.read_in_transaction = version
    subject._executors.execute_non_touch = execution
    result = await subject.apply(
        replace(command(ids, (("memberships.orgs.role", "admin"),)), roles=("user", "org_admin", "team_admin"))
    )
    assert result.outcome is ProfileOutcome.SUCCESS
    assert events[:4] == ["lock_users", "read", "prepare", "execute"]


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
