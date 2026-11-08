"""Coordinator-only live PostgreSQL qualification of the Task13 service.

Run serially against a dedicated official TEST_DATABASE_URL with
TLDW_TEST_NO_DOCKER=1. The existing isolated_test_environment fixture owns all
database provisioning/teardown. Implementer deliberately did not execute this.
"""

import asyncio
import os
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from datetime import timedelta
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.UserProfiles.overrides_repo import TeamProfileOverridesRepo, UserProfileOverridesRepo
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import InvalidateStorageQuotaCache
from tldw_Server_API.app.core.UserProfiles.pipeline.effects import ProfileEffectDispatcher
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileOutcome
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway
from tldw_Server_API.tests.UserProfile._stage2_executor_helpers import TIME, seed_accounts
from tldw_Server_API.tests.UserProfile.test_stage2_command_service import command, service

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


@pytest_asyncio.fixture
async def stage2_command_pg(isolated_test_environment):
    """Follow the staged executor fixture; never create an ad hoc database."""
    pool = DatabasePool(Settings(DATABASE_URL=os.environ["TEST_DATABASE_URL"]))
    await pool.initialize()
    try:
        yield pool, await seed_accounts(pool)
    finally:
        await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["team", "org"])
async def test_pg_direct_writer_removal_cannot_mask_inner_version_conflict(stage2_command_pg, monkeypatch, scope):
    from tldw_Server_API.tests.UserProfile.test_stage2_command_concurrency import assert_removed_membership_conflicts

    await assert_removed_membership_conflicts(*stage2_command_pg, monkeypatch, scope)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "form", ["expected-apply", "expected-dry-run", "dry-run", "org-role", "team-role", "team-member"]
)
@pytest.mark.parametrize("cancel", [False, True])
async def test_pg_all_slots_exhausted_command_reads_preserve_busy_and_cancellation(
    stage2_command_pg, monkeypatch, form, cancel
):
    from tldw_Server_API.app.core.UserProfiles import response_mappers
    from tldw_Server_API.app.core.UserProfiles.pipeline.composition import initialize_profile_pipeline
    from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileFailureCode
    from tldw_Server_API.tests.UserProfile.test_stage2_pretransaction_acquisition import acquisition_command

    pool, ids = stage2_command_pg
    monkeypatch.setenv("AUTHNZ_DB_POOL_ACQUIRE_TIMEOUT_SECONDS", "0.05")
    monkeypatch.setenv("AUTHNZ_SQLITE_LOCK_RETRY_AFTER_SECONDS", "86401")
    root = await initialize_profile_pipeline(pool)
    native = pool.pool
    calls, entered = [], asyncio.Event()
    acquire = native.acquire

    async def acquiring(selected, *args, **kwargs):
        assert selected is native
        calls.append(kwargs.get("timeout"))
        entered.set()
        return await acquire(*args, **kwargs)

    async with AsyncExitStack() as holders:
        for _ in range(native.get_max_size()):
            await holders.enter_async_context(pool.acquire())
        assert native.get_idle_size() == 0
        with monkeypatch.context() as patch:
            patch.setattr(type(native), "acquire", acquiring)
            task = asyncio.create_task(root.service.apply(acquisition_command(ids, form)))
            try:
                async with asyncio.timeout(2):
                    await entered.wait()
                    if cancel:
                        task.cancel("official caller cancellation")
                        with pytest.raises(asyncio.CancelledError, match="official caller cancellation"):
                            await task
                    else:
                        result = await task
                        assert result.outcome is ProfileOutcome.DATABASE_BUSY
                        assert result.failure_code is ProfileFailureCode.DATABASE_BUSY
                        assert result.applied_keys == () and result.retry_after_seconds == 86401
                        decision = response_mappers.map_v2_self_update(result)
                        assert decision.status_code == 503 and decision.retry_after_seconds == 86401
                        assert decision.detail == "Authentication database is busy. Please retry shortly."
                assert calls == [0.05]
                assert task.done() and native.get_idle_size() == 0
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    assert native.get_idle_size() == native.get_size()
    async with pool.acquire(timeout=0.5) as conn:
        assert await conn.fetchval("SELECT 1") == 1
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1]) == []


@pytest.mark.asyncio
async def test_pg_service_membership_order_one_touch_and_rollback(stage2_command_pg):
    pool, ids = stage2_command_pg
    # seed_accounts creates actor before target: lower actor must lock first.
    assert ids[0] < ids[1]
    subject = service(pool)
    prepared, reads, touches = [], [], []
    lock, read, touch = (
        subject._executors.lock_membership_users,
        subject._versions.read_in_transaction,
        subject._executors.execute_touch,
    )

    async def locking(conn, plan):
        result = await lock(conn, plan)
        prepared.append(conn)
        return result

    async def version(conn, user_id, *, lock_user):
        assert prepared and conn is prepared[0] and not lock_user
        reads.append(user_id)
        return await read(conn, user_id, lock_user=lock_user)

    async def touching(conn, marker, value, **kwargs):
        touches.append(value)
        return await touch(conn, marker, value, **kwargs)

    subject._executors.lock_membership_users, subject._versions.read_in_transaction = locking, version
    subject._executors.execute_touch = touching
    update = replace(
        command(
            ids,
            (
                ("preferences.ui.theme", "paper"),
                ("memberships.teams.member", {"team_id": ids[3], "action": "remove"}),
            ),
        ),
        roles=("user", "org_admin", "team_admin"),
    )
    before = await ProfileVersionGateway(pool).read(ids[1])
    result = await subject.apply(update)
    assert result.outcome is ProfileOutcome.SUCCESS and result.profile_version > before
    assert touches == [result.profile_version] and reads
    # A last-owner failure must roll back an earlier scalar in the same service.
    owner_update = replace(
        command(
            (ids[0], ids[0]),
            (
                ("preferences.ui.theme", "paper"),
                ("memberships.orgs.role", {"org_id": ids[2], "role": "member"}),
            ),
        ),
        roles=("user", "org_admin"),
    )
    failed = await service(pool).apply(owner_update)
    assert failed.outcome is ProfileOutcome.EXECUTION_FAILED and failed.applied_keys == ()
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[0]) == []


@pytest.mark.asyncio
async def test_pg_service_barrier_expected_version_conflict(stage2_command_pg):
    pool, ids = stage2_command_pg
    expected = await ProfileVersionGateway(pool).read(ids[1])
    subject = service(pool)
    barrier = asyncio.Barrier(2)
    plan = subject._planner.plan

    async def planning(*args, **kwargs):
        result = await plan(*args, **kwargs)
        await barrier.wait()
        return result

    subject._planner.plan = planning
    async with asyncio.timeout(15):
        results = await asyncio.gather(*[subject.apply(command(ids, expected_version=expected)) for _ in range(2)])
    assert sorted(result.outcome.value for result in results) == ["success", "version_conflict"]
    assert next(result for result in results if result.outcome is ProfileOutcome.VERSION_CONFLICT).applied_keys == ()
    stale = await service(pool).apply(command(ids, (("unknown", "secret"),), expected_version=expected))
    assert stale.outcome is ProfileOutcome.VERSION_CONFLICT


@pytest.mark.asyncio
async def test_pg_service_transaction_exit_failure_no_postcommit(stage2_command_pg):
    pool, ids = stage2_command_pg
    original, best = pool.transaction, AsyncMock()

    @asynccontextmanager
    async def transaction(**kwargs):
        async with original(**kwargs) as conn:
            yield conn
            raise RuntimeError("private commit boundary")

    pool.transaction = transaction
    result = await service(
        pool, effects=ProfileEffectDispatcher(handlers=((InvalidateStorageQuotaCache, best),))
    ).apply(command(ids, (("limits.storage_quota_mb", 27),)))
    assert result.outcome is ProfileOutcome.EXECUTION_FAILED and result.applied_keys == ()
    assert best.await_count == 0
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1]) == []


@pytest.mark.asyncio
async def test_pg_service_deleted_future_candidate_floor(stage2_command_pg):
    pool, ids = stage2_command_pg
    from tldw_Server_API.app.core.UserProfiles.overrides_repo import TeamProfileOverridesRepo

    future = TIME + timedelta(days=2)
    # Override owner stamps wall time; use the official strict executor floor via
    # a personal future override, then delete it alongside membership removal.
    async with pool.transaction() as conn:
        await UserProfileOverridesRepo(pool).upsert_override_on_connection(
            conn, user_id=ids[1], key="preferences.ui.theme", value="old", updated_by=ids[0], operation_time=future
        )
    await TeamProfileOverridesRepo(pool).upsert_override(
        team_id=ids[3], key="preferences.ui.theme", value="dark", updated_by=ids[0]
    )
    result = await service(pool).apply(
        replace(
            command(
                ids,
                (
                    ("memberships.teams.member", {"team_id": ids[3], "action": "remove"}),
                    ("preferences.ui.theme", None),
                ),
            ),
            roles=("user", "org_admin", "team_admin"),
        )
    )
    assert result.outcome is ProfileOutcome.SUCCESS
    assert result.profile_version == future + timedelta(microseconds=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("sequence", ["adjacent", "override-only", "retained"])
async def test_pg_service_exact_intermediate_inherited_floor(stage2_command_pg, sequence):
    """I1 regression; only the coordinator executes the official PG fixture."""
    pool, ids = stage2_command_pg
    team = await AuthnzOrgsTeamsRepo(pool).create_team(org_id=ids[2], name="unjoined-future-team")
    team_id = int(team["id"])
    future = TIME + timedelta(days=3)
    await TeamProfileOverridesRepo(pool).upsert_override(
        team_id=team_id, key="preferences.ui.theme", value="dark", updated_by=ids[0]
    )
    async with pool.transaction() as conn:
        await conn.execute("UPDATE team_config_overrides SET updated_at=$1 WHERE team_id=$2", future, team_id)
    updates = [("memberships.teams.member", {"team_id": team_id, "action": "add"})]
    if sequence == "override-only":
        updates.extend((("preferences.ui.theme", "paper"), ("preferences.ui.theme", None)))
    if sequence != "retained":
        updates.append(("memberships.teams.member", {"team_id": team_id, "action": "remove"}))
    assert await ProfileVersionGateway(pool).read(ids[1]) < TIME
    result = await service(pool).apply(replace(command(ids, tuple(updates)), roles=("user", "org_admin", "team_admin")))
    assert result.outcome is ProfileOutcome.SUCCESS
    assert result.applied_keys == tuple(key for key, _ in updates)
    assert any(
        row["team_id"] == team_id for row in await AuthnzOrgsTeamsRepo(pool).list_memberships_for_user(ids[1])
    ) == (sequence == "retained")
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1]) == []
    assert result.profile_version == future + timedelta(microseconds=1)
    assert await ProfileVersionGateway(pool).read(ids[1]) == future + timedelta(microseconds=1)
