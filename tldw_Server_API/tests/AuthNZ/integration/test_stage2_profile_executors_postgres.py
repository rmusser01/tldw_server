"""Coordinator-only controls using the official isolated PostgreSQL fixture.

Do not run until the coordinator assigns a dedicated official TEST_DATABASE_URL
and serializes this module with other PostgreSQL suites. No ad hoc schemas.
"""

import os
from datetime import timedelta

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    ActorMembershipWriteContext,
    MembershipAuthority,
)
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.exceptions import RollbackSignal
from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import LockoutConfiguration, ProfileUpdateCommand
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileErrorCode
from tldw_Server_API.app.core.UserProfiles.pipeline.executor import MutationExecutorRegistry, ProfileExecutionError
from tldw_Server_API.app.core.UserProfiles.pipeline.planner import ProfileUpdatePlanner
from tldw_Server_API.app.core.UserProfiles.user_profile_catalog import load_user_profile_catalog
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway
from tldw_Server_API.tests.UserProfile._stage2_executor_helpers import TIME, seed_accounts

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


@pytest_asyncio.fixture
async def stage2_pg_accounts(isolated_test_environment):
    """Use only the database provisioned by the official fixture, never fixed tldw_test."""
    pool = DatabasePool(Settings(DATABASE_URL=os.environ["TEST_DATABASE_URL"]))
    await pool.initialize()
    try:
        yield pool, await seed_accounts(pool)
    finally:
        await pool.close()


async def _plan(pool, ids, updates):
    return await ProfileUpdatePlanner(
        catalog=load_user_profile_catalog().entries, memberships=AuthnzOrgsTeamsRepo(pool)
    ).plan(
        ProfileUpdateCommand(
            actor_user_id=ids[0],
            target_user_id=ids[1],
            updates=updates,
            roles=("user", "org_admin", "team_admin", "platform_admin"),
        ),
        operation_time=TIME,
        lockout=LockoutConfiguration(lockout_threshold=8, lockout_duration_minutes=19),
    )


@pytest.mark.asyncio
async def test_pg_exact_lock_set_repeat_unlock_and_rollback(stage2_pg_accounts):
    pool, ids = stage2_pg_accounts
    registry = MutationExecutorRegistry.for_pool(pool)
    plan = await _plan(pool, ids, (("identity.is_locked", True),))
    for _ in range(2):
        async with pool.transaction() as conn:
            await registry.execute_non_touch(conn, plan, operation_time=TIME, memberships=None)
    rows = await pool.fetchall("SELECT attempt_count, window_start FROM public.failed_attempts")
    assert [(row["attempt_count"], row["window_start"]) for row in rows] == [(8, TIME)]
    assert await pool.fetchval("SELECT locked_until FROM public.account_lockouts") == TIME + timedelta(minutes=19)
    unlock = await _plan(pool, ids, (("identity.is_locked", False),))
    with pytest.raises(RollbackSignal):
        async with pool.transaction() as conn:
            await registry.execute_non_touch(conn, unlock, operation_time=TIME, memberships=None)
            raise RollbackSignal()
    assert await pool.fetchval("SELECT COUNT(*) FROM public.account_lockouts") == 1
    async with pool.transaction() as conn:
        await registry.execute_non_touch(conn, unlock, operation_time=TIME, memberships=None)
    assert await pool.fetchval("SELECT COUNT(*) FROM public.failed_attempts") == 0
    assert await pool.fetchval("SELECT COUNT(*) FROM public.account_lockouts") == 0


@pytest.mark.asyncio
async def test_pg_mixed_duplicates_removed_floor_and_exact_late_touch(stage2_pg_accounts):
    pool, ids = stage2_pg_accounts
    actor, target, org_id, team_id = ids
    # Scoped membership authority, not an invented platform-admin claim.
    command = ProfileUpdateCommand(
        actor_user_id=actor,
        target_user_id=target,
        roles=("user", "org_admin", "team_admin"),
        updates=(
            ("memberships.teams.member", {"team_id": team_id, "action": "remove"}),
            ("identity.email", "stage2-changed@example.com"),
            ("preferences.ui.theme", None),
            ("memberships.orgs.role", {"org_id": org_id, "role": "admin"}),
            ("memberships.teams.member", {"team_id": team_id, "action": "add", "role": "lead"}),
        ),
    )
    future = TIME + timedelta(days=1)
    async with pool.transaction() as conn:
        await UserProfileOverridesRepo(pool).upsert_override_on_connection(
            conn, user_id=target, key="preferences.ui.theme", value="old", updated_by=actor, operation_time=future
        )
    plan = await ProfileUpdatePlanner(
        catalog=load_user_profile_catalog().entries, memberships=AuthnzOrgsTeamsRepo(pool)
    ).plan(command, operation_time=TIME, lockout=LockoutConfiguration(lockout_threshold=8, lockout_duration_minutes=19))
    registry = MutationExecutorRegistry.for_pool(pool)
    before = await pool.fetchval("SELECT profile_version FROM public.users WHERE id = $1", target)
    async with pool.transaction() as conn:
        prepared = await registry.prepare_memberships(conn, plan, operation_time=TIME)
        state = await registry.execute_non_touch(conn, plan, operation_time=TIME, memberships=prepared)
        assert state.floor_for(target) == future
        assert await conn.fetchval("SELECT profile_version FROM public.users WHERE id = $1", target) == before
        await registry.execute_touch(conn, plan.mutations[-1], future + timedelta(microseconds=1), user_id=target)
    assert await ProfileVersionGateway(pool).read(target) == future + timedelta(microseconds=1)
    assert (
        await pool.fetchval("SELECT role FROM public.team_members WHERE team_id = $1 AND user_id = $2", team_id, target)
        == "lead"
    )


@pytest.mark.asyncio
async def test_pg_authority_rechecked_before_any_mixed_write(stage2_pg_accounts):
    pool, ids = stage2_pg_accounts
    actor, target, org_id, _ = ids
    command = ProfileUpdateCommand(
        actor_user_id=actor,
        target_user_id=target,
        roles=("user", "org_admin"),
        updates=(("preferences.ui.theme", "paper"), ("memberships.orgs.role", "admin")),
    )
    plan = await ProfileUpdatePlanner(
        catalog=load_user_profile_catalog().entries, memberships=AuthnzOrgsTeamsRepo(pool)
    ).plan(command, operation_time=TIME, lockout=LockoutConfiguration(lockout_threshold=8, lockout_duration_minutes=19))
    context = ActorMembershipWriteContext(actor_user_id=actor, required_authority=MembershipAuthority.SCOPED_MEMBERSHIP)
    repo = AuthnzOrgsTeamsRepo(pool)
    await repo.update_org_member_role(org_id=org_id, user_id=target, role="owner", context=context)
    await repo.update_org_member_role(org_id=org_id, user_id=actor, role="member", context=context)
    with pytest.raises(RollbackSignal):
        async with pool.transaction() as conn:
            with pytest.raises(ProfileExecutionError) as caught:
                await MutationExecutorRegistry.for_pool(pool).prepare_memberships(conn, plan, operation_time=TIME)
            raise RollbackSignal()
    assert caught.value.rejection.code is ProfileErrorCode.FORBIDDEN_SCOPE
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(target) == []
