"""Real SQLite transaction and dormant executor-registry controls."""

import sqlite3
from datetime import timedelta
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    ActorMembershipWriteContext,
    AnchorOwnership,
    MembershipAuthority,
    MembershipLockPhase,
    MembershipMutation,
    MembershipMutationKind,
    MembershipPlanningPreflight,
    MembershipScopeType,
    MembershipWriter,
    MembershipWriterContractError,
    OrganizationOwnerPreflight,
    TeamParentOrganization,
)
from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.exceptions import RollbackSignal
from tldw_Server_API.app.core.UserProfiles.overrides_repo import TeamProfileOverridesRepo, UserProfileOverridesRepo
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import (
    ExecutionContext,
    LockoutConfiguration,
    PlanAccepted,
    ProfileUpdateCommand,
    TouchUserVersionMutation,
    UserFieldMutation,
)
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileErrorCode, ProfileFailureCode
from tldw_Server_API.app.core.UserProfiles.pipeline.executor import (
    MutationExecutorRegistry,
    ProfileExecutionError,
    RegistryConfigurationError,
)
from tldw_Server_API.app.core.UserProfiles.pipeline.planner import ProfileUpdatePlanner
from tldw_Server_API.app.core.UserProfiles.user_profile_catalog import load_user_profile_catalog
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway
from tldw_Server_API.tests.UserProfile import _stage2_executor_helpers as helpers

TIME = helpers.TIME
stage2_storage = helpers.stage2_storage


async def make_plan(pool, ids, updates):
    actor, target, _, _ = ids
    return await ProfileUpdatePlanner(
        catalog=load_user_profile_catalog().entries,
        memberships=AuthnzOrgsTeamsRepo(pool),
    ).plan(
        ProfileUpdateCommand(
            actor_user_id=actor, target_user_id=target, roles=("user", "org_admin", "team_admin"), updates=updates
        ),
        operation_time=TIME,
        lockout=LockoutConfiguration(lockout_threshold=8, lockout_duration_minutes=19),
    )


def test_registry_duplicate_and_missing_handlers_fail_before_connection_access():
    handler = AsyncMock()
    with pytest.raises(RegistryConfigurationError):
        MutationExecutorRegistry(handlers=((UserFieldMutation, handler), (UserFieldMutation, handler)))
    registry = MutationExecutorRegistry(handlers=())

    plan = PlanAccepted(
        context=ExecutionContext(actor_user_id=1, target_user_id=2),
        accepted_keys=("identity.email",),
        mutations=(
            UserFieldMutation(key="identity.email", ordinal=0, column="email", value="a@example.com"),
            TouchUserVersionMutation(),
        ),
    )
    with pytest.raises(RegistryConfigurationError):
        registry.validate_plan(plan)
    with pytest.raises(RegistryConfigurationError):
        registry.validate_plan(object())


@pytest.mark.asyncio
async def test_touch_uses_required_explicit_target_and_exact_value():
    versions = AsyncMock()
    registry = MutationExecutorRegistry(handlers=(), versions=versions)
    conn = object()
    await registry.execute_touch(conn, TouchUserVersionMutation(), TIME, user_id=9)
    versions.touch.assert_awaited_once_with(conn, 9, TIME)
    for user_id in (0, -1, True):
        with pytest.raises(RegistryConfigurationError):
            await registry.execute_touch(conn, TouchUserVersionMutation(), TIME, user_id=user_id)
    with pytest.raises(RegistryConfigurationError):
        await registry.execute_touch(conn, object(), TIME, user_id=9)
    with pytest.raises(RegistryConfigurationError):
        await registry.execute_touch(conn, TouchUserVersionMutation(), TIME.replace(tzinfo=None), user_id=9)


@pytest.mark.asyncio
async def test_mixed_order_duplicates_floors_and_exactly_one_late_touch(stage2_storage, monkeypatch):
    pool, ids = stage2_storage
    _, target, org_id, team_id = ids
    versions = ProfileVersionGateway(pool)
    future = TIME + timedelta(days=1)
    async with pool.transaction() as conn:
        await UserProfileOverridesRepo(pool).upsert_override_on_connection(
            conn,
            user_id=target,
            key="preferences.ui.theme",
            value="old",
            updated_by=ids[0],
            operation_time=future,
        )
    updates = (
        ("memberships.teams.member", {"team_id": team_id, "action": "remove"}),
        ("identity.email", "changed@example.com"),
        ("memberships.orgs.role", {"org_id": org_id, "role": "admin"}),
        ("preferences.ui.theme", None),
        ("memberships.teams.member", {"team_id": team_id, "action": "add", "role": "lead"}),
        ("memberships.teams.role", {"team_id": team_id, "role": "member"}),
    )
    plan = await make_plan(pool, ids, updates)
    registry = MutationExecutorRegistry.for_pool(pool)
    events = []
    original_member = registry._memberships._apply_mutation
    original_up = VersionedUserWriteGateway.execute_update
    original_del = UserProfileOverridesRepo.delete_override_on_connection

    async def member(*args):
        events.append("member")
        return await original_member(*args)

    async def user(self, *args, **kwargs):
        events.append("user")
        return await original_up(self, *args, **kwargs)

    async def delete(self, *args, **kwargs):
        events.append("delete")
        return await original_del(self, *args, **kwargs)

    monkeypatch.setattr(registry._memberships, "_apply_mutation", member)
    monkeypatch.setattr(VersionedUserWriteGateway, "execute_update", user)
    monkeypatch.setattr(UserProfileOverridesRepo, "delete_override_on_connection", delete)
    async with pool.transaction() as conn:
        cursor = await conn.execute("SELECT profile_version FROM users WHERE id = ?", (target,))
        before_anchor = (await cursor.fetchone())[0]
        prepared = await registry.prepare_memberships(conn, plan, operation_time=TIME)
        state = await registry.execute_non_touch(conn, plan, operation_time=TIME, memberships=prepared)
        assert events == ["member", "user", "member", "delete", "member", "member"]
        assert state.affected_user_ids == (target,)
        assert state.floor_for(target) == future
        # No executor or staged membership operation owns the profile anchor.
        cursor = await conn.execute("SELECT profile_version FROM users WHERE id = ?", (target,))
        anchor = (await cursor.fetchone())[0]
        assert anchor == before_anchor
        await registry.execute_touch(conn, plan.mutations[-1], future + timedelta(microseconds=1), user_id=target)
    assert await versions.read(target) == future + timedelta(microseconds=1)


@pytest.mark.asyncio
async def test_authority_revocation_rejected_before_any_mixed_mutation(stage2_storage):
    pool, ids = stage2_storage
    actor, target, org_id, _ = ids
    plan = await make_plan(pool, ids, (("preferences.ui.theme", "paper"), ("memberships.orgs.role", "admin")))
    repo = AuthnzOrgsTeamsRepo(pool)
    # A valid direct owner mutation revokes authority; no raw membership SQL.
    context = ActorMembershipWriteContext(actor_user_id=actor, required_authority=MembershipAuthority.SCOPED_MEMBERSHIP)
    await repo.update_org_member_role(org_id=org_id, user_id=target, role="owner", context=context)
    await repo.update_org_member_role(org_id=org_id, user_id=actor, role="member", context=context)
    registry = MutationExecutorRegistry.for_pool(pool)
    with pytest.raises(RollbackSignal):
        async with pool.transaction() as conn:
            with pytest.raises(ProfileExecutionError) as caught:
                await registry.prepare_memberships(conn, plan, operation_time=TIME)
            raise RollbackSignal()
    assert caught.value.rejection.code is ProfileErrorCode.FORBIDDEN_SCOPE
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(target) == []


@pytest.mark.asyncio
async def test_unique_email_and_unknown_storage_failure_are_sanitized_and_rollback(stage2_storage):
    pool, ids = stage2_storage
    actor, target, _, _ = ids
    row = await pool.fetchone("SELECT email FROM users WHERE id = ?", (actor,))
    plan = await make_plan(pool, ids, (("preferences.ui.theme", "paper"), ("identity.email", row["email"])))
    registry = MutationExecutorRegistry.for_pool(pool)
    with pytest.raises(RollbackSignal):
        async with pool.transaction() as conn:
            with pytest.raises(ProfileExecutionError) as caught:
                await registry.execute_non_touch(conn, plan, operation_time=TIME, memberships=None)
            raise RollbackSignal()
    assert caught.value.rejection.ordinal == 1
    assert caught.value.rejection.code is ProfileErrorCode.INVALID_EMAIL
    assert row["email"] not in str(caught.value)
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(target) == []
    broken = AsyncMock()
    broken.side_effect = RuntimeError("private database detail")
    registry = MutationExecutorRegistry.for_pool(pool)
    registry._overrides.upsert_override_on_connection = broken
    with pytest.raises(RollbackSignal):
        async with pool.transaction() as conn:
            with pytest.raises(ProfileExecutionError) as caught:
                await registry.execute_non_touch(conn, plan, operation_time=TIME, memberships=None)
            raise RollbackSignal()
    assert caught.value.failure_code is ProfileFailureCode.EXECUTION_FAILED
    assert "private" not in str(caught.value)


@pytest.mark.asyncio
async def test_membership_preparation_required_before_execution(stage2_storage):
    pool, ids = stage2_storage
    plan = await make_plan(pool, ids, (("memberships.orgs.role", "admin"),))
    registry = MutationExecutorRegistry.for_pool(pool)
    async with pool.transaction() as conn:
        with pytest.raises(RegistryConfigurationError):
            await registry.execute_non_touch(conn, plan, operation_time=TIME, memberships=None)


@pytest.mark.asyncio
async def test_staged_writer_enforces_writer_connection_order_and_finalization(stage2_storage):
    pool, ids = stage2_storage
    actor, target, org_id, _ = ids
    writer = MembershipWriter(pool)
    mutation = MembershipMutation(
        scope_type=MembershipScopeType.ORGANIZATION,
        scope_id=org_id,
        user_id=target,
        kind=MembershipMutationKind.UPDATE_ROLE,
        role="admin",
    )
    async with pool.transaction() as conn:
        prepared = await writer.prepare_membership_mutations(
            conn=conn,
            context=ActorMembershipWriteContext(
                actor_user_id=actor, required_authority=MembershipAuthority.SCOPED_MEMBERSHIP
            ),
            mutations=(mutation, mutation),
            anchor_ownership=AnchorOwnership.CALLER_OWNS_ANCHOR,
            operation_time=TIME,
        )
        assert "scope_id" not in repr(prepared)
        for wrong_writer, wrong_conn, ordinal in (
            (writer, object(), 0),
            (MembershipWriter(pool), conn, 0),
            (writer, conn, 1),
        ):
            with pytest.raises(MembershipWriterContractError):
                await wrong_writer.execute_prepared_membership_mutation(
                    conn=wrong_conn,
                    preparation=prepared,
                    ordinal=ordinal,
                )
        with pytest.raises(MembershipWriterContractError):
            await writer.finalize_membership_mutations(conn=conn, preparation=prepared)
        for ordinal in (0, 1):
            await writer.execute_prepared_membership_mutation(conn=conn, preparation=prepared, ordinal=ordinal)
        result = await writer.finalize_membership_mutations(conn=conn, preparation=prepared)
        assert [r.changed for r in result.mutation_results] == [True, False]
        with pytest.raises(MembershipWriterContractError):
            await writer.finalize_membership_mutations(conn=conn, preparation=prepared)
        with pytest.raises(MembershipWriterContractError):
            await writer.execute_prepared_membership_mutation(conn=conn, preparation=prepared, ordinal=0)


@pytest.mark.asyncio
async def test_preparation_executes_complete_sorted_user_locks_first(monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.AuthNZ import membership_writer as module

    writer = MembershipWriter(SimpleNamespace(pool=object()))
    events = []
    conn = AsyncMock()
    conn.fetchrow.side_effect = lambda sql, *params: events.append((sql, params))
    conn.fetch.side_effect = lambda sql, *params: events.append((sql, params))
    preflight = MembershipPlanningPreflight(
        team_parents=(TeamParentOrganization(team_id=4, organization_id=3),),
        organization_owners=(OrganizationOwnerPreflight(organization_id=3, owner_user_ids=(11,)),),
    )
    monkeypatch.setattr(writer, "_read_preflight", AsyncMock(return_value=preflight))
    monkeypatch.setattr(writer, "_read_locked_scopes", AsyncMock(return_value={"teams": {4: {"org_id": 3}}}))
    monkeypatch.setattr(writer, "_authorize_context", AsyncMock())
    monkeypatch.setattr(writer, "_require_targets_exist", AsyncMock())
    monkeypatch.setattr(writer, "_team_add_parent_preconditions", AsyncMock(return_value=set()))
    monkeypatch.setattr(module.VersionedUserWriteGateway, "capture_floor", AsyncMock(return_value=TIME))
    mutations = (
        MembershipMutation(
            scope_type=MembershipScopeType.TEAM,
            scope_id=4,
            user_id=9,
            kind=MembershipMutationKind.UPDATE_ROLE,
            role="member",
        ),
        MembershipMutation(
            scope_type=MembershipScopeType.ORGANIZATION,
            scope_id=3,
            user_id=2,
            kind=MembershipMutationKind.UPDATE_ROLE,
            role="member",
        ),
    )
    prepared = await writer.prepare_membership_mutations(
        conn=conn,
        context=ActorMembershipWriteContext(actor_user_id=11, required_authority=MembershipAuthority.SCOPED_MEMBERSHIP),
        mutations=mutations,
        anchor_ownership=AnchorOwnership.CALLER_OWNS_ANCHOR,
        operation_time=TIME,
    )
    expected = module.plan_membership_lock_statements(prepared.plan, backend=module.MembershipLockBackend.POSTGRESQL)
    assert events == [(item.sql, item.parameters) for item in expected]
    assert [params for sql, params in events[:3]] == [(2,), (9,), (11,)]
    assert [item.phase for item in expected[:3]] == [MembershipLockPhase.USER_ROWS] * 3
    assert prepared.results == []


@pytest.mark.asyncio
@pytest.mark.parametrize("actor,target", [(2, 9), (9, 2), (2, 2)])
async def test_profile_user_lock_stage_is_sorted_before_any_scope_discovery(actor, target):
    from types import SimpleNamespace

    writer = MembershipWriter(SimpleNamespace(pool=object()))
    conn = AsyncMock()
    mutation = MembershipMutation(
        scope_type=MembershipScopeType.TEAM,
        scope_id=4,
        user_id=target,
        kind=MembershipMutationKind.UPDATE_ROLE,
        role="admin",
    )
    await writer._lock_mutation_users(
        conn=conn,
        context=ActorMembershipWriteContext(
            actor_user_id=actor, required_authority=MembershipAuthority.SCOPED_MEMBERSHIP
        ),
        mutations=(mutation,),
    )
    assert [call.args for call in conn.fetchrow.await_args_list] == [
        ("SELECT id FROM public.users WHERE id = $1 FOR UPDATE", user_id) for user_id in sorted({actor, target})
    ]
    conn.fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_profile_user_lock_error_is_not_deferred_or_replaced_by_version_check():
    from types import SimpleNamespace

    writer = MembershipWriter(SimpleNamespace(pool=object()))
    error = RuntimeError("native lock failure")
    conn = AsyncMock()
    conn.fetchrow.side_effect = error
    mutation = MembershipMutation(
        scope_type=MembershipScopeType.TEAM,
        scope_id=4,
        user_id=9,
        kind=MembershipMutationKind.UPDATE_ROLE,
        role="admin",
    )
    with pytest.raises(RuntimeError) as caught:
        await writer._lock_mutation_users(
            conn=conn,
            context=ActorMembershipWriteContext(
                actor_user_id=2, required_authority=MembershipAuthority.SCOPED_MEMBERSHIP
            ),
            mutations=(mutation,),
        )
    assert caught.value is error and conn.fetchrow.await_count == 1


@pytest.mark.asyncio
async def test_strict_overrides_never_fallback_on_falsey_connection():
    from types import SimpleNamespace

    class FalseyConnection:
        execute = AsyncMock()

        def __bool__(self):
            return False

    conn = FalseyConnection()
    repo = UserProfileOverridesRepo(SimpleNamespace(pool=None))
    await repo.upsert_override_on_connection(
        conn, user_id=9, key="preferences.ui.theme", value="paper", updated_by=2, operation_time=TIME
    )
    assert conn.execute.await_args.args[1][3:5] == (TIME.isoformat(), TIME.isoformat())
    await repo.delete_override_on_connection(conn, user_id=9, key="preferences.ui.theme")
    assert conn.execute.await_count == 2
    with pytest.raises(ValueError):
        await repo.delete_override_on_connection(None, user_id=9, key="preferences.ui.theme")


@pytest.mark.asyncio
async def test_changed_operation_time_or_plan_cannot_consume_preparation(stage2_storage):
    pool, ids = stage2_storage
    plan = await make_plan(pool, ids, (("memberships.orgs.role", "admin"),))
    registry = MutationExecutorRegistry.for_pool(pool)
    async with pool.transaction() as conn:
        prepared = await registry.prepare_memberships(conn, plan, operation_time=TIME)
        with pytest.raises(RegistryConfigurationError):
            await registry.execute_non_touch(
                conn, plan, operation_time=TIME + timedelta(microseconds=1), memberships=prepared
            )


@pytest.mark.asyncio
async def test_last_owner_failure_is_typed_and_rolls_back_mixed_scalar(stage2_storage):
    pool, ids = stage2_storage
    # The owner can act on itself, but cannot demote the last owner.
    own_ids = (ids[0], ids[0], ids[2], ids[3])
    plan = await make_plan(pool, own_ids, (("preferences.ui.theme", "paper"), ("memberships.orgs.role", "member")))
    registry = MutationExecutorRegistry.for_pool(pool)
    with pytest.raises(RollbackSignal):
        async with pool.transaction() as conn:
            prepared = await registry.prepare_memberships(conn, plan, operation_time=TIME)
            with pytest.raises(ProfileExecutionError) as caught:
                await registry.execute_non_touch(conn, plan, operation_time=TIME, memberships=prepared)
            raise RollbackSignal()
    assert caught.value.rejection.code is ProfileErrorCode.OWNER_REQUIRED
    assert caught.value.failure_code is ProfileFailureCode.INVALID
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[0]) == []


@pytest.mark.asyncio
async def test_missing_scope_reports_its_key_and_ordinal_before_mixed_writes(stage2_storage):
    pool, ids = stage2_storage
    plan = await make_plan(
        pool,
        ids,
        (
            ("preferences.ui.theme", "paper"),
            ("memberships.orgs.role", "admin"),
            ("memberships.teams.role", {"team_id": ids[3], "role": "lead"}),
        ),
    )
    # A planned team disappears through the official guarded scope-deletion writer.
    await AuthnzOrgsTeamsRepo(pool).delete_team_with_provider_secrets(
        team_id=ids[3],
        context=ActorMembershipWriteContext(
            actor_user_id=ids[0], required_authority=MembershipAuthority.SCOPED_MEMBERSHIP
        ),
    )
    with pytest.raises(RollbackSignal):
        async with pool.transaction() as conn:
            with pytest.raises(ProfileExecutionError) as caught:
                await MutationExecutorRegistry.for_pool(pool).prepare_memberships(conn, plan, operation_time=TIME)
            raise RollbackSignal()
    assert caught.value.rejection.code is ProfileErrorCode.TEAM_NOT_FOUND
    assert caught.value.rejection.ordinal == 2
    assert caught.value.rejection.key == "memberships.teams.role"
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1]) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("column,value", [("role", "member"), ("is_active", False), ("is_verified", True)])
async def test_whitelisted_fields_use_caller_owned_anchor(stage2_storage, column, value):
    pool, ids = stage2_storage
    plan = PlanAccepted(
        context=ExecutionContext(actor_user_id=ids[0], target_user_id=ids[1]),
        accepted_keys=("identity." + column,),
        mutations=(
            UserFieldMutation(key="identity." + column, ordinal=0, column=column, value=value),
            TouchUserVersionMutation(),
        ),
    )
    registry = MutationExecutorRegistry.for_pool(pool)
    before = await pool.fetchone("SELECT profile_version FROM users WHERE id = ?", (ids[1],))
    async with pool.transaction() as conn:
        await registry.execute_non_touch(conn, plan, operation_time=TIME, memberships=None)
    after = await pool.fetchone(
        "SELECT role, is_active, is_verified, profile_version FROM users WHERE id = ?", (ids[1],)
    )
    assert after[column] == value
    assert before["profile_version"] == after["profile_version"]


@pytest.mark.asyncio
async def test_execution_never_acquires_another_connection_ensures_or_calls_limiter(stage2_storage, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import rate_limiter
    from tldw_Server_API.app.core.AuthNZ.repos.rate_limits_repo import AuthnzRateLimitsRepo

    pool, ids = stage2_storage
    plan = await make_plan(pool, ids, (("preferences.ui.theme", "paper"), ("memberships.orgs.role", "admin")))
    registry = MutationExecutorRegistry.for_pool(pool)

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected pool/schema/limiter call in supplied-connection execution")

    async with pool.transaction() as conn:
        with monkeypatch.context() as patch:
            patch.setattr(pool, "acquire", forbidden)
            patch.setattr(pool, "transaction", forbidden)
            patch.setattr(UserProfileOverridesRepo, "ensure_tables", forbidden)
            patch.setattr(AuthnzRateLimitsRepo, "ensure_schema", forbidden)
            patch.setattr(rate_limiter, "get_rate_limiter", forbidden)
            prepared = await registry.prepare_memberships(conn, plan, operation_time=TIME)
            await registry.execute_non_touch(conn, plan, operation_time=TIME, memberships=prepared)


@pytest.mark.asyncio
async def test_removed_membership_target_rechecked_before_mixed_dml(stage2_storage):
    pool, ids = stage2_storage
    plan = await make_plan(
        pool,
        ids,
        (
            ("preferences.ui.theme", "paper"),
            ("memberships.teams.member", {"team_id": ids[3], "action": "remove"}),
        ),
    )
    await AuthnzOrgsTeamsRepo(pool).remove_team_member(
        team_id=ids[3],
        user_id=ids[1],
        context=ActorMembershipWriteContext(
            actor_user_id=ids[0], required_authority=MembershipAuthority.SCOPED_MEMBERSHIP
        ),
    )
    with pytest.raises(RollbackSignal):
        async with pool.transaction() as conn:
            with pytest.raises(ProfileExecutionError) as caught:
                await MutationExecutorRegistry.for_pool(pool).prepare_memberships(conn, plan, operation_time=TIME)
            raise RollbackSignal()
    assert caught.value.rejection.code is ProfileErrorCode.MEMBERSHIP_NOT_FOUND
    assert caught.value.rejection.ordinal == 1
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(ids[1]) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("sequence", ["adjacent", "override-only", "retained"])
async def test_membership_ordinals_retain_exact_intermediate_inherited_floor(stage2_storage, sequence):
    pool, ids = stage2_storage
    team = await AuthnzOrgsTeamsRepo(pool).create_team(org_id=ids[2], name="unjoined-team")
    team_id = int(team["id"])
    future = TIME + timedelta(days=3)
    await TeamProfileOverridesRepo(pool).upsert_override(
        team_id=team_id, key="preferences.ui.theme", value="dark", updated_by=ids[0]
    )
    with sqlite3.connect(pool._sqlite_fs_path) as conn:
        conn.execute("UPDATE team_config_overrides SET updated_at=? WHERE team_id=?", (future.isoformat(), team_id))
    updates = [("memberships.teams.member", {"team_id": team_id, "action": "add"})]
    if sequence == "override-only":
        updates.extend((("preferences.ui.theme", "paper"), ("preferences.ui.theme", None)))
    if sequence != "retained":
        updates.append(("memberships.teams.member", {"team_id": team_id, "action": "remove"}))
    plan = await make_plan(pool, ids, tuple(updates))
    registry = MutationExecutorRegistry.for_pool(pool)
    before = await pool.fetchone("SELECT profile_version FROM users WHERE id = ?", (ids[1],))
    assert await ProfileVersionGateway(pool).read(ids[1]) < TIME
    async with pool.transaction() as conn:
        prepared = await registry.prepare_memberships(conn, plan, operation_time=TIME)
        state = await registry.execute_non_touch(conn, plan, operation_time=TIME, memberships=prepared)
    assert state.affected_user_ids == (ids[1],)
    assert await pool.fetchone("SELECT profile_version FROM users WHERE id = ?", (ids[1],)) == before
    assert any(
        row["team_id"] == team_id for row in await AuthnzOrgsTeamsRepo(pool).list_memberships_for_user(ids[1])
    ) == (sequence == "retained")
    assert state.floor_for(ids[1]) == future
