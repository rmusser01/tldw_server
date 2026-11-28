"""Independent planning controls; no active facade or storage writes."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.UserProfiles.pipeline import update_policy
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import (
    AccountLockStateMutation,
    InvalidateStorageQuotaCache,
    LockoutConfiguration,
    OrgRoleMutation,
    OverrideDeleteMutation,
    OverrideUpsertMutation,
    PlanAccepted,
    PlanRejected,
    ProfileUpdateCommand,
    TeamMembershipMutation,
    TeamRoleMutation,
    TouchUserVersionMutation,
    UserFieldMutation,
)
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileErrorCode
from tldw_Server_API.app.core.UserProfiles.pipeline.planner import ProfilePlanningError, ProfileUpdatePlanner
from tldw_Server_API.app.core.UserProfiles.user_profile_catalog import load_user_profile_catalog

TIME = datetime(2026, 8, 8, 1, 2, 3, 456789, tzinfo=timezone.utc)
LOCKOUT = LockoutConfiguration(lockout_threshold=7, lockout_duration_minutes=13)


@pytest.fixture(autouse=True)
def _isolate_user_profile_authnz_db():
    """Pure planner controls must not bootstrap the parent DB fixture."""
    yield


def command(updates, **kwargs):
    return ProfileUpdateCommand(
        actor_user_id=2,
        target_user_id=9,
        updates=updates,
        roles=("user", "org_admin", "team_admin", "platform_admin"),
        **kwargs,
    )


def reader():
    gateway = AsyncMock()
    gateway.list_org_memberships_for_user.return_value = [{"org_id": 3, "role": "member"}]
    gateway.list_memberships_for_user.return_value = [{"team_id": 4, "org_id": 3, "role": "member"}]
    gateway.get_team_parent_organization_id.return_value = 3
    return gateway


async def plan(updates, *, memberships=None, **kwargs):
    return await ProfileUpdatePlanner(
        catalog=load_user_profile_catalog().entries,
        memberships=memberships if memberships is not None else reader(),
    ).plan(command(updates, **kwargs), operation_time=TIME, lockout=LOCKOUT)


@pytest.mark.asyncio
async def test_scalar_plans_are_isolated_ordered_and_mutation_coupled():
    gateway = reader()
    result = await plan(
        (
            ("identity.email", "SomeOne@EXAMPLE.com"),
            ("limits.evaluations_per_day", 17),
            ("preferences.ui.theme", "paper"),
            ("limits.evaluations_per_day", None),
            ("identity.is_locked", True),
        ),
        memberships=gateway,
    )
    assert isinstance(result, PlanAccepted)
    assert [type(m) for m in result.mutations] == [
        UserFieldMutation,
        OverrideUpsertMutation,
        OverrideUpsertMutation,
        OverrideDeleteMutation,
        AccountLockStateMutation,
        TouchUserVersionMutation,
    ]
    assert result.mutations[0].value == "someone@example.com"
    assert result.mutations[-2].failed_attempts == 7
    assert result.mutations[-2].locked_until == TIME + timedelta(minutes=13)
    assert result.effects == (InvalidateStorageQuotaCache(user_id=9),)
    assert gateway.mock_calls == []


@pytest.mark.asyncio
async def test_validate_normalize_and_parse_only_once(monkeypatch):
    counts = {
        "validate_update": 0,
        "normalize_email": 0,
        "parse_scoped_role_payload": 0,
        "parse_team_membership_payload": 0,
    }
    for name in counts:
        original = getattr(update_policy, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            counts[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(update_policy, name, counted)
    result = await plan(
        (
            ("identity.email", "A@EXAMPLE.com"),
            ("memberships.orgs.role", {"org_id": 3, "role": "admin"}),
            ("memberships.teams.role", "lead"),
            ("memberships.teams.member", {"team_id": 4, "action": "add"}),
        )
    )
    assert isinstance(result, PlanAccepted)
    assert counts == {
        "validate_update": 4,
        "normalize_email": 1,
        "parse_scoped_role_payload": 2,
        "parse_team_membership_payload": 1,
    }


@pytest.mark.asyncio
async def test_membership_variants_preserve_duplicate_ordinals_and_minimum_snapshot():
    result = await plan(
        (
            ("memberships.orgs.role", "admin"),
            ("memberships.teams.role", {"team_id": 4, "role": "lead"}),
            ("memberships.teams.member", {"team_id": 4, "action": "remove"}),
            ("memberships.teams.member", {"team_id": 4, "action": "add", "role": "member"}),
        )
    )
    assert [type(m) for m in result.mutations] == [
        OrgRoleMutation,
        TeamRoleMutation,
        TeamMembershipMutation,
        TeamMembershipMutation,
        TouchUserVersionMutation,
    ]
    assert [m.ordinal for m in result.mutations[:-1]] == [0, 1, 2, 3]
    assert result.context.membership_snapshot.target_org_roles == {3: "member"}
    assert result.context.membership_snapshot.actor_org_roles == {}


@pytest.mark.asyncio
async def test_invalid_and_unknown_memberships_do_not_load_context():
    gateway = reader()
    result = await plan(
        (
            ("memberships.unknown", "owner"),
            ("memberships.orgs.role", {"org_id": "bad", "role": "admin"}),
            ("memberships.teams.member", {"team_id": 4, "action": "bad"}),
        ),
        memberships=gateway,
    )
    assert isinstance(result, PlanRejected)
    assert [r.code for r in result.rejections] == [
        ProfileErrorCode.UNKNOWN_KEY,
        ProfileErrorCode.INVALID_ORG_ID,
        ProfileErrorCode.INVALID_TEAM_ACTION,
    ]
    assert gateway.mock_calls == []


@pytest.mark.asyncio
async def test_read_failure_is_sanitized_not_empty_authorization():
    gateway = reader()
    gateway.list_org_memberships_for_user.side_effect = RuntimeError("secret backend text")
    with pytest.raises(ProfilePlanningError) as caught:
        await plan((("memberships.orgs.role", "admin"),), memberships=gateway)
    assert "secret" not in str(caught.value)
    assert "secret" not in repr(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope_id", [0, -1])
@pytest.mark.parametrize("key", ["memberships.orgs.role", "memberships.teams.role", "memberships.teams.member"])
async def test_nonpositive_legacy_ids_are_diagnostics_not_constructor_crashes(scope_id, key):
    payload = {"org_id": scope_id, "team_id": scope_id, "role": "member", "action": "add"}
    result = await plan(((key, payload),))
    assert isinstance(result, PlanRejected)
    assert result.rejections[0].code in {ProfileErrorCode.MEMBERSHIP_NOT_FOUND, ProfileErrorCode.TEAM_NOT_FOUND}


@pytest.mark.asyncio
async def test_rejection_is_all_or_nothing_and_diagnostics_keep_request_order():
    result = await plan(
        (
            ("preferences.ui.theme", "paper"),
            ("identity.email", "bad"),
            ("no-such-key", 1),
            ("identity.is_verified", "yes"),
        )
    )
    assert isinstance(result, PlanRejected)
    assert result.accepted_keys == ("preferences.ui.theme",)
    assert [(r.ordinal, r.code) for r in result.rejections] == [
        (1, ProfileErrorCode.INVALID_EMAIL),
        (2, ProfileErrorCode.UNKNOWN_KEY),
        (3, ProfileErrorCode.TYPE_MISMATCH),
    ]
    assert not hasattr(result, "mutations")


@pytest.mark.asyncio
async def test_empty_and_unlock_plans():
    empty = await plan(())
    assert empty.mutations == empty.effects == ()
    unlock = await plan((("identity.is_locked", False),))
    assert unlock.mutations[0] == AccountLockStateMutation(
        key="identity.is_locked",
        ordinal=0,
        locked=False,
        failed_attempts=0,
        locked_until=None,
    )


@pytest.mark.asyncio
async def test_blank_global_role_gets_closed_diagnostic():
    result = await plan((("identity.role", "   "),))
    assert isinstance(result, PlanRejected)
    assert result.rejections[0].code is ProfileErrorCode.INVALID_ROLE


@pytest.mark.asyncio
async def test_org_only_loads_no_teams_and_checks_actor_scope():
    gateway = reader()
    gateway.list_org_memberships_for_user.side_effect = [
        [{"org_id": 3, "role": "member"}],
        [{"org_id": 3, "role": "owner"}],
    ]
    result = await ProfileUpdatePlanner(catalog=load_user_profile_catalog().entries, memberships=gateway).plan(
        ProfileUpdateCommand(
            actor_user_id=2, target_user_id=9, roles=("org_admin",), updates=(("memberships.orgs.role", "member"),)
        ),
        operation_time=TIME,
        lockout=LOCKOUT,
    )
    assert isinstance(result, PlanAccepted)
    assert gateway.list_org_memberships_for_user.await_count == 2
    gateway.list_memberships_for_user.assert_not_awaited()
    gateway.get_team_parent_organization_id.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicit_team_member_needs_only_parent_not_target_role_lists():
    gateway = reader()
    result = await plan((("memberships.teams.member", {"team_id": 4, "action": "add"}),), memberships=gateway)
    assert isinstance(result, PlanAccepted)
    gateway.list_org_memberships_for_user.assert_not_awaited()
    gateway.list_memberships_for_user.assert_not_awaited()
    gateway.get_team_parent_organization_id.assert_awaited_once_with(4)
    assert result.context.membership_snapshot.target_team_roles == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "active,code", [(None, ProfileErrorCode.AMBIGUOUS_ORG_MEMBERSHIP), (8, ProfileErrorCode.MEMBERSHIP_NOT_FOUND)]
)
async def test_scope_resolution_diagnostics(active, code):
    gateway = reader()
    gateway.list_org_memberships_for_user.return_value = [
        {"org_id": 3, "role": "member"},
        {"org_id": 5, "role": "admin"},
    ]
    result = await plan((("memberships.orgs.role", "member"),), memberships=gateway, active_org_id=active)
    assert result.rejections[0].code is code


@pytest.mark.asyncio
@settings(max_examples=30)
@given(
    st.lists(
        st.tuples(
            st.sampled_from(
                [
                    "preferences.audio.diarization_enabled",
                    "preferences.rag.rerank_enabled",
                ]
            ),
            st.booleans(),
        ),
        max_size=20,
    )
)
async def test_generated_duplicate_preferences_preserve_exact_order(updates):
    result = await plan(tuple(updates))
    assert isinstance(result, PlanAccepted)
    assert [(m.key, m.value, m.ordinal) for m in result.mutations if isinstance(m, OverrideUpsertMutation)] == [
        (key, value, ordinal) for ordinal, (key, value) in enumerate(updates)
    ]
    assert sum(isinstance(m, TouchUserVersionMutation) for m in result.mutations) == bool(updates)
