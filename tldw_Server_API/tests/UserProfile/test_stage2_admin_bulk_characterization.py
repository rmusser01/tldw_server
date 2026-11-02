"""Task15 compatibility controls over the active admin service and bulk facade."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.admin import admin_profiles
from tldw_Server_API.app.api.v1.schemas.user_profile_schemas import (
    UserProfileBulkUpdateRequest,
    UserProfileUpdateRequest,
)
from tldw_Server_API.app.core.AuthNZ import orgs_teams
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    MembershipPreflightChanged,
    MembershipWriter,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos import users_repo
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB
from tldw_Server_API.app.core.UserProfiles import overrides_repo, update_service
from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway
from tldw_Server_API.app.services import admin_profiles_service
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user
from tldw_Server_API.tests.UserProfile._stage2_executor_helpers import TIME
from tldw_Server_API.tests.UserProfile._stage2_executor_helpers import (
    stage2_storage as stage2_storage,
)

pytestmark = pytest.mark.integration


class _BeforeVersionFloor(datetime):
    @classmethod
    def now(cls, tz=None):
        value = TIME - timedelta(days=1)
        return value.replace(tzinfo=None) if tz is None else value.astimezone(tz)


@pytest_asyncio.fixture
async def admin_storage(stage2_storage, monkeypatch):
    """Bind existing global pool entry points to the managed SQLite fixture."""
    pool, (actor, target, org, team) = stage2_storage
    users = UsersDB(pool)
    await users.initialize(ensure_schema=False)
    await users.update_user(actor, role="admin")
    for module in (admin_profiles_service, users_repo, orgs_teams):
        monkeypatch.setattr(module, "get_db_pool", AsyncMock(return_value=pool))
    # Keep the version floor dominant even when wall time eventually passes TIME.
    for module in (update_service, overrides_repo):
        monkeypatch.setattr(module, "datetime", _BeforeVersionFloor)
    principal = AuthPrincipal(
        kind="user",
        user_id=actor,
        roles=["admin", "user"],
        is_admin=True,
        active_org_id=org,
        active_team_id=team,
    )
    return pool, principal, target, org, team


def _command_construction_trap(*_args, **_kwargs):
    raise AssertionError("rejected requests must not construct the command service")


async def test_admin_scope_denial_precedes_pool_and_command_construction(
    admin_storage,
    monkeypatch,
):
    pool, principal, target, _org, _team = admin_storage
    # The member cannot update the organization's owner: exercise real hierarchy.
    member = AuthPrincipal(kind="user", user_id=target, roles=["user"])
    monkeypatch.setattr(admin_profiles_service, "get_db_pool", _command_construction_trap)
    monkeypatch.setattr(
        admin_profiles_service,
        "ProfileCommandService",
        _command_construction_trap,
    )
    async with pool.transaction() as conn:
        with pytest.raises(HTTPException) as denied:
            await admin_profiles_service.update_user_profile(
                user_id=principal.user_id,
                payload=UserProfileUpdateRequest(
                    updates=[{"key": "identity.is_verified", "value": True}],
                ),
                principal=member,
                db=conn,
            )
    assert (denied.value.status_code, denied.value.detail) == (
        403,
        "Not authorized to update this user",
    )


async def test_admin_missing_target_returns_exact_error_without_command_or_audit(
    admin_storage,
    monkeypatch,
):
    pool, principal, _target, _org, _team = admin_storage
    monkeypatch.setattr(
        admin_profiles_service,
        "ProfileCommandService",
        _command_construction_trap,
    )
    async with pool.transaction() as conn:
        response, audit = await admin_profiles_service.update_user_profile(
            user_id=2147483647,
            payload=UserProfileUpdateRequest(
                updates=[{"key": "preferences.ui.theme", "value": "paper"}],
            ),
            principal=principal,
            db=conn,
        )
    assert (response.status_code, json.loads(response.body), audit) == (
        404,
        {
            "error_code": "profile_update_not_found",
            "detail": "User 2147483647 not found",
            "errors": [{"key": "user_id", "message": "not_found"}],
        },
        None,
    )


@pytest.mark.parametrize("dry_run", [False, True])
async def test_admin_exact_response_and_value_free_audit_tuple(admin_storage, dry_run):
    pool, principal, target, _org, _team = admin_storage
    versions = ProfileVersionGateway(pool)
    before = await versions.read(target)
    async with pool.transaction() as conn:
        response, audit = await admin_profiles_service.update_user_profile(
            user_id=target,
            payload=UserProfileUpdateRequest(
                dry_run=dry_run,
                updates=[
                    {"key": "preferences.ui.theme", "value": "paper"},
                    {"key": "preferences.ui.theme", "value": "midnight"},
                ],
            ),
            principal=principal,
            db=conn,
        )
    after = await versions.read(target)
    assert response.model_dump() == {
        "profile_version": after,
        "applied": ["preferences.ui.theme", "preferences.ui.theme"],
        "skipped": [],
    }
    assert audit == {
        "event_type": "data.read" if dry_run else "data.update",
        "category": "data_access" if dry_run else "data_modification",
        "resource_type": "user_profile",
        "resource_id": str(target),
        "action": "user_profile.update_preview" if dry_run else "user_profile.update",
        "metadata": {
            "dry_run": dry_run,
            "update_keys": ["preferences.ui.theme", "preferences.ui.theme"],
            "applied_count": 2,
            "skipped_count": 0,
        },
    }
    overrides = await UserProfileOverridesRepo(pool).list_overrides_for_user(target)
    assert [(row["key"], row["value"]) for row in overrides] == (
        [] if dry_run else [("preferences.ui.theme", "midnight")]
    )
    assert after == before if dry_run else after > before


async def test_admin_command_conflict_returns_no_success_audit(admin_storage, monkeypatch):
    pool, principal, target, org, _team = admin_storage
    before = await ProfileVersionGateway(pool).read(target)

    async def conflict(*_args, **_kwargs):
        raise MembershipPreflightChanged()

    monkeypatch.setattr(MembershipWriter, "apply_membership_mutations", conflict)
    async with pool.transaction() as conn:
        response, audit = await admin_profiles_service.update_user_profile(
            user_id=target,
            payload=UserProfileUpdateRequest(
                updates=[
                    {
                        "key": "memberships.orgs.role",
                        "value": {"org_id": org, "role": "admin"},
                    }
                ]
            ),
            principal=principal,
            db=conn,
        )
    assert (response.status_code, json.loads(response.body), audit) == (
        409,
        {
            "error_code": "profile_update_conflict",
            "detail": "Membership write conflicted; retry the request",
            "errors": [{"key": "memberships.orgs.role", "message": "membership_conflict"}],
        },
        None,
    )
    assert await ProfileVersionGateway(pool).read(target) == before
    assert (await AuthnzOrgsTeamsRepo(pool).get_org_member(org, target))["role"] == "member"


async def test_admin_rolled_back_real_write_cannot_emit_success_audit(
    admin_storage,
    monkeypatch,
):
    pool, principal, target, _org, _team = admin_storage
    before = await ProfileVersionGateway(pool).read(target)
    emit = AsyncMock()
    monkeypatch.setattr(admin_profiles, "_get_emit_admin_audit_event", lambda: emit)
    original = UserProfileOverridesRepo.upsert_override
    written = []

    async def fail_after_write(self, **kwargs):
        await original(self, **kwargs)
        written.append(kwargs["user_id"])
        raise RuntimeError("injected write failure")

    monkeypatch.setattr(UserProfileOverridesRepo, "upsert_override", fail_after_write)
    with pytest.raises(TransactionError, match="^Transaction failed during: SQLite transaction$"):
        async with pool.transaction() as conn:
            await admin_profiles.admin_update_user_profile(
                user_id=target,
                payload=UserProfileUpdateRequest(
                    updates=[
                        {
                            "key": "preferences.ui.theme",
                            "value": "paper",
                        }
                    ]
                ),
                http_request=object(),
                principal=principal,
                db=conn,
            )
    assert written == [target]
    assert emit.await_count == 0
    assert await UserProfileOverridesRepo(pool).list_overrides_for_user(target) == []
    assert await ProfileVersionGateway(pool).read(target) == before


@pytest.mark.parametrize("dry_run", [False, True])
async def test_bulk_mixed_changes_share_one_final_anchor_and_preserve_duplicate_order(
    admin_storage,
    monkeypatch,
    dry_run,
):
    pool, principal, target, org, team = admin_storage
    versions = ProfileVersionGateway(pool)
    async with pool.transaction() as conn:
        await versions.touch(conn, target, TIME)
    user_before = await AuthnzUsersRepo(pool).get_user_by_id(target)
    original = ProfileVersionGateway.touch
    touches = []

    async def observe_touch(self, conn, user_id, value):
        touches.append((user_id, value))
        return await original(self, conn, user_id, value)

    monkeypatch.setattr(ProfileVersionGateway, "touch", observe_touch)
    updates = [
        {"key": "identity.is_verified", "value": not user_before["is_verified"]},
        {"key": "preferences.ui.theme", "value": "paper"},
        {"key": "memberships.orgs.role", "value": {"org_id": org, "role": "admin"}},
        {"key": "memberships.teams.role", "value": {"team_id": team, "role": "lead"}},
        {"key": "preferences.ui.theme", "value": "midnight"},
        {"key": "limits.storage_quota_mb", "value": 8192},
        {"key": "memberships.orgs.role", "value": 7},
    ]
    response, audit = await admin_profiles_service.bulk_update_user_profiles(
        payload=UserProfileBulkUpdateRequest(
            user_ids=[target],
            updates=updates,
            dry_run=dry_run,
            confirm=True,
        ),
        principal=principal,
    )
    after = await versions.read(target)
    assert touches == ([] if dry_run else [(target, TIME + timedelta(microseconds=1))])
    assert after == (TIME if dry_run else TIME + timedelta(microseconds=1))
    assert response.model_dump(exclude={"results"}) == {
        "total_targets": 1,
        "updated": 1,
        "skipped": 0,
        "failed": 0,
        "dry_run": dry_run,
    }
    result = response.results[0]
    assert result.applied == [
        "identity.is_verified",
        "preferences.ui.theme",
        "memberships.orgs.role",
        "memberships.teams.role",
        "preferences.ui.theme",
        "limits.storage_quota_mb",
    ]
    assert [item.model_dump() for item in result.skipped] == [
        {"key": "memberships.orgs.role", "message": "invalid_value"},
    ]
    assert result.profile_version == after
    assert result.error is None
    assert [diff.key for diff in result.diffs] == result.applied + ["memberships.orgs.role"]
    # Legacy diffs select by accepted key, so the rejected duplicate remains visible.
    assert [diff.after for diff in result.diffs if diff.key == "preferences.ui.theme"] == [
        "paper",
        "midnight",
    ]
    assert audit["metadata"]["update_keys"] == [entry["key"] for entry in updates]
    assert audit["action"] == ("user_profile.bulk_preview" if dry_run else "user_profile.bulk_update")
    user_after = await AuthnzUsersRepo(pool).get_user_by_id(target)
    assert user_after["is_verified"] == (user_before["is_verified"] if dry_run else not user_before["is_verified"])
    repo = AuthnzOrgsTeamsRepo(pool)
    assert (await repo.get_org_member(org, target))["role"] == ("member" if dry_run else "admin")
    assert (await repo.get_team_member(team, target))["role"] == ("member" if dry_run else "lead")
    overrides = await UserProfileOverridesRepo(pool).list_overrides_for_user(target)
    assert [(row["key"], row["value"]) for row in overrides] == (
        [] if dry_run else [("limits.storage_quota_mb", 8192), ("preferences.ui.theme", "midnight")]
    )


@pytest.mark.parametrize("case", ["all_rejected", "same_user", "same_override", "same_role", "absent_delete"])
async def test_bulk_rejected_batch_vs_accepted_value_noop_anchor_policy(
    admin_storage,
    monkeypatch,
    case,
):
    pool, principal, target, org, _team = admin_storage
    overrides = UserProfileOverridesRepo(pool)
    async with pool.transaction() as conn:
        if case == "same_override":
            await overrides.upsert_override(
                user_id=target,
                key="preferences.ui.theme",
                value="paper",
                updated_by=principal.user_id,
                db_conn=conn,
            )
        await ProfileVersionGateway(pool).touch(conn, target, TIME)
    user = await AuthnzUsersRepo(pool).get_user_by_id(target)
    key, value = {
        "all_rejected": ("preferences.ui.nonexistent", "ignored"),
        "same_user": ("identity.is_verified", user["is_verified"]),
        "same_override": ("preferences.ui.theme", "paper"),
        "same_role": ("memberships.orgs.role", {"org_id": org, "role": "member"}),
        "absent_delete": ("limits.storage_quota_mb", None),
    }[case]
    original = ProfileVersionGateway.touch
    touches = []

    async def observe_touch(self, conn, user_id, version):
        touches.append(user_id)
        return await original(self, conn, user_id, version)

    monkeypatch.setattr(ProfileVersionGateway, "touch", observe_touch)
    response, _audit = await admin_profiles_service.bulk_update_user_profiles(
        payload=UserProfileBulkUpdateRequest(
            user_ids=[target],
            updates=[{"key": key, "value": value}],
            confirm=True,
        ),
        principal=principal,
    )
    rejected = case == "all_rejected"
    assert touches == ([] if rejected else [target])
    assert await ProfileVersionGateway(pool).read(target) == (TIME if rejected else TIME + timedelta(microseconds=1))
    assert (response.updated, response.skipped, response.failed) == ((0, 1, 0) if rejected else (1, 0, 0))
    assert response.results[0].applied == ([] if rejected else [key])
    assert [item.model_dump() for item in response.results[0].skipped] == (
        [{"key": key, "message": "unknown_key"}] if rejected else []
    )
    stored = await overrides.list_overrides_for_user(target)
    assert [(row["key"], row["value"]) for row in stored] == (
        [("preferences.ui.theme", "paper")] if case == "same_override" else []
    )
    assert (await AuthnzOrgsTeamsRepo(pool).get_org_member(org, target))["role"] == "member"
    assert (await AuthnzUsersRepo(pool).get_user_by_id(target))["is_verified"] == user["is_verified"]


async def test_bulk_failed_target_rolls_back_only_its_transaction_and_keeps_sorted_shape(
    admin_storage,
    monkeypatch,
):
    pool, principal, first, _org, _team = admin_storage
    failing = await ensure_test_user(pool, "stage2_failing_target")
    last = await ensure_test_user(pool, "stage2_last_target")
    targets = [first, failing, last]
    versions = ProfileVersionGateway(pool)
    before = {user_id: await versions.read(user_id) for user_id in targets}
    transaction = pool.transaction
    events = []

    @asynccontextmanager
    async def observe_transaction(**kwargs):
        events.append("enter")
        try:
            async with transaction(**kwargs) as conn:
                yield conn
        except TransactionError:
            events.append("rollback")
            raise
        else:
            events.append("commit")

    monkeypatch.setattr(pool, "transaction", observe_transaction)
    original = ProfileVersionGateway.touch
    touched = []

    async def fail_after_real_touch(self, conn, user_id, value):
        await original(self, conn, user_id, value)
        touched.append(user_id)
        if user_id == failing:
            raise RuntimeError("private failure: /private/profiles.db secret-value")

    monkeypatch.setattr(ProfileVersionGateway, "touch", fail_after_real_touch)
    response, audit = await admin_profiles_service.bulk_update_user_profiles(
        payload=UserProfileBulkUpdateRequest(
            user_ids=[last, failing, first],
            updates=[{"key": "preferences.ui.theme", "value": "paper"}],
            confirm=True,
        ),
        principal=principal,
    )
    assert events == ["enter", "commit", "enter", "rollback", "enter", "commit"]
    assert touched == targets
    assert response.model_dump(exclude={"results"}) == {
        "total_targets": 3,
        "updated": 2,
        "skipped": 0,
        "failed": 1,
        "dry_run": False,
    }
    assert [result.user_id for result in response.results] == targets
    assert response.results[1].model_dump() == {
        "user_id": failing,
        "profile_version": None,
        "applied": [],
        "skipped": [],
        "diffs": [],
        "error": "update_failed",
    }
    assert (audit["metadata"]["updated"], audit["metadata"]["failed"]) == (2, 1)
    for user_id, result in zip(targets, response.results, strict=True):
        stored = await UserProfileOverridesRepo(pool).list_overrides_for_user(user_id)
        assert [(row["key"], row["value"]) for row in stored] == (
            [] if user_id == failing else [("preferences.ui.theme", "paper")]
        )
        after = await versions.read(user_id)
        assert after == before[user_id] if user_id == failing else after > before[user_id]
        if user_id != failing:
            assert result.applied == ["preferences.ui.theme"]
            assert result.profile_version == after
            assert result.error is None
