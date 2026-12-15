"""Profile role validation against real SQLite transactions and membership writes."""

from __future__ import annotations

import json
import secrets
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    TrustedMembershipReason,
    TrustedMembershipWriteContext,
)
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.UserProfiles.command_service import ProfileCommandService
from tldw_Server_API.app.core.UserProfiles.contracts import ProfileUpdateCommand
from tldw_Server_API.app.core.UserProfiles.update_service import (
    ProfileUpdateScope,
    UserProfileUpdateService,
)
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway


@pytest_asyncio.fixture
async def membership_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[Any, AuthnzOrgsTeamsRepo, dict[str, int]]]:
    """Build an isolated owner, target, organization and explicit child team."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'profiles.db'}")
    reset_settings()
    await reset_db_pool()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    bootstrap = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)
    ids: dict[str, int] = {}
    async with pool.transaction() as conn:
        gateway = VersionedUserWriteGateway("sqlite")
        for label in ("actor", "target"):
            result = await gateway.insert_user(
                conn,
                values={
                    "username": label,
                    "email": f"{label}@example.com",
                    "password_hash": secrets.token_hex(32),
                    "is_active": True,
                },
            )
            ids[label] = result.affected_user_ids[0]
    repo = AuthnzOrgsTeamsRepo(pool)
    org = await repo.create_organization_with_owner_membership(
        name="Role validation",
        owner_user_id=ids["actor"],
        context=bootstrap,
    )
    ids["org"] = int(org["id"])
    await repo.add_org_member(org_id=ids["org"], user_id=ids["target"], role="member", context=bootstrap)
    team = await repo.create_team(org_id=ids["org"], name="Role validation team")
    ids["team"] = int(team["id"])
    await repo.add_team_member(team_id=ids["team"], user_id=ids["target"], role="member", context=bootstrap)
    try:
        yield pool, repo, ids
    finally:
        await reset_db_pool()
        reset_settings()


@pytest.mark.asyncio
@pytest.mark.parametrize("expected_version", [False, True])
async def test_optional_actor_membership_command_does_not_invent_authority(
    membership_profile,
    expected_version: bool,
) -> None:
    pool, repo, ids = membership_profile
    before = await ProfileVersionGateway(pool).read(ids["target"])
    command = ProfileUpdateCommand(
        actor_user_id=None,
        target_user_id=ids["target"],
        updates=(("memberships.orgs.role", {"org_id": ids["org"], "role": "admin"}),),
        roles=frozenset({"platform_admin"}),
        dry_run=False,
        expected_profile_version=before if expected_version else None,
    )

    async with pool.transaction() as conn:
        with pytest.raises(ValueError, match="^membership_context_unavailable$"):
            await ProfileCommandService(db_pool=pool).apply(command, db_conn=conn, scope=None)

    assert (await repo.get_org_member(ids["org"], ids["target"]))["role"] == "member"
    assert await ProfileVersionGateway(pool).read(ids["target"]) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("scope_type", ["org", "team"])
@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(
    ("role", "message"),
    [
        (None, "invalid_value"),
        (7, "invalid_value"),
        ({}, "invalid_value"),
        ([], "invalid_value"),
        ("", "enum_violation"),
        ("superadmin", "enum_violation"),
    ],
)
async def test_invalid_dictionary_role_returns_validation_without_partial_writes(
    membership_profile,
    scope_type: str,
    dry_run: bool,
    role: Any,
    message: str,
) -> None:
    pool, repo, ids = membership_profile
    key = "memberships.orgs.role" if scope_type == "org" else "memberships.teams.role"
    before = await ProfileVersionGateway(pool).read(ids["target"])
    command = ProfileUpdateCommand(
        actor_user_id=ids["actor"],
        target_user_id=ids["target"],
        updates=(
            ("preferences.ui.theme", "paper"),
            ("memberships.teams.role", {"team_id": ids["team"], "role": "lead"}),
            (key, {f"{scope_type}_id": ids[scope_type], "role": role}),
        ),
        roles=frozenset({"org_admin", "user"}),
        dry_run=dry_run,
    )

    async with pool.transaction() as conn:
        result = await ProfileCommandService(db_pool=pool).apply(
            command,
            db_conn=conn,
            scope=ProfileUpdateScope(actor_user_id=ids["actor"]),
        )

    assert result.status_code == 422
    assert result.error_code == "profile_update_invalid"
    assert result.skipped == ({"key": key, "message": message},)
    assert (await repo.get_org_member(ids["org"], ids["target"]))["role"] == "member"
    assert (await repo.get_team_member(ids["team"], ids["target"]))["role"] == "member"
    assert await pool.fetchval("SELECT COUNT(*) FROM user_config_overrides WHERE user_id = ?", (ids["target"],)) == 0
    assert await ProfileVersionGateway(pool).read(ids["target"]) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("scope_type", ["org", "team"])
@pytest.mark.parametrize("dictionary", [False, True])
@pytest.mark.parametrize(
    ("role", "canonical"),
    [("owner", "owner"), ("admin", "admin"), ("lead", "lead"), ("member", "member"), (" AdMiN ", "admin")],
)
async def test_role_update_normalizes_before_closed_writer(
    membership_profile,
    dry_run: bool,
    scope_type: str,
    dictionary: bool,
    role: str,
    canonical: str,
) -> None:
    pool, repo, ids = membership_profile
    key = "memberships.orgs.role" if scope_type == "org" else "memberships.teams.role"
    value = {f"{scope_type}_id": ids[scope_type], "role": role} if dictionary else role
    before = await ProfileVersionGateway(pool).read(ids["target"])

    async with pool.transaction() as conn:
        result = await UserProfileUpdateService(pool).apply_updates(
            user_id=ids["target"],
            updates=((key, value),),
            roles={"org_admin"},
            dry_run=dry_run,
            db_conn=conn,
            updated_by=ids["actor"],
            scope=ProfileUpdateScope(
                actor_user_id=ids["actor"],
                active_org_id=ids["org"],
                active_team_id=ids["team"],
            ),
        )

    assert result.applied == [key]
    assert result.skipped == []
    member = await (
        repo.get_org_member(ids["org"], ids["target"])
        if scope_type == "org"
        else repo.get_team_member(ids["team"], ids["target"])
    )
    assert member["role"] == ("member" if dry_run else canonical)
    after = await ProfileVersionGateway(pool).read(ids["target"])
    assert after == before if dry_run else after > before


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("scope_type", ["org", "team"])
async def test_direct_invalid_role_batch_does_not_write_valid_memberships_or_overrides(
    membership_profile,
    reverse: bool,
    scope_type: str,
) -> None:
    pool, repo, ids = membership_profile
    key = "memberships.orgs.role" if scope_type == "org" else "memberships.teams.role"
    before = await ProfileVersionGateway(pool).read(ids["target"])
    updates = (
        ("preferences.ui.theme", "paper"),
        ("memberships.teams.role", {"team_id": ids["team"], "role": "lead"}),
        (key, {f"{scope_type}_id": ids[scope_type], "role": "superadmin"}),
    )

    async with pool.transaction() as conn:
        result = await UserProfileUpdateService(pool).apply_updates(
            user_id=ids["target"],
            updates=updates[::-1] if reverse else updates,
            roles={"org_admin", "user"},
            dry_run=False,
            db_conn=conn,
            updated_by=ids["actor"],
            scope=ProfileUpdateScope(actor_user_id=ids["actor"]),
        )

    assert (await repo.get_org_member(ids["org"], ids["target"]))["role"] == "member"
    assert (await repo.get_team_member(ids["team"], ids["target"]))["role"] == "member"
    assert await pool.fetchval("SELECT COUNT(*) FROM user_config_overrides WHERE user_id = ?", (ids["target"],)) == 0
    assert await ProfileVersionGateway(pool).read(ids["target"]) == before
    assert result.skipped == [{"key": key, "message": "enum_violation"}]
    assert result.applied == []


@pytest.mark.asyncio
@pytest.mark.parametrize("bulk", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("scope_type", ["org", "team"])
async def test_invalid_scalar_role_preserves_legacy_partial_success(
    membership_profile,
    monkeypatch: pytest.MonkeyPatch,
    bulk: bool,
    reverse: bool,
    scope_type: str,
) -> None:
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.api.v1.schemas.user_profile_schemas import UserProfileBulkUpdateRequest
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.services import admin_profiles_service

    pool, repo, ids = membership_profile
    before = await ProfileVersionGateway(pool).read(ids["target"])
    key = "memberships.orgs.role" if scope_type == "org" else "memberships.teams.role"
    updates = (("preferences.ui.theme", "paper"), (key, 7))
    if reverse:
        updates = updates[::-1]
    if bulk:
        monkeypatch.setattr(
            admin_profiles_service,
            "_load_bulk_user_candidates",
            AsyncMock(return_value=[ids["target"]]),
        )
        monkeypatch.setattr(
            admin_profiles_service.admin_scope_service,
            "enforce_admin_user_scope",
            AsyncMock(return_value=None),
        )
        payload = UserProfileBulkUpdateRequest(
            user_ids=[ids["target"]],
            updates=[{"key": name, "value": value} for name, value in updates],
            dry_run=False,
            confirm=True,
        )
        response, _audit = await admin_profiles_service.bulk_update_user_profiles(
            payload=payload,
            principal=AuthPrincipal(
                kind="user",
                user_id=ids["actor"],
                roles=["admin", "user"],
                is_admin=True,
                active_org_id=ids["org"],
                active_team_id=ids["team"],
            ),
        )
        result = response.results[0]
        skipped = [item.model_dump() for item in result.skipped]
        assert (response.updated, response.failed) == (1, 0)
    else:
        async with pool.transaction() as conn:
            result = await UserProfileUpdateService(pool).apply_updates(
                user_id=ids["target"],
                updates=updates,
                roles={"org_admin", "user"},
                dry_run=False,
                db_conn=conn,
                updated_by=ids["actor"],
                scope=ProfileUpdateScope(
                    actor_user_id=ids["actor"],
                    active_org_id=ids["org"],
                    active_team_id=ids["team"],
                ),
            )
        skipped = result.skipped

    assert result.applied == ["preferences.ui.theme"]
    assert skipped == [{"key": key, "message": "invalid_value"}]
    stored = await pool.fetchval(
        "SELECT value_json FROM user_config_overrides WHERE user_id = ? AND key = ?",
        (ids["target"], "preferences.ui.theme"),
    )
    assert json.loads(stored) == "paper"
    assert await ProfileVersionGateway(pool).read(ids["target"]) > before
    assert (await repo.get_org_member(ids["org"], ids["target"]))["role"] == "member"
    assert (await repo.get_team_member(ids["team"], ids["target"]))["role"] == "member"


async def _bulk_receipt(monkeypatch, ids, targets, updates, *, dry_run=False):
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.api.v1.schemas.user_profile_schemas import UserProfileBulkUpdateRequest
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.services import admin_profiles_service

    monkeypatch.setattr(admin_profiles_service, "_load_bulk_user_candidates", AsyncMock(return_value=targets))
    monkeypatch.setattr(admin_profiles_service.admin_scope_service, "enforce_admin_user_scope", AsyncMock())
    response, audit = await admin_profiles_service.bulk_update_user_profiles(
        payload=UserProfileBulkUpdateRequest(
            user_ids=targets, updates=[{"key": k, "value": v} for k, v in updates], dry_run=dry_run, confirm=True
        ),
        principal=AuthPrincipal(kind="user", user_id=ids["actor"], roles=["admin", "user"], is_admin=True),
    )
    return response, audit["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_run", [True, False])
async def test_bulk_receipt_distinguishes_repeated_values_and_team_ids(membership_profile, monkeypatch, dry_run):
    pool, repo, ids = membership_profile
    uid = ids["target"]
    await pool.execute(
        "INSERT OR IGNORE INTO user_roles(user_id, role_id) SELECT ?, id FROM roles WHERE name='admin'", ids["actor"]
    )
    other_team = await repo.create_team(org_id=ids["org"], name="another team")
    other = int(other_team["id"])
    await repo.add_team_member(
        team_id=other,
        user_id=uid,
        role="lead",
        context=TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP),
    )
    key, membership = "limits.storage_quota_mb", "memberships.teams.role"
    first, second = {"team_id": ids["team"], "role": "lead"}, {"team_id": other, "role": "member"}
    before = await ProfileVersionGateway(pool).read(uid)
    response, audit = await _bulk_receipt(
        monkeypatch,
        ids,
        [uid],
        [(key, 128), (key, "bad"), (key, 256), (membership, first), (membership, second)],
        dry_run=dry_run,
    )
    receipt = response.results[0]
    assert receipt.applied == [key, key, membership, membership]
    assert [item.key for item in receipt.skipped] == [key]
    assert [(x.key, x.after) for x in receipt.diffs] == [
        (key, 128),
        (key, 256),
        (membership, first),
        (membership, second),
    ]
    assert [x.before for x in receipt.diffs[1:]] == [128, "member", "lead"]
    assert (audit["updated"], audit["failed"], audit["skipped"]) == (1, 0, 0)
    assert receipt.profile_version == await ProfileVersionGateway(pool).read(uid)
    assert (receipt.profile_version == before) == dry_run
    roles = {int(row["team_id"]): row["role"] for row in await repo.list_memberships_for_user(uid)}
    assert (roles[ids["team"]], roles[other]) == (("member", "lead") if dry_run else ("lead", "member"))


@pytest.mark.asyncio
async def test_bulk_receipt_revision_failure_rolls_back_only_that_user(membership_profile, monkeypatch):
    from tldw_Server_API.app.core.UserProfiles.service import UserProfileService

    pool, _, ids = membership_profile
    before = await ProfileVersionGateway(pool).read(ids["target"])
    get_version = UserProfileService.get_profile_version

    async def unavailable(self, *, user_id, db_conn=None, lock_user=False):
        if user_id == ids["target"] and not lock_user:
            raise RuntimeError("receipt read failed")
        return await get_version(self, user_id=user_id, db_conn=db_conn, lock_user=lock_user)

    monkeypatch.setattr(UserProfileService, "get_profile_version", unavailable)
    response, audit = await _bulk_receipt(
        monkeypatch, ids, [ids["target"], ids["actor"]], [("limits.storage_quota_mb", 512)]
    )
    assert [r.error for r in response.results] == ["update_failed", None]
    assert (response.updated, response.failed, audit["updated"], audit["failed"]) == (1, 1, 1, 1)
    rows = await pool.fetchall("SELECT user_id FROM user_config_overrides WHERE key = ?", "limits.storage_quota_mb")
    assert [row[0] for row in rows] == [ids["actor"]]
    assert await ProfileVersionGateway(pool).read(ids["target"]) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize(
    ("action", "existing_inactive_member", "inherited"),
    [("remove", False, None), ("add", False, 512), ("add", True, None)],
)
async def test_bulk_receipt_reset_reflects_team_change_in_same_batch(
    membership_profile, monkeypatch, dry_run, action, existing_inactive_member, inherited
):
    from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import _execute_membership_scope_sql
    from tldw_Server_API.app.core.UserProfiles.overrides_repo import TeamProfileOverridesRepo, UserProfileOverridesRepo
    from tldw_Server_API.app.core.UserProfiles.service import UserProfileService

    pool, repo, ids = membership_profile
    uid, team, actor = ids["target"], ids["team"], ids["actor"]
    if existing_inactive_member:
        async with pool.transaction() as conn:
            await _execute_membership_scope_sql(
                conn,
                "UPDATE main.team_members SET status = 'inactive' WHERE team_id = ? AND user_id = ?",
                (team, uid),
                backend="sqlite",
            )
    elif action == "add":
        team = int((await repo.create_team(org_id=ids["org"], name="New quota team"))["id"])
    await pool.execute(
        "INSERT OR IGNORE INTO user_roles(user_id, role_id) SELECT ?, id FROM roles WHERE name='admin'", actor
    )
    key = "limits.storage_quota_mb"
    await UserProfileOverridesRepo(pool).upsert_override(user_id=uid, key=key, value=1024, updated_by=actor)
    await TeamProfileOverridesRepo(pool).upsert_override(team_id=team, key=key, value=512, updated_by=actor)
    response, _ = await _bulk_receipt(
        monkeypatch,
        ids,
        [uid],
        [("memberships.teams.member", {"team_id": team, "action": action}), (key, None)],
        dry_run=dry_run,
    )
    receipt = response.results[0]
    assert receipt.error is None
    assert (receipt.diffs[-1].before, receipt.diffs[-1].after) == (1024, inherited)
    state = await UserProfileService(pool)._build_effective_config(uid, include_sources=False, mask_secrets=True)
    assert state.get(key) == (1024 if dry_run else inherited)


@pytest.mark.asyncio
async def test_bulk_receipt_survives_cleanup_failure_after_acknowledged_commit(membership_profile, monkeypatch):
    from contextlib import asynccontextmanager

    from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionCleanupAfterCommitError

    pool, _, ids = membership_profile
    original = pool.transaction

    @asynccontextmanager
    async def fail_after_commit(**options):
        async with original(**options) as conn:
            yield conn
        raise TransactionCleanupAfterCommitError("connection cleanup")

    with monkeypatch.context() as patch:
        patch.setattr(pool, "transaction", fail_after_commit)
        response, audit = await _bulk_receipt(patch, ids, [ids["target"]], [("limits.storage_quota_mb", 512)])
    receipt = response.results[0]
    assert (receipt.error, receipt.diffs[0].after) == (None, 512)
    assert (audit["updated"], audit["failed"]) == (1, 0)
    assert receipt.profile_version == await ProfileVersionGateway(pool).read(ids["target"])
    row = await pool.fetchone(
        "SELECT value_json FROM user_config_overrides WHERE user_id = ? AND key = ?",
        ids["target"],
        "limits.storage_quota_mb",
    )
    assert json.loads(row["value_json"]) == 512


@pytest.mark.asyncio
async def test_bulk_lock_receipt_with_cold_tracker_uses_one_connection_at_a_time(membership_profile, monkeypatch):
    from contextlib import asynccontextmanager

    from tldw_Server_API.app.core.AuthNZ.rate_limiter import reset_rate_limiter

    pool, _, ids = membership_profile
    original = pool.transaction
    active = 0
    nested = []

    @asynccontextmanager
    async def track_transactions(**kwargs):
        nonlocal active
        if active:
            nested.append(kwargs)
        async with original(**kwargs) as conn:
            active += 1
            try:
                yield conn
            finally:
                active -= 1

    monkeypatch.setattr(pool, "transaction", track_transactions)
    await reset_rate_limiter()
    try:
        for dry_run in (True, False):
            response, _ = await _bulk_receipt(
                monkeypatch, ids, [ids["target"]], [("identity.is_locked", True)], dry_run=dry_run
            )
            receipt = response.results[0]
            assert receipt.error is None
            assert [(item.before, item.after) for item in receipt.diffs] == [(False, True)]
        assert nested == []
    finally:
        await reset_rate_limiter()
