"""Bulk membership previews share the persisted writer's validation and entry ordering."""

from uuid import uuid4

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.initialize import setup_database
from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.exceptions import MembershipAuthorizationError
from tldw_Server_API.app.core.UserProfiles.update_service import ProfileUpdateScope, UserProfileUpdateService

ORG_ROLE = "memberships.orgs.role"
TEAM_MEMBER = "memberships.teams.member"
BOOTSTRAP = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)


@pytest_asyncio.fixture(params=["sqlite", "postgres"])
async def membership_db(request, tmp_path, monkeypatch, fresh_services):
    backend = request.param
    url = request.getfixturevalue("pg_temp_db")["dsn"] if backend == "postgres" else f"sqlite:///{tmp_path}/profile.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("JWT_SECRET_KEY", uuid4().hex + uuid4().hex)
    reset_settings()
    try:
        assert await setup_database()
        pool = await get_db_pool()
        assert bool(pool.pool) == (backend == "postgres")
        async with pool.transaction() as conn:
            ids = []
            for name, role in (("preview-admin", "admin"), ("preview-target", "user")):
                result = await VersionedUserWriteGateway(backend).insert_user(
                    conn,
                    values={
                        "username": name,
                        "email": name + "@example.com",
                        "uuid": str(uuid4()),
                        "role": role,
                        "password_hash": uuid4().hex,
                        "is_active": True,
                    },
                )
                ids.append(result.affected_user_ids[0])
        yield pool, *ids
    finally:
        await reset_db_pool()
        reset_settings()


async def run_updates(pool, actor, target, updates, *, preview):
    async with pool.transaction() as conn:
        if preview:
            await conn.execute("SET TRANSACTION READ ONLY" if pool.pool else "PRAGMA query_only = ON")
        try:
            return await UserProfileUpdateService(pool).apply_updates(
                user_id=target,
                updates=updates,
                roles={"platform_admin", "org_admin"},
                dry_run=preview,
                db_conn=conn,
                scope=ProfileUpdateScope(actor_user_id=actor),
                updated_by=actor,
                bulk_receipt=True,
            )
        finally:
            if preview and not pool.pool:
                await conn.execute("PRAGMA query_only = OFF")


@pytest.mark.asyncio
async def test_preview_rejects_last_owner_and_ineligible_team_add_in_order(membership_db):
    pool, actor, target = membership_db
    repo = AuthnzOrgsTeamsRepo(pool)
    org = (
        await repo.create_organization_with_owner_membership(
            name="Target owns",
            owner_user_id=target,
            context=BOOTSTRAP,
        )
    )["id"]
    other = (
        await repo.create_organization_with_owner_membership(
            name="Outside target",
            owner_user_id=actor,
            context=BOOTSTRAP,
        )
    )["id"]
    eligible = (await repo.create_team(org_id=org, name="Eligible"))["id"]
    ineligible = (await repo.create_team(org_id=other, name="Ineligible"))["id"]
    add = {"team_id": eligible, "action": "add", "role": "lead"}
    remove = {"team_id": eligible, "action": "remove"}
    updates = [
        (ORG_ROLE, {"org_id": org, "role": "member"}),
        (TEAM_MEMBER, add),
        (TEAM_MEMBER, {"team_id": ineligible, "action": "add"}),
        (TEAM_MEMBER, remove),
    ]
    preview = await run_updates(pool, actor, target, updates, preview=True)
    assert not await repo.get_team_member(eligible, target)
    actual = await run_updates(pool, actor, target, updates, preview=False)
    assert (
        preview.skipped
        == actual.skipped
        == [
            {"key": ORG_ROLE, "message": "owner_required"},
            {"key": TEAM_MEMBER, "message": "org_membership_required"},
        ]
    )
    assert preview.entries == actual.entries
    assert [(e.value, e.membership_before) for e in actual.entries] == [
        (add, {"member": False, "role": None}),
        (remove, {"member": True, "role": "lead"}),
    ]


@pytest.mark.asyncio
async def test_preview_requires_persisted_authority_and_aborts_invalid_dictionary(membership_db):
    pool, actor, target = membership_db
    repo = AuthnzOrgsTeamsRepo(pool)
    org = (
        await repo.create_organization_with_owner_membership(
            name="One owner",
            owner_user_id=target,
            context=BOOTSTRAP,
        )
    )["id"]
    update = (ORG_ROLE, {"org_id": org, "role": "owner"})
    for preview in (True, False):
        with pytest.raises(MembershipAuthorizationError):
            await run_updates(pool, target, target, [update], preview=preview)
        result = await run_updates(
            pool,
            actor,
            target,
            [
                update,
                (ORG_ROLE, {"org_id": org, "role": "unknown"}),
            ],
            preview=preview,
        )
        assert result.entries == []
        assert result.skipped == [{"key": ORG_ROLE, "message": "enum_violation"}]


@pytest.mark.asyncio
async def test_only_bulk_receipts_capture_values_and_their_repr_omits_both_sides():
    from tldw_Server_API.app.core.UserProfiles.update_service import AppliedProfileEntry, UpdateResult

    key, value = "identity.email", "private@example.com"
    service = UserProfileUpdateService(None)
    result = await service.apply_updates(
        user_id=2,
        updates=[(key, value)],
        roles={"user"},
        dry_run=True,
        db_conn=None,
        updated_by=1,
    )
    assert result.applied == [key] and result.entries == []
    entry = AppliedProfileEntry(key, value, "old-private@example.com")
    assert "@example.com" not in repr(entry)
    assert "entries=" not in repr(UpdateResult(entries=[entry]))
