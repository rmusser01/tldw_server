"""Real transaction contracts shared by SQLite and PostgreSQL invitation suites."""

from __future__ import annotations

import asyncio

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
from tldw_Server_API.app.core.AuthNZ.repos.org_invites_repo import AuthnzOrgInvitesRepo
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.services.org_invite_service import OrgInviteService
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

_BOOTSTRAP = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)


class TestInviteRedemptionContract:
    """All checks operate on a disposable migrated database supplied by each backend."""

    @pytest.fixture
    async def grant(self, invite_pool: DatabasePool) -> tuple:
        owner, first, second = [
            await ensure_test_user(invite_pool, f"invite_{name}") for name in ("owner", "first", "second")
        ]
        repo = AuthnzOrgsTeamsRepo(invite_pool)
        invites = AuthnzOrgInvitesRepo(invite_pool)
        service = OrgInviteService(invite_pool, invites, repo)
        org = await repo.create_organization_with_owner_membership(
            name="Redemption fixture", owner_user_id=owner, context=_BOOTSTRAP
        )
        team = await repo.create_team(org_id=org["id"], name="Engineering")
        invite = await invites.create_invite(
            org_id=org["id"], created_by=owner, team_id=team["id"], role_to_grant="lead"
        )
        return service, invites, repo, invite, first, second

    async def test_last_use_serializes_and_allows_replay(self, grant: tuple) -> None:
        service, invites, repo, invite, first, second = grant
        results = await asyncio.gather(
            *(service.redeem_invite(code=invite["code"], user_id=u) for u in (first, second))
        )
        assert sum(r.success for r in results) == 1
        winner, loser = (first, second) if results[0].success else (second, first)
        replay = await service.redeem_invite(code=invite["code"], user_id=winner)
        assert replay.success and replay.was_already_member
        assert (await invites.get_invite_by_id(invite["id"]))["uses_count"] == 1
        assert await invites.has_user_redeemed(invite["id"], winner)
        assert not await invites.has_user_redeemed(invite["id"], loser)
        assert (await repo.get_team_member(invite["team_id"], winner))["role"] == "lead"
        assert await repo.get_team_member(invite["team_id"], loser) is None
        assert await repo.get_org_member(invite["org_id"], loser) is None

    async def test_existing_org_role_survives_team_grant(self, grant: tuple) -> None:
        service, invites, repo, invite, user, _ = grant
        await repo.add_org_member(org_id=invite["org_id"], user_id=user, role="admin", context=_BOOTSTRAP)
        for _ in range(2):
            result = await service.redeem_invite(code=invite["code"], user_id=user)
            assert result.success and result.was_already_member
            assert result.role == "lead"
            assert (await repo.get_team_member(invite["team_id"], user))["role"] == "lead"
        assert (await repo.get_org_member(invite["org_id"], user))["role"] == "admin"
        assert (await invites.get_invite_by_id(invite["id"]))["uses_count"] == 1

    async def test_explicit_default_team_uses_invited_role(self, grant: tuple, invite_pool: DatabasePool) -> None:
        service, invites, repo, invite, user, _ = grant
        async with invite_pool.transaction() as conn:
            team_id = await repo._get_or_create_default_team_id(conn, invite["org_id"])
        default_invite = await invites.create_invite(
            org_id=invite["org_id"], created_by=invite["created_by"], team_id=team_id, role_to_grant="lead"
        )
        result = await service.redeem_invite(code=default_invite["code"], user_id=user)
        assert result.success and result.role == "lead"
        assert (await repo.get_team_member(team_id, user))["role"] == "lead"

    async def test_replay_cannot_restore_removed_team_membership(self, grant: tuple) -> None:
        service, invites, repo, invite, user, _ = grant
        assert (await service.redeem_invite(code=invite["code"], user_id=user)).success
        await repo.remove_team_member(team_id=invite["team_id"], user_id=user, context=_BOOTSTRAP)
        replay = await service.redeem_invite(code=invite["code"], user_id=user)
        assert not replay.success
        assert await repo.get_team_member(invite["team_id"], user) is None
        assert (await invites.get_invite_by_id(invite["id"]))["uses_count"] == 1
        replacement = await invites.create_invite(
            org_id=invite["org_id"], created_by=invite["created_by"], team_id=invite["team_id"]
        )
        result = await service.redeem_invite(code=replacement["code"], user_id=user)
        assert result.success and result.was_already_member
        assert (await repo.get_team_member(invite["team_id"], user))["role"] == "member"

    @pytest.mark.parametrize(
        "stage", ["provision_org_membership_on_connection", "add_team_member_on_connection", "record_redemption"]
    )
    async def test_write_failure_rolls_back_then_retries(
        self, grant: tuple, monkeypatch: pytest.MonkeyPatch, stage: str
    ) -> None:
        service, invites, repo, invite, user, _ = grant
        if stage == "add_team_member_on_connection":
            await repo.add_org_member(org_id=invite["org_id"], user_id=user, role="admin", context=_BOOTSTRAP)
        original = await repo.get_org_member(invite["org_id"], user)
        target = invites if stage == "record_redemption" else repo
        write = getattr(target, stage)

        async def fail_after_write(**kwargs: object) -> None:
            await write(**kwargs)
            raise RuntimeError("injected failure")

        with monkeypatch.context() as patch:
            patch.setattr(target, stage, fail_after_write)
            result = await service.redeem_invite(code=invite["code"], user_id=user)
            assert not result.success
        assert await repo.get_org_member(invite["org_id"], user) == original
        assert await repo.get_team_member(invite["team_id"], user) is None
        assert not await invites.has_user_redeemed(invite["id"], user)
        assert (await invites.get_invite_by_id(invite["id"]))["uses_count"] == 0
        assert (await service.redeem_invite(code=invite["code"], user_id=user)).success

    async def test_revoked_and_expired_do_not_reserve(self, grant: tuple) -> None:
        service, invites, repo, invite, user, _ = grant
        expired = await invites.create_invite(org_id=invite["org_id"], created_by=invite["created_by"], expiry_days=0)
        await invites.deactivate_invite(invite["id"], invite["org_id"])
        for unavailable in (invite, expired):
            result = await service.redeem_invite(code=unavailable["code"], user_id=user)
            assert not result.success
            assert not await invites.increment_uses_count(unavailable["id"])
            assert (await invites.get_invite_by_id(unavailable["id"]))["uses_count"] == 0
        assert await repo.get_org_member(invite["org_id"], user) is None
