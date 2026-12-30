"""Exercise organization membership against both real AuthNZ backends."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    MembershipParentRequired,
    MembershipScopeType,
    MembershipWriter,
    TrustedMembershipReason,
    TrustedMembershipWriteContext,
)
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

_BOOTSTRAP = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)


@dataclass(frozen=True)
class Memberships:
    """A member belongs to two teams in one organization and a third team elsewhere."""

    repo: AuthnzOrgsTeamsRepo
    user: int
    org: int
    other: int
    first: int
    second: int
    independent: int


class TestOrganizationMembership:
    """Every case uses its backend's own pool fixture and managed membership writer."""

    @pytest.fixture
    async def memberships(self, membership_pool: DatabasePool) -> Memberships:
        owner = await ensure_test_user(membership_pool, "membership-owner")
        user = await ensure_test_user(membership_pool, "membership-user")
        repo = AuthnzOrgsTeamsRepo(membership_pool)

        async def join_org(name: str) -> int:
            org = await repo.create_organization_with_owner_membership(
                name=name, owner_user_id=owner, context=_BOOTSTRAP
            )
            await repo.add_org_member(org_id=org["id"], user_id=user, role="admin", context=_BOOTSTRAP)
            return org["id"]

        async def join_team(org_id: int, name: str) -> int:
            team = await repo.create_team(org_id=org_id, name=name)
            await repo.add_team_member(team_id=team["id"], user_id=user, role="lead", context=_BOOTSTRAP)
            return team["id"]

        org = await join_org("Departure")
        other = await join_org("Retained")
        return Memberships(
            repo, user, org, other, await join_team(org, "One"), await join_team(org, "Two"),
            await join_team(other, "Independent"),
        )

    async def test_individual_membership_fields(self, memberships: Memberships) -> None:
        m = memberships
        org = await m.repo.get_org_member(m.org, m.user)
        team = await m.repo.get_team_member(m.first, m.user)
        for row, scope, value, role in ((org, "org_id", m.org, "admin"), (team, "team_id", m.first, "lead")):
            assert set(row) == {scope, "user_id", "role", "status", "added_at"}
            assert (row[scope], row["user_id"], row["role"], row["status"]) == (value, m.user, role, "active")
            assert isinstance(datetime.fromisoformat(row["added_at"]), datetime)
        assert await m.repo.get_org_member(m.org, -1) is None
        assert await m.repo.get_team_member(m.first, -1) is None

    async def test_departure_only_removes_teams_in_one_org(self, memberships: Memberships) -> None:
        m = memberships
        before = await m.repo.list_active_team_memberships_for_user(m.user)
        retained = [row for row in before if row["org_id"] == m.other]
        assert m.independent in {row["team_id"] for row in retained}
        for expected in (True, False):
            result = await m.repo.remove_org_member(org_id=m.org, user_id=m.user, context=_BOOTSTRAP)
            assert result == {"org_id": m.org, "user_id": m.user, "removed": expected}
            assert await m.repo.get_org_member(m.org, m.user) is None
            assert (await m.repo.get_org_member(m.other, m.user))["role"] == "admin"
            for team_id in (m.first, m.second):
                assert await m.repo.get_team_member(team_id, m.user) is None
            assert await m.repo.list_active_team_memberships_for_user(m.user) == retained

    async def test_cleanup_failure_rolls_back_parent_teams_and_version(
        self, memberships: Memberships, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        m = memberships
        versions = ProfileVersionGateway(m.repo.db_pool)
        version = await versions.read(m.user)
        original = await m.repo.list_active_team_memberships_for_user(m.user)
        delete = MembershipWriter._delete_membership
        injected = False

        async def fail_after_child(self, conn, mutation):
            nonlocal injected
            await delete(self, conn, mutation)
            if mutation.scope_type is MembershipScopeType.TEAM and mutation.scope_id == m.second:
                injected = True
                raise RuntimeError("synthetic team cleanup failure")

        with monkeypatch.context() as patch:
            patch.setattr(MembershipWriter, "_delete_membership", fail_after_child)
            with pytest.raises(TransactionError):
                await m.repo.remove_org_member(org_id=m.org, user_id=m.user, context=_BOOTSTRAP)
        assert injected
        assert (await m.repo.get_org_member(m.org, m.user))["role"] == "admin"
        assert await m.repo.list_active_team_memberships_for_user(m.user) == original
        assert await versions.read(m.user) == version

    async def test_removal_racing_new_team_enrollment_leaves_no_orphan(self, memberships: Memberships) -> None:
        m = memberships
        team = await m.repo.create_team(org_id=m.org, name="Concurrent enrollment")
        removal, enrollment = await asyncio.gather(
            m.repo.remove_org_member(org_id=m.org, user_id=m.user, context=_BOOTSTRAP),
            m.repo.add_team_member(team_id=team["id"], user_id=m.user, context=_BOOTSTRAP),
            return_exceptions=True,
        )
        assert removal == {"org_id": m.org, "user_id": m.user, "removed": True}
        assert isinstance(enrollment, (dict, MembershipParentRequired))
        assert await m.repo.get_org_member(m.org, m.user) is None
        assert await m.repo.get_team_member(team["id"], m.user) is None
