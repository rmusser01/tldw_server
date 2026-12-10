"""An invite is redeemed, and redeeming it again counts no second use (TASK-15682, A6)."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    TrustedMembershipReason,
    TrustedMembershipWriteContext,
)
from tldw_Server_API.app.core.AuthNZ.repos.org_invites_repo import AuthnzOrgInvitesRepo
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login

pytestmark = pytest.mark.asyncio


async def test_invite_redeem_adds_the_member_once(two_user_client) -> None:
    """bob redeems alice's invite twice: one membership, one counted use, one redemption row."""
    ctx = two_user_client
    pool = await get_db_pool()
    org = await AuthnzOrgsTeamsRepo(pool).create_organization_with_owner_membership(
        name="Alice's organization",
        owner_user_id=ctx.alice_id,
        context=TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP),
    )
    # max_uses=2 keeps the second call out of the "exhausted" answer.
    invite = await AuthnzOrgInvitesRepo(pool).create_invite(org_id=org["id"], created_by=ctx.alice_id, max_uses=2)
    headers = bearer(login(ctx.client, "bob", ctx.password))

    async def stored() -> tuple:
        return (
            await pool.fetchval("SELECT role FROM org_members WHERE org_id = ? AND user_id = ?", org["id"], ctx.bob_id),
            await pool.fetchval("SELECT uses_count FROM org_invites WHERE id = ?", invite["id"]),
            await pool.fetchval(
                "SELECT COUNT(*) FROM org_invite_redemptions WHERE invite_id = ? AND user_id = ?",
                invite["id"],
                ctx.bob_id,
            ),
        )

    first = ctx.client.post("/api/v1/invites/redeem", json={"code": invite["code"]}, headers=headers)
    assert first.status_code == 200, first.text
    assert first.json()["was_already_member"] is False
    assert first.json()["org_id"] == org["id"]
    assert await stored() == ("member", 1, 1)

    again = ctx.client.post("/api/v1/invites/redeem", json={"code": invite["code"]}, headers=headers)
    assert again.status_code == 200, again.text
    assert again.json()["was_already_member"] is True
    assert await stored() == ("member", 1, 1)


async def test_active_org_invite_directory_filters_the_invite_row(two_user_client) -> None:
    """The joined team and the invite both have their own activation state."""
    pool = await get_db_pool()
    org = await AuthnzOrgsTeamsRepo(pool).create_organization_with_owner_membership(
        name="Invitation directory",
        owner_user_id=two_user_client.alice_id,
        context=TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP),
    )
    repo = AuthnzOrgInvitesRepo(pool)
    active = await repo.create_invite(org_id=org["id"], created_by=two_user_client.alice_id)
    inactive = await repo.create_invite(org_id=org["id"], created_by=two_user_client.alice_id)
    await repo.deactivate_invite(inactive["id"], org["id"])

    rows, total = await repo.list_org_invites(org["id"], include_expired=True)
    assert total == 1
    assert [row["id"] for row in rows] == [active["id"]]
