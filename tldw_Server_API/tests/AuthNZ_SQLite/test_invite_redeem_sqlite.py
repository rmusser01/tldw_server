"""An invite is redeemed, and redeeming it again counts no second use (TASK-15682, A6)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    TrustedMembershipReason,
    TrustedMembershipWriteContext,
)
from tldw_Server_API.app.core.AuthNZ.repos.org_invites_repo import AuthnzOrgInvitesRepo
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.services.org_invite_service import reset_invite_service
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login
from tldw_Server_API.tests.helpers import invite_redemption

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
async def isolated_invite_service():
    """Each disposable database has its own cached invitation service and repository."""
    await reset_invite_service()
    yield
    await reset_invite_service()


async def test_invite_redeem_adds_the_member_once(two_user_client) -> None:
    """bob redeems alice's invite twice: one membership, one counted use, one redemption row."""
    ctx = two_user_client
    pool = await get_db_pool()
    org = await AuthnzOrgsTeamsRepo(pool).create_organization_with_owner_membership(
        name="Alice's organization",
        owner_user_id=ctx.alice_id,
        context=TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP),
    )
    invite = await AuthnzOrgInvitesRepo(pool).create_invite(org_id=org["id"], created_by=ctx.alice_id, max_uses=1)
    assert datetime.fromisoformat(invite["expires_at"]).tzinfo == timezone.utc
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

async def test_restricted_invitation_and_stable_org_pages(two_user_client) -> None:
    """Create and reopen the owner's restricted code, with a stable two-page directory."""
    ctx = two_user_client
    headers = bearer(login(ctx.client, "alice", ctx.password))
    org = ctx.client.post("/api/v1/orgs", headers=headers, json={"name": "Invitation test"}).json()
    base = f"/api/v1/orgs/{org['id']}"
    team = ctx.client.post(f"{base}/teams", headers=headers, json={"name": "Invited team"})
    assert team.status_code == 201, team.text
    settings = {"role_to_grant": "lead", "team_id": team.json()["id"], "max_uses": 4,
                "expiry_days": 3, "allowed_email_domain": "example.test", "description": "Intake"}
    created = ctx.client.post(f"{base}/invites", headers=headers, json=settings)
    assert created.status_code == 201
    invitation = created.json()
    assert invitation["code"]
    pool = await get_db_pool()
    with sqlite3.connect(pool.db_path) as conn:
        conn.executemany(
            "INSERT INTO org_invites(code, org_id, role_to_grant, created_by, expires_at) VALUES (?,?, 'member',?,?)",
            [(f"directory-fixture-{i}", org["id"], ctx.alice_id, "2090-01-01") for i in range(50)],
        )
        conn.execute("UPDATE org_invites SET created_at='2026-01-01' WHERE org_id=?", (org["id"],))
    params = {"limit": 50, "include_inactive": True, "include_expired": True}
    first = ctx.client.get(f"{base}/invites", headers=headers, params=params).json()
    second = ctx.client.get(f"{base}/invites", headers=headers, params={**params, "offset": 50}).json()
    assert first["total"] == second["total"] == 51
    ids = [r["id"] for r in first["items"] + second["items"]]
    assert ids == sorted(set(ids), reverse=True)
    reloaded, = second["items"]
    assert reloaded["code"] == invitation["code"]
    for field in ("org_id", "team_id", "role_to_grant", "max_uses", "allowed_email_domain", "description", "expires_at"):
        assert reloaded[field] == invitation[field]
    denied_headers = bearer(login(ctx.client, "bob", ctx.password))
    assert ctx.client.get(f"{base}/invites", headers=denied_headers).status_code == 403


class TestSQLiteInvites(invite_redemption.TestInviteRedemptionContract):
    @pytest.fixture
    async def invite_pool(self, two_user_client):
        return await get_db_pool()
