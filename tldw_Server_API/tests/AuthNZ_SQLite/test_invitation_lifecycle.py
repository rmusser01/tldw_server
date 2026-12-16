"""Mounted registration and org invitation lifecycle checks with local stores."""

from __future__ import annotations

import re
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import pytest
from loguru import logger

from tldw_Server_API.app.api.v1.endpoints import org_invites, orgs
from tldw_Server_API.app.core.AuthNZ import email_service
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
from tldw_Server_API.app.core.AuthNZ.repos import org_invites_repo
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.services import admin_system_ops_service as ops
from tldw_Server_API.app.services import org_invite_service, registration_service
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login

pytestmark = pytest.mark.asyncio


async def test_admin_link_registers_invited_role_once(two_user_client, monkeypatch, tmp_path) -> None:
    """Use the email template's actual URL and the public registration route."""
    ctx = two_user_client
    pool = await get_db_pool()
    await AuthnzUsersRepo(pool).assign_role_if_missing(user_id=ctx.alice_id, role_name="admin")
    monkeypatch.setattr(ops, "_STORE_PATH", tmp_path / "ops.json")
    monkeypatch.setenv("ENABLE_REGISTRATION", "true")
    monkeypatch.setenv("REQUIRE_REGISTRATION_CODE", "true")
    reset_settings()
    monkeypatch.setattr(registration_service, "_registration_service", None)
    send = AsyncMock(return_value=True)
    monkeypatch.setattr(email_service.get_email_service(), "send_email", send)
    headers = bearer(login(ctx.client, "alice", ctx.password))
    address = "carol@example.com"
    issued = ctx.client.post("/api/v1/admin/users/invite", headers=headers, json={"email": address, "role": "viewer"})
    assert issued.status_code == 200, issued.status_code
    assert issued.json()["email_sent"]
    link = re.search(r"https?://\S+", send.await_args.args[3]).group()
    token = parse_qs(urlsplit(link).query)["token"][0]
    payload = {"username": "carol", "email": address, "password": ctx.password, "token": token}
    path = "/api/v1/auth/register"
    registered = ctx.client.post(path, json=payload)
    assert registered.status_code == 200, registered.status_code
    assert registered.json()["requires_verification"] is True
    assert ctx.client.post(path, json=payload).status_code == 400
    row = await pool.fetchrow(
        "SELECT u.role, r.name FROM users u JOIN user_roles ur ON u.id=ur.user_id "
        "JOIN roles r ON r.id=ur.role_id WHERE u.email=?",
        address,
    )
    assert (row["role"], row["name"]) == ("viewer", "viewer")
    listed = ctx.client.get("/api/v1/admin/users/invitations", headers=headers).json()["items"]
    assert len(listed) == 1
    assert listed[0]["status"] == "accepted" and listed[0]["accepted_at"]


async def test_org_invites_use_ids_in_logs_and_audit(two_user_client, monkeypatch) -> None:
    """Create and redeem through the real service without recording code material."""
    ctx = two_user_client
    await org_invite_service.reset_invite_service()
    pool = await get_db_pool()
    org = await AuthnzOrgsTeamsRepo(pool).create_organization_with_owner_membership(
        name="Invite audit",
        owner_user_id=ctx.alice_id,
        context=TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP),
    )
    owner = bearer(login(ctx.client, "alice", ctx.password))
    member = bearer(login(ctx.client, "bob", ctx.password))
    audit = AsyncMock()
    for module in (orgs, org_invites):
        monkeypatch.setattr(module, "get_or_create_audit_service_for_user_id", AsyncMock(return_value=audit))
    monkeypatch.setattr(org_invites_repo, "generate_invite_code", lambda: "ORG_ZwKq-example")
    messages = []
    sink = logger.add(lambda m: messages.append(str(m)))
    try:
        issue = ctx.client.post(f"/api/v1/orgs/{org['id']}/invites", headers=owner, json={"max_uses": 2})
        assert issue.status_code == 201, issue.status_code
        invite = issue.json()
        path = "/api/v1/invites/redeem"
        for _ in range(2):
            assert ctx.client.post(path, headers=member, json={"code": invite["code"]}).status_code == 200
        assert ctx.client.post(path, headers=member, json={"code": "ORG_KqBw"}).status_code == 404
    finally:
        logger.remove(sink)
        await org_invite_service.reset_invite_service()
    events = [call.kwargs for call in audit.log_event.await_args_list]
    assert [item["metadata"]["outcome"] for item in events] == ["created", "joined", "already_member", "rejected"]
    assert events[-1]["resource_id"] is None
    assert events[-1]["result"] == "failure"
    recorded = str(messages) + str(events)
    assert "ZwKq" not in recorded and "KqBw" not in recorded
    assert all(e["resource_id"] == str(invite["id"]) for e in events[:3])


async def test_registration_rollback_reopens_only_the_failed_invitation(two_user_client, monkeypatch, tmp_path) -> None:
    """Requiring default-key audit must leave an invited recipient able to retry after rollback."""
    from tldw_Server_API.app.core.Audit.unified_audit_service import MandatoryAuditWriteError
    from tldw_Server_API.app.core.AuthNZ import api_key_manager

    monkeypatch.setattr(ops, "_STORE_PATH", tmp_path / "ops.json")
    monkeypatch.setenv("ENABLE_REGISTRATION", "true")
    monkeypatch.setenv("REQUIRE_REGISTRATION_CODE", "true")
    reset_settings()
    monkeypatch.setattr(registration_service, "_registration_service", None)
    address = "auditfail@example.com"
    invitation = ops.create_invitation(email=address)
    payload = {
        "username": "auditfail",
        "email": address,
        "password": two_user_client.password,
        "invitation_token": invitation["token"],
    }
    with monkeypatch.context() as patch:
        manager = AsyncMock()
        manager.create_api_key.side_effect = MandatoryAuditWriteError("audit unavailable")
        patch.setattr(api_key_manager, "get_api_key_manager", AsyncMock(return_value=manager))
        response = two_user_client.client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 503, response.status_code
    assert ops.list_invitations()[0]["status"] == "pending"
    assert two_user_client.client.post("/api/v1/auth/register", json=payload).status_code == 200
