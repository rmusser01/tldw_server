"""Credential grants must remain in scope until the broker uses them."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.managed_secret_refs_repo import ManagedSecretRefsRepo
from tldw_Server_API.app.core.AuthNZ.secret_backends.local_encrypted import LocalEncryptedSecretBackend
from tldw_Server_API.app.services.mcp_credential_broker_service import McpCredentialBrokerService
from tldw_Server_API.app.services.mcp_hub_external_access_resolver import McpHubExternalAccessResolver

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("slot", [None, "read"])
@pytest.mark.parametrize("reason", ["owner", "disabled", "expired", "server"])
async def test_runtime_does_not_substitute_server_credentials(monkeypatch, slot, reason):
    """Refuse stale bindings even if another secret exists on the same server."""
    target = {"owner_scope_type": "user", "owner_scope_id": 4}
    configured = True
    server = {
        "id": "docs",
        "enabled": True,
        "secret_configured": configured,
        "config": {"auth": {"mode": "bearer_token"}},
        "owner_scope_type": "global",
        "owner_scope_id": None,
    }
    if reason == "server":
        server.update(owner_scope_type="user", owner_scope_id=6)
    binding = {
        "binding_target_type": "profile",
        "binding_target_id": "3",
        "external_server_id": "docs",
        "binding_mode": "disable" if reason == "disabled" else "grant",
        "slot_name": slot,
        "credential_ref": "managed_secret_ref:12",
    }
    ref = {**target, "id": 12, "backend_name": "fixture", "status": "active"}
    if reason == "owner":
        ref["owner_scope_id"] = 5
    if reason == "expired":
        ref["expires_at"] = "2000-01-01T00:00:00+00:00"
    monkeypatch.setattr(ManagedSecretRefsRepo, "ensure_tables", AsyncMock())
    monkeypatch.setattr(ManagedSecretRefsRepo, "get_ref", AsyncMock(return_value=ref))
    monkeypatch.setattr(ManagedSecretRefsRepo, "list_refs_by_ids", AsyncMock(return_value={12: ref}))
    backend = SimpleNamespace(
        ensure_tables=AsyncMock(),
        describe_status=AsyncMock(return_value={"state": "ready"}),
        resolve_for_use=AsyncMock(side_effect=AssertionError("unexpected credential hydration")),
    )
    for module in ("mcp_credential_broker_service", "mcp_hub_external_access_resolver"):
        monkeypatch.setattr(f"tldw_Server_API.app.services.{module}.get_secret_backend", lambda *a, **k: backend)
    slots = [{"slot_name": slot, "secret_configured": configured}] if slot else []
    repo = SimpleNamespace(
        db_pool=object(),
        get_permission_profile=AsyncMock(return_value=target),
        get_external_server=AsyncMock(return_value=server),
        get_external_server_default_slot=AsyncMock(return_value=None),
        list_external_server_credential_slots=AsyncMock(return_value=slots),
        list_credential_bindings=AsyncMock(return_value=[binding]),
    )
    bridge = SimpleNamespace(get_required_slot_names=lambda **kw: [slot] if slot else [])
    sources = [{"profile_id": 3}]
    access = await McpHubExternalAccessResolver(repo, bridge).resolve_for_sources(
        sources=sources, effective_policy={"capabilities": ["network.external"]}
    )
    assert not any(s["runtime_executable"] for s in access["servers"])
    broker = McpCredentialBrokerService(repo=repo, auth_bridge=bridge)
    with pytest.raises(PermissionError):
        await broker._resolve_runtime_secret_payload(server=server, sources=sources)
    backend.resolve_for_use.assert_not_awaited()


async def test_local_backend_rejects_foreign_reference(monkeypatch):
    """A reference registered on another backend cannot rotate a local credential."""
    ref = {"id": 3, "owner_scope_type": "user", "owner_scope_id": 4, "provider_key": "demo", "backend_name": "other"}
    monkeypatch.setattr(ManagedSecretRefsRepo, "get_ref", AsyncMock(return_value=ref))
    backend = LocalEncryptedSecretBackend(db_pool=object())
    monkeypatch.setattr(backend, "store_ref", AsyncMock())
    with pytest.raises(ValueError):
        await backend.rotate_if_supported(3, payload={})
    backend.store_ref.assert_not_awaited()


@pytest.mark.parametrize("status,allowed", [("active", True), ("revoked", False), (None, False)])
async def test_current_membership_required(monkeypatch, status, allowed):
    """Permission is reevaluated against active persisted membership."""
    from tldw_Server_API.app.services import mcp_credential_scope as scopes

    membership = SimpleNamespace(
        list_organizations=AsyncMock(return_value=([{"is_active": True}], 1)),
        get_org_member=AsyncMock(return_value={"status": status} if status else None),
        list_active_team_memberships_for_user=AsyncMock(return_value=[{"team_id": 1}] if allowed else []),
    )
    monkeypatch.setattr(scopes, "AuthnzOrgsTeamsRepo", lambda pool: membership)
    user = {"owner_scope_type": "user", "owner_scope_id": 5}
    for kind in ("org", "team"):
        parent = {"owner_scope_type": kind, "owner_scope_id": 1}
        assert await scopes.includes_target(SimpleNamespace(db_pool=None), parent, user) is allowed
