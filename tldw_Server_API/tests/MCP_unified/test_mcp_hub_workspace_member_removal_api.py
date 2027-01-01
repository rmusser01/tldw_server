"""Exercise the workspace member removal route with persisted memberships and audit."""

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps import get_or_create_audit_service_for_user_id
from tldw_Server_API.app.api.v1.endpoints import mcp_hub_management as api
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.permissions import SYSTEM_CONFIGURE
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.services import mcp_hub_service as hub

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_full_fixtures",)


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_services", "real_audit_service")
async def test_delete_workspace_member_persists_one_scoped_audit_on_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "users.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(db_path)
    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    set_ids = []
    for name in ("Primary", "Other"):
        workspace_set = await repo.create_workspace_set_object(
            name=name, description=None, owner_scope_type="org", owner_scope_id=42,
            is_active=True, actor_id=None,
        )
        set_ids.append(workspace_set["id"])
        await repo.add_workspace_set_member(workspace_set["id"], workspace_id="shared", actor_id=None)
    target, other = set_ids
    await repo.add_workspace_set_member(target, workspace_id="keep", actor_id=None)

    service = hub.McpHubService(repo=repo)
    bus = hub.McpHubEventBus()
    monkeypatch.setattr(hub, "_mcp_hub_event_bus", bus)
    principal = AuthPrincipal(kind="user", user_id=7, subject="7", org_ids=[42], permissions=[SYSTEM_CONFIGURE])
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1")
    app.dependency_overrides[api.get_auth_principal] = lambda: principal
    app.dependency_overrides[api.get_mcp_hub_service] = lambda: service

    path = f"/api/v1/mcp/hub/workspace-set-objects/{target}/members/shared"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.delete(path)
        assert response.status_code == 200
        assert response.json() == {"ok": True}
        assert [row["workspace_id"] for row in await repo.list_workspace_set_members(target)] == ["keep"]

        audit = await get_or_create_audit_service_for_user_id(7)
        (event,) = await audit.query_events()
        assert event["context_user_id"] == "7"
        assert event["action"] == "mcp_hub.workspace_set_object.member.delete"
        assert event["resource_type"] == "mcp_workspace_set_object"
        assert event["resource_id"] == str(target)
        metadata = json.loads(event["metadata"])
        assert (metadata["owner_scope_type"], metadata["owner_scope_id"], metadata["workspace_id"]) == (
            "org", 42, "shared",
        )

        repeat = await client.delete(path)
        assert repeat.status_code == 404
        assert repeat.json() == {"detail": f"mcp_workspace_set_object_member not found: {target}:shared"}

    assert [row["workspace_id"] for row in await repo.list_workspace_set_members(other)] == ["shared"]
    assert [row["event_id"] for row in await audit.query_events()] == [event["event_id"]]
    assert [row["event_id"] for row in await bus.replay()] == [event["event_id"]]
