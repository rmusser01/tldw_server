"""Maintenance and scoped flag reasons survive an actual audit database round trip."""
import json

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.API_Deps import Audit_DB_Deps
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops
from tldw_Server_API.app.core.Audit.unified_audit_service import UnifiedAuditService
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.services import admin_system_ops_service


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["user", "api_key"])
async def test_operator_reason_is_persisted_with_actor_and_exact_scope(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(admin_system_ops_service, "_STORE_PATH", tmp_path / "ops.json")
    principal = AuthPrincipal(kind=kind, user_id=19, api_key_id=4 if kind == "api_key" else None,
                              username="operator", roles=["admin"], is_admin=True)
    service = UnifiedAuditService(db_path=str(tmp_path / "audit.db"), storage_mode="shared", inline_io=True)
    await service.initialize(start_background_tasks=False)

    async def get_service(actor_id):
        assert actor_id == 19
        return service

    monkeypatch.setattr(Audit_DB_Deps, "get_or_create_audit_service_for_user_id", get_service)
    app = FastAPI()
    app.include_router(admin_ops.router, prefix="/admin")
    app.dependency_overrides[get_auth_principal] = lambda: principal
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            path = "/admin/feature-flags/deployment.window"
            for org in (3, 8):
                response = await client.put(path, json={"scope": "org", "org_id": org, "enabled": True})
                assert response.status_code == 200, response.text
            response = await client.request("DELETE", path, params={"scope": "org", "org_id": 8},
                                            json={"reason": "Finish rollout for organization eight"})
            assert response.status_code == 200, response.text
            response = await client.put("/admin/maintenance", json={"enabled": True, "reason": "Prepare storage migration"})
            assert response.status_code == 200, response.text
            rejected = await client.request("DELETE", path, params={"scope": "org", "org_id": 3},
                                            json={"reason": "   "})
            assert rejected.status_code == 422
            remaining = (await client.get("/admin/feature-flags")).json()["items"]
            assert [(flag["key"], flag["org_id"]) for flag in remaining] == [("deployment.window", 3)]
        events = {row["action"]: row for row in await service.query_events(allow_cross_tenant=True)}
        deleted, maintenance = events["feature_flag.delete"], events["maintenance.update"]
        assert deleted["resource_id"] == "deployment.window"
        assert deleted["context_user_id"] == maintenance["context_user_id"] == "19"
        assert json.loads(deleted["metadata"]) == {"org_id": 8, "scope": "org", "user_id": None,
                                       "reason": "Finish rollout for organization eight"}
        assert maintenance["resource_id"] == "maintenance_mode"
        assert json.loads(maintenance["metadata"]) == {"enabled": True, "reason": "Prepare storage migration"}
    finally:
        await service.stop()
