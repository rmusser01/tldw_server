"""Hosted billing capabilities reflect the methods served by this deployment."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.admin import admin_ops
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.core.Billing import runtime_flags


@pytest.mark.parametrize("runtime, routes", [(False, False), (True, False), (True, True)])
def test_capabilities_require_both_hosted_runtime_and_mounted_interfaces(monkeypatch, runtime, routes):
    app = FastAPI()
    app.include_router(admin_ops.router, prefix="/api/v1/admin")
    app.dependency_overrides[get_auth_principal] = object
    monkeypatch.setattr(admin_ops, "_require_platform_admin", lambda _: None)
    monkeypatch.setattr(runtime_flags, "is_billing_enabled", lambda: runtime)
    if routes:
        async def hosted_interface():
            return {}
        app.add_api_route("/api/v1/billing/plans", hosted_interface, methods=["GET", "POST"])
        app.add_api_route("/api/v1/billing/plans/{id}", hosted_interface, methods=["PUT"])
        app.add_api_route("/api/v1/billing/feature-registry", hosted_interface, methods=["GET"])
        app.add_api_route("/api/v1/billing/onboarding", hosted_interface, methods=["POST"])
    response = TestClient(app).get("/api/v1/admin/billing/capabilities")
    assert response.status_code == 200
    assert response.json() == {
        "plans_read": routes, "plans_create": routes, "plans_update": routes, "plans_delete": False,
        "features_read": routes, "features_update": False, "checkout": routes,
    }
