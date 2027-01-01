from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_unified import router as evals_router
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
from tldw_Server_API.app.core.Evaluations import audit_adapter


@pytest.mark.integration
def test_abtest_audit_hooks_emitted(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("TESTING", "false")
    monkeypatch.setenv("EVALS_HEAVY_ADMIN_ONLY", "false")
    monkeypatch.setenv("EVALUATIONS_TEST_DB_PATH", str(tmp_path / "evals.db"))
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_db"))
    reset_settings()

    audit = AsyncMock()

    async def resolve_audit_service(user_id: str) -> AsyncMock:
        return audit

    monkeypatch.setattr(audit_adapter, "get_or_create_audit_service_for_user_id_optional", resolve_audit_service)

    def assert_written(action: str) -> None:
        audit.log_event.assert_awaited_once()
        assert audit.log_event.await_args.kwargs["action"] == action
        audit.flush.assert_awaited_once_with(raise_on_failure=True)
        audit.reset_mock()

    app = FastAPI()
    app.include_router(evals_router, prefix="/api/v1")
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user",
        user_id=1,
        roles=["admin"],
        is_admin=True,
    )

    settings = get_settings()
    headers = {"X-API-KEY": settings.SINGLE_USER_API_KEY, "Content-Type": "application/json"}

    payload = {
        "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
        "media_ids": [],
        "retrieval": {"k": 3, "search_mode": "vector"},
        "queries": [{"text": "hello"}],
        "metric_level": "media",
    }

    with TestClient(app) as client:
        created = client.post(
            "/api/v1/evaluations/embeddings/abtest",
            json={"name": "audit-test", "config": payload},
            headers=headers,
        )
        assert created.status_code == 200, created.text
        test_id = created.json()["test_id"]
        assert_written("evaluation_create")

        run_resp = client.post(
            f"/api/v1/evaluations/embeddings/abtest/{test_id}/run",
            json={"config": payload},
            headers=headers,
        )
        assert run_resp.status_code == 200, run_resp.text
        assert_written("run_create")

        export_resp = client.get(
            f"/api/v1/evaluations/embeddings/abtest/{test_id}/export?format=json",
            headers=headers,
        )
        assert export_resp.status_code == 200, export_resp.text
        assert_written("evaluation_export")

        delete_resp = client.delete(
            f"/api/v1/evaluations/embeddings/abtest/{test_id}",
            headers=headers,
        )
        assert delete_resp.status_code == 200, delete_resp.text
        assert_written("evaluation_delete")

    reset_settings()
