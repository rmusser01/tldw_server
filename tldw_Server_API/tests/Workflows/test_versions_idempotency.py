import time

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import workflows as wf_mod
from tldw_Server_API.app.core.AuthNZ.permissions import (
    WORKFLOWS_RUNS_CONTROL,
    WORKFLOWS_RUNS_READ,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.main import app

pytestmark = pytest.mark.integration


@pytest.fixture()
def client_with_wf(tmp_path, auth_headers, request, monkeypatch):
    uses_dual_backend = "workflows_dual_backend_db" in request.fixturenames
    if uses_dual_backend:
        _, db = request.getfixturevalue("workflows_dual_backend_db")
    else:
        db = WorkflowsDatabase(str(tmp_path / "wf.db"))

    async def override_user():
        return User(
            id=1,
            username="tester",
            email="t@e.com",
            is_active=True,
            is_admin=True,
            tenant_id="default",
            roles=["admin"],
            permissions=[WORKFLOWS_RUNS_READ, WORKFLOWS_RUNS_CONTROL],
        )

    async def override_principal():
        return AuthPrincipal(
            kind="user",
            user_id=1,
            username="tester",
            email="t@e.com",
            roles=["admin"],
            permissions=[WORKFLOWS_RUNS_READ, WORKFLOWS_RUNS_CONTROL],
        )

    def override_db():

        return db

    monkeypatch.setitem(app.dependency_overrides, get_request_user, override_user)
    monkeypatch.setitem(app.dependency_overrides, get_auth_principal, override_principal)
    monkeypatch.setitem(app.dependency_overrides, wf_mod._get_db, override_db)

    try:
        with TestClient(app, headers=auth_headers) as client:
            yield client
    finally:
        if not uses_dual_backend:
            db.close()


@pytest.mark.usefixtures("workflows_dual_backend_db")
def test_duplicate_definition_keeps_original_on_both_backends(
    client_with_wf: TestClient,
):
    """The duplicate create and version routes expose the same backend-neutral contract."""
    client = client_with_wf
    headers = {"X-TLDW-Expected-User-ID": "1"}
    definition = {
        "name": "Duplicate publication",
        "version": 1,
        "steps": [{"id": "s1", "type": "prompt", "config": {"template": "Original"}}],
    }

    created = client.post("/api/v1/workflows", json=definition, headers=headers)
    assert created.status_code == 201
    workflow_id = created.json()["id"]
    duplicate = {**definition, "description": "Must not replace the original"}
    for path, detail in (
        ("/api/v1/workflows", "Workflow with same name and version already exists"),
        (f"/api/v1/workflows/{workflow_id}/versions", "Workflow version already exists"),
    ):
        refused = client.post(path, json=duplicate, headers=headers)
        assert refused.status_code == 422
        assert refused.json() == {"detail": detail}

    listed = client.get("/api/v1/workflows", headers=headers)
    assert [row["id"] for row in listed.json()] == [workflow_id]
    stored = client.get(f"/api/v1/workflows/{workflow_id}", headers=headers)
    assert stored.json()["definition"]["description"] is None


def test_versioning_and_soft_delete(client_with_wf: TestClient):
    client = client_with_wf

    base_def = {
        "name": "ver-demo",
        "version": 1,
        "steps": [{"id": "s1", "type": "prompt", "config": {"template": "A"}}],
    }
    wid = client.post("/api/v1/workflows", json=base_def).json()["id"]

    v2 = {**base_def, "version": 2}
    r = client.post(f"/api/v1/workflows/{wid}/versions", json=v2)
    assert r.status_code == 201

    lst = client.get("/api/v1/workflows").json()
    names = [d["name"] for d in lst]
    assert "ver-demo" in names

    # Soft delete
    ddel = client.delete(f"/api/v1/workflows/{wid}")
    assert ddel.status_code == 200
    lst2 = client.get("/api/v1/workflows").json()
    # Deleted definition should be excluded
    assert not any(d["id"] == wid and d["is_active"] for d in lst2)


def test_idempotent_runs(client_with_wf: TestClient):
    client = client_with_wf
    db = app.dependency_overrides[wf_mod._get_db]()
    definition = {
        "name": "idem",
        "version": 1,
        "steps": [{"id": "s1", "type": "log", "config": {"message": "ok"}}],
    }
    saved_id = client.post("/api/v1/workflows", json=definition).json()["id"]
    for kind in ("saved", "adhoc"):
        for mode in ("sync", "async"):
            body = {"inputs": {"value": 1}, "idempotency_key": f"{kind}-{mode}", "validation_mode": "non-block"}
            if kind == "saved":
                path = f"/api/v1/workflows/{saved_id}/run"
            else:
                path = "/api/v1/workflows/run"
                body["definition"] = definition
            first = client.post(path, params={"mode": mode}, json=body)
            assert first.status_code == 200, first.text
            run_id = first.json()["run_id"]
            deadline = time.monotonic() + 5
            while db.get_run(run_id).status != "succeeded" and time.monotonic() < deadline:
                time.sleep(0.02)
            assert db.get_run(run_id).status == "succeeded"
            replay = client.post(path, params={"mode": mode}, json={**body, "inputs": {"value": 2}})
            assert replay.status_code == 200, replay.text
            result = replay.json()
            assert result["id"] == result["run_id"] == run_id
            assert result["workflow_id"] == (saved_id if kind == "saved" else None)
            assert result["user_id"] == "1"
            assert result["inputs"] == {"value": 1}
            assert result["status"] == "succeeded"
            assert result["definition_version"] == first.json()["definition_version"]
            # The legacy replay response leaves this optional field unset.
            assert result["validation_mode"] is None
            assert len(db.get_events(run_id, types=["run_started"])) == 1


def test_retry_from_failed_step(client_with_wf: TestClient):
    client = client_with_wf
    definition = {
        "name": "retry-fail-then-continue",
        "version": 1,
        "steps": [
            {"id": "s1", "type": "prompt", "config": {"template": "bad", "force_error": True}},
            {"id": "s2", "type": "prompt", "config": {"template": "OK"}},
        ],
    }
    wid = client.post("/api/v1/workflows", json=definition).json()["id"]
    run_id = client.post(f"/api/v1/workflows/{wid}/run", json={"inputs": {}}).json()["run_id"]

    # Wait until failed
    for _ in range(200):
        response = client.get(f"/api/v1/workflows/runs/{run_id}")
        assert response.status_code == 200, response.text
        data = response.json()
        if data["status"] in ("failed", "succeeded"):
            break
        time.sleep(0.02)
    assert data["status"] == "failed"

    # Retry must attempt s1 again; it cannot bypass the failed prerequisite.
    rr = client.post(f"/api/v1/workflows/runs/{run_id}/retry")
    assert rr.status_code == 200

    db = app.dependency_overrides[wf_mod._get_db]()
    for _ in range(200):
        data2 = client.get(f"/api/v1/workflows/runs/{run_id}").json()
        failed_steps = [row for row in db.list_step_runs(run_id=run_id) if row["step_id"] == "s1"]
        retried = len(failed_steps) == 2 and all(row["status"] == "failed" for row in failed_steps)
        # The step is recorded as failed just before its run is.
        if retried and data2["status"] == "failed":
            break
        time.sleep(0.02)
    assert data2["status"] == "failed"  # nosec B101 -- a failed prerequisite cannot become success by skipping.
    assert len(failed_steps) == 2  # nosec B101 -- original failure and actual retry remain recorded.
    assert not any(  # nosec B101 -- dependent stays blocked.
        row["step_id"] == "s2" for row in db.list_step_runs(run_id=run_id)
    )
