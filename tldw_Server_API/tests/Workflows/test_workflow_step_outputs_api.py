"""GET /runs/{id}/steps returns each step's outputs, capped, and never 500s on bad stored text."""

import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import workflows as wf_mod
from tldw_Server_API.app.core.AuthNZ.permissions import WORKFLOWS_RUNS_CONTROL, WORKFLOWS_RUNS_READ
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.main import app

from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase

pytestmark = pytest.mark.integration


@pytest.fixture(params=("sqlite", "postgres"))
def workflow_db(request, tmp_path):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    db = WorkflowsDatabase(str(tmp_path / "workflows.db"), backend=backend)
    try:
        yield db
    finally:
        db.close()


@pytest.fixture()
def api_client(workflow_db, auth_headers, tmp_path, monkeypatch):
    """TestClient over workflow_db; state["id"] switches the non-admin caller."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    monkeypatch.setenv("TEST_MODE", "1")
    state = {"id": 1}
    perms = [WORKFLOWS_RUNS_READ, WORKFLOWS_RUNS_CONTROL]

    async def override_user() -> User:
        uid = state["id"]
        return User(
            id=uid, username=f"user{uid}", email=f"user{uid}@example.com", is_active=True,
            is_admin=False, tenant_id="default", roles=["user"], permissions=perms,
        )

    async def override_principal() -> AuthPrincipal:
        uid = state["id"]
        return AuthPrincipal(
            kind="user", user_id=uid, username=f"user{uid}", email=f"user{uid}@example.com",
            roles=["user"], permissions=perms,
        )

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_auth_principal] = override_principal
    app.dependency_overrides[wf_mod._get_db] = lambda: workflow_db
    with TestClient(app, headers=auth_headers) as client:
        yield client, state, workflow_db
    app.dependency_overrides.clear()


def _seed_step(db, outputs):
    run_id = uuid4().hex
    step_run_id = run_id + ":first:1"
    db.create_run(
        run_id=run_id, tenant_id="default", user_id="1", inputs={}, definition_version=1,
        definition_snapshot={"name": "outputs", "version": 1, "steps": []},
    )
    db.create_step_run(
        step_run_id=step_run_id, tenant_id="default", run_id=run_id, step_id="first",
        name="First", step_type="template_render", status="running", inputs={},
    )
    db.complete_step_run(step_run_id=step_run_id, status="succeeded", outputs=outputs)
    return run_id, step_run_id


def _step(client, run_id):
    resp = client.get(f"/api/v1/workflows/runs/{run_id}/steps")
    assert resp.status_code == 200, resp.text
    return resp.json()["steps"][0]


def test_run_steps_return_each_steps_outputs(api_client):
    client, _, db = api_client
    run_id, _ = _seed_step(db, {"text": "hello"})
    step = _step(client, run_id)
    assert step["outputs"] == {"text": "hello"}  # nosec B101 -- stored outputs are returned.
    assert step["outputs_truncated"] is False  # nosec B101 -- small outputs are not truncated.


def test_large_step_outputs_are_truncated_with_a_flag(api_client):
    client, _, db = api_client
    outputs = {"text": "x" * 70000}
    assert len(json.dumps(outputs)) > 65536  # nosec B101 -- fixture is over the cap.
    run_id, _ = _seed_step(db, outputs)
    step = _step(client, run_id)
    assert step["outputs"] is None  # nosec B101 -- over-cap outputs are withheld.
    assert step["outputs_truncated"] is True  # nosec B101 -- and flagged.


@pytest.mark.parametrize("outputs", ([1, 2], "text"))
def test_stored_outputs_of_any_shape_do_not_break_the_listing(api_client, outputs):
    client, _, db = api_client
    run_id, _ = _seed_step(db, outputs)
    assert _step(client, run_id)["outputs"] == outputs  # nosec B101 -- lists and strings come back as stored.


# SQLite only: a raw UPDATE through db._conn is not visible on the Postgres backend.
@pytest.mark.parametrize("workflow_db", ["sqlite"], indirect=True)
def test_invalid_stored_outputs_come_back_null(api_client):
    client, _, db = api_client
    run_id, step_run_id = _seed_step(db, {"text": "ok"})
    db._conn.execute("UPDATE workflow_step_runs SET outputs_json=? WHERE step_run_id=?", ("not json", step_run_id))
    step = _step(client, run_id)
    assert step["outputs"] is None  # nosec B101 -- invalid JSON yields null.
    assert step["outputs_truncated"] is False  # nosec B101 -- invalid is not truncated.


def test_another_users_run_steps_are_not_found(api_client):
    client, state, db = api_client
    run_id, _ = _seed_step(db, {"text": "private"})
    state["id"] = 2
    assert client.get(f"/api/v1/workflows/runs/{run_id}/steps").status_code == 404  # nosec B101 -- not the owner.
    assert client.get(f"/api/v1/workflows/runs/{run_id}").status_code == 404  # nosec B101 -- not the owner.
