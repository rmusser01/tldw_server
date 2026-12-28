"""A Human Approval step without an approver waits for the person who started the run."""

import time
from collections.abc import Generator
from pathlib import Path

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
from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine
from tldw_Server_API.app.main import app

pytestmark = [pytest.mark.integration, pytest.mark.unit]

_PERMISSIONS = [WORKFLOWS_RUNS_READ, WORKFLOWS_RUNS_CONTROL]


@pytest.fixture()
def wf_client(
    tmp_path: Path,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, dict[str, int], WorkflowsDatabase], None, None]:
    """TestClient whose caller is a non-admin user; state["id"] switches the caller."""
    base = tmp_path / "user_databases"
    base.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base))
    monkeypatch.setenv("TEST_MODE", "1")
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    state = {"id": 1}

    async def override_user() -> User:
        uid = state["id"]
        return User(
            id=uid,
            username=f"user{uid}",
            email=f"user{uid}@example.com",
            is_active=True,
            is_admin=False,
            tenant_id="default",
            roles=["user"],
            permissions=_PERMISSIONS,
        )

    async def override_principal() -> AuthPrincipal:
        uid = state["id"]
        return AuthPrincipal(
            kind="user",
            user_id=uid,
            username=f"user{uid}",
            email=f"user{uid}@example.com",
            roles=["user"],
            permissions=_PERMISSIONS,
        )

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_auth_principal] = override_principal
    app.dependency_overrides[wf_mod._get_db] = lambda: db

    with TestClient(app, headers=auth_headers) as client:
        yield client, state, db

    app.dependency_overrides.clear()


def _definition(name: str, config: dict) -> dict:
    return {
        "name": name,
        "version": 1,
        "steps": [{"id": "w1", "type": "wait_for_approval", "config": config}],
    }


def _run_until_waiting(client: TestClient, definition: dict, inputs: dict | None = None) -> str:
    created = client.post("/api/v1/workflows", json=definition)
    assert created.status_code == 201, created.text
    wid = created.json()["id"]
    started = client.post(f"/api/v1/workflows/{wid}/run", json={"inputs": inputs or {}})
    assert started.status_code in (200, 202), started.text
    run_id = started.json()["run_id"]
    deadline = time.monotonic() + 15
    data: dict = {}
    while time.monotonic() < deadline:
        data = client.get(f"/api/v1/workflows/runs/{run_id}").json()
        if data["status"] in ("waiting_approval", "failed", "cancelled", "succeeded"):
            break
        time.sleep(0.1)
    assert data["status"] == "waiting_approval", data
    return run_id


def _assert_starter_alone_can_approve(client, state, db, run_id: str) -> None:
    run = db.get_run(run_id)
    step_run = db.get_latest_step_run(run_id=run_id, step_id="w1")
    assert step_run["assigned_to"] == run.user_id == str(state["id"])

    state["id"] = 2  # another non-admin user must not be able to approve
    other = client.post(f"/api/v1/workflows/runs/{run_id}/steps/w1/approve", json={})
    assert other.status_code == 404, other.text

    state["id"] = int(run.user_id)
    ok = client.post(f"/api/v1/workflows/runs/{run_id}/steps/w1/approve", json={})
    assert ok.status_code == 200, ok.text


def test_definition_without_approver_is_accepted(wf_client) -> None:
    client, _, _ = wf_client
    resp = client.post("/api/v1/workflows", json=_definition("no-approver", {}))
    assert resp.status_code == 201, resp.text
    assert resp.json()["name"] == "no-approver"


def test_null_approver_is_accepted_at_save(wf_client) -> None:
    client, _, _ = wf_client
    resp = client.post(
        "/api/v1/workflows", json=_definition("null-approver", {"assigned_to_user_id": None})
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["name"] == "null-approver"


def test_step_types_do_not_require_an_approver(wf_client) -> None:
    client, _, _ = wf_client
    resp = client.get("/api/v1/workflows/step-types")
    assert resp.status_code == 200, resp.text
    by_name = {s["name"]: s for s in resp.json()}
    for name in ("wait_for_human", "wait_for_approval"):
        schema = by_name[name]["schema"]
        assert "assigned_to_user_id" not in (schema.get("required") or [])
        assert schema["properties"]["assigned_to_user_id"]["description"] == (
            "Who can approve. Leave empty to assign the person who starts the run."
        )


def test_run_without_approver_waits_for_its_starter_who_can_approve(wf_client) -> None:
    client, state, db = wf_client
    run_id = _run_until_waiting(client, _definition("default-approver", {}))
    _assert_starter_alone_can_approve(client, state, db, run_id)


@pytest.mark.parametrize("inputs", [{}, {"reviewer_user_id": None}])
def test_blank_template_approver_is_stored_as_the_run_user(wf_client, inputs: dict) -> None:
    client, state, db = wf_client
    definition = _definition(
        "blank-template-approver",
        {"assigned_to_user_id": "{{ inputs.reviewer_user_id }}"},
    )
    run_id = _run_until_waiting(client, definition, inputs)
    _assert_starter_alone_can_approve(client, state, db, run_id)


def test_explicit_approver_is_kept(tmp_path: Path) -> None:
    engine = WorkflowEngine(WorkflowsDatabase(str(tmp_path / "wf.db")))
    got = engine._resolve_assigned_to("wait_for_human", {"assigned_to_user_id": 42}, {"user_id": "7"})
    assert got == "42"


def test_rendered_template_approver_is_kept(tmp_path: Path) -> None:
    engine = WorkflowEngine(WorkflowsDatabase(str(tmp_path / "wf.db")))
    got = engine._resolve_assigned_to(
        "wait_for_human",
        {"assigned_to_user_id": "{{ inputs.reviewer_user_id }}"},
        {"user_id": "7", "inputs": {"reviewer_user_id": 9}},
    )
    assert got == "9"
