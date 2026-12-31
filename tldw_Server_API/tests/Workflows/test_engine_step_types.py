import time
import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.main import app
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.api.v1.endpoints import workflows as wf_mod
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user


pytestmark = pytest.mark.integration


@pytest.fixture()
def client_with_wf(tmp_path, auth_headers):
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
        )

    def override_db():

        return db

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[wf_mod._get_db] = override_db

    with TestClient(app, headers=auth_headers) as client:
        yield client

    app.dependency_overrides.clear()


def _wait_for_status(
    client: TestClient,
    run_id: str,
    statuses: set[str],
    timeout_s: float = 30.0,
) -> dict:
    deadline = time.monotonic() + timeout_s
    last_response = None
    last_data = None
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/workflows/runs/{run_id}")
        last_response = response
        if response.status_code == 404:
            time.sleep(0.05)
            continue
        assert response.status_code == 200, response.text
        data = response.json()
        assert isinstance(data, dict)
        assert "status" in data, data
        last_data = data
        if data["status"] in statuses:
            return data
        time.sleep(0.02)
    response = client.get(f"/api/v1/workflows/runs/{run_id}")
    if response.status_code == 404 and last_response is not None:
        response = last_response
    assert response.status_code == 200, response.text
    data = response.json()
    assert "status" in data, data
    pytest.fail(
        f"workflow run {run_id} did not reach {sorted(statuses)} within {timeout_s}s; "
        f"last_data={last_data or data}"
    )


def _wait_for_terminal(client: TestClient, run_id: str, timeout_s: float = 30.0):
    return _wait_for_status(client, run_id, {"succeeded", "failed", "cancelled"}, timeout_s)


def test_delay_step_then_log_succeeds(client_with_wf: TestClient):
    client = client_with_wf
    definition = {
        "name": "delay-log",
        "version": 1,
        "steps": [
            {"id": "d1", "type": "delay", "config": {"milliseconds": 10}},
            {"id": "l1", "type": "log", "config": {"message": "Done for {{ inputs.name || '' }}", "level": "info"}},
        ],
    }
    wid = client.post("/api/v1/workflows", json=definition).json()["id"]
    run_id = client.post(
        f"/api/v1/workflows/{wid}/run",
        json={"inputs": {"name": "Alice"}},
        params={"mode": "sync"},
    ).json()["run_id"]
    data = _wait_for_terminal(client, run_id)
    assert data["status"] == "succeeded"
    # Final outputs should be from the last step (log)
    assert (data.get("outputs") or {}).get("logged") is True
    assert "Alice" in (data.get("outputs") or {}).get("message", "")


def test_wait_for_approval_then_resume(client_with_wf: TestClient):
    client = client_with_wf
    # Flow: log -> wait_for_approval -> log
    definition = {
        "name": "approval-flow",
        "version": 1,
        "steps": [
            {"id": "l1", "type": "log", "config": {"message": "Start", "level": "info"}},
            {
                "id": "w1",
                "type": "wait_for_approval",
                "config": {"instructions": "Approve to continue", "assigned_to_user_id": 1},
            },
            {"id": "l2", "type": "log", "config": {"message": "Approved by {{ inputs.name }}", "level": "info"}},
        ],
    }
    wid = client.post("/api/v1/workflows", json=definition).json()["id"]
    run_id = client.post(f"/api/v1/workflows/{wid}/run", json={"inputs": {"name": "Nina"}}).json()["run_id"]
    waiting = _wait_for_status(
        client,
        run_id,
        {"waiting_human", "waiting_approval", "failed", "cancelled"},
    )
    assert waiting.get("status") in {"waiting_human", "waiting_approval"}, waiting
    # Approve step w1 and resume (use Approvals endpoint)
    r = client.post(f"/api/v1/workflows/runs/{run_id}/steps/w1/approve", json={"comment": "ok"})
    assert r.status_code == 200
    data = _wait_for_terminal(client, run_id)
    assert data["status"] == "succeeded"
    assert "Nina" in (data.get("outputs") or {}).get("message", "")


def test_log_only_outputs_shape(client_with_wf: TestClient):
    client = client_with_wf
    definition = {
        "name": "log-only",
        "version": 1,
        "steps": [
            {"id": "l1", "type": "log", "config": {"message": "Hello {{ inputs.name }}", "level": "debug"}},
        ],
    }
    wid = client.post("/api/v1/workflows", json=definition).json()["id"]
    run_id = client.post(f"/api/v1/workflows/{wid}/run", json={"inputs": {"name": "Bob"}}).json()["run_id"]
    data = _wait_for_terminal(client, run_id)
    assert data["status"] == "succeeded"
    out = data.get("outputs") or {}
    db = app.dependency_overrides[wf_mod._get_db]()
    assert out.get("logged") is True, str(
        {
            "response": data,
            "persisted_run": db.get_run(run_id),
            "step_runs": db.list_step_runs(run_id=run_id),
            "attempts": db.list_step_attempts(run_id=run_id, step_id="l1"),
            "events": db.get_events(run_id),
        }
    )
    assert out.get("level") == "debug"
    assert out.get("message", "").endswith("Bob")


def test_log_only_run_persists_canonical_attempt_row(client_with_wf: TestClient):
    client = client_with_wf
    definition = {
        "name": "log-only-attempt-row",
        "version": 1,
        "steps": [
            {"id": "l1", "type": "log", "config": {"message": "Hello {{ inputs.name }}", "level": "info"}},
        ],
    }
    wid = client.post("/api/v1/workflows", json=definition).json()["id"]
    run_id = client.post(f"/api/v1/workflows/{wid}/run", json={"inputs": {"name": "Ivy"}}).json()["run_id"]
    data = _wait_for_terminal(client, run_id)
    assert data["status"] == "succeeded"

    db = app.dependency_overrides[wf_mod._get_db]()
    attempts = db.list_step_attempts(run_id=run_id, step_id="l1")
    assert len(attempts) == 1
    assert attempts[0]["attempt_number"] == 1
    assert attempts[0]["status"] == "succeeded"
    assert attempts[0]["ended_at"] is not None


def test_step_types_include_deep_research(client_with_wf: TestClient):
    client = client_with_wf
    r = client.get("/api/v1/workflows/step-types")
    assert r.status_code == 200
    payload = r.json()
    deep_research = next((item for item in payload if item.get("name") == "deep_research"), None)
    assert deep_research is not None
    assert "does not wait for completion" in (deep_research.get("description") or "")
    schema = deep_research.get("schema") or {}
    properties = schema.get("properties") or {}
    assert "query" in properties
    assert "source_policy" in properties
    assert "autonomy_mode" in properties
    assert "limits_json" in properties
    assert "provider_overrides" in properties
    assert "save_artifact" in properties


def test_step_types_include_deep_research_wait(client_with_wf: TestClient):
    client = client_with_wf
    r = client.get("/api/v1/workflows/step-types")
    assert r.status_code == 200
    payload = r.json()
    deep_research_wait = next((item for item in payload if item.get("name") == "deep_research_wait"), None)
    assert deep_research_wait is not None
    assert "waits for a launched deep-research run" in (deep_research_wait.get("description") or "")
    schema = deep_research_wait.get("schema") or {}
    properties = schema.get("properties") or {}
    assert "run_id" in properties
    assert "run" in properties
    assert "include_bundle" in properties
    assert "fail_on_cancelled" in properties
    assert "fail_on_failed" in properties
    assert "poll_interval_seconds" in properties
    assert "save_artifact" in properties


def test_step_types_include_deep_research_load_bundle(client_with_wf: TestClient):
    client = client_with_wf
    r = client.get("/api/v1/workflows/step-types")
    assert r.status_code == 200
    payload = r.json()
    deep_research_load_bundle = next(
        (item for item in payload if item.get("name") == "deep_research_load_bundle"),
        None,
    )
    assert deep_research_load_bundle is not None
    assert "completed deep research run" in (deep_research_load_bundle.get("description") or "")
    schema = deep_research_load_bundle.get("schema") or {}
    properties = schema.get("properties") or {}
    assert "run_id" in properties
    assert "run" in properties
    assert "save_artifact" in properties


def test_on_failure_routing_to_log(client_with_wf: TestClient, failing_prompt_adapter):
    client = client_with_wf
    # First step intentionally fails; on_failure routes to log step
    definition = {
        "name": "fail-then-log",
        "version": 1,
        "steps": [
            {"id": "p1", "type": "prompt", "config": {"template": "ordinary"}, "on_failure": "l1"},
            {"id": "l1", "type": "log", "config": {"message": "Fallback for {{ inputs.name }}", "level": "info"}},
        ],
    }
    wid = client.post("/api/v1/workflows", json=definition).json()["id"]
    run_id = client.post(f"/api/v1/workflows/{wid}/run", json={"inputs": {"name": "Zoe"}}).json()["run_id"]
    data = _wait_for_terminal(client, run_id)
    assert data["status"] == "succeeded"
    failing_prompt_adapter.assert_awaited_once()
    out = data.get("outputs") or {}
    assert out.get("logged") is True
    assert "Zoe" in out.get("message", "")
