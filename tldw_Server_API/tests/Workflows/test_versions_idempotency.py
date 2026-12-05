import time
import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.main import app
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.api.v1.endpoints import workflows as wf_mod
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.core.AuthNZ.permissions import (
    WORKFLOWS_RUNS_CONTROL,
    WORKFLOWS_RUNS_READ,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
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

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_auth_principal] = override_principal
    app.dependency_overrides[wf_mod._get_db] = override_db

    with TestClient(app, headers=auth_headers) as client:
        yield client

    app.dependency_overrides.clear()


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
    definition = {
        "name": "idem",
        "version": 1,
        "steps": [{"id": "s1", "type": "prompt", "config": {"template": "X"}}],
    }
    wid = client.post("/api/v1/workflows", json=definition).json()["id"]

    body = {"inputs": {}, "idempotency_key": "key-1"}
    r1 = client.post(f"/api/v1/workflows/{wid}/run", json=body).json()
    r2 = client.post(f"/api/v1/workflows/{wid}/run", json=body).json()
    assert r1["run_id"] == r2["run_id"]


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
        # Read retry history before status so the original failure cannot satisfy completion.
        failed_steps = [row for row in db.list_step_runs(run_id=run_id) if row["step_id"] == "s1"]
        data2 = client.get(f"/api/v1/workflows/runs/{run_id}").json()
        if (
            data2["status"] == "failed"
            and len(failed_steps) == 2
            and all(row["status"] == "failed" for row in failed_steps)
        ):
            break
        time.sleep(0.02)
    else:
        raise AssertionError("Retry did not reach a failed run and two failed s1 attempts within the polling budget")
    assert data2["status"] == "failed"  # nosec B101 -- a failed prerequisite cannot become success by skipping.
    assert len(failed_steps) == 2  # nosec B101 -- original failure and actual retry remain recorded.
    assert not any(  # nosec B101 -- dependent stays blocked.
        row["step_id"] == "s2" for row in db.list_step_runs(run_id=run_id)
    )


class _RetryObservationResponse:
    """Return one closed HTTP snapshot without invoking an application route."""

    status_code = 200
    text = "closed retry observation"

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def json(self) -> dict:
        """Return a fresh response payload for the consumer."""
        return dict(self._payload)


class _RetryObservations:
    """Replay finite observations, making the first retry history visible immediately."""

    def __init__(self, retry_snapshots: tuple, initial_statuses: tuple = ("failed",)) -> None:
        self._retry_snapshots = retry_snapshots
        self._initial_statuses = initial_statuses
        self._step_rows = retry_snapshots[0][1]
        self.initial_reads = 0
        self.retry_reads = 0
        self.step_reads = 0
        self.retry_requested = False

    def post(self, path: str, json: dict | None = None) -> _RetryObservationResponse:
        """Accept only the three requests made by the retry consumer."""
        if path == "/api/v1/workflows":
            return _RetryObservationResponse({"id": "observed-workflow"})
        if path == "/api/v1/workflows/observed-workflow/run":
            return _RetryObservationResponse({"run_id": "observed-run"})
        if path == "/api/v1/workflows/runs/observed-run/retry":
            self.retry_requested = True
            return _RetryObservationResponse({})
        raise ValueError("Unexpected closed retry observation request")

    def get(self, path: str) -> _RetryObservationResponse:
        """Read the next HTTP status and expose its associated history."""
        if path != "/api/v1/workflows/runs/observed-run":
            raise ValueError("Unexpected closed retry observation request")
        if not self.retry_requested:
            index = min(self.initial_reads, len(self._initial_statuses) - 1)
            status = self._initial_statuses[index]
            self.initial_reads += 1
        else:
            index = min(self.retry_reads, len(self._retry_snapshots) - 1)
            status, self._step_rows = self._retry_snapshots[index]
            self.retry_reads += 1
        return _RetryObservationResponse({"status": status})

    def list_step_runs(self, *, run_id: str) -> list[dict]:
        """Return visible history, including before the first retry HTTP read."""
        if run_id != "observed-run":
            raise ValueError("Unexpected closed retry observation run")
        self.step_reads += 1
        return [{"step_id": step_id, "status": status} for step_id, status in self._step_rows]


def _replay_retry_observations(monkeypatch, observations: _RetryObservations) -> None:
    """Exercise the actual consumer with a scoped history dependency override."""
    with monkeypatch.context() as scoped:
        scoped.setitem(app.dependency_overrides, wf_mod._get_db, lambda: observations)
        test_retry_from_failed_step(observations)


def test_retry_observation_waits_for_the_terminal_run_snapshot(monkeypatch):
    failed_attempts = (("s1", "failed"), ("s1", "failed"))
    observations = _RetryObservations((("running", failed_attempts), ("failed", failed_attempts)))
    previous_overrides = app.dependency_overrides.copy()

    _replay_retry_observations(monkeypatch, observations)

    assert observations.retry_reads == 2
    assert app.dependency_overrides == previous_overrides


def test_retry_observation_waits_past_stale_initial_failure(monkeypatch):
    failed_attempts = (("s1", "failed"), ("s1", "failed"))
    observations = _RetryObservations(
        (("failed", failed_attempts[:1]), ("running", failed_attempts), ("failed", failed_attempts)),
        initial_statuses=("running", "failed"),
    )

    _replay_retry_observations(monkeypatch, observations)

    assert observations.initial_reads == 2
    assert observations.retry_reads == 3


@pytest.mark.parametrize("run_status", ("running", "succeeded"))
def test_retry_observation_rejects_an_unexpected_run_status(monkeypatch, run_status):
    failed_attempts = (("s1", "failed"), ("s1", "failed"))
    observations = _RetryObservations(((run_status, failed_attempts),))
    previous_overrides = app.dependency_overrides.copy()

    with pytest.raises(AssertionError):
        _replay_retry_observations(monkeypatch, observations)

    assert observations.retry_reads == 200
    assert observations.step_reads == 200
    assert app.dependency_overrides == previous_overrides


@pytest.mark.parametrize("attempt_count", (1, 3))
def test_retry_observation_rejects_missing_or_extra_attempts(monkeypatch, attempt_count):
    observations = _RetryObservations((("failed", (("s1", "failed"),) * attempt_count),))
    previous_overrides = app.dependency_overrides.copy()

    with pytest.raises(AssertionError):
        _replay_retry_observations(monkeypatch, observations)

    assert observations.retry_reads == 200
    assert observations.step_reads == 200
    assert app.dependency_overrides == previous_overrides


@pytest.mark.parametrize("dependent_status", ("failed", "succeeded"))
def test_retry_observation_rejects_dependent_execution(monkeypatch, dependent_status):
    rows = (("s1", "failed"), ("s1", "failed"), ("s2", dependent_status))
    observations = _RetryObservations((("failed", rows),))

    with pytest.raises(AssertionError):
        _replay_retry_observations(monkeypatch, observations)

    assert observations.retry_reads == 1
    assert observations.step_reads == 2


def test_retry_observation_preserves_the_initial_poll_limit(monkeypatch):
    failed_attempts = (("s1", "failed"), ("s1", "failed"))
    observations = _RetryObservations((("failed", failed_attempts),), initial_statuses=("running",))
    previous_overrides = app.dependency_overrides.copy()

    with pytest.raises(AssertionError):
        _replay_retry_observations(monkeypatch, observations)

    assert observations.initial_reads == 200
    assert observations.retry_reads == 0
    assert not observations.retry_requested
    assert app.dependency_overrides == previous_overrides


class _HistoryAdvancesRetry(_RetryObservations):
    """Expose the old failure until history reveals that the retry has run."""

    def __init__(self, *, terminal_arrives: bool = True) -> None:
        failed_attempts = (("s1", "failed"), ("s1", "failed"))
        super().__init__((("failed", failed_attempts),))
        self.terminal_arrives = terminal_arrives
        self.current_run_status = "failed"
        self.post_history_statuses = []

    def get(self, path: str) -> _RetryObservationResponse:
        """Observe retry progress only after the history read has advanced it."""
        response = super().get(path)
        if not self.retry_requested:
            return response
        if self.step_reads:
            self.current_run_status = "failed" if self.terminal_arrives and self.post_history_statuses else "running"
            self.post_history_statuses.append(self.current_run_status)
        return _RetryObservationResponse({"status": self.current_run_status})

    def list_step_runs(self, *, run_id: str) -> list[dict]:
        """Make two failed attempts visible while the current run is running."""
        rows = super().list_step_runs(run_id=run_id)
        if self.step_reads == 1:
            self.current_run_status = "running"
        return rows


def test_retry_observation_reads_run_status_after_retry_history(monkeypatch):
    observations = _HistoryAdvancesRetry()

    _replay_retry_observations(monkeypatch, observations)

    assert (
        observations.current_run_status == "failed"
    ), "The consumer accepted an old failure while the retry was running"
    assert observations.post_history_statuses == ["running", "failed"]
    assert observations.retry_reads == 2


def test_retry_observation_rejects_stale_failure_when_terminal_never_arrives(monkeypatch):
    observations = _HistoryAdvancesRetry(terminal_arrives=False)
    previous_overrides = app.dependency_overrides.copy()

    with pytest.raises(AssertionError):
        _replay_retry_observations(monkeypatch, observations)

    assert observations.current_run_status == "running"
    assert observations.retry_reads == 200
    assert observations.step_reads == 200
    assert observations.post_history_statuses == ["running"] * 200
    assert app.dependency_overrides == previous_overrides


@pytest.mark.parametrize("attempt_status", ("running", "succeeded"))
def test_retry_observation_rejects_a_nonfailed_retry_attempt(monkeypatch, attempt_status):
    rows = (("s1", "failed"), ("s1", attempt_status))
    observations = _RetryObservations((("failed", rows),))
    previous_overrides = app.dependency_overrides.copy()

    with pytest.raises(AssertionError):
        _replay_retry_observations(monkeypatch, observations)

    assert observations.retry_reads == 200
    assert observations.step_reads == 200
    assert app.dependency_overrides == previous_overrides
