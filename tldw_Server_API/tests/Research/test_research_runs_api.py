from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import research_runs
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Research.jobs import enqueue_research_phase_job
from tldw_Server_API.app.core.Research.phase_dispatch import new_phase_dispatch
from tldw_Server_API.app.core.Research.phase_jobs import adopt_bound_legacy_dispatch
from tldw_Server_API.app.core.Research.service import ResearchService


class DummyJobs:
    def __init__(self):
        self.next_id = 10

    def create_job(self, **kwargs):
        self.next_id += 1
        return {"id": self.next_id, "uuid": f"job-{self.next_id}", "status": "queued", **kwargs}

    def cancel_job(self, job_id: int, *, reason: str | None = None):
        return True


def _research_client(tmp_path, manager=None):
    service = ResearchService(
        research_db_path=tmp_path / "research.db",
        outputs_dir=tmp_path / "outputs",
        job_manager=manager if manager is not None else DummyJobs(),
    )
    app = FastAPI()
    app.include_router(research_runs.router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[research_runs.get_research_service] = lambda: service
    return TestClient(app), service


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("recovery", ["request", "before_queue", "after_queue"])
def test_queued_research_cancel_closes_queue_and_event_stream(tmp_path, legacy, recovery):
    manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    client, service = _research_client(tmp_path, manager)
    db = service._db_for_user("1")
    if legacy:
        run = db.create_session(
            owner_user_id="1", query="Observatory", source_policy="web", autonomy_mode="manual", limits_json={}
        )
        job = enqueue_research_phase_job(jm=manager, owner_user_id="1", session_id=run.id, phase=run.phase)
        run = db.update_phase(run.id, phase=run.phase, status="queued", active_job_id=str(job["id"]))
    else:
        run = service.create_session(owner_user_id="1", query="Observatory", source_policy="web", autonomy_mode="manual")
    job_id = int(run.active_job_id)
    path = f"/api/v1/research/runs/{run.id}"
    if recovery != "request":
        db.update_control_state(run.id, control_state="cancel_requested")
        if recovery == "after_queue":
            manager.cancel_job(job_id, reason="research_cancel_requested")
        client, _ = _research_client(tmp_path, JobManager(tmp_path / "jobs.db", backend="sqlite"))
    with client:
        response = client.post(f"{path}/cancel") if recovery == "request" else client.get(path)
        assert response.status_code == 200
        assert response.json()["status"] == "cancelled"
        observed = db.get_session(run.id)
        assert (observed.control_state, observed.active_job_id) == ("cancelled", None)
        assert manager.get_job(job_id)["status"] == "cancelled"
        assert manager.acquire_next_job(domain="research", queue="default", worker_id="research-test", lease_seconds=5) is None
        assert client.post(f"{path}/cancel").status_code == 400
        stream = client.get(f"{path}/events/stream")
        assert stream.text.count("event: terminal") == 1
        assert stream.text.count("[DONE]") == 1
    events = db.list_run_events_after(owner_user_id="1", session_id=run.id, after_id=0)
    assert sum(event.event_type == "terminal" for event in events) == 1


def test_cancel_cannot_overwrite_a_finished_run(tmp_path, monkeypatch):
    manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    client, service = _research_client(tmp_path, manager)
    run = service.create_session(owner_user_id="1", query="Observatory", source_policy="web", autonomy_mode="manual")
    db = service._db_for_user("1")
    cancel = manager.cancel_job

    def worker_finishes(job_id, **kwargs):
        claimed = manager.acquire_next_job(domain="research", queue="default", worker_id="finishing", lease_seconds=5)
        db.update_phase(run.id, phase="completed", status="completed", control_state="running", active_job_id=None)
        manager.complete_job(job_id, expected_uuid=claimed["uuid"], worker_id="finishing", lease_id=claimed["lease_id"])
        return cancel(job_id, **kwargs)

    monkeypatch.setattr(manager, "cancel_job", worker_finishes)
    with client:
        response = client.post(f"/api/v1/research/runs/{run.id}/cancel")
    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    current = db.get_session(run.id)
    assert (current.control_state, current.active_job_id) == ("running", None)
    assert manager.get_job(int(run.active_job_id))["status"] == "completed"


def test_late_cancel_acknowledgement_preserves_the_successor(tmp_path, monkeypatch):
    manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    client, service = _research_client(tmp_path, manager)
    run = service.create_session(owner_user_id="1", query="Observatory", source_policy="web", autonomy_mode="manual")
    db = service._db_for_user("1")
    cancel = manager.cancel_job

    def advance_phase(job_id, **kwargs):
        acknowledgement = cancel(job_id, **kwargs)
        dispatch = new_phase_dispatch("collecting")
        successor = enqueue_research_phase_job(
            jm=manager, owner_user_id="1", session_id=run.id, phase="collecting", phase_dispatch=dispatch
        )
        db.compare_and_set_phase(
            db.get_session(run.id), phase="collecting", status="queued", control_state="running",
            active_job_id=str(successor["id"]), phase_dispatch_json={**dispatch, "job_uuid": successor["uuid"]},
        )
        return acknowledgement

    monkeypatch.setattr(manager, "cancel_job", advance_phase)
    with client:
        response = client.post(f"/api/v1/research/runs/{run.id}/cancel")
    assert response.status_code == 200
    current = db.get_session(run.id)
    assert (current.phase, current.control_state) == ("collecting", "running")
    assert manager.get_job(int(current.active_job_id))["status"] == "queued"
    events = db.list_run_events_after(owner_user_id="1", session_id=run.id, after_id=0)
    assert all(event.event_type != "terminal" for event in events)


def test_cancellation_racing_the_initial_job_binding_settles_both_records(tmp_path, monkeypatch):
    manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    client, service = _research_client(tmp_path, manager)
    db = service._db_for_user("1")
    run = db.create_session(
        owner_user_id="1", query="Observatory", source_policy="web", autonomy_mode="manual", limits_json={}
    )
    db.compare_and_set_phase(
        run, phase=run.phase, status=run.status, control_state=run.control_state,
        active_job_id=None, phase_dispatch_json=new_phase_dispatch(run.phase),
    )
    get_owned = service._get_owned_session
    claimed = []

    def observe_then_bind(**kwargs):
        observed = get_owned(**kwargs)
        if not claimed:
            other = ResearchService(research_db_path=tmp_path / "research.db", outputs_dir=tmp_path, job_manager=manager)
            claimed.append(other.get_session(owner_user_id="1", session_id=run.id).active_job_id)
        return observed

    monkeypatch.setattr(service, "_get_owned_session", observe_then_bind)
    with client:
        response = client.post(f"/api/v1/research/runs/{run.id}/cancel")
    assert response.json()["status"] == "cancelled"
    assert manager.get_job(int(claimed[0]))["status"] == "cancelled"
    events = db.list_run_events_after(owner_user_id="1", session_id=run.id, after_id=0)
    assert sum(event.event_type == "terminal" for event in events) == 1


@pytest.mark.parametrize("claimed", [False, True])
def test_cancellation_racing_legacy_dispatch_adoption_records_cancellation(tmp_path, monkeypatch, claimed):
    manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    client, service = _research_client(tmp_path, manager)
    db = service._db_for_user("1")
    run = db.create_session(
        owner_user_id="1", query="Observatory", source_policy="web", autonomy_mode="manual", limits_json={}
    )
    job = enqueue_research_phase_job(jm=manager, owner_user_id="1", session_id=run.id, phase=run.phase)
    run = db.update_phase(run.id, phase=run.phase, status="queued", active_job_id=str(job["id"]))
    assert run.phase_dispatch_json == {}
    get_owned = service._get_owned_session
    adopted = []

    def observe_then_adopt(**kwargs):
        observed = get_owned(**kwargs)
        if not adopted:
            active_job = (
                manager.acquire_next_job(domain="research", queue="default", worker_id="adopting", lease_seconds=30)
                if claimed
                else job
            )
            adopted.append(active_job)
            adopt_bound_legacy_dispatch(db, observed, active_job)
        return observed

    monkeypatch.setattr(service, "_get_owned_session", observe_then_adopt)
    with client:
        response = client.post(f"/api/v1/research/runs/{run.id}/cancel")
    assert response.status_code == 200
    current = db.get_session(run.id)
    if claimed:
        assert response.json()["control_state"] == "cancel_requested"
        assert (current.control_state, current.active_job_id) == ("cancel_requested", str(job["id"]))
        assert current.phase_dispatch_json["job_uuid"] == job["uuid"]
        stored_job = manager.get_job(job["id"])
        assert (stored_job["status"], stored_job["lease_id"]) == ("processing", adopted[0]["lease_id"])
    else:
        assert response.json()["status"] == "cancelled"
        assert (current.status, current.control_state, current.active_job_id) == ("cancelled", "cancelled", None)
        assert manager.get_job(job["id"])["status"] == "cancelled"
        events = db.list_run_events_after(owner_user_id="1", session_id=run.id, after_id=0)
        assert sum(event.event_type == "terminal" for event in events) == 1


@pytest.mark.parametrize("legacy", [False, True])
def test_cancellation_racing_pause_parking_cancels_the_run(tmp_path, monkeypatch, legacy):
    manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    client, service = _research_client(tmp_path, manager)
    db = service._db_for_user("1")
    if legacy:
        run = db.create_session(
            owner_user_id="1", query="Observatory", source_policy="web", autonomy_mode="manual", limits_json={}
        )
        job = enqueue_research_phase_job(jm=manager, owner_user_id="1", session_id=run.id, phase=run.phase)
        db.update_phase(run.id, phase=run.phase, status="queued", active_job_id=str(job["id"]))
    else:
        run = service.create_session(owner_user_id="1", query="Observatory", source_policy="web", autonomy_mode="manual")
        job = manager.get_job(int(run.active_job_id))
    paused = service.pause_run(owner_user_id="1", session_id=run.id)
    assert paused.control_state == "pause_requested"
    get_owned = service._get_owned_session
    parked = []

    def observe_then_park(**kwargs):
        observed = get_owned(**kwargs)
        if not parked:
            parked.append(True)
            base = adopt_bound_legacy_dispatch(db, observed, job) if legacy else observed
            result = db.compare_and_set_phase(
                base,
                phase=base.phase,
                status=base.status,
                control_state="paused",
                active_job_id=None,
                phase_dispatch_json=base.phase_dispatch_json,
            )
            assert result is not None
        return observed

    monkeypatch.setattr(service, "_get_owned_session", observe_then_park)
    with client:
        response = client.post(f"/api/v1/research/runs/{run.id}/cancel")
    assert response.status_code == 200
    assert response.json()["status"] == "cancelled"
    current = db.get_session(run.id)
    assert (current.status, current.control_state, current.active_job_id) == ("cancelled", "cancelled", None)
    events = db.list_run_events_after(owner_user_id="1", session_id=run.id, after_id=0)
    assert sum(event.event_type == "terminal" for event in events) == 1


@pytest.mark.parametrize("window", ["before_admission", "before_binding", "lost_ack"])
def test_unbound_research_cancel_retires_only_its_admission(tmp_path, monkeypatch, window):
    manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    client, service = _research_client(tmp_path, manager)
    create_job = manager.create_job
    admitted = []

    def admit(**kwargs):
        run_id = kwargs["payload"]["session_id"]
        if window == "before_admission":
            service.cancel_run(owner_user_id="1", session_id=run_id)
        job = create_job(**kwargs)
        admitted.append((run_id, job["id"]))
        if window == "lost_ack":
            raise ConnectionError("Lost admission acknowledgement")
        if window == "before_binding":
            service.cancel_run(owner_user_id="1", session_id=run_id)
        return job

    monkeypatch.setattr(manager, "create_job", admit)
    if window == "lost_ack":
        with pytest.raises(ConnectionError):
            service.create_session(owner_user_id="1", query="Observatory", source_policy="web", autonomy_mode="manual")
        service.cancel_run(owner_user_id="1", session_id=admitted[0][0])
    else:
        service.create_session(owner_user_id="1", query="Observatory", source_policy="web", autonomy_mode="manual")
    (run_id, job_id), = admitted
    assert manager.get_job(job_id)["status"] == "cancelled"
    with client:
        assert client.get(f"/api/v1/research/runs/{run_id}").json()["status"] == "cancelled"
    events = service._db_for_user("1").list_run_events_after(owner_user_id="1", session_id=run_id, after_id=0)
    assert sum(event.event_type == "terminal" for event in events) == 1


def test_claimed_research_job_keeps_its_lease_during_cooperative_cancel(tmp_path):
    manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    client, service = _research_client(tmp_path, manager)
    run = service.create_session(owner_user_id="1", query="Observatory", source_policy="web", autonomy_mode="manual")
    job = manager.acquire_next_job(domain="research", queue="default", worker_id="working", lease_seconds=30)
    with client:
        cancelled = client.post(f"/api/v1/research/runs/{run.id}/cancel")
        assert cancelled.json()["control_state"] == "cancel_requested"
    current = manager.get_job(job["id"])
    assert (current["status"], current["lease_id"]) == ("processing", job["lease_id"])


def test_research_runs_list_supports_status_offset_and_session_filter(tmp_path):
    client, service = _research_client(tmp_path)
    with client:
        first = client.post("/api/v1/research/runs", json={"query": "First research"}).json()
        second = client.post("/api/v1/research/runs", json={"query": "Second research"}).json()
        service._db_for_user("1").update_status_with_event(
            first["id"],
            status="cancelled",
            owner_user_id="1",
            event_type="status",
            event_payload={"id": first["id"], "status": "cancelled"},
            phase="drafting_plan",
            control_state="cancelled",
            active_job_id=None,
        )

        cancelled = client.get("/api/v1/research/runs", params={"status": "cancelled", "limit": 10})
        assert cancelled.status_code == 200
        assert [item["id"] for item in cancelled.json()] == [first["id"]]

        offset = client.get("/api/v1/research/runs", params={"offset": 1, "limit": 1})
        assert offset.status_code == 200
        assert [item["id"] for item in offset.json()] == [first["id"]]

        filtered = client.get("/api/v1/research/runs", params={"session_id": second["id"], "limit": 10})
        assert filtered.status_code == 200
        assert [item["id"] for item in filtered.json()] == [second["id"]]


def test_delete_research_run_removes_it_from_server_listing(tmp_path):
    client, _service = _research_client(tmp_path)
    with client:
        created = client.post("/api/v1/research/runs", json={"query": "Disposable research"}).json()

        delete_response = client.delete(f"/api/v1/research/runs/{created['id']}")

        assert delete_response.status_code == 200
        assert delete_response.json() == {"deleted": True}
        list_response = client.get("/api/v1/research/runs", params={"limit": 10})
        assert list_response.status_code == 200
        assert all(item["id"] != created["id"] for item in list_response.json())


def test_research_stream_disables_intermediary_compression(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("RESEARCH_RUNS_SSE_TEST_MAX_SECONDS", "0.02")
    client, _service = _research_client(tmp_path)
    with client:
        run = client.post("/api/v1/research/runs", json={"query": "Rowan Observatory"}).json()
        response = client.get(f"/api/v1/research/runs/{run['id']}/events/stream")
        assert response.status_code == 200  # nosec B101 # Pytest regression checks SSE delivery and checkpoint integrity.
        assert "no-cache" in response.headers["cache-control"]  # nosec B101 # Pytest regression checks SSE delivery and checkpoint integrity.
        assert "no-transform" in response.headers["cache-control"]  # nosec B101 # Pytest regression checks SSE delivery and checkpoint integrity.
        assert response.headers["x-accel-buffering"] == "no"  # nosec B101 # Pytest regression checks SSE delivery and checkpoint integrity.


@pytest.mark.parametrize("live", [False, True])
def test_research_stream_current_checkpoint_keeps_reviewable_proposal(tmp_path, monkeypatch, live):
    import json

    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("RESEARCH_RUNS_SSE_TEST_MAX_SECONDS", "0.2")
    monkeypatch.setenv("RESEARCH_RUNS_SSE_POLL_INTERVAL", "0.01")
    client, service = _research_client(tmp_path)
    proposal = {"query": "Rowan Observatory", "focus_areas": ["telescope"], "stop_criteria": {"min_cited_sections": 1}}
    with client:
        run = client.post("/api/v1/research/runs", json={"query": proposal["query"]}).json()
        db = service._db_for_user("1")
        checkpoints = []

        def publish():
            checkpoint = db.create_checkpoint(
                session_id=run["id"], checkpoint_type="plan_review", proposed_payload=proposal
            )
            db.update_phase(run["id"], phase="awaiting_plan_review", status="waiting_human", active_job_id=None)
            db.record_run_event(
                owner_user_id="1",
                session_id=run["id"],
                event_type="checkpoint",
                event_payload=service._checkpoint_event_payload(checkpoint=checkpoint, phase="awaiting_plan_review"),
                phase="awaiting_plan_review",
            )
            checkpoints.append(checkpoint)

        if live:
            list_events = service.list_run_events_after
            reads = 0

            def events_after(**kwargs):
                nonlocal reads
                reads += 1
                if reads == 2:
                    publish()
                return list_events(**kwargs)

            monkeypatch.setattr(service, "list_run_events_after", events_after)
        else:
            publish()
        response = client.get(f"/api/v1/research/runs/{run['id']}/events/stream")
        events = [
            json.loads(line.removeprefix("data: "))
            for frame in response.text.split("\n\n")
            if "event: checkpoint" in frame
            for line in frame.splitlines()
            if line.startswith("data: ")
        ]
        assert len(events) == len(checkpoints) == 1  # nosec B101 # Pytest regression checks SSE delivery and checkpoint integrity.
        assert events[0]["checkpoint_id"] == checkpoints[0].id  # nosec B101 # Pytest regression checks SSE delivery and checkpoint integrity.
        assert events[0].get("proposed_payload") == proposal  # nosec B101 # Pytest regression checks SSE delivery and checkpoint integrity.
        assert db.get_checkpoint(checkpoints[0].id).status == "pending"  # nosec B101 # Pytest regression checks SSE delivery and checkpoint integrity.
