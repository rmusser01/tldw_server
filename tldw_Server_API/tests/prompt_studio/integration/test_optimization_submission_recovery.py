"""Retry real optimization admissions and deliveries on SQLite and PostgreSQL."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_optimization as api
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import jobs_adapter

pytestmark = pytest.mark.integration
ROOT = "/api/v1/prompt-studio/optimizations"
HEADERS = {"Idempotency-Key": "launch-1"}


@pytest.fixture
def submission(prompt_studio_dual_backend_db, request, tmp_path, monkeypatch):
    """Give each run an empty real queue, including the PostgreSQL Jobs schema."""
    backend, db = prompt_studio_dual_backend_db
    if backend == "postgres":
        manager = JobManager(backend="postgres", db_url=request.getfixturevalue("pg_temp_db")["dsn"])
    else:
        manager = JobManager(backend="sqlite", db_path=tmp_path / "jobs.db")
    monkeypatch.setattr(jobs_adapter, "_jobs_manager", lambda: manager)
    project = db.create_project(name=str(uuid4()), user_id="7")
    prompt = db.create_prompt(project_id=project["id"], name="Review", user_prompt="Review {{q}}")
    cases = [
        db.create_test_case(
            project_id=project["id"], name=str(i), inputs={"q": str(i)}, expected_outputs={"response": "ok"}
        )
        for i in range(5)
    ]
    app = FastAPI()
    app.include_router(api.router)

    async def request_db():
        """Release the connection on the TestClient thread that checked it out."""
        try:
            yield db
        finally:
            db.close_connection()

    app.dependency_overrides[api.get_prompt_studio_db] = request_db
    app.dependency_overrides[api.get_prompt_studio_user] = lambda: {"user_id": "7", "is_admin": True}
    app.dependency_overrides[api.get_security_config] = lambda: {}
    app.dependency_overrides[api._rl_optimizations] = lambda: True
    body = {
        "project_id": project["id"],
        "initial_prompt_id": prompt["id"],
        "test_case_ids": [case["id"] for case in cases],
        "optimization_config": {"optimizer_type": "iterative", "target_metric": "accuracy", "max_iterations": 2},
    }
    return app, db, manager, body


def assert_rows(submission, ids, jobs):
    _, db, manager, body = submission
    rows = db.list_optimizations(project_id=body["project_id"])
    assert rows["pagination"]["total"] == len(ids)
    assert {row["id"] for row in rows["optimizations"]} == set(ids)
    queued = manager.list_jobs(domain="prompt_studio", owner_user_id="7", job_type="optimization")
    assert len(queued) == len(jobs)
    adapter = jobs_adapter.PromptStudioJobsAdapter()
    for entity_id, job_id in zip(ids, jobs, strict=True):
        job = adapter.get_job(job_id, db=db, user_id="7", job_type="optimization")
        assert job and job["entity_id"] == entity_id


@pytest.mark.parametrize("when", ["before", "after"])
def test_retry_interrupted_optimization(submission, monkeypatch, when):
    app, _, _, body = submission
    create = jobs_adapter.PromptStudioJobsAdapter.create_job

    def interrupted(adapter, **kwargs):
        if when == "after":
            create(adapter, **kwargs)
        raise RuntimeError("interrupted")

    with TestClient(app) as client:
        with monkeypatch.context() as patch:
            patch.setattr(jobs_adapter.PromptStudioJobsAdapter, "create_job", interrupted)
            failure = client.post(ROOT + "/create", json=body, headers=HEADERS)
        assert failure.status_code == 503, failure.text
        accepted = failure.json()["detail"]["optimization_id"]
        result = client.post(ROOT + "/create", json=body, headers=HEADERS).json()["data"]
        assert result["optimization"]["id"] == accepted
        assert result["job_id"]
        assert client.post(ROOT + "/create", json=body, headers=HEADERS).json()["data"]["job_id"] == result["job_id"]
        assert client.post(ROOT + "/create", json=dict(body, name="different"), headers=HEADERS).status_code == 409
        assert_rows(submission, [accepted], [result["job_id"]])


def test_racing_submissions_converge(submission, monkeypatch):
    app, _, _, body = submission
    create = jobs_adapter.PromptStudioJobsAdapter.create_job
    barrier = Barrier(2, timeout=10)

    def overlap(adapter, **kwargs):
        barrier.wait()
        return create(adapter, **kwargs)

    monkeypatch.setattr(jobs_adapter.PromptStudioJobsAdapter, "create_job", overlap)

    def submit():
        with TestClient(app) as client:
            response = client.post(ROOT + "/create", json=body, headers=HEADERS)
            assert response.status_code in (200, 201), response.text
            return response.json()["data"]

    with ThreadPoolExecutor(2) as pool:
        calls = [pool.submit(submit) for _ in range(2)]
        first, second = (call.result() for call in calls)
    assert first["optimization"]["id"] == second["optimization"]["id"]
    assert first["job_id"] == second["job_id"]
    assert_rows(submission, [first["optimization"]["id"]], [first["job_id"]])


def test_partial_comparison_resumes_at_failed_strategy(submission, monkeypatch):
    app, _, _, data = submission
    body = {
        "prompt_id": data["initial_prompt_id"],
        "test_case_ids": data["test_case_ids"],
        "strategies": ["iterative", "mipro", "bootstrap"],
        "model_configuration": {"provider": "openai", "model_name": "gpt-4o-mini"},
    }
    create = jobs_adapter.PromptStudioJobsAdapter.create_job
    dispatched = []

    def interrupt_second(adapter, **kwargs):
        if len(dispatched) == 1:
            raise RuntimeError("queue unavailable")
        job = create(adapter, **kwargs)
        dispatched.append(str(job["uuid"]))
        return job

    with TestClient(app) as client:
        with monkeypatch.context() as patch:
            patch.setattr(jobs_adapter.PromptStudioJobsAdapter, "create_job", interrupt_second)
            failure = client.post(ROOT + "/compare", json=body, headers=HEADERS)
        assert failure.status_code == 503, failure.text
        response = client.post(ROOT + "/compare-strategies", json=body, headers=HEADERS)
        assert response.status_code in (200, 201), response.text
        result = response.json()["data"]
        assert result["job_ids"][0] == dispatched[0]
        assert result["optimization_ids"][1] == failure.json()["detail"]["optimization_id"]
        assert client.post(ROOT + "/compare", json=body, headers=HEADERS).json()["data"] == result
        changed = dict(body, strategies=["iterative", "bootstrap"])
        assert client.post(ROOT + "/compare", json=changed, headers=HEADERS).status_code == 409
        assert_rows(submission, result["optimization_ids"], result["job_ids"])


@pytest.mark.parametrize("enqueued", [True, False])
def test_adopt_previous_optimization_map_without_duplicating_jobs(submission, enqueued):
    _, db, manager, body = submission
    record = db.create_optimization(
        project_id=body["project_id"],
        initial_prompt_id=body["initial_prompt_id"],
        name=None,
        optimizer_type="iterative",
        optimization_config=api._full_config(api.OptimizationCreate(**body)),
        max_iterations=2,
    )
    db.update_optimization(record["id"], {"test_case_ids": body["test_case_ids"]})
    db.record_idempotency("optimization", HEADERS["Idempotency-Key"], record["id"], "7")
    if enqueued:
        original = jobs_adapter.PromptStudioJobsAdapter().create_job(
            user_id="7",
            job_type="optimization",
            entity_id=record["id"],
            project_id=record["project_id"],
            payload={"optimization_uuid": record["uuid"], "optimization_id": record["id"]},
        )
    with TestClient(submission[0]) as client:
        result = client.post(ROOT + "/create", json=body, headers=HEADERS).json()["data"]
    assert result["job_id"]
    if enqueued:
        assert result["job_id"] == str(original["uuid"])
    assert_rows(submission, [record["id"]], [result["job_id"]])


def test_compatibility_route_replays_stable_identity(submission):
    app, _, _, data = submission
    body = {"prompt_id": data["initial_prompt_id"], "test_case_ids": data["test_case_ids"]}
    with TestClient(app) as client:
        first = client.post(ROOT, json=body, headers=HEADERS)
        assert first.status_code == 200, first.text
        assert client.post(ROOT, json=body, headers=HEADERS).json()["id"] == first.json()["id"]


@pytest.mark.parametrize("delivery", ["missing", "cancelled", "archived"])
def test_cancelled_retry_never_starts_new_work(submission, monkeypatch, delivery):
    """A lost dispatch receipt must not undo cancellation on retry."""
    app, db, manager, body = submission
    enqueued = delivery != "missing"
    create = jobs_adapter.PromptStudioJobsAdapter.create_job

    def interrupted(adapter, **kwargs):
        if enqueued:
            create(adapter, **kwargs)
        raise RuntimeError("interrupted")

    with TestClient(app) as client:
        with monkeypatch.context() as patch:
            patch.setattr(jobs_adapter.PromptStudioJobsAdapter, "create_job", interrupted)
            failure = client.post(ROOT + "/create", json=body, headers=HEADERS)
        assert failure.status_code == 503, failure.text
        accepted = failure.json()["detail"]["optimization_id"]
        cancelled = client.post(f"{ROOT}/cancel/{accepted}")
        assert cancelled.status_code == 200, cancelled.text
        jobs = manager.list_jobs(domain="prompt_studio", owner_user_id="7", job_type="optimization")
        assert len(jobs) == int(enqueued)
        expected = str(jobs[0]["uuid"]) if enqueued else None
        if delivery == "archived":
            monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "1")
            assert manager.prune_jobs(statuses=["cancelled"], older_than_days=0, domain="prompt_studio") == 1
        for _ in range(2):
            replay = client.post(ROOT + "/create", json=body, headers=HEADERS)
            assert replay.status_code == 201, replay.text
            data = replay.json()["data"]
            assert data["optimization"]["id"] == accepted
            assert data["optimization"]["status"] == "cancelled"
            assert data["job_id"] == expected
        rows = db.list_optimizations(project_id=body["project_id"])
        assert rows["pagination"]["total"] == 1
        remaining = manager.list_jobs(domain="prompt_studio", owner_user_id="7", job_type="optimization")
        assert [job["uuid"] for job in remaining] == ([expected] if delivery == "cancelled" else [])


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_terminal_retry_without_job_keeps_outcome(submission, monkeypatch, status):
    """Do not manufacture a job when an outcome has already been recorded."""
    app, db, manager, body = submission

    def interrupted(adapter, **kwargs):
        raise RuntimeError("interrupted")

    with TestClient(app) as client:
        with monkeypatch.context() as patch:
            patch.setattr(jobs_adapter.PromptStudioJobsAdapter, "create_job", interrupted)
            failure = client.post(ROOT + "/create", json=body, headers=HEADERS)
        assert failure.status_code == 503, failure.text
        accepted = failure.json()["detail"]["optimization_id"]
        db.update_optimization(accepted, {"status": status})
        replay = client.post(ROOT + "/create", json=body, headers=HEADERS)
        assert replay.status_code == 201, replay.text
        data = replay.json()["data"]
        assert data["optimization"]["id"] == accepted
        assert data["optimization"]["status"] == status
        assert data["job_id"] is None
        assert not manager.list_jobs(domain="prompt_studio", owner_user_id="7", job_type="optimization")
