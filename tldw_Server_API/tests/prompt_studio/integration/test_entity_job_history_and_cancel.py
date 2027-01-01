"""Native Prompt Studio Jobs history and confirmed optimization cancellation."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps import get_prompt_studio_db, get_prompt_studio_user
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_optimization as endpoint
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase
from tldw_Server_API.app.core.exceptions import BadRequestError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import jobs_adapter

pytestmark = pytest.mark.integration
ROOT = "/api/v1/prompt-studio/optimizations"


@pytest.fixture(params=["sqlite", "postgres"])
def stores(request, tmp_path, monkeypatch):
    kind = request.param
    backend = None
    if kind == "postgres":
        dsn = str(request.getfixturevalue("pg_temp_db")["dsn"])
        monkeypatch.setenv("JOBS_DB_URL", dsn)
        manager = JobManager(backend="postgres", db_url=dsn)
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    else:
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
        manager = JobManager(tmp_path / "jobs.sqlite")
    studio = PromptStudioDatabase(str(tmp_path / "studio.sqlite"), "history-test", backend=backend)
    monkeypatch.setattr(jobs_adapter, "_jobs_manager", lambda: manager)
    try:
        yield manager, studio
    finally:
        studio.close()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.fixture
def mounted(stores):
    manager, studio = stores
    project = studio.create_project("History", user_id="7")
    prompt = studio.create_prompt(project["id"], "Initial", system_prompt="Answer", user_prompt="{text}")
    opts = [
        studio.create_optimization(
            project_id=project["id"],
            initial_prompt_id=prompt["id"],
            name=name,
            optimizer_type="iterative",
            optimization_config={},
            max_iterations=2,
            status="running",
        )
        for name in ["old", "second", "third"]
    ]
    app = FastAPI()
    app.include_router(endpoint.router)
    app.dependency_overrides[get_prompt_studio_db] = lambda: studio
    app.dependency_overrides[get_prompt_studio_user] = lambda: {
        "user_id": "7",
        "client_id": "history-test",
        "is_admin": False,
    }
    with TestClient(app, raise_server_exceptions=False) as client:
        yield manager, studio, client, opts


def enqueue(manager, entity, *, owner="7", kind="optimization", domain="prompt_studio", key=None):
    return manager.create_job(
        domain=domain,
        queue="default",
        job_type=kind,
        owner_user_id=owner,
        payload={key or f"{kind}_id": str(entity["id"]), "optimization_uuid": entity.get("uuid")},
    )


def stamp(manager, jobs, when="2026-07-01 12:34:56"):
    """Native, deterministic timestamps retain the real row IDs, owner and job payloads."""
    with closing(manager._connect()) as conn, closing(conn.cursor()) as cursor:
        sql = (
            "UPDATE jobs SET created_at = %s WHERE id = %s"
            if manager.backend == "postgres"
            else "UPDATE jobs SET created_at = ? WHERE id = ?"
        )
        cursor.executemany(sql, [(when, job["id"]) for job in jobs])
        conn.commit()


@pytest.mark.parametrize(
    "kind,key", [("optimization", "optimization_id"), ("evaluation", "evaluation_id"), ("generation", "entity_id")]
)
def test_scoped_entity_limits_select_the_oldest_or_latest_matches(stores, monkeypatch, kind, key):
    manager, studio = stores
    monkeypatch.setattr(jobs_adapter, "_ENTITY_LOOKUP_PAGE_SIZE", 3)
    adapter = jobs_adapter.PromptStudioJobsAdapter(backend="legacy")
    ids = []
    created = []
    for i in range(20):
        record = enqueue(manager, {"id": 42 if i % 6 == 0 else 51 + i % 2}, kind=kind, key=key)
        created.append(record)
        if i % 6 == 0:
            ids.append(record["uuid"])
    created.extend(
        [
            enqueue(manager, {"id": 42}, owner="8", kind=kind, key=key),
            enqueue(manager, {"id": 42}, domain="other", kind=kind, key=key),
            enqueue(manager, {"id": 42}, kind="another", key=key),
        ]
    )
    # Real SQLite defaults to seconds; imported rows can keep fractions.
    stamp(manager, created, "2026-07-01 12:34:56.123456")
    params = {"db": studio, "user_id": "7", "job_type": kind, "entity_id": 42}
    assert adapter.get_latest_job_for_entity(**params)["id"] == ids[-1]  # nosec B101
    for ascending, expected in [(True, ids), (False, list(reversed(ids)))]:
        for limit in (0, 1, 2, 30):
            actual = adapter.list_jobs_for_entity(**params, limit=limit, ascending=ascending)
            assert [row["id"] for row in actual] == expected[:limit]  # nosec B101


def test_forward_and_backward_cursor_are_strict_and_time_only_filters_remain_inclusive(stores):
    manager, _ = stores
    created = [enqueue(manager, {"id": 42}) for _ in range(5)]
    stamp(manager, created)
    when = datetime(2026, 7, 1, 12, 34, 56, tzinfo=timezone.utc)
    ids = [j["id"] for j in created]
    query = {"domain": "prompt_studio", "owner_user_id": "7", "job_type": "optimization", "sort_by": "created_at"}
    assert [r["id"] for r in manager.list_jobs(**query, sort_order="asc", created_after=when, after_id=ids[2])] == ids[
        3:
    ]  # nosec B101
    assert [
        r["id"] for r in manager.list_jobs(**query, sort_order="desc", created_before=when, before_id=ids[2])
    ] == ids[:2][::-1]  # nosec B101
    assert [r["id"] for r in manager.list_jobs(**query, sort_order="asc", created_after=when)] == ids  # nosec B101


def test_mounted_timeline_and_cancel_find_distant_matching_jobs(mounted, monkeypatch):
    manager, studio, client, (target, second, third) = mounted
    monkeypatch.setattr(jobs_adapter, "_ENTITY_LOOKUP_PAGE_SIZE", 11)
    relevant = [enqueue(manager, target) for _ in range(53)]
    noise = [enqueue(manager, second if i % 2 else third) for i in range(104)]
    noise.append(enqueue(manager, target, owner="8"))
    stamp(manager, [*relevant, *noise])
    response = client.get(f"{ROOT}/history/{target['id']}")
    assert response.status_code == 200, response.text  # nosec B101
    result = response.json()["data"]
    assert result["job"]["id"] == relevant[-1]["uuid"]  # nosec B101
    assert [row["job_id"] for row in result["timeline"]] == [row["uuid"] for row in relevant[:50]]  # nosec B101
    response = client.post(f"{ROOT}/cancel/{target['id']}", json="stop")
    assert response.status_code == 200, response.text  # nosec B101
    assert studio.get_optimization(target["id"])["status"] == "cancelled"  # nosec B101
    assert manager.get_job(relevant[-1]["id"])["status"] == "cancelled"  # nosec B101
    assert manager.get_job(relevant[-2]["id"])["status"] == manager.get_job(noise[-1]["id"])["status"] == "queued"  # nosec B101


@pytest.mark.parametrize("outcome", ["absent", "already_cancelled", "completed"])
def test_cancellation_reports_real_job_state_outcomes(mounted, outcome):
    manager, studio, client, (opt, _, _) = mounted
    job = enqueue(manager, opt) if outcome != "absent" else None
    if outcome == "already_cancelled":
        assert manager.cancel_job(job["id"])  # nosec B101
    elif outcome == "completed":
        with closing(manager._connect()) as conn, closing(conn.cursor()) as cursor:
            q = (
                "UPDATE jobs SET status='completed' WHERE id=%s"
                if manager.backend == "postgres"
                else "UPDATE jobs SET status='completed' WHERE id=?"
            )
            cursor.execute(q, (job["id"],))
            conn.commit()
    response = client.post(f"{ROOT}/cancel/{opt['id']}", json="stop")
    if outcome in {"absent", "already_cancelled"}:
        assert response.status_code == 200, response.text  # nosec B101
        assert studio.get_optimization(opt["id"])["status"] == "cancelled"  # nosec B101
    else:
        assert response.status_code == 409, response.text  # nosec B101
        assert studio.get_optimization(opt["id"])["status"] == "running"  # nosec B101


@pytest.mark.parametrize(
    "fault_attr,failure_mode,expected_status",
    [
        ("cancel_job", "rejected", 409),
        ("cancel_job", "unavailable", 500),
        ("get_job_by_uuid", "unavailable", 500),
        ("list_jobs", "unavailable", 500),
    ],
)
def test_cancellation_handles_injected_storage_and_rejection_faults(
    mounted, monkeypatch, fault_attr, failure_mode, expected_status
):
    manager, studio, client, (opt, _, _) = mounted
    enqueue(manager, opt)

    def unavailable(*args, **kwargs):
        raise ConnectionError("injected private storage diagnostic")

    handler = (lambda *_a, **_kw: False) if failure_mode == "rejected" else unavailable
    monkeypatch.setattr(manager, fault_attr, handler)
    response = client.post(f"{ROOT}/cancel/{opt['id']}", json="stop")
    assert response.status_code == expected_status, response.text  # nosec B101
    if expected_status == 500:
        assert response.json() == {"detail": "Failed to cancel optimization"}  # nosec B101
    assert "private storage diagnostic" not in response.text  # nosec B101
    assert studio.get_optimization(opt["id"])["status"] == "running"  # nosec B101


def test_cancellation_does_not_overwrite_concurrent_terminal_optimization(mounted, monkeypatch):
    manager, studio, client, (opt, _, _) = mounted
    job = enqueue(manager, opt)
    cancel = manager.cancel_job
    assert cancel(job["id"])  # nosec B101

    def latest_completed(*args, **kwargs):
        # The old core attempt is terminal. Another worker wins the
        # domain completion after the endpoint read its running state.
        studio.set_optimization_status(opt["id"], "completed", mark_completed=True)
        return cancel(*args, **kwargs)

    monkeypatch.setattr(manager, "cancel_job", latest_completed)
    response = client.post(f"{ROOT}/cancel/{opt['id']}", json="stop")
    assert response.status_code in (400, 409), response.text  # nosec B101
    assert studio.get_optimization(opt["id"])["status"] == "completed"  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("archive_cancelled", [False, True])
async def test_worker_replay_of_a_cancelled_attempt_preserves_a_later_completed_attempt(
    mounted, monkeypatch, archive_cancelled
):
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.job_processor import JobProcessor
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.services import jobs_worker

    manager, studio, _, (opt, _, _) = mounted
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "1")
    old = enqueue(manager, opt)
    assert manager.cancel_job(old["id"], reason="previous attempt")  # nosec B101
    if archive_cancelled:
        assert manager.prune_jobs(domain="prompt_studio", statuses=["cancelled"], older_than_days=0) == 1  # nosec B101
    new = enqueue(manager, opt)
    acquired = manager.acquire_next_job(domain="prompt_studio", queue="default", lease_seconds=60, worker_id="winner")
    assert acquired["uuid"] == new["uuid"]  # nosec B101
    assert manager.complete_job(
        new["id"],
        worker_id="winner",
        lease_id=acquired.get("lease_id"),
        completion_token=new["uuid"],
        expected_uuid=new["uuid"],
        result={"result": "new success"},
    )  # nosec B101
    studio.set_optimization_status(opt["id"], "completed", mark_completed=True)
    winner = studio.get_optimization(opt["id"])
    # Normal archive retention may also have moved the later success.
    assert manager.prune_jobs(domain="prompt_studio", statuses=["completed"], older_than_days=0) == 1  # nosec B101
    monkeypatch.setattr(jobs_worker, "_create_reconciliation_processor", lambda _owner: JobProcessor(studio))
    await jobs_worker._reconcile_cancelled_optimization_jobs(manager, include_archived=True)
    after = studio.get_optimization(opt["id"])
    for field in ("uuid", "status", "completed_at", "final_metrics", "error_message", "optimized_prompt_id"):
        assert after[field] == winner[field]  # nosec B101


def test_cancel_of_running_attempt_cannot_overwrite_another_attempts_success(mounted, monkeypatch):
    manager, studio, client, (opt, _, _) = mounted
    old = enqueue(manager, opt)
    cancel = manager.cancel_job

    def cancel_then_finish_next_attempt(*args, **kwargs):
        accepted = cancel(*args, **kwargs)
        new = enqueue(manager, opt)
        acquired = manager.acquire_next_job(domain="prompt_studio", queue="default", lease_seconds=60, worker_id="next")
        assert acquired["id"] == new["id"]  # nosec B101
        assert manager.complete_job(  # nosec B101
            new["id"],
            worker_id="next",
            lease_id=acquired.get("lease_id"),
            expected_uuid=new["uuid"],
            completion_token=new["uuid"],
            result={"result": "new success"},
        )
        studio.update_optimization(
            opt["id"], {"status": "completed", "final_metrics": {"score": 1}}, set_completed_at=True
        )
        return accepted

    monkeypatch.setattr(manager, "cancel_job", cancel_then_finish_next_attempt)
    response = client.post(f"{ROOT}/cancel/{opt['id']}", json="stop")
    assert response.status_code in (400, 409), response.text  # nosec B101
    winner = studio.get_optimization(opt["id"])
    assert (winner["status"], winner["final_metrics"]) == ("completed", {"score": 1})  # nosec B101
    assert manager.get_job(old["id"])["status"] == "cancelled"  # nosec B101


def test_admin_history_and_cancel_use_the_authorized_project_owner(mounted):
    manager, studio, client, (opt, _, _) = mounted
    project_job = enqueue(manager, opt)
    other_job = enqueue(manager, opt, owner="99")
    client.app.dependency_overrides[get_prompt_studio_user] = lambda: {"user_id": "99", "is_admin": True}
    response = client.get(f"{ROOT}/history/{opt['id']}")
    assert response.status_code == 200, response.text  # nosec B101
    data = response.json()["data"]
    assert data["job"]["id"] == project_job["uuid"]  # nosec B101
    assert [entry["job_id"] for entry in data["timeline"]] == [project_job["uuid"]]  # nosec B101
    assert client.post(f"{ROOT}/cancel/{opt['id']}", json="stop").status_code == 200  # nosec B101
    assert manager.get_job(project_job["id"])["status"] == "cancelled"  # nosec B101
    assert manager.get_job(other_job["id"])["status"] == "queued"  # nosec B101


def test_cursor_rejects_unpaired_and_misordered_requests(stores):
    manager, _ = stores
    when = datetime(2026, 7, 1, tzinfo=timezone.utc)
    for request in (
        {"sort_order": "asc"},
        {"created_after": when},
        {"sort_order": "asc", "sort_by": "status", "created_after": when},
    ):
        with pytest.raises(BadRequestError, match="after_id"):
            manager.list_jobs(after_id=1, **request)


def test_exact_job_lookup_keeps_public_uuid_numeric_and_owner_scope(stores):
    manager, studio = stores
    mine = enqueue(manager, {"id": 10}, kind="evaluation")
    foreign = enqueue(manager, {"id": 10}, owner="8", kind="evaluation")
    other_domain = enqueue(manager, {"id": 10}, domain="other", kind="evaluation")
    adapter = jobs_adapter.PromptStudioJobsAdapter()
    params = {"db": studio, "user_id": "7", "job_type": "evaluation"}
    for identifier in (mine["uuid"], str(mine["id"])):
        assert adapter.get_job(identifier, **params)["id"] == mine["uuid"]  # nosec B101
    for row in (foreign, other_domain):
        assert adapter.get_job(row["uuid"], **params) is None  # nosec B101
        assert adapter.get_job(str(row["id"]), **params) is None  # nosec B101
    assert adapter.get_job(mine["uuid"], db=studio, user_id="7", job_type="optimization") is None  # nosec B101


def test_historical_prompt_queue_keeps_independent_entity_order_on_both_stores(stores):
    _, studio = stores
    a = studio.create_job("generation", 41, {})
    studio.create_job("evaluation", 41, {})
    studio.create_job("generation", 42, {})
    b = studio.create_job("generation", 41, {})
    c = studio.create_job("generation", 41, {})
    for ascending, expected in [(True, [a, b]), (False, [c, b])]:
        rows = studio.list_jobs_for_entity("generation", 41, limit=2, ascending=ascending)
        assert [row["id"] for row in rows] == [row["id"] for row in expected]  # nosec B101


def test_chronology_uses_creation_time_before_id_and_stops_after_enough_matches(stores, monkeypatch):
    manager, studio = stores
    jobs = [enqueue(manager, {"id": 10}) for _ in range(5)]
    for row, suffix in zip(jobs, ("02.123456", "01.999999", "02.123456", "01.1", "01.999999"), strict=True):
        stamp(manager, [row], "2026-07-01 12:34:" + suffix)
    original = manager.list_jobs
    calls = []

    def list_page(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(manager, "list_jobs", list_page)
    monkeypatch.setattr(jobs_adapter, "_ENTITY_LOOKUP_PAGE_SIZE", 2)
    adapter = jobs_adapter.PromptStudioJobsAdapter()
    params = {"db": studio, "user_id": "7", "job_type": "optimization", "entity_id": 10}
    for ascending, expected in [(True, [3, 1, 4, 0, 2]), (False, [2, 0, 4, 1, 3])]:
        for limit in (0, 1, 2, 4, 5):
            calls.clear()
            rows = adapter.list_jobs_for_entity(**params, limit=limit, ascending=ascending)
            assert [row["id"] for row in rows] == [jobs[i]["uuid"] for i in expected[:limit]]  # nosec B101
            assert len(calls) == (limit + 1) // 2  # nosec B101


def test_rejected_storage_write_leaves_both_records_runnable(mounted):
    manager, studio, client, (opt, _, _) = mounted
    job = enqueue(manager, opt)
    # Install a store-level failure after the real core row and identity checks.
    with closing(manager._connect()) as conn, closing(conn.cursor()) as cursor:
        if manager.backend == "postgres":
            cursor.execute(
                "CREATE FUNCTION refuse_test_cancel() RETURNS trigger LANGUAGE plpgsql AS $$ "
                "BEGIN RAISE EXCEPTION 'private test diagnostic'; END $$"
            )
            cursor.execute(
                "CREATE TRIGGER refuse_test_cancel BEFORE UPDATE OF status ON jobs FOR EACH ROW "
                "WHEN (NEW.status='cancelled') EXECUTE FUNCTION refuse_test_cancel()"
            )
        else:
            cursor.execute(
                "CREATE TRIGGER refuse_test_cancel BEFORE UPDATE OF status ON jobs WHEN NEW.status='cancelled' "
                "BEGIN SELECT RAISE(ABORT, 'private test diagnostic'); END"
            )
        conn.commit()
    response = client.post(f"{ROOT}/cancel/{opt['id']}", json="stop")
    assert response.status_code == 500, response.text  # nosec B101
    assert response.json() == {"detail": "Failed to cancel optimization"}  # nosec B101
    assert "private test diagnostic" not in response.text  # nosec B101
    assert manager.get_job(job["id"])["status"] == "queued"  # nosec B101
    assert studio.get_optimization(opt["id"])["status"] == "running"  # nosec B101


def test_history_maps_native_job_store_errors_to_structured_500(mounted, monkeypatch):
    import sqlite3

    manager, _, client, (opt, _, _) = mounted
    error_cls: type[Exception] = sqlite3.OperationalError
    if manager.backend == "postgres":
        import psycopg

        error_cls = psycopg.OperationalError

    def broken_list(*_args, **_kwargs):
        raise error_cls("private native store diagnostic")

    monkeypatch.setattr(manager, "list_jobs", broken_list)
    response = client.get(f"{ROOT}/history/{opt['id']}")
    assert response.status_code == 500, response.text  # nosec B101
    assert response.json() == {"detail": "Failed to fetch optimization history"}  # nosec B101
    assert "private native store diagnostic" not in response.text  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_before_handler", [True, False])
async def test_worker_replaying_an_old_lease_preserves_completed_optimization(
    mounted, monkeypatch, cancel_before_handler
):
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.job_processor import JobProcessor
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.services import jobs_worker

    manager, studio, _, (opt, _, _) = mounted
    old = enqueue(manager, opt)
    delayed = manager.acquire_next_job(domain="prompt_studio", queue="default", lease_seconds=60, worker_id="delayed")
    assert delayed["id"] == old["id"]  # nosec B101
    if cancel_before_handler:
        assert manager.cancel_job(old["id"])  # nosec B101
    new = enqueue(manager, opt)
    newer = manager.acquire_next_job(domain="prompt_studio", queue="default", lease_seconds=60, worker_id="new")
    assert manager.complete_job(  # nosec B101
        new["id"],
        worker_id="new",
        lease_id=newer.get("lease_id"),
        expected_uuid=new["uuid"],
        completion_token=new["uuid"],
        result={"value": "later success"},
    )
    studio.update_optimization(opt["id"], {"status": "completed", "final_metrics": {"score": 1}}, set_completed_at=True)
    monkeypatch.setattr(jobs_worker, "_get_processor", lambda _owner: JobProcessor(studio))
    if cancel_before_handler:
        with pytest.raises(jobs_worker.PromptStudioJobError) as exc:
            await jobs_worker._handle_job(delayed, job_manager=manager)
        assert exc.value.failure_code == "job_cancelled"  # nosec B101
    else:
        # The worker may recover the completed Prompt result before its own
        # core lease is cancelled and the SDK rejects its completion.
        result = await jobs_worker._handle_job(delayed, job_manager=manager)
        assert result["final_metrics"] == {"score": 1}  # nosec B101
        assert manager.cancel_job(old["id"])  # nosec B101
        assert not manager.complete_job(  # nosec B101
            old["id"],
            worker_id="delayed",
            lease_id=delayed.get("lease_id"),
            expected_uuid=old["uuid"],
            completion_token=old["uuid"],
            result=result,
        )
        await jobs_worker._reconcile_rejected_optimization_completion(delayed, result, manager)
    winner = studio.get_optimization(opt["id"])
    assert (winner["status"], winner["final_metrics"]) == ("completed", {"score": 1})  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("unified", [True, False])
async def test_project_stream_filters_before_taking_latest_jobs(stores, monkeypatch, unified):
    """Both transports must read past unrelated jobs, including ties on created_at."""
    import asyncio
    import json

    from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_websocket as ws

    manager, studio = stores
    monkeypatch.setenv("STREAMS_UNIFIED", "1" if unified else "0")
    monkeypatch.setattr(jobs_adapter, "_ENTITY_LOOKUP_PAGE_SIZE", 4)
    project = studio.create_project("Active", user_id="7")["id"]
    other = studio.create_project("Other", user_id="7")["id"]
    created, expected = [], []
    for i in range(36):
        project_id = project if i < 24 and i % 2 == 0 else other
        row = manager.create_job(
            domain="prompt_studio",
            queue="default",
            job_type="generation",
            owner_user_id="7",
            project_id=project_id,
            payload={"entity_id": i},
        )
        created.append(row)
        if project_id == project:
            expected.append(row["uuid"])
    created.append(
        manager.create_job(
            domain="prompt_studio",
            queue="default",
            job_type="generation",
            owner_user_id="8",
            project_id=project,
            payload={},
        )
    )
    stamp(manager, created)
    response = await ws.sse_endpoint("client", project, studio, {"user_id": "7", "is_admin": False})
    frames = response.body_iterator

    async def next_data():
        async for line in frames:
            if line.startswith("data:"):
                return json.loads(line[5:])
        raise AssertionError("SSE connection ended before initial state")

    try:
        connected = await asyncio.wait_for(next_data(), 5)
        assert connected == {"type": "connection", "status": "connected", "client_id": "client"}
        state = await asyncio.wait_for(next_data(), 5)
        assert state["type"] == "initial_state"
        assert state["project_id"] == project
        assert [job["uuid"] for job in state["jobs"]] == expected[::-1][:10]
    finally:
        await frames.aclose()


@pytest.mark.asyncio
async def test_project_stream_rejects_inaccessible_projects_before_connecting(stores):
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_websocket as ws

    _, studio = stores
    other = studio.create_project("Other owner", user_id="8")["id"]
    for project, admin, status_code in [(other, False, 403), (0, False, 404), (other + 1, True, 404)]:
        with pytest.raises(HTTPException) as exc:
            await ws.sse_endpoint("client", project, studio, {"user_id": "7", "is_admin": admin})
        assert exc.value.status_code == status_code


def test_job_project_scope_accepts_legacy_payload_but_rejects_conflicting_metadata(stores):
    """A payload-only legacy record is usable, but two project claims must agree."""
    manager, studio = stores
    adapter = jobs_adapter.PromptStudioJobsAdapter()
    for column, payload in [(None, "11"), (11, 22), (22, "11"), (None, None)]:
        manager.create_job(
            domain="prompt_studio",
            queue="default",
            job_type="generation",
            owner_user_id="7",
            project_id=column,
            payload={"project_id": payload},
        )
    rows = adapter.list_jobs(db=studio, user_id="7", project_id=11, limit=10)
    assert [row["project_id"] for row in rows] == ["11"]
    assert not adapter.list_jobs(db=studio, user_id="7", project_id=22)
