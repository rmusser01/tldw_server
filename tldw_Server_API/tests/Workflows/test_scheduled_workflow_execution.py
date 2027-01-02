"""Real scheduled-workflow routing, admission and snapshot regressions."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.api.v1.endpoints import scheduler_workflows as routes
from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.backends.base import TransientContentionError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.Scheduler import Scheduler, SchedulerConfig
from tldw_Server_API.app.core.Scheduler.base.exceptions import SchedulerError
from tldw_Server_API.app.core.Scheduler.base.registry import TaskRegistry
from tldw_Server_API.app.core.Scheduler.handlers import workflows as handler
from tldw_Server_API.app.core.Usage import quota_checks
from tldw_Server_API.app.core.Watchlists import briefing_delivery
from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine, WorkflowScheduler
from tldw_Server_API.app.services import workflows_scheduler as recurring

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
MARKER = "DUE-ORBIT-742"
DEFINITION = {
    "name": "scheduled-marker",
    "steps": [{"id": "marker", "type": "template_render", "config": {"template": "{{ inputs.marker }}"}}],
}


@pytest.fixture
def owned_db(tmp_path, monkeypatch):
    db = WorkflowsDatabase(db_path=str(tmp_path / "workflows.db"))
    previous_scheduler = WorkflowScheduler._inst
    WorkflowScheduler._inst = None
    handles = []

    def open_workflow_store():
        handle = WorkflowsDatabase(db_path=db.db_path)
        handles.append(handle)
        return handle

    monkeypatch.setattr(handler, "_get_wf_db", open_workflow_store)
    yield db
    for handle in handles:
        handle.close()
    WorkflowScheduler._inst = previous_scheduler
    db.close()


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "schedules.db"))
    monkeypatch.delenv("WORKFLOWS_MINT_VIRTUAL_KEYS", raising=False)
    svc = recurring._WFRecurringScheduler()
    monkeypatch.setattr("tldw_Server_API.app.services.workflows_scheduler.get_workflows_scheduler", lambda: svc)
    yield svc
    for db in svc._db_cache.values():
        db.backend.get_pool().close_all()


def saved_definition(db, *, tenant="default", owner="1", definition=None):
    return db.create_definition(
        tenant_id=tenant, name="scheduled-marker", version=7, owner_id=owner,
        visibility="private", description=None, tags=[],
        definition=DEFINITION if definition is None else definition,
    )


def create_schedule(svc, workflow_id, *, enabled=True):
    return svc.create(
        tenant_id="default", user_id="1", workflow_id=workflow_id,
        name="due-marker", cron="* * * * *", timezone="UTC",
        inputs={"marker": MARKER}, run_mode="async", validation_mode="block", enabled=enabled,
    )


async def wait_for(predicate):
    async with asyncio.timeout(5):
        while not (value := predicate()):
            await asyncio.sleep(0.02)
        return value


@pytest.mark.parametrize("tenant, expected", [(None, "default"), ("", "default"), ("   ", "default"), (" tenant-a ", "tenant-a"), ("None", "None")])
async def test_create_uses_canonical_tenant_claim(service, owned_db, tenant, expected):
    user = User(id=1, username="owner", is_active=True, tenant_id=tenant)
    response = await routes.create_schedule(
        routes.ScheduleCreateRequest(workflow_id=saved_definition(owned_db, tenant=expected), cron="* * * * *", enabled=False), current_user=user,
    )
    record = service.get(response["id"])
    assert record.tenant_id == expected  # nosec B101 # pytest behavior oracle, not production authorization
    assert record.user_id == "1"  # nosec B101 # pytest behavior oracle, not production authorization


@pytest.mark.parametrize("tenant", [None, "", "   "])
async def test_list_finds_default_tenant_schedule_for_absent_claim(service, owned_db, tenant):
    schedule_id = create_schedule(service, saved_definition(owned_db), enabled=False)
    response = await routes.list_schedules(
        owner=None, limit=50, offset=0,
        current_user=User(id=1, username="owner", is_active=True, tenant_id=tenant),
    )
    assert [record.id for record in response] == [schedule_id]  # nosec B101 # pytest behavior oracle, not production authorization


@pytest.mark.parametrize("boundary", ["omitted", "snapshot", "missing", "tenant", "owner", "deleted"])
async def test_create_refuses_unrunnable_target_before_writing(service, owned_db, boundary):
    from fastapi import HTTPException

    body = {"cron": "* * * * *"}
    if boundary == "snapshot":
        body["inputs"] = {"definition_snapshot": DEFINITION}
    elif boundary == "missing":
        body["workflow_id"] = 999
    elif boundary != "omitted":
        workflow_id = saved_definition(
            owned_db, tenant="other" if boundary == "tenant" else "default",
            owner="2" if boundary == "owner" else "1",
        )
        body["workflow_id"] = workflow_id
        if boundary == "deleted":
            owned_db.soft_delete_definition(workflow_id)
    with pytest.raises(HTTPException) as exc:
        await routes.create_schedule(
            routes.ScheduleCreateRequest(**body), current_user=User(id=1, username="owner", is_active=True),
        )
    assert exc.value.status_code == 422
    assert service.list(tenant_id="default", user_id="1", limit=50, offset=0) == []


@pytest.mark.parametrize("legacy", [True, False])
async def test_invalid_schedule_never_reaches_cron_or_run_now(service, owned_db, monkeypatch, legacy):
    from fastapi import HTTPException

    db = service._get_db(1)
    workflow_id = None if legacy else saved_definition(owned_db)
    db.create_schedule(
        id="invalid", tenant_id="default", user_id="1", workflow_id=workflow_id,
        name="invalid", cron="* * * * *", timezone="UTC", inputs={},
    )
    if workflow_id:
        owned_db.soft_delete_definition(workflow_id)
    core = AsyncMock()
    service._core_scheduler = core
    get_core = AsyncMock(return_value=core)
    monkeypatch.setattr("tldw_Server_API.app.core.Scheduler.get_global_scheduler", get_core)
    for _ in range(2):
        await service._run_schedule("invalid", user_id=1)
    assert db.get_schedule("invalid").last_status == "skipped_invalid_target"
    core.submit.assert_not_awaited()
    user = User(id=1, username="owner", is_active=True)
    with pytest.raises(HTTPException) as exc:
        await routes.run_now("invalid", current_user=user)
    assert exc.value.status_code == 422
    get_core.assert_not_awaited()
    with pytest.raises(HTTPException) as exc:
        await routes.update_schedule("invalid", routes.ScheduleUpdateRequest(enabled=True), current_user=user)
    assert exc.value.status_code == 422
    await routes.update_schedule("invalid", routes.ScheduleUpdateRequest(enabled=False), current_user=user)
    assert not service.get("invalid").enabled


async def test_patch_cannot_strip_the_only_watchlist_target(service):
    from fastapi import HTTPException

    user = User(id=1, username="owner", is_active=True)
    body = routes.ScheduleCreateRequest(cron="* * * * *", inputs={"watchlist_job_id": 7})
    sid = (await routes.create_schedule(body, current_user=user))["id"]
    before = service.get(sid)
    with pytest.raises(HTTPException) as exc:
        await routes.update_schedule(sid, routes.ScheduleUpdateRequest(inputs={}), current_user=user)
    assert exc.value.status_code == 422
    assert service.get(sid) == before


async def test_postgres_target_check_preserves_the_worker_pool(service, pg_restricted_backend, monkeypatch):
    db = WorkflowsDatabase(backend=pg_restricted_backend)
    monkeypatch.setattr(handler, "_get_wf_db", lambda: db)
    workflow_id = saved_definition(db)
    user = User(id=1, username="owner", is_active=True)
    created = await routes.create_schedule(
        routes.ScheduleCreateRequest(cron="* * * * *", workflow_id=workflow_id), current_user=user,
    )
    assert service.get(created["id"]).workflow_id == workflow_id
    assert db.get_definition(workflow_id).owner_id == "1"


async def test_acp_schedule_cannot_be_dispatched_as_a_plain_workflow(service, monkeypatch):
    from fastapi import HTTPException

    service._get_db(1).create_schedule(
        id="acp-only", tenant_id="default", user_id="1", workflow_id=None,
        name="ACP", cron="* * * * *", timezone="UTC", inputs={}, acp_config_json='{"prompt":"Hi"}',
    )
    get_core = AsyncMock()
    monkeypatch.setattr("tldw_Server_API.app.core.Scheduler.get_global_scheduler", get_core)
    with pytest.raises(HTTPException) as exc:
        await routes.run_now("acp-only", current_user=User(id=1, username="owner", is_active=True))
    assert exc.value.status_code == 422
    get_core.assert_not_awaited()


async def test_due_schedule_admits_real_workflows_worker_and_executes_saved_marker(service, owned_db, tmp_path):
    core = Scheduler(SchedulerConfig(
        database_url=f"sqlite:///{tmp_path}/tasks.db", base_path=tmp_path / "scheduler",
        min_workers=1, max_workers=2, write_buffer_flush_interval=0.01,
    ))
    await core.start()
    service._core_scheduler = core
    workflow_id = saved_definition(owned_db)
    schedule_id = create_schedule(service, workflow_id)
    try:
        assert core.get_status()["worker_pool"]["workers_by_queue"] == {"default": 1}  # nosec B101 # pytest behavior oracle, not production authorization
        await service._run_schedule(schedule_id, user_id=1)
        assert core.get_status()["worker_pool"]["workers_by_queue"].get("workflows", 0) >= 1  # nosec B101 # pytest behavior oracle, not production authorization
        runs = await wait_for(lambda: owned_db.list_runs(tenant_id="default", user_id="1", workflow_id=workflow_id))
        run = await wait_for(lambda: (r if (r := owned_db.get_run(runs[0].run_id)).status == "succeeded" else None))
        assert json.loads(run.outputs_json)["text"] == MARKER  # nosec B101 # pytest behavior oracle, not production authorization
        assert run.definition_version == 7  # nosec B101 # pytest behavior oracle, not production authorization
        assert json.loads(run.definition_snapshot_json) == DEFINITION  # nosec B101 # pytest behavior oracle, not production authorization
        assert owned_db.list_step_runs(run_id=run.run_id)[0]["step_id"] == "marker"  # nosec B101 # pytest behavior oracle, not production authorization
        assert service.get(schedule_id).last_status == "queued"  # nosec B101 # pytest behavior oracle, not production authorization
    finally:
        await core.stop()


@pytest.mark.parametrize("failure", ["capacity", "scheduler_error"])
async def test_worker_admission_failure_refuses_enqueue(service, owned_db, tmp_path, monkeypatch, failure):
    core = Scheduler(SchedulerConfig(
        database_url=f"sqlite:///{tmp_path}/tasks.db", base_path=tmp_path / "scheduler",
        min_workers=1, max_workers=1, write_buffer_flush_interval=0.01,
    ))
    await core.start()
    service._core_scheduler = core
    if failure == "scheduler_error":
        monkeypatch.setattr(core, "scale_workers", AsyncMock(side_effect=SchedulerError("worker unavailable")))
    schedule_id = create_schedule(service, saved_definition(owned_db))
    try:
        await service._run_schedule(schedule_id, user_id=1)
        assert service.get(schedule_id).last_status == "error"  # nosec B101 # pytest behavior oracle, not production authorization
        await core.write_buffer.flush()
        assert await core.backend.get_ready_tasks("workflows") == []  # nosec B101 # pytest behavior oracle, not production authorization
        assert owned_db.list_runs(tenant_id="default", user_id="1") == []  # nosec B101 # pytest behavior oracle, not production authorization
    finally:
        await core.stop()


async def test_existing_workflows_workers_are_not_downscaled(service, owned_db, tmp_path):
    core = Scheduler(SchedulerConfig(
        database_url=f"sqlite:///{tmp_path}/tasks.db", base_path=tmp_path / "scheduler",
        min_workers=0, max_workers=2, write_buffer_flush_interval=0.01,
    ))
    await core.start()
    service._core_scheduler = core
    await core.scale_workers(2, "workflows")
    schedule_id = create_schedule(service, saved_definition(owned_db))
    try:
        await service._run_schedule(schedule_id, user_id=1)
        runs = await wait_for(lambda: owned_db.list_runs(tenant_id="default", user_id="1"))
        await wait_for(lambda: owned_db.get_run(runs[0].run_id).status == "succeeded")
        assert core.get_status()["worker_pool"]["workers_by_queue"]["workflows"] == 2  # nosec B101 # pytest behavior oracle, not production authorization
        assert json.loads(owned_db.get_run(runs[0].run_id).outputs_json)["text"] == MARKER  # nosec B101 # pytest behavior oracle, not production authorization
    finally:
        await core.stop()


def _routed_schedule(service, queue: str, *, workflow_id: int | None = None) -> str:
    return service.create(
        tenant_id="default",
        user_id="1",
        workflow_id=workflow_id,
        name=f"scheduled-{queue}",
        cron="* * * * *",
        timezone="UTC",
        inputs={"watchlist_job_id": 5} if queue == "watchlists" else {},
        run_mode="async",
        validation_mode="block",
        enabled=True,
        acp_config_json=json.dumps({"prompt": "test"}) if queue == "acp" else None,
    )


@pytest.mark.parametrize("workers", [True, False], ids=["local", "submit-only"])
async def test_recurring_queues_cold_start(service, owned_db, tmp_path, workers: bool) -> None:
    """Exercise routing, persistence and real workers with isolated, offline handlers."""
    core = Scheduler(
        SchedulerConfig(
            database_url=f"sqlite:///{tmp_path}/tasks.db",
            base_path=tmp_path / "scheduler",
            min_workers=1,
            max_workers=4,
            write_buffer_flush_interval=0.01,
        )
    )
    core.registry = TaskRegistry()
    handlers = {"default": "marker", "workflows": "workflow_run", "watchlists": "watchlist_run", "acp": "acp_run"}
    completed = []

    def register(name: str) -> None:
        async def record(payload: dict) -> dict:
            completed.append(name)
            return {"handled": name}

        core.registry.register(name, record)

    for name in handlers.values():
        register(name)
    await core.start(start_workers=workers)
    service._core_scheduler = core
    try:
        await core.submit("marker", payload={"marker": MARKER}, metadata={"user_id": "1"})
        for queue in ("workflows", "watchlists", "acp"):
            workflow_id = saved_definition(owned_db) if queue == "workflows" else None
            schedule_id = _routed_schedule(service, queue, workflow_id=workflow_id)
            submit = service._run_acp_schedule if queue == "acp" else service._run_schedule
            await submit(schedule_id, user_id=1)
            assert service.get(schedule_id).last_status == "queued"  # nosec B101

        if workers:
            pool = core.worker_pool
            assert pool.get_status()["workers_by_queue"] == dict.fromkeys(handlers, 1)  # nosec B101
            await wait_for(lambda: pool.get_status()["total_tasks_processed"] == 4)
            assert sorted(completed) == sorted(handlers.values())  # nosec B101
        else:
            assert core.worker_pool is None  # nosec B101
            await core.write_buffer.flush()
            for queue, name in handlers.items():
                (task_id,) = await core.backend.get_ready_tasks(queue)
                task = await core.get_task(task_id)
                assert task is not None and task.handler == name  # nosec B101
    finally:
        await core.stop()


async def test_acp_does_not_enqueue_without_capacity(service, tmp_path) -> None:
    core = Scheduler(
        SchedulerConfig(
            database_url=f"sqlite:///{tmp_path}/tasks.db",
            base_path=tmp_path / "scheduler",
            min_workers=1,
            max_workers=1,
            write_buffer_flush_interval=0.01,
        )
    )
    await core.start()
    service._core_scheduler = core
    try:
        schedule_id = _routed_schedule(service, "acp")
        await service._run_acp_schedule(schedule_id, user_id=1)
        assert service.get(schedule_id).last_status == "error"  # nosec B101
        await core.write_buffer.flush()
        assert await core.backend.get_ready_tasks("acp") == []  # nosec B101
        assert core.worker_pool.get_status()["workers_by_queue"] == {"default": 1}  # nosec B101
    finally:
        await core.stop()


async def test_saved_handler_freezes_owned_definition_and_version(owned_db):
    workflow_id = saved_definition(owned_db)
    payload = {"user_id": "1", "tenant_id": "default", "workflow_id": workflow_id,
               "inputs": {"marker": MARKER}, "mode": "sync", "metadata": {"source": "schedule"},
               "definition_snapshot": {"steps": []}}
    result = await handler.workflow_run(payload)
    run = owned_db.get_run(result["run_id"])
    assert json.loads(run.outputs_json)["text"] == MARKER  # nosec B101 # pytest behavior oracle, not production authorization
    assert run.definition_version == 7  # nosec B101 # pytest behavior oracle, not production authorization
    assert json.loads(run.definition_snapshot_json) == {**DEFINITION, "metadata": {"source": "schedule"}}  # nosec B101 # pytest behavior oracle, not production authorization
    assert payload["definition_snapshot"] == {"steps": []}  # nosec B101 # pytest behavior oracle, not production authorization


@pytest.mark.parametrize("boundary", ["foreign_owner", "foreign_tenant", "missing", "malformed"])
async def test_saved_definition_refusal_precedes_quota_and_run_creation(owned_db, monkeypatch, boundary):
    workflow_id = 999 if boundary == "missing" else saved_definition(
        owned_db, owner="2" if boundary == "foreign_owner" else "1",
        tenant="other" if boundary == "foreign_tenant" else "default",
        definition=[] if boundary == "malformed" else None,
    )
    consume = AsyncMock(return_value=quota_checks.UNLIMITED)
    monkeypatch.setattr(quota_checks, "workflows_runs_consume", consume)
    with pytest.raises(ValueError):
        await handler.workflow_run({"user_id": "1", "tenant_id": "default", "workflow_id": workflow_id,
                                    "inputs": {"marker": MARKER}, "mode": "sync"})
    assert consume.await_count == 0  # nosec B101 # pytest behavior oracle, not production authorization
    assert owned_db.list_runs(tenant_id="default", user_id="1") == []  # nosec B101 # pytest behavior oracle, not production authorization


async def test_valid_saved_definition_still_obeys_quota_refusal(owned_db, monkeypatch):
    workflow_id = saved_definition(owned_db)
    monkeypatch.setattr(quota_checks, "workflows_runs_consume", AsyncMock(return_value=SimpleNamespace(allowed=False)))
    with pytest.raises(RuntimeError, match="Daily workflow run quota exceeded"):
        await handler.workflow_run({"user_id": "1", "tenant_id": "default", "workflow_id": workflow_id})
    assert owned_db.list_runs(tenant_id="default", user_id="1") == []  # nosec B101 # pytest behavior oracle, not production authorization


async def test_ad_hoc_definition_executes_without_saved_lookup(owned_db):
    result = await handler.workflow_run({"user_id": "1", "tenant_id": "default",
                                       "definition_snapshot": DEFINITION, "inputs": {"marker": MARKER}, "mode": "sync"})
    run = owned_db.get_run(result["run_id"])
    assert json.loads(run.outputs_json)["text"] == MARKER  # nosec B101 # pytest behavior oracle, not production authorization
    assert run.workflow_id is None  # nosec B101 # pytest behavior oracle, not production authorization
    assert run.definition_version is None  # nosec B101 # pytest behavior oracle, not production authorization


@pytest.mark.parametrize("foreign", ["owner", "tenant"])
async def test_resume_preserves_existing_owner_and_tenant_refusal(owned_db, foreign):
    owned_db.create_run(run_id="resume", tenant_id="other" if foreign == "tenant" else "default",
                        user_id="2" if foreign == "owner" else "1", inputs={}, definition_snapshot=DEFINITION)
    with pytest.raises(ValueError, match="resume run not found"):
        await handler.workflow_run({"user_id": "1", "tenant_id": "default", "resume_run_id": "resume", "resume_step_id": "marker"})
    assert owned_db.get_run("resume").status == "queued"  # nosec B101 # pytest behavior oracle, not production authorization


async def test_cancelled_owned_resume_does_not_execute_again(owned_db):
    owned_db.create_run(run_id="resume", tenant_id="default", user_id="1", inputs={"marker": MARKER}, definition_snapshot=DEFINITION)
    WorkflowEngine(owned_db).cancel("resume")
    await handler.workflow_run({"user_id": "1", "tenant_id": "default", "resume_run_id": "resume", "resume_step_id": "marker"})
    assert owned_db.get_run("resume").status == "cancelled"  # nosec B101 # pytest behavior oracle, not production authorization
    assert owned_db.list_step_runs(run_id="resume") == []  # nosec B101 # pytest behavior oracle, not production authorization


@pytest.mark.parametrize("capacity", [1, 2])
async def test_run_now_uses_same_real_worker_admission(service, owned_db, tmp_path, monkeypatch, capacity):
    from fastapi import HTTPException

    core = Scheduler(SchedulerConfig(
        database_url=f"sqlite:///{tmp_path}/tasks.db", base_path=tmp_path / "scheduler",
        min_workers=1, max_workers=capacity, write_buffer_flush_interval=0.01,
    ))
    await core.start()
    async def existing_core():
        return core
    monkeypatch.setattr("tldw_Server_API.app.core.Scheduler.get_global_scheduler", existing_core)
    workflow_id = saved_definition(owned_db)
    schedule_id = create_schedule(service, workflow_id, enabled=False)
    user = User(id=1, username="owner", is_active=True, tenant_id="default")
    try:
        if capacity == 1:
            with pytest.raises(HTTPException) as refused:
                await routes.run_now(schedule_id, current_user=user)
            assert refused.value.status_code == 503  # nosec B101 # pytest refusal oracle
            await core.write_buffer.flush()
            assert await core.backend.get_ready_tasks("workflows") == []  # nosec B101 # pytest no-enqueue oracle
        else:
            response = await routes.run_now(schedule_id, current_user=user)
            assert core.get_status()["worker_pool"]["workers_by_queue"].get("workflows", 0) >= 1  # nosec B101 # pytest admission oracle
            runs = await wait_for(lambda: owned_db.list_runs(tenant_id="default", user_id="1", workflow_id=workflow_id))
            run = await wait_for(lambda: (r if (r := owned_db.get_run(runs[0].run_id)).status == "succeeded" else None))
            assert json.loads(run.outputs_json)["text"] == MARKER  # nosec B101 # pytest actual execution oracle
            assert await core.get_task(response["task_id"]) is not None  # nosec B101 # pytest actual task oracle
    finally:
        await core.stop()


def _blocked_seven(monkeypatch) -> None:
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({7}))


async def test_workflow_run_skips_a_blocked_owner(owned_db, monkeypatch) -> None:
    _blocked_seven(monkeypatch)
    payload = {
        "user_id": "7", "tenant_id": "default", "mode": "sync",
        "definition_snapshot": DEFINITION, "inputs": {"marker": MARKER},
    }
    assert await handler.workflow_run(payload) == {"status": "skipped", "reason": "owner_blocked"}
    assert owned_db.list_runs(tenant_id="default", user_id="7") == []


def _audio_occurrence(db):
    """A finished watchlist run of user 7 with an audio briefing occurrence: (job, run, occurrence)."""
    job = db.create_job(
        name="blocked owner job", description=None, scope_json=json.dumps({}), schedule_expr=None,
        schedule_timezone="UTC", active=True, max_concurrency=1, per_host_delay_ms=0,
        retry_policy_json=json.dumps({}), output_prefs_json=json.dumps({}), job_filters_json=None,
    )
    run = db.create_run(int(job.id), status="finished")
    occurrence = db.create_or_get_briefing_occurrence(
        run_id=int(run.id), occurrence_key="blocked-audio",
        contract_json=json.dumps({"audio": {"enabled": True}, "delivery": {}}),
    )
    return job, run, occurrence


def _queued_audio_attempt(db):
    """A queued audio attempt of blocked user 7: (run, occurrence, attempt id, the audio workflow's payload)."""
    job, run, occurrence = _audio_occurrence(db)
    claimed = db.claim_briefing_attempt(occurrence_id=int(occurrence.id), artifact_version=1, adapter="audio")
    attempt_id = int(db.transition_briefing_attempt(int(claimed.id), expected_states={"intent"}, state="queued").id)
    metadata = {
        "source": "watchlist_audio_briefing", "briefing_occurrence_id": int(occurrence.id),
        "briefing_attempt_id": attempt_id, "watchlist_job_id": int(job.id), "watchlist_run_id": int(run.id),
    }
    payload = {
        "user_id": "7", "tenant_id": "default", "mode": "sync",
        "definition_snapshot": DEFINITION, "inputs": {}, "metadata": metadata,
    }
    return run, occurrence, attempt_id, payload


async def test_skipped_audio_briefing_closes_its_attempt_and_shows_on_the_run(owned_db, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = WatchlistsDatabase.for_user(7)
    run, occurrence, attempt_id, payload = _queued_audio_attempt(db)
    _blocked_seven(monkeypatch)
    assert await handler.workflow_run(payload) == {"status": "skipped", "reason": "owner_blocked"}
    attempt = db.get_briefing_attempt(attempt_id)
    stage = briefing_delivery._read_stages(db.get_briefing_occurrence(int(occurrence.id)))[
        attempt.requested_stage or "generate_audio"
    ]
    assert (attempt.state, stage["status"], stage["code"]) == ("failed", "failed", "owner_blocked")
    # What GET /watchlists/runs/{run_id}/audio reads: the run says failed, and why.
    stats = json.loads(db.get_run(int(run.id)).stats_json or "{}")
    assert (stats.get("audio"), stats.get("audio_briefing_status")) == (
        {"run_id": int(run.id), "status": "failed", "fallback_reason": "owner_blocked", "audio_request_id": None},
        "failed",
    )


async def test_a_skip_never_overwrites_a_finished_audio_projection(owned_db, monkeypatch, tmp_path) -> None:
    # A guard: a skipped task that is delivered after the briefing really finished changes nothing on the run.
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = WatchlistsDatabase.for_user(7)
    run, _occurrence, attempt_id, payload = _queued_audio_attempt(db)
    db.transition_briefing_attempt(attempt_id, expected_states={"queued"}, state="successful")
    finished = {"audio": {"status": "completed", "download_url": "/audio/1"}}
    db.update_run(int(run.id), stats_json=json.dumps(finished))
    _blocked_seven(monkeypatch)
    assert await handler.workflow_run(payload) == {"status": "skipped", "reason": "owner_blocked"}
    assert db.get_briefing_attempt(attempt_id).state == "successful"
    assert json.loads(db.get_run(int(run.id)).stats_json) == finished


async def test_a_skip_whose_projection_cannot_be_written_still_skips(owned_db, monkeypatch, tmp_path) -> None:
    # A guard: the Scheduler task must still complete as skipped, or the dependent delivery task never runs.
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = WatchlistsDatabase.for_user(7)
    _run, _occurrence, attempt_id, payload = _queued_audio_attempt(db)
    _blocked_seven(monkeypatch)

    def _busy(self, *_args, **_kwargs):  # what the content stores raise for a locked SQLite file
        raise TransientContentionError("database is locked")

    monkeypatch.setattr(WatchlistsDatabase, "update_run", _busy)
    assert await handler.workflow_run(payload) == {"status": "skipped", "reason": "owner_blocked"}
    assert db.get_briefing_attempt(attempt_id).state == "failed"


async def test_a_skip_still_skips_when_the_collections_store_cannot_be_opened(owned_db, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = WatchlistsDatabase.for_user(7)
    _run, _occurrence, attempt_id, payload = _queued_audio_attempt(db)
    _blocked_seven(monkeypatch)

    def _no_collections_db(_user_id):
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(CollectionsDatabase, "for_user", _no_collections_db)
    assert await handler.workflow_run(payload) == {"status": "skipped", "reason": "owner_blocked"}
    assert db.get_briefing_attempt(attempt_id).state == "failed"


async def test_skipped_audio_workflow_with_a_missing_attempt_row_still_skips(owned_db, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = WatchlistsDatabase.for_user(7)
    job, run, occurrence = _audio_occurrence(db)  # the occurrence exists; attempt 999 does not
    stages = briefing_delivery._read_stages(occurrence)
    _blocked_seven(monkeypatch)
    metadata = {
        "source": "watchlist_audio_briefing", "briefing_occurrence_id": int(occurrence.id),
        "briefing_attempt_id": 999, "watchlist_job_id": int(job.id), "watchlist_run_id": int(run.id),
    }
    payload = {
        "user_id": "7", "tenant_id": "default", "mode": "sync",
        "definition_snapshot": DEFINITION, "inputs": {}, "metadata": metadata,
    }
    assert await handler.workflow_run(payload) == {"status": "skipped", "reason": "owner_blocked"}
    assert owned_db.list_runs(tenant_id="default", user_id="7") == []
    assert briefing_delivery._read_stages(db.get_briefing_occurrence(int(occurrence.id))) == stages  # nothing written


@pytest.fixture
def virtual_key(monkeypatch):
    """Observe issuance time without generating or logging a real token."""
    from tldw_Server_API.app.core.AuthNZ import jwt_service

    clock = SimpleNamespace(now=0, issued=[])

    class Issuer:
        def __init__(self, settings):
            self.settings = settings

        def create_virtual_access_token(self, **claims):
            clock.issued.append((clock.now, claims))
            return f"scheduled-canary-{clock.now}"

    monkeypatch.setenv("WORKFLOWS_MINT_VIRTUAL_KEYS", "true")
    monkeypatch.setenv("WORKFLOWS_VIRTUAL_KEY_TTL_MIN", "2")
    monkeypatch.setattr(jwt_service, "JWTService", Issuer)
    return clock


async def queued_workflow(service, db, *, mode="async", inputs=None):
    """Use the real schedule dispatcher and capture its durable task boundary."""
    service._core_scheduler = SimpleNamespace(
        worker_pool=SimpleNamespace(get_status=lambda: {"workers_by_queue": {"workflows": 1}}),
        submit=AsyncMock(return_value="submitted"),
    )
    sid = service.create(
        tenant_id="default", user_id="1", workflow_id=saved_definition(db), name="virtual",
        cron="* * * * *", timezone="UTC", inputs=inputs or {"marker": MARKER}, run_mode=mode,
        validation_mode="block", enabled=True,
    )
    await service._run_schedule(sid, user_id=1)
    return sid, service._core_scheduler.submit.await_args.kwargs


@pytest.mark.parametrize("backend_name", ["sqlite", "postgres"])
async def test_no_virtual_key_in_scheduler_storage(
    service, owned_db, virtual_key, tmp_path, backend_name, request,
):
    """Inspect the queued task, compressed payload, diagnostics and actual DLQ row."""
    from loguru import logger

    from tldw_Server_API.app.core.Scheduler.backends.factory import create_backend
    from tldw_Server_API.app.core.Scheduler.base import Task
    from tldw_Server_API.app.core.Scheduler.services.payload_service import PayloadService

    url = (request.getfixturevalue("pg_temp_db")["dsn"] if backend_name == "postgres"
           else f"sqlite:///{tmp_path}/tasks.db")
    config = SchedulerConfig(
        database_url=url, base_path=tmp_path, payload_threshold_bytes=1024, payload_compression=True,
    )
    backend = create_backend(config)
    await backend.connect()
    messages = []
    sink = logger.add(messages.append, format="{message} {extra}")
    try:
        sid, submission = await queued_workflow(service, owned_db, inputs={"marker": "a" * 2048})
        # Scheduler.submit also accepts admission controls that never enter Task.
        task = Task(
            handler=submission["handler"], payload=submission["payload"],
            queue_name=submission["queue_name"], metadata=submission["metadata"],
        )
        await backend.enqueue(task)
        persisted = await backend.get_task(task.id)
        blobs = PayloadService(backend, config)
        ref = await blobs.store_payload(task.id, task.payload)
        assert ref
        header, _ = blobs._read_payload_file(blobs._get_payload_path(ref))
        assert header["compressed"] is True
        restored = await blobs.load_payload(ref)
        assert restored == persisted.payload == task.payload
        assert await backend.move_to_dlq(task.id, "test delivery failure")
        dead = await backend.fetch("SELECT * FROM dead_letter_queue")
        assert len(dead) == 1
        assert "scheduled-canary-" not in repr((submission, persisted.to_dict(), header, restored, dead, messages))
        assert virtual_key.issued == []
        assert restored["virtual_key_schedule_id"] == sid
        assert "secrets" not in restored
    finally:
        logger.remove(sink)
        await backend.disconnect()


@pytest.mark.parametrize("mode", ["async", "sync"])
async def test_virtual_key_minted_after_both_queues(service, owned_db, virtual_key, mode, monkeypatch):
    """An engine concurrency wait must not consume the bearer lifetime either."""
    sid, task = await queued_workflow(service, owned_db, mode=mode)
    payload = task["payload"]
    original = json.dumps(payload)
    virtual_key.now += 600
    scheduler = WorkflowScheduler.instance()
    scheduler.tenant_limit = 1
    scheduler._active_tenant["default"] = 1
    scheduler._active_runs["prior"] = ("default", None)
    seen = []
    execute = WorkflowEngine._run_step_adapter

    async def observe(self, kind, config, context, *args, **kwargs):
        seen.append(context.get("secrets"))
        return await execute(self, kind, config, context, *args, **kwargs)

    monkeypatch.setattr(WorkflowEngine, "_run_step_adapter", observe)
    dispatch = asyncio.create_task(handler.workflow_run(payload))
    await wait_for(lambda: scheduler._queue)
    issued_while_queued = list(virtual_key.issued)
    virtual_key.now += 600
    scheduler.notify_finished("default", None, run_id="prior")
    result = await asyncio.wait_for(dispatch, 5)
    assert result["status"] == ("queued" if mode == "async" else "succeeded")
    rid = result["run_id"]
    await wait_for(lambda: owned_db.get_run(rid).status == "succeeded")
    assert issued_while_queued == []
    assert virtual_key.issued == [(1200, {
        "user_id": 1, "username": "1", "role": "user", "scope": "workflows",
        "ttl_minutes": 2, "schedule_id": sid,
    })]
    assert seen == [{"jwt": "scheduled-canary-1200"}]
    # The engine reports success before it drops the run's in-memory secret.
    await wait_for(lambda: rid not in WorkflowEngine._RUN_SECRETS)
    assert json.dumps(payload) == original
    assert "scheduled-canary-" not in repr((result, owned_db.get_run(rid), owned_db.get_events(rid)))


@pytest.mark.parametrize("change", ["deleted", "disabled", "tenant", "owner", "workflow", "inputs"])
async def test_stale_virtual_key_authority_cannot_mint(service, owned_db, virtual_key, change):
    sid, task = await queued_workflow(service, owned_db, mode="sync")
    if change == "deleted":
        service.delete(sid)
    elif change == "disabled":
        service.update(sid, {"enabled": False})
    elif change == "inputs":
        task["payload"]["inputs"] = {"marker": "different"}
    elif change == "workflow":
        service._get_db(1).update_schedule(sid, {"workflow_id": task["payload"]["workflow_id"] + 1})
    else:
        # Ownership is not editable through the store, so simulate a replaced row.
        column = "user_id" if change == "owner" else "tenant_id"
        service._get_db(1).backend.execute(f"UPDATE workflow_schedules SET {column} = '2' WHERE id = ?", (sid,))
    result = await handler.workflow_run(task["payload"])
    assert result["status"] == "failed"
    assert virtual_key.issued == []


@pytest.mark.parametrize("phase", ["enqueue", "worker"])
async def test_worker_respects_disabled_virtual_keys(service, owned_db, virtual_key, phase, monkeypatch):
    if phase == "enqueue":
        monkeypatch.delenv("WORKFLOWS_MINT_VIRTUAL_KEYS")
    _, task = await queued_workflow(service, owned_db, mode="sync")
    monkeypatch.setenv("WORKFLOWS_MINT_VIRTUAL_KEYS", "true" if phase == "enqueue" else "false")
    assert (await handler.workflow_run(task["payload"]))["status"] == "succeeded"
    assert virtual_key.issued == []


@pytest.mark.parametrize("field, value", [
    ("secrets", {"jwt": "caller-provided"}), ("definition_snapshot", DEFINITION),
    ("metadata", {"source": "other"}), ("user_id", None), ("virtual_key_schedule_id", " "),
])
async def test_virtual_key_intent_rejects_ambiguous_task(service, owned_db, virtual_key, field, value):
    _, task = await queued_workflow(service, owned_db, mode="sync")
    task["payload"][field] = value
    with pytest.raises(ValueError):
        await handler.workflow_run(task["payload"])
    assert virtual_key.issued == []
    assert owned_db.list_runs(tenant_id="default", user_id="1") == []


async def test_virtual_key_failure_is_sanitized(service, owned_db, virtual_key, monkeypatch):
    from loguru import logger

    from tldw_Server_API.app.core.AuthNZ import jwt_service

    _, task = await queued_workflow(service, owned_db, mode="sync")

    def fail(*args, **kwargs):
        raise RuntimeError("scheduled-canary-error")

    monkeypatch.setattr(jwt_service.JWTService, "create_virtual_access_token", fail)
    messages = []
    sink = logger.add(messages.append, format="{message} {extra}", diagnose=True)
    try:
        result = await handler.workflow_run(task["payload"])
        rid = result["run_id"]
        assert result["status"] == "failed"
        assert "scheduled-canary-" not in repr((messages, result, owned_db.get_run(rid), owned_db.get_events(rid)))
    finally:
        logger.remove(sink)


async def test_scheduled_virtual_key_postgres_authority(pg_temp_db, owned_db, virtual_key, monkeypatch):
    """A worker can validate the shared PostgreSQL schedule without redoing schema setup."""
    monkeypatch.delenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", raising=False)
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", pg_temp_db["dsn"])
    service = recurring._WFRecurringScheduler()
    try:
        sid, task = await queued_workflow(service, owned_db, mode="sync")

        def unexpected_bootstrap(*args):
            pytest.fail("Worker cannot initialize the schedule schema")

        monkeypatch.setattr(recurring.WorkflowsSchedulerDB, "_ensure_schema", unexpected_bootstrap)
        assert (await handler.workflow_run(task["payload"]))["status"] == "succeeded"
        assert virtual_key.issued[0][1]["schedule_id"] == sid
    finally:
        service._db.backend.get_pool().close_all()
