"""Recurring concurrency is decided by persisted execution, even after a scheduler restart."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import quote
from uuid import UUID

import pytest

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from tldw_Server_API.app.core.Scheduler import Scheduler, SchedulerConfig
from tldw_Server_API.app.core.Scheduler.core.worker_pool import Worker
from tldw_Server_API.app.core.Scheduler.handlers import workflows
from tldw_Server_API.app.core.Usage import quota_checks
from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine
from tldw_Server_API.app.services import workflows_scheduler as recurring

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture(params=["sqlite", "postgres"])
async def stores(request, tmp_path, monkeypatch):
    """Run real queue and definition stores with deterministic, manually stepped workers."""
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "definitions.db"))
    monkeypatch.setattr(blocked_owners, "owner_blocked_async", AsyncMock(return_value=False))
    monkeypatch.setattr(recurring, "ensure_schedule_queue_worker", AsyncMock())
    monkeypatch.setattr(quota_checks, "workflows_runs_consume", AsyncMock(return_value=SimpleNamespace(allowed=True)))
    postgres = request.param == "postgres"
    backend = request.getfixturevalue("pg_restricted_backend") if postgres else None
    url = f"sqlite:///{tmp_path}/tasks.db"
    if backend:
        cfg = backend.config
        url = (
            f"postgresql://{cfg.pg_user}:{quote(cfg.pg_password, safe='')}@{cfg.pg_host}:{cfg.pg_port}/"
            f"{cfg.pg_database}"
        )
    db = WorkflowsDatabase(backend=backend, db_path=str(tmp_path / "runs.db"))
    monkeypatch.setattr(
        workflows, "_get_wf_db", lambda: db if backend else WorkflowsDatabase(db_path=str(tmp_path / "runs.db"))
    )
    definition = db.create_definition(
        tenant_id="default", name="daily", version=1, owner_id="1", visibility="private",
        description=None, tags=[], definition={"name": "daily", "steps": []},
    )
    core = Scheduler(SchedulerConfig(database_url=url, base_path=tmp_path / "scheduler", min_workers=1, max_workers=1))
    await core.start()

    def service():
        scheduler = recurring._WFRecurringScheduler()
        scheduler._core_scheduler = core
        if backend:
            scheduler._db = WorkflowsSchedulerDB(backend=backend)
        return scheduler

    schedules = service()._get_db(1)

    def register(*, mode="skip", acp=False):
        schedules.create_schedule(
            id="daily", tenant_id="default", user_id="1", workflow_id=definition,
            name="daily", cron="0 9 * * *", timezone="UTC", inputs={}, concurrency_mode=mode,
            acp_config_json='{"prompt":"daily"}' if acp else None,
        )

    async def fire(acp=False, *, scheduled_for=None):
        scheduler = service()
        if acp:
            result = await scheduler._run_acp_schedule("daily", 1, scheduled_for=scheduled_for)
        else:
            result = await scheduler._run_schedule("daily", 1, scheduled_for=scheduled_for)
        await core.write_buffer.flush()
        return result

    try:
        yield register, fire, core, schedules, db
    finally:
        await core.stop()
        db.close()


@pytest.mark.parametrize("mode", ["skip", "queue"])
async def test_async_workflow_outlives_its_completed_scheduler_task(stores, monkeypatch, mode):
    register, fire, core, schedules, db = stores
    register(mode=mode)
    active = []

    def slow_submit(self, run_id, mode):
        active.append(run_id)
        db.update_run_status(run_id, "running")

    monkeypatch.setattr(WorkflowEngine, "submit", slow_submit)
    worker = Worker("test", core.backend, core.registry, core.config, "workflows")
    await fire()
    first = await core.backend.dequeue_atomic("workflows", "test")
    assert first is not None and await worker._process_task(first)
    assert len(active) == 1 and db.get_run(active[0]).status == "running"
    await fire()
    second = await core.backend.dequeue_atomic("workflows", "test")
    if mode == "skip":
        assert second is None
        assert schedules.get_schedule("daily").last_status == "skipped_overlap"
        db.update_run_status(active[0], "succeeded")
        await fire()
        second = await core.backend.dequeue_atomic("workflows", "test")
    assert second is not None and await worker._process_task(second)
    assert len(set(active)) == 2


@pytest.mark.parametrize("mode", ["skip", "queue"])
async def test_acp_overlap_and_terminal_release(stores, mode):
    register, fire, core, schedules, _ = stores
    register(mode=mode, acp=True)
    await fire(True)
    first = await core.backend.dequeue_atomic("acp", "runner")
    assert first is not None
    await fire(True)
    second = await core.backend.dequeue_atomic("acp", "runner")
    if mode == "skip":
        assert second is None
        assert schedules.get_schedule("daily").last_status == "skipped_overlap"
    assert await core.backend.ack(first.id, {}, lease_id=first.lease_id, worker_id="runner")
    if mode == "skip":
        await fire(True)
        second = await core.backend.dequeue_atomic("acp", "runner")
    assert second is not None and second.id != first.id


async def test_independent_schedulers_cannot_admit_two_queued_acp_runs(stores):
    register, fire, core, _, _ = stores
    register(acp=True)
    await asyncio.gather(fire(True), fire(True))
    assert await core.backend.dequeue_atomic("acp", "runner") is not None
    assert await core.backend.dequeue_atomic("acp", "runner") is None


async def test_expired_worker_lease_retries_same_acp_claim_before_releasing_it(stores):
    register, fire, core, _, _ = stores
    register(acp=True)
    await fire(True)
    queue = core.backend
    first = await queue.dequeue_atomic("acp", "abandoned")
    expired = datetime.now(timezone.utc) - timedelta(hours=1)
    if queue.config.is_sqlite:
        await queue.execute("UPDATE task_leases SET expires_at = ? WHERE lease_id = ?", expired.isoformat(), first.lease_id)
    else:
        await queue.pool.execute("UPDATE tasks SET lease_expires_at = $1 WHERE lease_id = $2", expired, first.lease_id)
    assert await queue.reclaim_expired_leases() == 1
    await fire(True)
    retry = await queue.dequeue_atomic("acp", "recovered")
    assert retry.id == first.id
    assert await queue.dequeue_atomic("acp", "duplicate") is None
    assert await queue.nack(retry.id, "failed", retry=False, lease_id=retry.lease_id, worker_id="recovered")
    await fire(True)
    assert (await queue.dequeue_atomic("acp", "next")).id != first.id


async def test_abandoned_unpublished_claim_can_be_recovered(stores, monkeypatch):
    register, fire, core, schedules, _ = stores
    register(acp=True)
    with monkeypatch.context() as failure:
        failure.setattr(core.backend, "enqueue", AsyncMock(side_effect=ConnectionError("publisher interrupted")))
        await fire(True)
    await fire(True)
    assert await core.backend.dequeue_atomic("acp", "premature") is None
    original = schedules.get_skip_claim("daily")
    receipt = json.loads(original)
    receipt["reserved_at"] = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    assert schedules.replace_skip_claim("daily", original, json.dumps(receipt))
    await fire(True)
    assert (await core.backend.dequeue_atomic("acp", "next")).id != receipt["task_id"]


async def test_engine_rejection_leaves_no_permanent_skip_claim(stores, monkeypatch):
    register, fire, core, _, db = stores
    register()
    await fire()
    task = await core.backend.dequeue_atomic("workflows", "test")
    worker = Worker("test", core.backend, core.registry, core.config, "workflows")

    def reject(self, run_id, mode):
        raise RuntimeError("engine did not accept the run")

    monkeypatch.setattr(WorkflowEngine, "submit", reject)
    assert await worker._process_task(task) is False
    await fire()
    assert await core.backend.dequeue_atomic("workflows", "next") is not None
    assert db.list_runs(tenant_id="default")[0].status == "failed"


async def test_active_acp_prompt_blocks_another_business_run(stores, monkeypatch):
    from tldw_Server_API.app.core.Agent_Client_Protocol import runner_client

    register, fire, core, _, _ = stores
    register(acp=True)
    started, resume = asyncio.Event(), asyncio.Event()

    async def slow_prompt(session_id, prompt):
        started.set()
        await resume.wait()
        return {}

    runner = AsyncMock()
    runner.prompt.side_effect = slow_prompt
    runner.create_session.return_value = "session"
    monkeypatch.setattr(runner_client, "get_runner_client", AsyncMock(return_value=runner))
    await fire(True)
    task = await core.backend.dequeue_atomic("acp", "test")
    worker = Worker("test", core.backend, core.registry, core.config, "acp")
    processing = asyncio.create_task(worker._process_task(task))
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        await fire(True)
        assert await core.backend.dequeue_atomic("acp", "next") is None
    finally:
        resume.set()
        assert await processing
    runner.create_session.assert_awaited_once()
    runner.prompt.assert_awaited_once()
    runner.close_session.assert_awaited_once_with("session")


async def test_recovered_worker_uses_the_reserved_run_once_after_a_crash(stores, monkeypatch):
    register, fire, core, _, db = stores
    register()
    await fire()
    task = await core.backend.dequeue_atomic("workflows", "recovered")
    run_id = UUID(task.id).hex
    db.create_run(
        run_id=run_id, user_id="1", tenant_id="default", inputs={},
        workflow_id=task.payload["workflow_id"], definition_snapshot={"name": "daily", "steps": []},
    )
    submitted = []

    def start(self, run_id, mode):
        submitted.append(run_id)
        db.update_run_status(run_id, "running")

    monkeypatch.setattr(WorkflowEngine, "submit", start)
    from tldw_Server_API.app.core.Scheduler.recurring_skip import execute_task

    await execute_task(core.registry, task)
    assert submitted == [run_id]
    await execute_task(core.registry, task)
    assert submitted == [run_id]
    assert await core.backend.ack(task.id, {}, lease_id=task.lease_id, worker_id="recovered")
    await fire()
    assert await core.backend.dequeue_atomic("workflows", "next") is None
    db.update_run_status(run_id, "cancelled")
    await fire()
    assert await core.backend.dequeue_atomic("workflows", "next") is not None


@pytest.mark.parametrize("state", ["queued", "running"])
async def test_cancel_abandoned_engine_run_after_queue_retention(stores, monkeypatch, state):
    register, fire, core, schedules, db = stores
    register()
    await fire()
    task = await core.backend.dequeue_atomic("workflows", "test")
    run_id = UUID(task.id).hex
    db.create_run(run_id=run_id, user_id="1", tenant_id="default", inputs={}, workflow_id=task.payload["workflow_id"])
    db.update_run_status(run_id, state)
    assert await core.backend.ack(task.id, {"run_id": run_id}, lease_id=task.lease_id, worker_id="test")
    original = schedules.get_skip_claim("daily")
    old = json.loads(original)
    old["reserved_at"] = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
    assert schedules.replace_skip_claim("daily", original, json.dumps(old))

    # A missing queue row does not authorize replacing an active workflow.
    monkeypatch.setattr(core.backend, "get_task", AsyncMock(return_value=None))
    await fire()
    assert await core.backend.dequeue_atomic("workflows", "next") is None
    assert WorkflowEngine(db=db).cancel(run_id) == "applied"
    await fire()
    assert await core.backend.dequeue_atomic("workflows", "next") is not None


async def test_receipt_checks_and_updates_stay_off_event_loop(stores, monkeypatch):
    from threading import get_ident

    register, fire, core, _, _ = stores
    register()
    loop_thread = get_ident()
    observed = set()

    def probe(target, name):
        original = getattr(target, name)

        def check(*args, **kwargs):
            observed.add((name, get_ident() == loop_thread))
            return original(*args, **kwargs)

        monkeypatch.setattr(target, name, check)

    probe(WorkflowsSchedulerDB, "get_skip_claim")
    probe(WorkflowsSchedulerDB, "replace_skip_claim")
    probe(WorkflowsDatabase, "get_run")
    await fire()
    task = await core.backend.dequeue_atomic("workflows", "test")
    assert await core.backend.ack(task.id, {}, lease_id=task.lease_id, worker_id="test")
    await fire()
    assert observed == {("get_skip_claim", False), ("replace_skip_claim", False), ("get_run", False)}


@pytest.mark.parametrize("acp,queue", [(False, "workflows"), (True, "acp")])
async def test_skip_applies_to_distinct_nominal_slots(stores, acp, queue):
    """A replay uses its original task and a new slot waits for business completion."""
    register, fire, core, schedules, _ = stores
    register(acp=acp)
    slot = datetime(2026, 11, 1, 9, tzinfo=timezone.utc)
    await fire(acp, scheduled_for=slot)
    first = await core.backend.dequeue_atomic(queue, "runner")
    assert first is not None
    await fire(acp, scheduled_for=slot)
    await fire(acp, scheduled_for=slot + timedelta(days=1))
    assert await core.backend.dequeue_atomic(queue, "runner") is None
    assert schedules.get_schedule("daily").last_status == "skipped_overlap"
    assert await core.backend.ack(first.id, {}, lease_id=first.lease_id, worker_id="runner")
    await fire(acp, scheduled_for=slot)
    await fire(acp, scheduled_for=slot + timedelta(days=2))
    next_task = await core.backend.dequeue_atomic(queue, "runner")
    assert next_task is not None and next_task.id != first.id
    assert next_task.metadata["scheduled_for"] == (slot + timedelta(days=2)).isoformat()


@pytest.mark.parametrize("lost_reply", [True, False])
async def test_skip_retries_the_same_slot_across_publication_failure(stores, monkeypatch, lost_reply):
    """A retry can finish a missing insert and never requeues an admitted slot."""
    register, fire, core, schedules, _ = stores
    register(acp=True)
    slot = datetime(2026, 11, 1, 9, tzinfo=timezone.utc)
    enqueue = core.backend.enqueue_occurrence

    async def interrupt(task, key):
        if lost_reply:
            await enqueue(task, key)
        raise RuntimeError("interrupted publication")

    with monkeypatch.context() as failure:
        failure.setattr(core.backend, "enqueue_occurrence", interrupt)
        await fire(True, scheduled_for=slot)
    reserved = json.loads(schedules.get_skip_claim("daily"))["task_id"]
    await fire(True, scheduled_for=slot)
    first = await core.backend.dequeue_atomic("acp", "runner")
    assert first is not None and first.id == reserved
    assert await core.backend.dequeue_atomic("acp", "runner") is None
    assert await core.backend.ack(first.id, {}, lease_id=first.lease_id, worker_id="runner")
    await fire(True, scheduled_for=slot + timedelta(days=1))
    current = schedules.get_skip_claim("daily")
    assert json.loads(current)["task_id"] != reserved
    await fire(True, scheduled_for=slot)
    assert schedules.get_skip_claim("daily") == current


async def test_unpublished_same_slot_race_cannot_confirm_a_skip(stores, monkeypatch):
    """A replica can win the reservation and stop before committing its queue insert."""
    register, fire, core, schedules, _ = stores
    register(acp=True)
    slot = datetime(2026, 11, 1, 9, tzinfo=timezone.utc)
    replace = WorkflowsSchedulerDB.replace_skip_claim

    def interrupted_replica(db, schedule_id, expected, claim, *, expected_schedule=None):
        assert replace(db, schedule_id, expected, claim, expected_schedule=expected_schedule)
        return False

    with monkeypatch.context() as replica:
        replica.setattr(WorkflowsSchedulerDB, "replace_skip_claim", interrupted_replica)
        assert await fire(True, scheduled_for=slot) is False
    assert schedules.get_schedule("daily").last_status == "error"
    await fire(True, scheduled_for=slot)
    assert await core.backend.dequeue_atomic("acp", "runner") is not None
    assert await core.backend.dequeue_atomic("acp", "runner") is None


@pytest.mark.parametrize(("mutation", "expected_result", "expected_status"), [
    ({"enabled": False}, None, "pending"),
    ({"concurrency_mode": "queue"}, False, "error"),
])
async def test_concurrent_disable_or_mode_switch_does_not_record_false_overlap(
    stores, monkeypatch, mutation, expected_result, expected_status
):
    """Disabling or switching to queue mode mid-claim must never misreport skipped_overlap."""
    register, fire, _core, schedules, _ = stores
    register(acp=True)
    slot = datetime(2026, 11, 1, 10, tzinfo=timezone.utc)
    replace = WorkflowsSchedulerDB.replace_skip_claim

    def mutate_before_claim(db, schedule_id, expected, claim, *, expected_schedule=None):
        db.update_schedule(schedule_id, mutation)
        return replace(db, schedule_id, expected, claim, expected_schedule=expected_schedule)

    with monkeypatch.context() as race:
        race.setattr(WorkflowsSchedulerDB, "replace_skip_claim", mutate_before_claim)
        assert await fire(True, scheduled_for=slot) is expected_result
    assert schedules.get_schedule("daily").last_status == expected_status


async def test_concurrent_delete_of_previously_run_schedule_raises_schedule_changed_not_overlap(
    stores, monkeypatch
):
    """Deleting a schedule that already holds a completed skip_claim must not misclassify as overlap."""
    register, fire, core, schedules, _ = stores
    register(acp=True)
    first_slot = datetime(2026, 11, 1, 9, tzinfo=timezone.utc)
    assert await fire(True, scheduled_for=first_slot) is None
    first_task = await core.backend.dequeue_atomic("acp", "runner")
    assert first_task is not None
    assert await core.backend.ack(first_task.id, {"ok": True}, lease_id=first_task.lease_id, worker_id="runner")
    assert schedules.get_skip_claim("daily") is not None

    second_slot = datetime(2026, 11, 1, 10, tzinfo=timezone.utc)
    replace = WorkflowsSchedulerDB.replace_skip_claim
    orig_set_history = WorkflowsSchedulerDB.set_history
    recorded_statuses: list[str | None] = []
    deleted = False

    def delete_before_claim(db, schedule_id, expected, claim, *, expected_schedule=None):
        nonlocal deleted
        assert expected is not None
        deleted = db.delete_schedule(schedule_id)
        return replace(db, schedule_id, expected, claim, expected_schedule=expected_schedule)

    def track_history(db, schedule_id, *args, **kwargs):
        recorded_statuses.append(kwargs.get("last_status"))
        return orig_set_history(db, schedule_id, *args, **kwargs)

    with monkeypatch.context() as race:
        race.setattr(WorkflowsSchedulerDB, "replace_skip_claim", delete_before_claim)
        race.setattr(WorkflowsSchedulerDB, "set_history", track_history)
        assert await fire(True, scheduled_for=second_slot) is None
    assert deleted is True
    assert "skipped_overlap" not in recorded_statuses
    assert schedules.get_schedule("daily") is None
    assert await core.backend.dequeue_atomic("acp", "runner") is None
