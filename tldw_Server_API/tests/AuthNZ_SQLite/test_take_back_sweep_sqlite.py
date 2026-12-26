"""TASK-15683: a take-back pauses the account's automations and removes what an intruder set up."""
# ruff: noqa: F811 - the fixtures imported by name below are requested as test parameters
import asyncio
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg_pool
import pytest

from tldw_Server_API.app.core.Audit.unified_audit_service import AuditEventType
from tldw_Server_API.app.core.AuthNZ import account_lock, api_key_audit, blocked_owners, take_back_sweep
from tldw_Server_API.app.core.AuthNZ.account_lock import clear_lock
from tldw_Server_API.app.core.AuthNZ.blocked_owners import owner_blocked_async
from tldw_Server_API.app.core.AuthNZ.repos.prototype_workspaces_repo import PrototypeWorkspacesRepo
from tldw_Server_API.app.core.AuthNZ.repos.shared_workspace_repo import SharedWorkspaceRepo
from tldw_Server_API.app.core.AuthNZ.repos.telegram_runtime_repo import TelegramRuntimeRepo
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.take_back_sweep import PausedItem, SweepReport, take_back_notice_message
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.Meetings_DB import MeetingsDatabase
from tldw_Server_API.app.core.DB_Management.Scheduled_Tasks_DB import ScheduledTasksDatabase
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from tldw_Server_API.app.core.exceptions import DatabaseError as AuthnzDatabaseError
from tldw_Server_API.app.core.exceptions import StoragePathValidationError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Workflows import engine as engine_mod
from tldw_Server_API.app.services.scheduled_task_automation_service import ScheduledTaskAutomationService
from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import (  # noqa: F401 - lockable is a fixture
    lock_user,
    lockable,
    unlock_user,
)
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user
from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_schema_sqlite import (  # noqa: F401 - fixtures
    NEW,
    OLD,
    _move_email,
    _row,
    lock_db,
    owner_db,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_account_unlock_sqlite import INTRUDER, OWNER, _lock, _redeem, _set_email


def _with_scheduler(user_id, use):
    """Use the user's scheduler store, and close the pool a PostgreSQL store opened for it."""
    db = WorkflowsSchedulerDB(user_id=user_id)
    try:
        return use(db)
    finally:
        if db.backend.config.backend_type == BackendType.POSTGRESQL:
            db.backend.get_pool().close_all()


def _schedules(user_id):
    return _with_scheduler(user_id, lambda db: db.list_all_schedules(user_id=str(user_id), limit=200))


def _definition(user_id):
    rows, _total = ScheduledTasksDatabase.for_user(user_id).list_definitions(user_id, limit=200)
    return rows[0]


def _triggers(user_id):
    db = ACPSessionsDB()
    try:
        return db.list_webhook_triggers(user_id)
    finally:
        db.close()


def _add_definition(tasks, uid, tag="one"):
    schedule = {"kind": "interval", "every_minutes": 60}
    preview = tasks.create_preview(
        owner_id=uid, mode="create", family="recurring_question", definition_id=None, definition_version=None,
        status="valid", payload_hash=f"hash-{uid}-{tag}", normalized_config={}, validation_errors=[], warnings=[],
        risk_class=None, visibility_policy="owner", schedule_preview=schedule,
        redaction_policy={"fields": [], "mode": "none"},
        expires_at=(datetime.now(timezone.utc) + timedelta(hours=24)).isoformat(), created_by="test",
    )
    tasks.create_definition(
        owner_id=uid, family="recurring_question", name=f"Definition {tag}", description=None,
        lifecycle="configured", health="execution_unavailable", schedule=schedule,
        input={"question": "What changed today?"}, visibility_policy="owner", notification_policy={},
        approval_policy={}, preview_id=preview.id, created_by="test", updated_by="test",
    )


def _arrange(user_id, other_id):
    """For each user: two enabled workflow schedules (one with acp_config_json), one disabled schedule, one
    configured definition and one enabled ACP trigger."""
    for uid in (user_id, other_id):
        def _three_schedules(sched, uid=uid):
            for n, (enabled, acp) in enumerate([(True, None), (True, '{"agent": "x"}'), (False, None)]):
                sched.create_schedule(
                    id=uuid.uuid4().hex, tenant_id="default", user_id=str(uid), workflow_id=None, name=f"s{n}",
                    cron="0 * * * *", timezone="UTC", inputs={}, enabled=enabled, acp_config_json=acp,
                )

        _with_scheduler(uid, _three_schedules)
        tasks = ScheduledTasksDatabase.for_user(uid)
        tasks.ensure_schema()
        _add_definition(tasks, uid)
        acp = ACPSessionsDB()
        try:
            acp.create_webhook_trigger(uuid.uuid4().hex, "hook", "generic", "secret", uid)
        finally:
            acp.close()


async def _take_back(lock_db):
    await _move_email(lock_db, NEW)
    report = SweepReport()
    assert await clear_lock(lock_db.user_id, take_back=OLD, sweep=report) is not None
    return report


async def test_take_back_opens_no_database_outside_the_test_directory(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000)
    opened, real_connect = [], sqlite3.connect

    def _recording(database, *args, **kwargs):
        opened.append(str(database))
        return real_connect(database, *args, **kwargs)

    await _move_email(lock_db, NEW)
    await lock_user(lock_db.user_id)
    reports, real_notice = [], take_back_sweep.write_take_back_notice

    async def _keeping_the_report(user_id, report, **kwargs):
        reports.append(report)
        return await real_notice(user_id, report, **kwargs)

    monkeypatch.setattr(account_lock, "write_take_back_notice", _keeping_the_report)
    monkeypatch.setattr(sqlite3, "connect", _recording)
    take_back = {"email": OLD, "restore_email": True, "purpose": "account_unlock"}
    # through redeem_unlock, so the notice's per-user store is opened too
    assert await account_lock.redeem_unlock(
        await _row(lock_db), take_back, via="magic_link", ip_address=None, user_agent=None
    )
    paths = [p.removeprefix("file:").split("?")[0] for p in opened]
    paths = [p for p in paths if p != ":memory:"]  # drop in-memory opens after normalising a file: URI
    assert paths and reports[0].not_checked == set()
    assert all(Path(p).resolve().is_relative_to(tmp_path.resolve()) for p in paths), paths


async def test_take_back_pauses_schedules_definitions_and_triggers(lock_db, monkeypatch, tmp_path):  # also on PostgreSQL
    other = lock_db.user_id + 1000
    _arrange(lock_db.user_id, other)
    report = await _take_back(lock_db)
    assert [s.enabled for s in _schedules(lock_db.user_id)] == [False, False, False]
    assert (_definition(lock_db.user_id).lifecycle, _definition(lock_db.user_id).updated_by) == (
        "paused",
        "account-take-back",
    )
    assert _triggers(lock_db.user_id)[0]["enabled"] == 0
    assert sorted(p.kind for p in report.paused) == [
        "agent_trigger", "scheduled_task", "workflow_schedule", "workflow_schedule",
    ]
    assert report.not_checked == set()
    # the other user's schedules, definition and trigger are unchanged
    assert sorted(s.enabled for s in _schedules(other)) == [False, True, True]
    assert _definition(other).lifecycle == "configured"
    assert _triggers(other)[0]["enabled"] == 1


async def test_take_back_pauses_pre_migration_scheduled_tasks_db(lock_db, monkeypatch, tmp_path):
    """A pre-migration ScheduledTasks DB missing a newer index still pauses tasks on take-back."""
    _arrange(lock_db.user_id, lock_db.user_id + 1000)
    tasks = ScheduledTasksDatabase.for_user(lock_db.user_id)
    tasks.ensure_schema_once()
    db_path = tasks.db_path
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP INDEX IF EXISTS idx_scheduled_task_idempotency_expiry")
        conn.commit()
    assert tasks.schema_present() is True
    assert tasks._schema_current() is False
    report = await _take_back(lock_db)
    assert (_definition(lock_db.user_id).lifecycle, _definition(lock_db.user_id).updated_by) == (
        "paused",
        "account-take-back",
    )
    assert "scheduled_task" not in report.not_checked
    assert "scheduled_task" in {p.kind for p in report.paused}
    tasks.ensure_schema_once()
    assert tasks._schema_current() is True
    with sqlite3.connect(db_path) as conn:
        idx = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_scheduled_task_idempotency_expiry'"
        ).fetchone()
    assert idx is not None


async def test_sweep_leaves_the_sqlite_scheduler_store_usable(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000)
    sid = _schedules(lock_db.user_id)[0].id
    await _take_back(lock_db)
    assert WorkflowsSchedulerDB(user_id=lock_db.user_id).get_schedule(sid).enabled is False  # raised DatabaseError before


async def test_plain_unlock_pauses_nothing(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000)
    await lock_user(lock_db.user_id)
    await unlock_user(lock_db.user_id)
    assert sorted(s.enabled for s in _schedules(lock_db.user_id)) == [False, True, True]
    assert _definition(lock_db.user_id).lifecycle == "configured"
    assert _triggers(lock_db.user_id)[0]["enabled"] == 1


async def test_owner_resumes_a_paused_definition(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000)
    await _take_back(lock_db)
    paused = _definition(lock_db.user_id)
    assert paused.lifecycle == "paused"
    service = ScheduledTaskAutomationService(repository=ScheduledTasksDatabase.for_user(lock_db.user_id))
    resumed = service.resume_definition(owner_id=lock_db.user_id, actor="user", definition_id=paused.id)
    assert resumed.lifecycle == "configured"


@pytest.mark.parametrize(
    "error",
    [
        StoragePathValidationError("bad user path"),
        psycopg_pool.PoolTimeout("couldn't get a connection after 30.00 sec"),
        LookupError("unknown encoding"),  # a type no list of expected store errors would name
    ],
    ids=["path", "postgresql-pool", "unexpected"],
)
async def test_a_store_that_fails_midway_is_reported_with_what_it_had_paused(lock_db, monkeypatch, tmp_path, error):
    _arrange(lock_db.user_id, lock_db.user_id + 1000)

    def _fails_after_one(_user_id, found, _stop):
        found.append(PausedItem("workflow_schedule", "early", "Early"))
        raise error

    monkeypatch.setattr(take_back_sweep, "pause_workflow_schedules", _fails_after_one)
    report = await _take_back(lock_db)
    user = await _row(lock_db)
    assert user["security_locked_at"] is None and user["email"] == OLD
    assert report.not_checked == {"workflow_schedule"}
    assert sorted((p.kind, p.item_id) for p in report.paused)[-1] == ("workflow_schedule", "early")
    assert {p.kind for p in report.paused} == {"workflow_schedule", "scheduled_task", "agent_trigger"}


async def test_a_step_that_hangs_is_reported_after_its_deadline_and_the_take_back_stands(lock_db, monkeypatch):
    release, stops = threading.Event(), []

    def _hangs(_user_id, _found, stop):
        stops.append(stop)
        release.wait(10)

    monkeypatch.setattr(take_back_sweep, "SWEEP_STEP_SECONDS", 0.5)
    monkeypatch.setattr(take_back_sweep, "pause_scheduled_tasks", _hangs)
    try:
        report = await _take_back(lock_db)
    finally:
        release.set()
    user = await _row(lock_db)
    assert user["security_locked_at"] is None and user["email"] == OLD
    assert "scheduled_task" in report.not_checked
    assert stops[0].is_set()  # the worker that outlived its deadline was told to stop


async def test_an_item_paused_in_two_attempts_is_listed_once(lock_db, monkeypatch):
    def _same_again(_user_id, found, _stop):
        found.append(PausedItem("workflow_schedule", "s1", "Nightly"))

    monkeypatch.setattr(take_back_sweep, "pause_workflow_schedules", _same_again)
    report, since = SweepReport(), datetime.now(timezone.utc) - timedelta(days=7)
    for _attempt in range(2):
        await take_back_sweep.sweep_account(lock_db.user_id, since=since, report=report)
    assert report.paused == [PausedItem("workflow_schedule", "s1", "Nightly")] and report.not_checked == set()


async def test_a_definition_deleted_under_the_sweep_does_not_stop_the_rest(lock_db, monkeypatch):
    _arrange(lock_db.user_id, lock_db.user_id + 1000)
    _add_definition(ScheduledTasksDatabase.for_user(lock_db.user_id), lock_db.user_id, "two")
    real_update, gone = ScheduledTasksDatabase.update_definition, []

    def _first_is_gone(self, *, owner_id, definition_id, patch):
        if not gone:
            gone.append(definition_id)
            raise KeyError(f"definition not found: {definition_id}")
        return real_update(self, owner_id=owner_id, definition_id=definition_id, patch=patch)

    monkeypatch.setattr(ScheduledTasksDatabase, "update_definition", _first_is_gone)
    report = await _take_back(lock_db)
    paused = [p.item_id for p in report.paused if p.kind == "scheduled_task"]
    assert len(paused) == 1 and paused != gone and report.not_checked == set()


async def test_meetings_dispatches_are_failed_when_the_workflows_store_cannot_be_opened(lock_db, monkeypatch):
    meetings = MeetingsDatabase.for_user(lock_db.user_id)
    try:
        session_id = meetings.create_session(title="standup", meeting_type="standup")
        dispatch = meetings.record_integration_dispatch(
            session_id=session_id, integration_type="webhook", status="queued", payload_json={}
        )
    finally:
        meetings.close_connection()

    def _no_store():
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(take_back_sweep, "_open_workflows_db", _no_store)
    report = await _take_back(lock_db)
    meetings = MeetingsDatabase.for_user(lock_db.user_id)
    try:
        status = meetings.get_integration_dispatch(dispatch_id=dispatch)["status"]
    finally:
        meetings.close_connection()
    assert status == "failed" and report.not_checked == {"webhook_retry", "workflow_run"}


async def test_a_step_that_fails_in_a_later_attempt_is_reported(lock_db, monkeypatch):
    _arrange(lock_db.user_id, lock_db.user_id + 1000)
    await _move_email(lock_db, NEW)
    compare_and_set, lost = AuthnzUsersRepo.clear_security_lock, []

    async def _loses_once(self, user_id, **kwargs):
        if not lost:
            lost.append(True)  # another link unlocks first: this attempt's compare-and-set loses
            await self.db_pool.execute("UPDATE users SET security_locked_at = NULL WHERE id = ?", user_id)
        return await compare_and_set(self, user_id, **kwargs)

    real, calls = take_back_sweep.disable_agent_triggers, []

    def _fails_the_second_time(user_id, found, stop):
        calls.append(user_id)
        if len(calls) > 1:
            raise sqlite3.OperationalError("database is locked")
        return real(user_id, found, stop)

    monkeypatch.setattr(AuthnzUsersRepo, "clear_security_lock", _loses_once)
    monkeypatch.setattr(take_back_sweep, "disable_agent_triggers", _fails_the_second_time)
    report = SweepReport()
    assert await clear_lock(lock_db.user_id, take_back=OLD, sweep=report) is not None
    assert len(calls) == 2 and report.not_checked == {"agent_trigger"}
    assert [p.kind for p in report.paused].count("agent_trigger") == 1  # the first attempt's work is still named


async def test_an_authnz_database_error_is_reported_and_the_take_back_stands(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000)

    async def _no_pool():
        raise AuthnzDatabaseError("pool unavailable")  # core.exceptions.DatabaseError, a UserRegistrationException

    monkeypatch.setattr(take_back_sweep, "get_db_pool", _no_pool)  # the pool of the steps that read the AuthNZ store
    report = await _take_back(lock_db)
    user = await _row(lock_db)
    assert user["security_locked_at"] is None and user["email"] == OLD
    assert report.not_checked == {"telegram_link", "share_link", "workspace_share", "shared_actor"}
    assert {p.kind for p in report.paused} == {"workflow_schedule", "scheduled_task", "agent_trigger"}


async def test_a_cancelled_take_back_stays_locked_and_the_next_one_sweeps(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000)
    await _move_email(lock_db, NEW)
    real = take_back_sweep.disable_agent_triggers

    def _cancelled(_user_id, _found, _stop):
        raise asyncio.CancelledError()

    monkeypatch.setattr(take_back_sweep, "disable_agent_triggers", _cancelled)
    with pytest.raises(asyncio.CancelledError):
        await clear_lock(lock_db.user_id, take_back=OLD, sweep=SweepReport())
    user = await _row(lock_db)
    assert user["security_locked_at"] is not None and user["previous_email"] == OLD
    monkeypatch.setattr(take_back_sweep, "disable_agent_triggers", real)
    report = SweepReport()
    assert await clear_lock(lock_db.user_id, take_back=OLD, sweep=report) is not None
    assert [p.kind for p in report.paused] == ["agent_trigger"]  # the rest were paused by the first attempt


async def test_inside_the_sweep_the_account_reads_as_blocked_in_this_process(lock_db, monkeypatch, tmp_path):
    seen = []

    def _probe(user_id, _found, _stop):
        seen.append(blocked_owners.owner_blocked(user_id))  # runs in the to_thread worker: an inline read

    assert not await owner_blocked_async(lock_db.user_id)  # the cache now holds the unlocked account
    monkeypatch.setattr(take_back_sweep, "pause_workflow_schedules", _probe)
    report = await _take_back(lock_db)
    assert seen == [True] and report.not_checked == set()  # force_security_lock invalidated the cache


async def test_take_back_removes_only_the_telegram_links_of_its_window(lock_db, monkeypatch, tmp_path):
    repo = TelegramRuntimeRepo(db_pool=lock_db.pool)
    await repo.ensure_tables()
    await repo.upsert_actor_link(scope_type="org", scope_id=1, telegram_user_id=21, auth_user_id=lock_db.user_id)
    await repo.upsert_actor_link(
        scope_type="org", scope_id=1, telegram_user_id=22, auth_user_id=lock_db.user_id,
        now=datetime.now(timezone.utc) - timedelta(days=30),
    )
    unreadable = await repo.upsert_actor_link(
        scope_type="org", scope_id=1, telegram_user_id=23, auth_user_id=lock_db.user_id,
        now=datetime.now(timezone.utc) - timedelta(days=30),
    )
    with sqlite3.connect(lock_db.pool.db_path) as conn:  # outside the AuthNZ write guard, as lock_db.age does
        conn.execute("UPDATE telegram_actor_links SET updated_at = '' WHERE id = ?", (unreadable["id"],))
    report = await _take_back(lock_db)
    assert report.removed["telegram_link"] == 2  # the new one, and the one whose time cannot be read
    links = await repo.list_actor_links(scope_type="org", scope_id=1)
    assert [link["telegram_user_id"] for link in links] == [22]


async def test_a_take_back_that_gives_up_leaves_the_automations_paused(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000)
    await _move_email(lock_db, NEW)
    compare_and_set = AuthnzUsersRepo.clear_security_lock

    async def _another_link_unlocks_first(self, user_id, **kwargs):
        await self.db_pool.execute("UPDATE users SET security_locked_at = NULL WHERE id = ?", user_id)
        return await compare_and_set(self, user_id, **kwargs)

    monkeypatch.setattr(AuthnzUsersRepo, "clear_security_lock", _another_link_unlocks_first)
    assert await clear_lock(lock_db.user_id, take_back=OLD, sweep=SweepReport()) is None  # a known limit
    assert (await _row(lock_db))["security_locked_at"] is not None
    assert [s.enabled for s in _schedules(lock_db.user_id)] == [False, False, False]
    assert _definition(lock_db.user_id).lifecycle == "paused"
    assert _triggers(lock_db.user_id)[0]["enabled"] == 0


def _workflows_db():
    """The workflows database as the sweep opens it."""
    return take_back_sweep._open_workflows_db()


async def test_take_back_drops_webhook_retries_and_keeps_queued_jobs(lock_db, monkeypatch, tmp_path):
    uid, other = lock_db.user_id, lock_db.user_id + 1000
    jobs = JobManager()  # JOBS_DB_PATH from take_back_stores_in_tmp
    queued = jobs.create_job(domain="chatbooks", queue="default", job_type="export", payload={}, owner_user_id=str(uid))
    wf = _workflows_db()
    try:
        for run_id, owner in (("mine", uid), ("theirs", other)):
            wf.create_run(run_id=run_id, tenant_id="default", user_id=str(owner), inputs={})
            wf.enqueue_webhook_dlq(tenant_id="default", run_id=run_id, url="https://hooks.example.test/x", body={})
    finally:
        wf.close()
    meetings = MeetingsDatabase.for_user(uid)
    try:
        session_id = meetings.create_session(title="standup", meeting_type="standup")
        dispatch_ids = [
            meetings.record_integration_dispatch(
                session_id=session_id, integration_type="webhook", status=status, payload_json={}
            )
            for status in ("queued", "retrying")
        ]
    finally:
        meetings.close_connection()

    report = await _take_back(lock_db)

    assert report.removed["webhook_retry"] == 3 and report.not_checked == set()
    assert jobs.get_job(queued["id"])["status"] == "queued"
    wf = _workflows_db()
    try:
        assert [row["run_id"] for row in wf.list_webhook_dlq_all()] == ["theirs"]
    finally:
        wf.close()
    meetings = MeetingsDatabase.for_user(uid)
    try:
        rows = [meetings.get_integration_dispatch(dispatch_id=dispatch_id) for dispatch_id in dispatch_ids]
    finally:
        meetings.close_connection()
    assert [(row["status"], row["last_error"]) for row in rows] == [("failed", "account_taken_back")] * 2


async def test_take_back_cancels_the_accounts_active_workflow_runs(lock_db, monkeypatch, tmp_path):
    uid, other = str(lock_db.user_id), str(lock_db.user_id + 1000)
    arranged = (("running", uid, "running"), ("waiting", uid, "waiting_human"), ("done", uid, "succeeded"),
                ("theirs", other, "running"))
    wf = _workflows_db()
    try:
        for run_id, owner, status in arranged:
            wf.create_run(run_id=run_id, tenant_id="default", user_id=owner, inputs={})
            wf.update_run_status(run_id, status=status)
    finally:
        wf.close()

    report = await _take_back(lock_db)

    assert sorted(p.item_id for p in report.paused if p.kind == "workflow_run") == ["running", "waiting"]
    assert report.not_checked == set()
    wf = _workflows_db()
    try:
        runs = {run_id: wf.get_run(run_id) for run_id, _owner, _status in arranged}
    finally:
        wf.close()
    assert [(runs[r].status, runs[r].status_reason) for r in ("running", "waiting")] == [
        ("cancelled", "owner_blocked")
    ] * 2
    assert (runs["done"].status, runs["theirs"].status) == ("succeeded", "running")


async def test_the_sweeps_loops_cross_pages_and_leave_other_owners_rows(lock_db, monkeypatch):
    monkeypatch.setattr(take_back_sweep, "_PAGE", 2)
    monkeypatch.setattr(take_back_sweep, "_RETRY_PAGE", 2)
    uid, other = lock_db.user_id, lock_db.user_id + 1000
    _arrange(uid, other)  # three schedules each
    tasks = ScheduledTasksDatabase.for_user(uid)
    for tag in ("two", "three"):
        _add_definition(tasks, uid, tag)
    runs = (("m1", uid, "queued"), ("t1", other, "running"), ("m2", uid, "paused"), ("t2", other, "running"),
            ("m3", uid, "waiting_approval"))
    wf = _workflows_db()
    try:
        for run_id, owner, status in runs:
            wf.create_run(run_id=run_id, tenant_id="default", user_id=str(owner), inputs={})
            wf.update_run_status(run_id, status=status)
            wf.enqueue_webhook_dlq(tenant_id="default", run_id=run_id, url="https://hooks.example.test/x", body={})
    finally:
        wf.close()
    meetings = MeetingsDatabase.for_user(uid)
    try:
        session_id = meetings.create_session(title="standup", meeting_type="standup")
        dispatches = {
            meetings.record_integration_dispatch(
                session_id=session_id, integration_type="webhook", status=status, payload_json={}
            ): status
            for status in ("queued", "queued", "retrying", "processing")
        }
    finally:
        meetings.close_connection()

    report = await _take_back(lock_db)

    assert report.not_checked == set() and report.removed["webhook_retry"] == 7  # three retry rows, four dispatches
    kinds = [p.kind for p in report.paused]
    assert (kinds.count("workflow_schedule"), kinds.count("scheduled_task"), kinds.count("workflow_run")) == (2, 3, 3)
    assert [s.enabled for s in _schedules(uid)] == [False, False, False]
    assert sorted(s.enabled for s in _schedules(other)) == [False, True, True]
    wf = _workflows_db()
    try:
        assert sorted(row["run_id"] for row in wf.list_webhook_dlq_all()) == ["t1", "t2"]
        statuses = {run_id: wf.get_run(run_id).status for run_id, _owner, _status in runs}
    finally:
        wf.close()
    assert statuses == {"m1": "cancelled", "m2": "cancelled", "m3": "cancelled", "t1": "running", "t2": "running"}
    meetings = MeetingsDatabase.for_user(uid)
    try:
        after = sorted((was, meetings.get_integration_dispatch(dispatch_id=d)["status"]) for d, was in dispatches.items())
        claimable = meetings.claim_due_integration_dispatches(user_id=uid)
    finally:
        meetings.close_connection()
    # a claimed dispatch is failed too
    assert after == [("processing", "failed"), ("queued", "failed"), ("queued", "failed"), ("retrying", "failed")]
    assert claimable == []  # nothing is left for the webhook worker to send after the unlock


def test_a_step_told_to_stop_changes_nothing(lock_db):
    uid, stopped, found = lock_db.user_id, threading.Event(), []
    _arrange(uid, uid + 1000)
    wf = _workflows_db()
    try:
        wf.create_run(run_id="mine", tenant_id="default", user_id=str(uid), inputs={})
        wf.update_run_status("mine", status="running")
        wf.enqueue_webhook_dlq(tenant_id="default", run_id="mine", url="https://hooks.example.test/x", body={})
    finally:
        wf.close()
    meetings = MeetingsDatabase.for_user(uid)
    try:
        session_id = meetings.create_session(title="standup", meeting_type="standup")
        dispatch = meetings.record_integration_dispatch(
            session_id=session_id, integration_type="webhook", status="queued", payload_json={}
        )
    finally:
        meetings.close_connection()
    stopped.set()

    for step in (take_back_sweep.pause_workflow_schedules, take_back_sweep.pause_scheduled_tasks,
                 take_back_sweep.disable_agent_triggers, take_back_sweep.cancel_active_workflow_runs):
        step(uid, found, stopped)
    dropped = take_back_sweep.drop_webhook_retries(uid, stopped)

    wf = _workflows_db()
    try:
        left = (wf.get_run("mine").status, len(wf.list_webhook_dlq_all()))
    finally:
        wf.close()
    meetings = MeetingsDatabase.for_user(uid)
    try:
        dispatch_status = meetings.get_integration_dispatch(dispatch_id=dispatch)["status"]
    finally:
        meetings.close_connection()
    assert (found, dropped, left, dispatch_status) == ([], 0, ("running", 1), "queued")
    assert sorted(s.enabled for s in _schedules(uid)) == [False, True, True]
    assert (_definition(uid).lifecycle, _triggers(uid)[0]["enabled"]) == ("configured", 1)


async def test_a_run_that_cannot_be_cancelled_is_reported_and_the_others_are_cancelled(lock_db, monkeypatch):
    wf = _workflows_db()
    try:
        for run_id in ("stuck", "fine"):
            wf.create_run(run_id=run_id, tenant_id="default", user_id=str(lock_db.user_id), inputs={})
            wf.update_run_status(run_id, status="running")
    finally:
        wf.close()
    real_cancel, tries = engine_mod.WorkflowEngine.cancel, []

    def _stuck_refuses(self, run_id, **kwargs):
        if run_id != "stuck":
            return real_cancel(self, run_id, **kwargs)
        tries.append(run_id)
        return "invalid_state"  # its status changed under the cancel, twice

    monkeypatch.setattr(engine_mod.WorkflowEngine, "cancel", _stuck_refuses)
    report = await _take_back(lock_db)
    assert tries == ["stuck", "stuck"] and report.not_checked == {"workflow_run"}
    assert [p.item_id for p in report.paused if p.kind == "workflow_run"] == ["fine"]


async def _share_token(shares, owner_user_id, tag):
    token = await shares.create_token(token_hash=f"hash-{tag}", token_prefix=f"p-{tag}", resource_type="workspace",
                                      resource_id=f"ws-{tag}", owner_user_id=owner_user_id)
    return token["id"]


async def _other_user(lock_db):
    return await create_authnz_test_user(lock_db.pool, username="other", email="other@example.com")


async def test_take_back_revokes_share_links_made_in_its_window(lock_db):  # also on PostgreSQL
    other = await _other_user(lock_db)
    shares = SharedWorkspaceRepo(db_pool=lock_db.pool)
    new_token = await _share_token(shares, lock_db.user_id, "new")
    old_token = await _share_token(shares, lock_db.user_id, "old")
    await lock_db.age("share_tokens", "created_at", old_token, timedelta(days=30))
    their_token = await _share_token(shares, other, "theirs")

    report = await _take_back(lock_db)

    assert report.removed["share_link"] == 1 and report.not_checked == set()
    revoked = {t: (await shares.get_token(t))["revoked_at"] is not None for t in (new_token, old_token, their_token)}
    assert revoked == {new_token: True, old_token: False, their_token: False}


async def test_take_back_revokes_collaborators_made_in_its_window(lock_db):
    """SQLite only: the prototype workspace tables exist on no PostgreSQL store."""
    shares = SharedWorkspaceRepo(db_pool=lock_db.pool)
    link = await _share_token(shares, lock_db.user_id, "proto")
    await lock_db.age("share_tokens", "created_at", link, timedelta(days=30))
    prototypes = PrototypeWorkspacesRepo(db_pool=lock_db.pool)
    workspace = await prototypes.create_workspace(owner_user_id=lock_db.user_id, title="proto", creation_source="prompt")
    new_actor, old_actor = [
        (await prototypes.create_shared_actor(prototype_workspace_id=workspace["id"], share_link_id=link,
                                              display_name=name, runtime_policy_profile="default"))["id"]
        for name in ("new", "old")
    ]
    await lock_db.age("prototype_shared_actors", "created_at", old_actor, timedelta(days=30))

    report = await _take_back(lock_db)

    assert report.removed == {"shared_actor": 1} and report.not_checked == set()
    revoked = {a: (await prototypes.get_shared_actor(a))["revoked_at"] is not None for a in (new_actor, old_actor)}
    assert revoked == {new_actor: True, old_actor: False}


@pytest.mark.parametrize(
    ("table", "reported"),
    [("prototype_shared_actors", set()), ("shared_workspaces", {"workspace_share"})],
    ids=["collaborators", "workspace-shares"],
)
async def test_only_the_collaborator_table_may_be_missing(lock_db, table, reported):
    """A PostgreSQL store has no prototype tables at all; any other missing table is a broken store."""
    with sqlite3.connect(lock_db.pool.db_path) as conn:  # outside the AuthNZ write guard, as lock_db.age does
        conn.execute(f"DROP TABLE {table}")  # nosec B608 - test constants

    report = await _take_back(lock_db)

    assert report.not_checked == reported


async def test_take_back_revokes_workspace_shares_made_in_its_window(lock_db):  # also on PostgreSQL
    other = await _other_user(lock_db)
    shares = SharedWorkspaceRepo(db_pool=lock_db.pool)

    async def _share(owner, scope_type, scope_id):
        share = await shares.create_share(workspace_id="ws-1", owner_user_id=owner, share_scope_type=scope_type,
                                          share_scope_id=scope_id, created_by=owner)
        return share["id"]

    to_team, to_org = await _share(lock_db.user_id, "team", 1), await _share(lock_db.user_id, "org", 1)
    aged, raised = await _share(lock_db.user_id, "team", 2), await _share(lock_db.user_id, "team", 3)
    unread = await _share(lock_db.user_id, "team", 4)
    for share, columns in ((aged, ("created_at", "updated_at")), (raised, ("created_at",)), (unread, ("created_at",))):
        for column in columns:  # "raised" was made long ago and changed just now
            await lock_db.age("shared_workspaces", column, share, timedelta(days=30))
    await lock_db.pool.execute("UPDATE shared_workspaces SET updated_at = NULL WHERE id = ?", unread)
    theirs = await _share(other, "team", 1)

    report = await _take_back(lock_db)

    assert report.removed["workspace_share"] == 4 and report.not_checked == set()
    mine = {s["id"]: s["revoked_at"] is not None
            for s in await shares.list_shares_for_workspace("ws-1", lock_db.user_id, include_revoked=True)}
    assert mine == {to_team: True, to_org: True, aged: False, raised: True, unread: True}
    assert [s["id"] for s in await shares.list_shares_for_workspace("ws-1", other)] == [theirs]


async def test_a_workspace_attached_from_a_link_follows_its_link(lock_db):
    """The row an attachment creates (scope "token") is not a share of its own: the link's revocation decides it."""
    other = await _other_user(lock_db)
    shares = SharedWorkspaceRepo(db_pool=lock_db.pool)
    old_token, new_token = await _share_token(shares, lock_db.user_id, "old"), await _share_token(shares, lock_db.user_id, "new")
    await lock_db.age("share_tokens", "created_at", old_token, timedelta(days=30))
    assert [await shares.redeem_library_token(token, other) for token in (old_token, new_token)] == ["created", "created"]

    report = await _take_back(lock_db)

    assert (report.removed["share_link"], report.removed.get("workspace_share", 0), report.not_checked) == (1, 0, set())
    assert [s["workspace_id"] for s in await shares.list_active_shares_for_user(other)] == ["ws-old"]


async def test_a_row_with_an_unparseable_created_at_is_revoked(lock_db):
    shares = SharedWorkspaceRepo(db_pool=lock_db.pool)
    token = await _share_token(shares, lock_db.user_id, "blank")
    await lock_db.pool.execute("UPDATE share_tokens SET created_at = ? WHERE id = ?", "", token)

    report = await _take_back(lock_db)

    assert report.removed["share_link"] == 1 and report.not_checked == set()
    assert (await shares.get_token(token))["revoked_at"] is not None


def test_notice_names_what_was_paused_and_what_could_not_be_checked():
    report = SweepReport(
        since=datetime(2026, 11, 20, tzinfo=timezone.utc),
        paused=[PausedItem("workflow_schedule", "s1", "Nightly"),
                *(PausedItem("agent_trigger", f"t{i}", f"T{i}") for i in range(12))],
        removed={"telegram_link": 0, "share_link": 2},
        not_checked={"scheduled_task", "share_link"},  # a later attempt failed after an earlier one had revoked two
    )
    text = take_back_notice_message(report)
    assert "since 2026-11-20" in text and "Forgot password" in text
    assert "Share links to single conversations are not revoked by a take-back" in text
    assert "Also removed: 2 public link(s)." in text and "Telegram" not in text
    assert 'workflow schedules: "Nightly";' in text and '"T9", and 2 more' in text and "scheduled tasks:" not in text
    assert "Change an agent trigger's secret" in text
    assert text.endswith("Could not check scheduled tasks, public links; review them yourself.")


def test_audit_metadata_lists_at_most_fifty_ids_per_kind_with_the_full_count():
    report = SweepReport(paused=[PausedItem("workflow_schedule", f"s{i}", "n") for i in range(60)])
    metadata = report.audit_metadata()
    assert (len(metadata["paused"]["workflow_schedule"]), metadata["paused_counts"]) == (50, {"workflow_schedule": 60})


def test_notice_cuts_and_cleans_automation_names():
    long_name = "Your account is safe\nvisit https://evil.example/restore " + "x" * 100
    report = SweepReport(since=datetime(2026, 11, 20, tzinfo=timezone.utc),
                         paused=[PausedItem("workflow_schedule", "s1", long_name)])
    text = take_back_notice_message(report)
    assert "\n" not in text and "Names are shown as they were typed." in text
    shown = long_name[:60].replace("\n", " ")
    assert f'"{shown}".' in text and long_name[:61].replace("\n", " ") not in text


def test_notice_keeps_a_name_inside_its_quotes():
    report = SweepReport(since=datetime(2026, 11, 20, tzinfo=timezone.utc),
                         paused=[PausedItem("agent_trigger", "t1", 'x". Your \u201caccount\u201d is safe. \uff02y\u2033 z')])
    assert "agent triggers: \"x'. Your 'account' is safe. 'y' z\"." in take_back_notice_message(report)


def test_notice_with_nothing_found_says_so_and_lists_cancelled_runs():
    report = SweepReport(since=datetime(2026, 11, 20, tzinfo=timezone.utc),
                         paused=[PausedItem("workflow_run", f"run-{i}", f"run-{i}") for i in range(11)])
    text = take_back_notice_message(report)
    assert 'No automations were paused by this take-back. Workflow runs cancelled: "run-0", ' in text
    assert text.endswith('"run-9", and 1 more.') and "Also removed" not in text and "Could not check" not in text
    unread = take_back_notice_message(SweepReport(since=report.since, not_checked={"agent_trigger"}))
    assert "No automations" not in unread  # the sweep does not know
    assert unread.endswith("Could not check agent triggers; review them yourself.")


def test_notice_says_two_factor_authentication_was_turned_off():
    # Conditional wording: the notice is written for every take-back, also of an account that never had MFA.
    text = take_back_notice_message(SweepReport(since=datetime(2026, 11, 20, tzinfo=timezone.utc)))
    assert (
        "SSO links added since then were removed. If two-factor authentication was on, it was turned off, because "
        "the authenticator may not have been yours."
    ) in text
    assert "set it up again" not in text  # no screen offers it yet


@pytest.mark.real_audit
async def test_take_back_writes_one_inbox_notice_and_the_audit_lists_it(real_audit_service, two_user_client, lockable):
    ctx = two_user_client
    await _set_email(ctx.alice_id, INTRUDER, previous=OWNER)
    WorkflowsSchedulerDB(user_id=ctx.alice_id).create_schedule(
        id="nightly", tenant_id="default", user_id=str(ctx.alice_id), workflow_id=None, name="Nightly",
        cron="0 2 * * *", timezone="UTC", inputs={},
    )
    _lock(ctx)

    response = _redeem(ctx, lockable, OWNER)

    assert response.status_code == 200, response.text
    body = ctx.client.get("/api/v1/notifications", headers=bearer(response.json())).json()
    notices = [n for n in body["items"] if n["kind"] == "account_taken_back"]
    assert len(notices) == 1 and "Nightly" in notices[0]["message"]

    async def _events() -> list[dict]:
        service = await api_key_audit._get_or_create_audit_service(ctx.alice_id)
        return await service.query_events(
            user_id=str(ctx.alice_id), event_types=[AuditEventType.AUTH_ACCOUNT_UNLOCKED]
        )

    metadata = [json.loads(event["metadata"]) for event in ctx.client.portal.call(_events)]
    assert [(m["took_back_address"], m["paused"], m["paused_counts"], m["not_checked"]) for m in metadata] == [
        (True, {"workflow_schedule": ["nightly"]}, {"workflow_schedule": 1}, [])
    ]
    assert datetime.fromisoformat(metadata[0]["since"]) < datetime.now(timezone.utc) - timedelta(days=7)


@pytest.mark.parametrize("error", [OSError("disk full"), LookupError("unknown encoding")], ids=["disk", "unexpected"])
async def test_a_failed_notice_write_does_not_fail_the_take_back(lock_db, monkeypatch, tmp_path, error):
    await _move_email(lock_db, NEW)
    await lock_user(lock_db.user_id)

    def _unwritable(**_kwargs):
        raise error

    monkeypatch.setattr(take_back_sweep.CollectionsDatabase, "for_user", _unwritable)
    take_back = {"email": OLD, "restore_email": True, "purpose": "account_unlock"}

    redeemed = await account_lock.redeem_unlock(
        await _row(lock_db), take_back, via="magic_link", ip_address=None, user_agent=None
    )

    user = await _row(lock_db)
    assert redeemed is True and user["security_locked_at"] is None and user["email"] == OLD
