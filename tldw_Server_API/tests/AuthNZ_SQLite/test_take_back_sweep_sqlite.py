"""TASK-15683: a take-back pauses the account's automations and removes what an intruder set up."""
# ruff: noqa: F811 - the fixtures imported by name below are requested as test parameters
import asyncio
import json
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Audit.unified_audit_service import AuditEventType
from tldw_Server_API.app.core.AuthNZ import account_lock, api_key_audit, blocked_owners, take_back_sweep
from tldw_Server_API.app.core.AuthNZ.account_lock import clear_lock
from tldw_Server_API.app.core.AuthNZ.blocked_owners import owner_blocked_async
from tldw_Server_API.app.core.AuthNZ.repos.prototype_workspaces_repo import PrototypeWorkspacesRepo
from tldw_Server_API.app.core.AuthNZ.repos.shared_workspace_repo import SharedWorkspaceRepo
from tldw_Server_API.app.core.AuthNZ.repos.telegram_runtime_repo import TelegramRuntimeRepo
from tldw_Server_API.app.core.AuthNZ.take_back_sweep import PausedItem, SweepReport, take_back_notice_message
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.DB_Management.DB_Manager import create_workflows_database, get_content_backend_instance
from tldw_Server_API.app.core.DB_Management.Meetings_DB import MeetingsDatabase
from tldw_Server_API.app.core.DB_Management.Scheduled_Tasks_DB import ScheduledTasksDatabase
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from tldw_Server_API.app.core.exceptions import DatabaseError as AuthnzDatabaseError
from tldw_Server_API.app.core.exceptions import StoragePathValidationError
from tldw_Server_API.app.core.Jobs.manager import JobManager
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


def _schedules(user_id):
    return WorkflowsSchedulerDB(user_id=user_id).list_all_schedules(user_id=str(user_id), limit=200)


def _definition(user_id):
    rows, _total = ScheduledTasksDatabase.for_user(user_id).list_definitions(user_id, limit=200)
    return rows[0]


def _triggers(user_id):
    db = ACPSessionsDB()
    try:
        return db.list_webhook_triggers(user_id)
    finally:
        db.close()


def _arrange(user_id, other_id, tmp_path, monkeypatch):
    """For each user: two enabled workflow schedules (one with acp_config_json), one disabled schedule, one
    configured definition and one enabled ACP trigger."""
    for uid in (user_id, other_id):
        sched = WorkflowsSchedulerDB(user_id=uid)
        for n, (enabled, acp) in enumerate([(True, None), (True, '{"agent": "x"}'), (False, None)]):
            sched.create_schedule(
                id=uuid.uuid4().hex, tenant_id="default", user_id=str(uid), workflow_id=None, name=f"s{n}",
                cron="0 * * * *", timezone="UTC", inputs={}, enabled=enabled, acp_config_json=acp,
            )
        tasks = ScheduledTasksDatabase.for_user(uid)
        tasks.ensure_schema()
        schedule = {"kind": "interval", "every_minutes": 60}
        preview = tasks.create_preview(
            owner_id=uid, mode="create", family="recurring_question", definition_id=None, definition_version=None,
            status="valid", payload_hash=f"hash-{uid}", normalized_config={}, validation_errors=[], warnings=[],
            risk_class=None, visibility_policy="owner", schedule_preview=schedule,
            redaction_policy={"fields": [], "mode": "none"},
            expires_at=(datetime.now(timezone.utc) + timedelta(hours=24)).isoformat(), created_by="test",
        )
        tasks.create_definition(
            owner_id=uid, family="recurring_question", name="Test Definition", description=None,
            lifecycle="configured", health="execution_unavailable", schedule=schedule,
            input={"question": "What changed today?"}, visibility_policy="owner", notification_policy={},
            approval_policy={}, preview_id=preview.id, created_by="test", updated_by="test",
        )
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
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)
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
    _arrange(lock_db.user_id, other, tmp_path, monkeypatch)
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


async def test_sweep_leaves_the_sqlite_scheduler_store_usable(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)
    sid = _schedules(lock_db.user_id)[0].id
    await _take_back(lock_db)
    assert WorkflowsSchedulerDB(user_id=lock_db.user_id).get_schedule(sid).enabled is False  # raised DatabaseError before


async def test_plain_unlock_pauses_nothing(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)
    await lock_user(lock_db.user_id)
    await unlock_user(lock_db.user_id)
    assert sorted(s.enabled for s in _schedules(lock_db.user_id)) == [False, True, True]
    assert _definition(lock_db.user_id).lifecycle == "configured"
    assert _triggers(lock_db.user_id)[0]["enabled"] == 1


async def test_owner_resumes_a_paused_definition(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)
    await _take_back(lock_db)
    paused = _definition(lock_db.user_id)
    assert paused.lifecycle == "paused"
    service = ScheduledTaskAutomationService(repository=ScheduledTasksDatabase.for_user(lock_db.user_id))
    resumed = service.resume_definition(owner_id=lock_db.user_id, actor="user", definition_id=paused.id)
    assert resumed.lifecycle == "configured"


async def test_a_store_that_fails_is_reported_and_the_take_back_stands(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)

    def _bad_path(_user_id):
        raise StoragePathValidationError("bad user path")

    monkeypatch.setattr(take_back_sweep, "pause_workflow_schedules", _bad_path)
    report = await _take_back(lock_db)
    user = await _row(lock_db)
    assert user["security_locked_at"] is None and user["email"] == OLD
    assert report.not_checked == {"workflow_schedule"}
    assert {p.kind for p in report.paused} == {"scheduled_task", "agent_trigger"}


async def test_an_authnz_database_error_is_reported_and_the_take_back_stands(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)

    async def _no_pool():
        raise AuthnzDatabaseError("pool unavailable")  # core.exceptions.DatabaseError, a UserRegistrationException

    monkeypatch.setattr(take_back_sweep, "get_db_pool", _no_pool)  # the pool of the steps that read the AuthNZ store
    report = await _take_back(lock_db)
    user = await _row(lock_db)
    assert user["security_locked_at"] is None and user["email"] == OLD
    assert report.not_checked == {"telegram_link", "share_link", "workspace_share", "shared_actor"}
    assert {p.kind for p in report.paused} == {"workflow_schedule", "scheduled_task", "agent_trigger"}


async def test_a_cancelled_take_back_stays_locked_and_the_next_one_sweeps(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)
    await _move_email(lock_db, NEW)
    real = take_back_sweep.disable_agent_triggers

    def _cancelled(_user_id):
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

    def _probe(user_id):
        seen.append(blocked_owners.owner_blocked(user_id))  # runs in the to_thread worker: an inline read
        return []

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
    report = await _take_back(lock_db)
    assert report.removed["telegram_link"] == 1
    links = await repo.list_actor_links(scope_type="org", scope_id=1)
    assert [link["telegram_user_id"] for link in links] == [22]


async def test_a_take_back_that_gives_up_leaves_the_automations_paused(lock_db, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo

    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)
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
    """The workflows database as the sweep and the retry worker open it."""
    return create_workflows_database(backend=get_content_backend_instance())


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


async def test_a_store_whose_table_was_never_created_counts_as_checked(lock_db):
    """A PostgreSQL store has no prototype tables at all; the sweep must not report them as not checked."""
    with sqlite3.connect(lock_db.pool.db_path) as conn:  # outside the AuthNZ write guard, as lock_db.age does
        conn.execute("DROP TABLE prototype_shared_actors")

    report = await _take_back(lock_db)

    assert report.not_checked == set() and "shared_actor" in report.checked


async def test_take_back_revokes_workspace_shares_made_in_its_window(lock_db):  # also on PostgreSQL
    other = await _other_user(lock_db)
    shares = SharedWorkspaceRepo(db_pool=lock_db.pool)

    async def _share(owner, scope_type, scope_id):
        share = await shares.create_share(workspace_id="ws-1", owner_user_id=owner, share_scope_type=scope_type,
                                          share_scope_id=scope_id, created_by=owner)
        return share["id"]

    to_team, to_org = await _share(lock_db.user_id, "team", 1), await _share(lock_db.user_id, "org", 1)
    aged = await _share(lock_db.user_id, "team", 2)
    await lock_db.age("shared_workspaces", "created_at", aged, timedelta(days=30))
    theirs = await _share(other, "team", 1)

    report = await _take_back(lock_db)

    assert report.removed["workspace_share"] == 2 and report.not_checked == set()
    mine = {s["id"]: s["revoked_at"] is not None
            for s in await shares.list_shares_for_workspace("ws-1", lock_db.user_id, include_revoked=True)}
    assert mine == {to_team: True, to_org: True, aged: False}
    assert [s["id"] for s in await shares.list_shares_for_workspace("ws-1", other)] == [theirs]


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
        not_checked={"scheduled_task"},
    )
    text = take_back_notice_message(report)
    assert "since 2026-11-20" in text and "Forgot password" in text
    assert "Also removed: 2 public link(s)." in text and "Telegram" not in text
    assert "workflow schedules: Nightly;" in text and "T9, and 2 more" in text and "scheduled tasks:" not in text
    assert "Change an agent trigger's secret" in text
    assert text.endswith("Could not check scheduled tasks; review them yourself.")


def test_notice_cuts_and_cleans_automation_names():
    long_name = "Your account is safe\nvisit https://evil.example/restore " + "x" * 100
    report = SweepReport(since=datetime(2026, 11, 20, tzinfo=timezone.utc),
                         paused=[PausedItem("workflow_schedule", "s1", long_name)])
    text = take_back_notice_message(report)
    assert "\n" not in text and "Names are shown as they were typed." in text
    assert long_name[:60].replace("\n", " ") in text and long_name[:61].replace("\n", " ") not in text


def test_notice_with_nothing_found_says_so_and_lists_cancelled_runs():
    report = SweepReport(since=datetime(2026, 11, 20, tzinfo=timezone.utc),
                         paused=[PausedItem("workflow_run", f"run-{i}", f"run-{i}") for i in range(11)])
    text = take_back_notice_message(report)
    assert "No automations were active. Workflow runs cancelled: run-0, " in text
    assert text.endswith("run-9, and 1 more.") and "Also removed" not in text and "Could not check" not in text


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
    assert [(m["took_back_address"], m["paused"], m["not_checked"]) for m in metadata] == [
        (True, {"workflow_schedule": ["nightly"]}, [])
    ]


async def test_a_failed_notice_write_does_not_fail_the_take_back(lock_db, monkeypatch, tmp_path):
    await _move_email(lock_db, NEW)
    await lock_user(lock_db.user_id)

    def _unwritable(**_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(take_back_sweep.CollectionsDatabase, "for_user", _unwritable)
    take_back = {"email": OLD, "restore_email": True, "purpose": "account_unlock"}

    redeemed = await account_lock.redeem_unlock(
        await _row(lock_db), take_back, via="magic_link", ip_address=None, user_agent=None
    )

    user = await _row(lock_db)
    assert redeemed is True and user["security_locked_at"] is None and user["email"] == OLD
