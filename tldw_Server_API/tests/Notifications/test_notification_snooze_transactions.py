"""Notification snooze ownership across real storage, HTTP, and queued delivery."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import notifications
from tldw_Server_API.app.core.AuthNZ.permissions import NOTIFICATIONS_CONTROL, NOTIFICATIONS_READ
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.Reminders.reminder_jobs import handle_reminder_job
from tldw_Server_API.app.core.Reminders.reminders_service import RemindersService

ROOT = "/api/v1/notifications"
WHEN = "2026-06-01T09:00:00+00:00"


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "sqlite":
        backend = SQLiteBackend(
            DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "notifications.db"))
        )
    else:
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    try:
        yield CollectionsDatabase.from_backend(881, backend)
    finally:
        CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(backend))
        backend.get_pool().close_all()


@pytest.fixture
def api(store, monkeypatch):
    app = FastAPI()
    app.include_router(notifications.router, prefix="/api/v1")
    app.dependency_overrides[notifications.get_collections_db_for_user] = lambda: store
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=881, roles=["user"], permissions=[NOTIFICATIONS_READ, NOTIFICATIONS_CONTROL]
    )
    calls = []

    class Scheduler:
        async def reconcile_task(self, *, task_id, user_id):
            calls.append(("schedule", task_id))

        async def unschedule_task(self, *, task_id):
            calls.append(("remove", task_id))

    monkeypatch.setattr("tldw_Server_API.app.services.reminders_scheduler.get_reminders_scheduler", Scheduler)
    return app, calls


def _source(store):
    return store.create_user_notification(kind="job_completed", title="Review", message="Today", severity="info")


def _snooze(client, source, minutes=15):
    response = client.post(f"{ROOT}/{source.id}/snooze", json={"minutes": minutes})
    assert response.status_code == 200, response.text
    return response.json()["task_id"]


def _deliver(db, task_id, scheduled_for=WHEN):
    return asyncio.run(
        handle_reminder_job(
            {"owner_user_id": db.user_id, "payload": {"task_id": task_id, "scheduled_for": scheduled_for}},
            collections_db=db,
        )
    )


def test_repeat_and_cancel_retire_every_committed_schedule(store, api):
    source = _source(store)
    app, scheduler_calls = api
    with TestClient(app) as client:
        first = _snooze(client, source)
        second = _snooze(client, source, 45)
        assert first != second
        assert client.delete(f"{ROOT}/{source.id}/snooze").json() == {"cancelled": True, "deleted_tasks": 1}
        assert client.delete(f"{ROOT}/{source.id}/snooze").json() == {"cancelled": False, "deleted_tasks": 0}
    assert scheduler_calls == [("schedule", first), ("remove", first), ("schedule", second), ("remove", second)]
    for task_id in (first, second):
        assert _deliver(store, task_id)["reason"] == "task_missing"
    assert store.list_user_notifications() == []


@pytest.mark.parametrize("failure_point", ["after_create", "before_dismiss", "cancel"])
def test_write_failure_preserves_previous_state_and_scheduler(store, api, monkeypatch, failure_point):
    source = _source(store)
    app, calls = api
    with TestClient(app, raise_server_exceptions=False) as client:
        original = _snooze(client, source)
        previous = store.get_user_notification(source.id)
        execute = store.backend.execute

        def fail_at_write(query, *args, **kwargs):
            statement = " ".join(query.lower().split())
            if failure_point == "after_create" and statement.startswith("insert into reminder_tasks"):
                execute(query, *args, **kwargs)
                raise RuntimeError("injected write failure")
            if statement.startswith("update user_notifications set"):
                if failure_point == "before_dismiss" and "dismissed_at" in statement:
                    raise RuntimeError("injected write failure")
                if failure_point == "cancel" and "snooze_task_id" in statement:
                    raise RuntimeError("injected write failure")
            return execute(query, *args, **kwargs)

        monkeypatch.setattr(store.backend, "execute", fail_at_write)
        path = f"{ROOT}/{source.id}/snooze"
        response = client.delete(path) if failure_point == "cancel" else client.post(path, json={"minutes": 45})
        assert response.status_code == 500
    assert store.get_user_notification(source.id) == previous
    assert [task.id for task in store.list_reminder_tasks()] == [original]
    assert calls == [("schedule", original)]


def test_concurrent_posts_have_one_generation_and_cancel_suppresses_queued_jobs(store, api, monkeypatch):
    source = _source(store)
    app, _ = api
    inserted, release, second_started = Event(), Event(), Event()
    execute = store.backend.execute

    def pause_first_insert(query, *args, **kwargs):
        result = execute(query, *args, **kwargs)
        if query.lstrip().lower().startswith("insert into reminder_tasks") and not inserted.is_set():
            inserted.set()
            assert release.wait(8)
        return result

    monkeypatch.setattr(store.backend, "execute", pause_first_insert)

    def update(minutes):
        with TestClient(app) as client:
            if minutes == 45:
                second_started.set()
            return _snooze(client, source, minutes)

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(update, 15)
        assert inserted.wait(8)
        second = pool.submit(update, 45)
        try:
            assert second_started.wait(8)
            # A concurrent writer either commits first or waits for the current transaction.
            try:
                second.result(timeout=0.3)
            except TimeoutError:
                pass
        finally:
            release.set()
        ids = {first.result(timeout=8), second.result(timeout=8)}
    active = store.list_reminder_tasks(include_disabled=False)
    assert len(ids) == 2
    assert [task.id for task in active] == [store.get_user_notification(source.id).snooze_task_id]
    with TestClient(app) as client:
        assert client.delete(f"{ROOT}/{source.id}/snooze").json()["deleted_tasks"] == 1
    for task_id in ids:
        assert _deliver(store, task_id)["reason"] == "task_missing"
    assert store.list_user_notifications() == []


def test_cancel_racing_worker_publishes_only_before_committed_cancellation(store, api, monkeypatch):
    app, _ = api
    source = _source(store)
    worker = CollectionsDatabase.from_backend(store.user_id, store.backend)
    loaded, resume = Event(), Event()
    read = worker.get_reminder_task

    def pause_after_read(*args, **kwargs):
        task = read(*args, **kwargs)
        if not loaded.is_set():
            loaded.set()
            assert resume.wait(8)
        return task

    monkeypatch.setattr(worker, "get_reminder_task", pause_after_read)
    with TestClient(app) as client, ThreadPoolExecutor(2) as pool:
        original = _snooze(client, source)
        scheduled_for = store.get_reminder_task(original).run_at
        job = pool.submit(_deliver, worker, original, scheduled_for)
        assert loaded.wait(8)
        cancel = pool.submit(client.delete, f"{ROOT}/{source.id}/snooze")
        try:
            try:
                cancel.result(timeout=0.3)
            except TimeoutError:
                pass
            cancelled_first = cancel.done()
        finally:
            resume.set()
        result = job.result(timeout=8)
        assert cancel.result(timeout=8).status_code == 200
    if cancelled_first:
        assert result["reason"] == "task_missing"
        assert store.list_user_notifications() == []
    else:
        rows = store.list_user_notifications()
        assert [row.source_task_id for row in rows] == [original]
        assert result["status"] == "succeeded"


def test_explicit_and_legacy_ownership_is_global_across_list_modes_and_cancellation(store, api):
    # Match order is dismissal time, then ID. Identical rows span multiple physical pages.
    with store.transaction() as conn:
        store.backend.execute_many(
            "INSERT INTO user_notifications(user_id, kind, title, message, severity, created_at, dismissed_at) "
            "VALUES (?, 'job_completed', 'Review', 'Today', 'info', ?, ?)",
            [(store.user_id, WHEN, WHEN)] * 253,
            connection=conn,
        )
    rows = sorted(store.list_user_notifications(include_archived=True, limit=300), key=lambda row: row.id)
    first, unmatched, explicit = rows[0], rows[-2], rows[-1]
    legacy = store.create_reminder_task(
        title="Snoozed: Review", body="Today", schedule_kind="one_time", run_at=WHEN, cron=None, timezone="UTC"
    )
    app, _ = api
    with TestClient(app) as client:
        # This already dismissed source has no owned legacy task to replace.
        linked = _snooze(client, explicit, 45)
        for page_size in (1, 10, 500):
            found = {}
            for offset in range(0, 2, page_size):
                page = client.get(ROOT, params={"only_snoozed": True, "limit": page_size, "offset": offset}).json()
                assert page["total"] == 2
                found.update({item["id"]: item["snooze_until"] for item in page["items"]})
            assert found == {explicit.id: store.get_reminder_task(linked).run_at, first.id: WHEN}
        archived = {}
        for offset in range(0, len(rows), 47):
            page = client.get(ROOT, params={"include_archived": True, "limit": 47, "offset": offset}).json()
            archived.update({item["id"]: item["snooze_until"] for item in page["items"]})
        assert len(archived) == len(rows)
        assert {key: value for key, value in archived.items() if value} == found
        assert client.delete(f"{ROOT}/{unmatched.id}/snooze").json() == {"cancelled": False, "deleted_tasks": 0}
        assert {task.id for task in store.list_reminder_tasks()} == {legacy, linked}
        assert client.delete(f"{ROOT}/{first.id}/snooze").json()["deleted_tasks"] == 1
        assert [task.id for task in store.list_reminder_tasks()] == [linked]
        assert client.delete(f"{ROOT}/{explicit.id}/snooze").json()["deleted_tasks"] == 1


@pytest.mark.parametrize("operation", ["list", "cancel"])
def test_stored_explicit_and_historical_links_do_not_move_at_a_page_boundary(store, api, operation):
    with store.transaction() as conn:
        store.backend.execute_many(
            "INSERT INTO user_notifications(user_id, kind, title, message, severity, created_at, dismissed_at) "
            "VALUES (?, 'job_completed', 'Review', 'Today', 'info', ?, ?)",
            # Historical SQLite-style timestamps also coexist with offset-aware task timestamps.
            [(store.user_id, WHEN, "2026-06-01 09:00:00")] * 252,
            connection=conn,
        )
    rows = sorted(store.list_user_notifications(include_archived=True, limit=300), key=lambda row: row.id)
    legacy_owner, unmatched, explicit_owner = rows[0], rows[-2], rows[-1]

    def task(db, fire_time):
        return db.create_reminder_task(
            title="Snoozed: Review", body="Today", schedule_kind="one_time", run_at=fire_time, cron=None, timezone="UTC"
        )

    linked = task(store, "2026-06-01T09:30:00+00:00")
    unlinked = task(store, WHEN)
    store.set_user_notification_snooze_task(explicit_owner.id, linked)
    # The same signature and even a foreign explicit link cannot reserve this owner's task.
    other = CollectionsDatabase.from_backend(882, store.backend)
    foreign = _source(other)
    other.dismiss_user_notification(foreign.id)
    other.set_user_notification_snooze_task(foreign.id, unlinked)
    foreign_timer = task(other, WHEN)
    app, _ = api
    with TestClient(app) as client:
        if operation == "cancel":
            assert client.delete(f"{ROOT}/{unmatched.id}/snooze").json()["deleted_tasks"] == 0
        for limit in (2, 500):
            page = client.get(ROOT, params={"only_snoozed": True, "limit": limit}).json()
            assert page["total"] == 2
            assert [item["id"] for item in page["items"]] == [explicit_owner.id, legacy_owner.id]
        assert client.delete(f"{ROOT}/{foreign.id}/snooze").status_code == 404
        assert client.delete(f"{ROOT}/{legacy_owner.id}/snooze").json()["deleted_tasks"] == 1
        assert [t.id for t in store.list_reminder_tasks()] == [linked]
        assert [t.id for t in other.list_reminder_tasks()] == [foreign_timer]


def test_legacy_link_persisted_before_dismissal_still_reserves_the_task(store, api):
    partial, legacy, duplicate = _source(store), _source(store), _source(store)
    timer = store.create_reminder_task(
        title="Snoozed: Review", body="Today", schedule_kind="one_time", run_at=WHEN, cron=None, timezone="UTC"
    )
    store.set_user_notification_snooze_task(partial.id, timer)
    store.set_user_notification_snooze_task(duplicate.id, timer)
    store.dismiss_user_notification(duplicate.id)
    store.dismiss_user_notification(legacy.id)
    app, _ = api
    with TestClient(app) as client:
        assert client.get(ROOT, params={"only_snoozed": True}).json()["total"] == 0
        assert client.delete(f"{ROOT}/{legacy.id}/snooze").json()["deleted_tasks"] == 0
        assert client.delete(f"{ROOT}/{duplicate.id}/snooze").json()["deleted_tasks"] == 0
        replacement = _snooze(client, partial)
    assert [item.id for item in store.list_reminder_tasks()] == [replacement]


def test_worker_reuses_legacy_delivered_notification_and_finishes_one_time_run(store, api):
    app, _ = api
    source = _source(store)
    with TestClient(app) as client:
        task_id = _snooze(client, source)
    scheduled_for = store.get_reminder_task(task_id).run_at
    legacy_slot_key = datetime.fromisoformat(scheduled_for).replace(microsecond=0).isoformat()
    # A process running the earlier worker could stop after inserting the notification.
    previous = store.create_user_notification(
        kind="reminder_due",
        title="Snoozed: Review",
        message="Today",
        severity="info",
        source_task_id=task_id,
        dedupe_key=f"task:{task_id}:{legacy_slot_key}",
    )
    result = _deliver(store, task_id, scheduled_for)
    assert result["notification_id"] == previous.id
    assert _deliver(store, task_id, scheduled_for)["deduped"] is True
    assert store.list_user_notifications() == [previous]
    assert store.get_reminder_task(task_id).enabled is False


def test_real_scheduler_removes_retired_timers_and_queued_jobs_skip(store, api, monkeypatch, tmp_path):
    from apscheduler.schedulers.asyncio import AsyncIOScheduler

    from tldw_Server_API.app.services import reminders_scheduler

    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    scheduler = reminders_scheduler._RemindersScheduler()
    scheduler._aps = AsyncIOScheduler()
    scheduler._started = True
    monkeypatch.setattr(scheduler, "_get_db", lambda _user_id: store)
    monkeypatch.setattr(reminders_scheduler, "get_reminders_scheduler", lambda: scheduler)
    source = _source(store)
    app, _ = api
    with TestClient(app) as client:
        first = _snooze(client, source)
        assert [job.id for job in scheduler._aps.get_jobs()] == [first]
        store.update_reminder_task(first, {"next_run_at": WHEN})
        asyncio.run(scheduler._run_task_schedule(first, int(store.user_id)))
        second = _snooze(client, source, 45)
        assert [job.id for job in scheduler._aps.get_jobs()] == [second]
        store.update_reminder_task(second, {"next_run_at": WHEN})
        asyncio.run(scheduler._run_task_schedule(second, int(store.user_id)))
        assert client.delete(f"{ROOT}/{source.id}/snooze").json()["deleted_tasks"] == 1
    assert scheduler._aps.get_jobs() == []
    jobs = scheduler._jobs.list_jobs(domain="notifications", job_type="reminder_due")
    assert {job["payload"]["task_id"] for job in jobs} == {first, second}
    for job in jobs:
        assert asyncio.run(handle_reminder_job(job, collections_db=store))["reason"] == "task_missing"
    assert store.list_user_notifications() == []


@pytest.mark.asyncio
async def test_snooze_write_lock_is_acquired_off_the_request_loop(store, api, monkeypatch):
    from threading import get_ident

    from httpx import ASGITransport, AsyncClient

    app, _ = api
    source = _source(store)
    request_thread = get_ident()
    execute = store.backend.execute
    writer_threads = []

    def observe_link_write(query, *args, **kwargs):
        if query.lower().startswith("update user_notifications set snooze_task_id"):
            writer_threads.append(get_ident())
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(store.backend, "execute", observe_link_write)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        path = f"{ROOT}/{source.id}/snooze"
        assert (await client.post(path, json={"minutes": 15})).status_code == 200
        assert (await client.delete(path)).status_code == 200
    assert len(writer_threads) == 2
    assert request_thread not in writer_threads


@pytest.mark.parametrize("change", ["delivery", "disable", "delete"])
def test_legacy_task_change_and_cancellation_share_one_owner_assignment(store, api, monkeypatch, change):
    first, second = _source(store), _source(store)
    for source in (first, second):
        store.dismiss_user_notification(source.id)
    timers = [
        store.create_reminder_task(
            title="Snoozed: Review", body="Today", schedule_kind="one_time", run_at=WHEN, cron=None, timezone="UTC"
        )
        for _ in range(2)
    ]
    other_handle = CollectionsDatabase.from_backend(store.user_id, store.backend)
    observer = RemindersService(store.user_id, collections_db=other_handle)
    before = observer.list_notification_snoozes(notifications=[store.get_user_notification(first.id)])
    (first_timer,) = before[first.id].task_ids
    (second_timer,) = set(timers) - {first_timer}
    loaded, resume = Event(), Event()
    list_legacy = store.list_user_legacy_snooze_candidate_notifications

    def pause_after_ownership_read(*args, **kwargs):
        rows = list_legacy(*args, **kwargs)
        loaded.set()
        assert resume.wait(8)
        return rows

    monkeypatch.setattr(store, "list_user_legacy_snooze_candidate_notifications", pause_after_ownership_read)
    app, _ = api
    with TestClient(app) as client, ThreadPoolExecutor(2) as pool:
        cancellation = pool.submit(client.delete, f"{ROOT}/{second.id}/snooze")
        assert loaded.wait(8)
        if change == "delivery":
            competing = pool.submit(_deliver, other_handle, first_timer)
        elif change == "disable":
            competing = pool.submit(other_handle.update_reminder_task, first_timer, {"enabled": False})
        else:
            competing = pool.submit(other_handle.delete_reminder_task, first_timer)
        try:
            try:
                competing.result(timeout=0.3)
            except TimeoutError:
                pass
            changed_first = competing.done()
            if changed_first:
                visible = observer.list_notification_snoozes(
                    notifications=[other_handle.get_user_notification(first.id)]
                )
                assert visible[first.id].task_ids == (second_timer,)
        finally:
            resume.set()
        response = cancellation.result(timeout=8)
        changed = competing.result(timeout=8)
        if change == "delivery":
            assert changed["status"] == "succeeded"
    assert response.status_code == 200
    if changed_first:
        assert response.json()["deleted_tasks"] == 0
        assert other_handle.get_reminder_task(second_timer).enabled
    else:
        assert response.json()["deleted_tasks"] == 1
        assert other_handle.list_reminder_tasks(include_disabled=False) == []


def test_current_snoozes_materialize_only_a_page_and_count(
    store: CollectionsDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The archive size and unrelated active tasks must not affect the result size."""
    with store.transaction() as conn:
        store.backend.execute_many(
            "INSERT INTO reminder_tasks (id, user_id, tenant_id, title, schedule_kind, run_at, created_at, updated_at) "
            "VALUES (?, ?, 'default', 'Edited', 'one_time', ?, ?, ?)",
            [(f"task-{index}", store.user_id, WHEN, WHEN, WHEN) for index in range(600)],
            connection=conn,
        )
        store.backend.execute_many(
            "INSERT INTO user_notifications (user_id, kind, title, message, severity, created_at, dismissed_at, "
            "snooze_task_id, archived_at) VALUES (?, 'job_completed', ?, 'Ok', 'info', ?, ?, ?, ?)",
            [
                (
                    store.user_id,
                    str(index),
                    WHEN,
                    WHEN,
                    f"task-{index}" if index < 100 else None,
                    WHEN if index % 2 else None,
                )
                for index in range(10_000)
            ],
            connection=conn,
        )
    service = RemindersService(store.user_id, collections_db=store)
    reads = []
    execute = store.backend.execute

    def observe(query: str, *args, **kwargs):
        result = execute(query, *args, **kwargs)
        if "user_notifications" in query.lower() or "reminder_tasks" in query.lower():
            reads.append(len(result.rows))
        return result

    monkeypatch.setattr(store.backend, "execute", observe)
    page, matches, total = service.list_snoozed_notifications(limit=10, offset=20)
    assert total == 100  # nosec B101
    assert [row.title for row in page] == [str(i) for i in range(79, 69, -1)]  # nosec B101
    assert [matches[row.id].task_ids for row in page] == [(f"task-{row.title}",) for row in page]  # nosec B101
    assert sorted(reads) == [1, 10]  # nosec B101
    reads.clear()
    assert service.list_notification_snoozes(notifications=page) == matches  # nosec B101
    assert reads == [10]  # nosec B101
    assert service.list_snoozed_notifications(limit=10, offset=110) == ([], {}, 100)  # nosec B101

    # A single historical winner near the tail must not load unrelated dismissals.
    store.create_reminder_task(
        title="Snoozed: 9999", body="Ok", schedule_kind="one_time", run_at=WHEN, cron=None, timezone="UTC"
    )
    reads.clear()
    page, _, total = service.list_snoozed_notifications(limit=10, offset=20)
    assert total == 101  # nosec B101
    assert [row.title for row in page] == [str(i) for i in range(80, 70, -1)]  # nosec B101
    assert max(reads) <= 11 and len(reads) <= 4  # nosec B101


def test_disabled_incomplete_and_foreign_snooze_links_do_not_own_an_inbox_slot(store: CollectionsDatabase) -> None:
    service = RemindersService(store.user_id, collections_db=store)
    other = CollectionsDatabase.from_backend(882, store.backend)
    for db, enabled, run_at in ((store, False, WHEN), (store, True, None), (other, True, WHEN)):
        task_id = db.create_reminder_task(
            title="Snoozed: Review",
            body="Today",
            schedule_kind="one_time",
            run_at=run_at,
            cron=None,
            timezone="UTC",
            enabled=enabled,
        )
        source = _source(store)
        store.set_user_notification_snooze_task(source.id, task_id, dismiss=True)
    assert service.list_snoozed_notifications() == ([], {}, 0)  # nosec B101


def test_missing_snooze_count_is_a_database_error(store, monkeypatch):
    """An absent aggregate must not look like an empty inbox."""
    monkeypatch.setattr(store.backend, "execute", lambda *args, **kwargs: SimpleNamespace(first=None))
    with pytest.raises(DatabaseError, match="Missing notification snooze count"):
        store.count_notification_snoozes(title_prefix="Reminder", connection=None)
