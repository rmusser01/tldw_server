"""Reading digest recovery through the scheduler and authenticated owner-scoped routes."""

import asyncio
from datetime import datetime, timezone
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import reading
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.services import reading_digest_scheduler as digests

URL = "/api/v1/reading/digests/schedules"
STAMP = "2025-01-01T00:00:00+00:00"
CRON = "0 0 1 1 *"


@pytest.fixture(params=["sqlite", "postgres"])
def stores(request, tmp_path, monkeypatch):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("READING_DIGEST_SCHEDULER_RESCAN_SEC", "3600")
    monkeypatch.setitem(digests.core_settings, "SINGLE_USER_FIXED_ID", 1)
    directory = tmp_path / "owners"
    directory.mkdir()
    monkeypatch.setattr(digests.DatabasePaths, "get_user_db_base_dir", lambda: directory)
    backends = {}
    dbs = {}
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", request.param)
    if request.param == "postgres":
        shared = request.getfixturevalue("pg_restricted_backend")
    for owner in (1, 22, 33):
        if request.param == "sqlite":
            owner_dir = directory / str(owner)
            owner_dir.mkdir()
            backend = SQLiteBackend(
                DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(owner_dir / "Media_DB_v2.db"))
            )
        else:
            backend = shared
        backends[owner] = backend
        dbs[owner] = CollectionsDatabase.from_backend(owner, backend)
    scheduler = digests._ReadingDigestScheduler()
    monkeypatch.setattr(scheduler, "_get_db", lambda uid: dbs[int(uid)])
    try:
        yield scheduler, dbs, directory
    finally:
        for backend in set(backends.values()):
            CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(backend))
            if request.param == "sqlite":
                backend.get_pool().close_all()


def seed(db, records):
    with db.transaction() as conn:
        db.backend.execute_many(
            "INSERT INTO reading_digest_schedules "
            "(id,user_id,tenant_id,name,cron,timezone,enabled,require_online,filters_json,format,created_at,updated_at) "
            "VALUES (?, ?, ?, ?, ?, 'UTC', ?, ?, '{}', 'md', ?, ?)",
            [(sid, db.user_id, tenant, sid, CRON, enabled, False, STAMP, STAMP) for sid, tenant, enabled in records],
            connection=conn,
        )


def registered(scheduler):
    return {(int(job.args[1]), job.args[0]): job for job in scheduler._aps.get_jobs()}


@pytest.mark.asyncio
async def test_start_restart_and_rescan_page_all_enabled_owners_and_tenants(stores, monkeypatch):
    scheduler, dbs, _ = stores
    records = [(f"d-{i:04}", "work" if i >= 1006 else "default", i not in {0, 9, 450, 1000}) for i in range(1012)]
    seed(dbs[22], records)
    seed(dbs[33], [("other", "research", True)])
    expected = {(22, sid) for sid, _, enabled in records if enabled} | {(33, "other")}
    calls = []
    execute = dbs[22].backend.execute

    def count_pages(query, params=None, *args, **kwargs):
        if query.lstrip().upper().startswith("SELECT * FROM READING_DIGEST_SCHEDULES") and "LIMIT" in query:
            calls.append((query, params))
        return execute(query, params, *args, **kwargs)

    monkeypatch.setattr(dbs[22].backend, "execute", count_pages)
    await scheduler.start()
    try:
        first = registered(scheduler)
        assert set(first) == expected
        assert len(calls) > 1
        assert all("OFFSET" not in q.upper() and 0 < int(params[-1]) <= 1000 for q, params in calls)
        assert any("id >" in q.lower() for q, _ in calls)
        await scheduler._rescan_once()
        assert all(job is first[key] for key, job in registered(scheduler).items())
        await scheduler.stop()
        await scheduler.start()
        assert set(registered(scheduler)) == expected
        dbs[22].update_reading_digest_schedule("d-0001", {"enabled": False})
        dbs[33].delete_reading_digest_schedule("other")
        await scheduler._rescan_once()
        assert set(registered(scheduler)) == expected - {(22, "d-0001"), (33, "other")}
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_incomplete_owner_discovery_or_page_preserves_existing_timers(stores, monkeypatch):
    scheduler, dbs, _ = stores
    monkeypatch.setattr(digests, "_PAGE_SIZE", 2, raising=False)
    seed(dbs[22], [(f"active-{i}", "other", True) for i in range(5)])
    seed(dbs[33], [("to-remove", "default", True), ("keep", "default", True)])
    await scheduler.start()
    try:
        original = set(registered(scheduler))
        assert len(original) == 7
        dbs[33].delete_reading_digest_schedule("to-remove")
        backend = dbs[22].backend
        execute = backend.execute

        def broken_page(query, params=None, *args, **kwargs):
            if "FROM reading_digest_schedules" in query and "id >" in query and params and str(params[0]) == "22":
                raise DatabaseError("injected page failure")
            return execute(query, params, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(backend, "execute", broken_page)
            await scheduler._rescan_once()
            assert set(registered(scheduler)) == original - {(33, "to-remove")}
        dbs[22].delete_reading_digest_schedule("active-4")
        with monkeypatch.context() as patch:
            if backend.backend_type == BackendType.SQLITE:

                def discovery_failure():
                    raise OSError("injected directory failure")

                patch.setattr(digests.DatabasePaths, "get_user_db_base_dir", discovery_failure)
            else:

                def broken_owners(query, *args, **kwargs):
                    if "SELECT DISTINCT user_id FROM reading_digest_schedules" in query:
                        raise DatabaseError("injected discovery failure")
                    return execute(query, *args, **kwargs)

                patch.setattr(backend, "execute", broken_owners)
            await scheduler._rescan_once()
            assert (22, "active-4") in registered(scheduler)
        await scheduler._rescan_once()
        assert set(registered(scheduler)) == original - {(33, "to-remove"), (22, "active-4")}
    finally:
        await scheduler.stop()


def mounted(scheduler, dbs, actor, monkeypatch):
    app = FastAPI()
    app.include_router(reading.router, prefix="/api/v1")
    app.dependency_overrides[reading.get_request_user] = lambda: SimpleNamespace(id=actor[0], tenant_id=actor[1])
    app.dependency_overrides[reading.get_collections_db_for_user] = lambda: dbs[actor[0]]
    monkeypatch.setattr(digests, "_INSTANCE", scheduler)
    return app


@pytest.mark.asyncio
async def test_mounted_crud_and_restart_keep_timer_identity_in_the_owning_store(stores, monkeypatch):
    scheduler, dbs, _ = stores
    # Independent SQLite files may contain the very same durable primary key.
    first_id = "shared-id"
    second_id = first_id if dbs[1].backend.backend_type == BackendType.SQLITE else "other-id"
    seed(dbs[1], [(first_id, "research", True)])
    seed(dbs[22], [(second_id, "research", True), ("different-tenant", "private", True)])
    actor = [22, "research"]
    app = mounted(scheduler, dbs, actor, monkeypatch)
    await scheduler.start()
    try:
        assert len(registered(scheduler)) == 3
        with TestClient(app) as client:
            created = client.post(URL, json={"name": "Created", "cron": CRON, "timezone": "UTC"})
            assert created.status_code == 201, created.text
            new_id = created.json()["id"]
            assert {item["id"] for item in client.get(URL).json()} == {second_id, new_id}
            assert client.patch(f"{URL}/{second_id}", json={"name": "Owner 22", "enabled": False}).status_code == 200
            assert (1, first_id) in registered(scheduler) and (22, second_id) not in registered(scheduler)
            assert dbs[1].get_reading_digest_schedule(first_id).enabled
            assert client.delete(f"{URL}/{second_id}").json() == {"ok": True}
            assert client.get(f"{URL}/{second_id}").status_code == 404
            # A late callback for the deleted row must stay bound to that owner.
            await scheduler._run_schedule(second_id, user_id=22)
            assert scheduler._jobs.list_jobs(domain="reading", job_type="reading_digest") == []
        await scheduler._rescan_once()
        assert set(registered(scheduler)) == {(1, first_id), (22, new_id), (22, "different-tenant")}
        await scheduler.stop()
        await scheduler.start()
        assert (22, new_id) in registered(scheduler)
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_timer_reenabled_behind_the_page_cursor_keeps_its_registration(stores, monkeypatch):
    scheduler, dbs, _ = stores
    monkeypatch.setattr(digests, "_PAGE_SIZE", 1, raising=False)
    db = dbs[22]
    seed(db, [(sid, "work", True) for sid in ("a", "b", "c")])
    await scheduler.start()
    try:
        db.update_reading_digest_schedule("a", {"enabled": False})
        original = db.list_enabled_reading_digest_schedules_page

        def enable_after_page(*args, **kwargs):
            page = original(*args, **kwargs)
            if kwargs["after"] is None:
                db.update_reading_digest_schedule("a", {"enabled": True})
            return page

        monkeypatch.setattr(db, "list_enabled_reading_digest_schedules_page", enable_after_page)
        await scheduler._rescan_once()
        assert db.get_reading_digest_schedule("a").enabled
        assert set(registered(scheduler)) == {(22, "a"), (22, "b"), (22, "c")}
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_each_owner_enqueues_its_own_job_for_the_same_slot(stores):
    scheduler, dbs, _ = stores
    second_id = "same" if dbs[1].backend.backend_type == BackendType.SQLITE else "distinct"
    seed(dbs[1], [("same", "red", True)])
    seed(dbs[22], [(second_id, "blue", True)])
    await scheduler.start()
    try:
        for owner, sid in [(1, "same"), (22, second_id)]:
            dbs[owner].set_reading_digest_history(sid, next_run_at=STAMP)
            await scheduler._run_schedule(sid, user_id=owner)
        jobs = scheduler._jobs.list_jobs(domain="reading", job_type="reading_digest")
        assert {(str(job["owner_user_id"]), job["payload"]["tenant_id"]) for job in jobs} == {
            ("1", "red"),
            ("22", "blue"),
        }
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_postgres_owner_pages_continue_past_an_unroutable_historical_owner(
    pg_restricted_backend, monkeypatch, tmp_path
):
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgres")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setitem(digests.core_settings, "SINGLE_USER_FIXED_ID", 1)
    monkeypatch.setattr(digests, "_PAGE_SIZE", 1, raising=False)
    fixed = CollectionsDatabase.from_backend(1, pg_restricted_backend)
    seed(fixed, [("bad", "old", True), ("valid", "work", True)])
    fixed.backend.execute("UPDATE reading_digest_schedules SET user_id = ? WHERE id = ?", ("0invalid", "bad"))
    fixed.backend.execute("UPDATE reading_digest_schedules SET user_id = ? WHERE id = ?", ("99", "valid"))
    scheduler = digests._ReadingDigestScheduler()
    monkeypatch.setattr(
        scheduler, "_get_db", lambda owner: CollectionsDatabase.from_backend(owner, pg_restricted_backend)
    )
    await scheduler.start()
    try:
        assert set(registered(scheduler)) == {(99, "valid")}
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_sqlite_fixed_owner_failure_does_not_hide_other_user_stores(tmp_path, monkeypatch):
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setitem(digests.core_settings, "SINGLE_USER_FIXED_ID", 1)
    (tmp_path / "22").mkdir()
    monkeypatch.setattr(digests.DatabasePaths, "get_user_db_base_dir", lambda: tmp_path)
    backend = SQLiteBackend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "22" / "media.db"))
    )
    db = CollectionsDatabase.from_backend(22, backend)
    seed(db, [("visible", "work", True)])
    scheduler = digests._ReadingDigestScheduler()

    def lookup(owner):
        if owner == 1:
            raise DatabaseError("fixed owner unavailable")
        return db

    monkeypatch.setattr(scheduler, "_get_db", lookup)
    try:
        await scheduler.start()
        assert set(registered(scheduler)) == {(22, "visible")}
    finally:
        await scheduler.stop()
        backend.get_pool().close_all()


@pytest.mark.asyncio
async def test_registration_history_io_runs_off_the_event_loop(stores, monkeypatch):
    from threading import get_ident

    scheduler, dbs, _ = stores
    db = dbs[22]
    seed(db, [("new", "work", True)])
    event_loop = get_ident()
    writer_threads = []
    for method in ("execute", "execute_many"):
        original = getattr(db.backend, method)

        def observed(query, *args, _original=original, **kwargs):
            if query.lstrip().upper().startswith("UPDATE READING_DIGEST_SCHEDULES"):
                writer_threads.append(get_ident())
            return _original(query, *args, **kwargs)

        monkeypatch.setattr(db.backend, method, observed)
    await scheduler.start()
    try:
        assert db.get_reading_digest_schedule("new").next_run_at
        assert writer_threads and event_loop not in writer_threads
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_history_write_failure_does_not_starve_later_pages_or_break_create(stores, monkeypatch):
    scheduler, dbs, _ = stores
    db = dbs[22]
    monkeypatch.setattr(digests, "_PAGE_SIZE", 1, raising=False)
    seed(db, [(sid, "work", True) for sid in ("first", "later")])
    original = db.record_reading_digest_timer_page

    def fail_history(timers):
        raise DatabaseError("history update unavailable")

    monkeypatch.setattr(db, "record_reading_digest_timer_page", fail_history)
    await scheduler.start()
    try:
        assert set(registered(scheduler)) == {(22, "first"), (22, "later")}
        app = mounted(scheduler, dbs, [22, "work"], monkeypatch)
        with TestClient(app) as client:
            response = client.post(URL, json={"name": "Created", "cron": CRON})
            assert response.status_code == 201
            created_id = response.json()["id"]
        monkeypatch.setattr(db, "record_reading_digest_timer_page", original)
        await scheduler._rescan_once()
        for sid in ("first", "later", created_id):
            assert db.get_reading_digest_schedule(sid).next_run_at is not None
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_mounted_edits_win_over_an_older_inflight_storage_page(stores, monkeypatch):
    scheduler, dbs, _ = stores
    db = dbs[22]
    seed(db, [(sid, "work", True) for sid in ("edit", "remove")])
    app = mounted(scheduler, dbs, [22, "work"], monkeypatch)
    await scheduler.start()
    page_loaded, release = Event(), Event()
    original = db.list_enabled_reading_digest_schedules_page

    def hold_page(**kwargs):
        rows = original(**kwargs)
        page_loaded.set()
        if not release.wait(10):
            raise TimeoutError("test did not release the loaded page")
        return rows

    monkeypatch.setattr(db, "list_enabled_reading_digest_schedules_page", hold_page)
    scan = asyncio.create_task(scheduler._rescan_once())
    try:
        assert await asyncio.to_thread(page_loaded.wait, 5)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.patch(f"{URL}/edit", json={"cron": "15 4 1 1 *"})
            assert response.status_code == 200
            assert (await client.delete(f"{URL}/remove")).status_code == 200
            created = await client.post(URL, json={"name": "Created", "cron": CRON})
            assert created.status_code == 201
        release.set()
        await scan
        jobs = registered(scheduler)
        assert set(jobs) == {(22, "edit"), (22, created.json()["id"])}
        assert jobs[(22, "edit")].next_run_time.minute == 15
        assert db.get_reading_digest_schedule("edit").next_run_at == jobs[(22, "edit")].next_run_time.isoformat()
    finally:
        release.set()
        await scan
        await scheduler.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("due", [None, STAMP], ids=["first", "recorded"])
async def test_disable_before_claim_preserves_digest_slot(stores, monkeypatch, due):
    """Disable after reading an enabled row, then resume the same unconsumed slot."""
    scheduler, dbs, _ = stores
    db = dbs[22]
    sid = "disable-before-claim"
    seed(db, [(sid, "work", True)])
    db.update_reading_digest_schedule(sid, {"next_run_at": due, "last_status": "complete"})
    claim = db.try_claim_reading_digest_run
    disabled = []

    def disable_then_claim(schedule_id, **kwargs):
        disabled.append(db.update_reading_digest_schedule(schedule_id, {"enabled": False}))
        return claim(schedule_id, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(db, "try_claim_reading_digest_run", disable_then_claim)
        await scheduler._run_schedule(sid, user_id=22)

    assert scheduler._jobs.list_jobs(domain="reading", job_type="reading_digest") == []
    assert disabled == [db.get_reading_digest_schedule(sid)]

    db.update_reading_digest_schedule(sid, {"enabled": True})
    await scheduler._run_schedule(sid, user_id=22)
    queued = db.get_reading_digest_schedule(sid)
    assert queued.last_status == "queued"
    assert queued.last_run_at is not None
    assert queued.next_run_at not in (None, due)
    assert not claim(sid, expected_next_run_at=due, next_run_at=None, last_run_at=None, last_status="pending")
    assert db.get_reading_digest_schedule(sid) == queued
    jobs = scheduler._jobs.list_jobs(domain="reading", job_type="reading_digest")
    assert [job["payload"]["schedule_id"] for job in jobs] == [sid]


def test_registration_history_cannot_overwrite_a_newer_claim(stores):
    _, dbs, _ = stores
    db = dbs[22]
    seed(db, [("timer", "work", True)])
    old = db.get_reading_digest_schedule("timer")
    assert db.try_claim_reading_digest_run(
        "timer", expected_next_run_at=None, next_run_at=STAMP, last_run_at=STAMP, last_status="pending"
    )
    db.record_reading_digest_timer_page([(old, "2030-04-01T00:00:00+00:00")])
    assert db.get_reading_digest_schedule("timer").next_run_at == STAMP


@pytest.mark.asyncio
async def test_a_failed_final_owner_lookup_keeps_its_timer(stores, monkeypatch):
    scheduler, dbs, _ = stores
    seed(dbs[22], [("existing", "work", True)])
    await scheduler.start()
    try:
        # A completed owner listing can race a change in availability of that store.
        monkeypatch.setattr(scheduler, "_enumerate_user_ids", lambda: ({1}, True))
        monkeypatch.setattr(scheduler, "_get_db", {1: dbs[1]}.__getitem__)
        await scheduler._rescan_once()
        assert (22, "existing") in registered(scheduler)
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_stop_cancels_a_periodic_scan_waiting_for_storage(stores, monkeypatch):
    scheduler, dbs, _ = stores
    monkeypatch.setenv("READING_DIGEST_SCHEDULER_RESCAN_SEC", "0")
    seed(dbs[22], [("slow", "work", True)])
    await scheduler.start()
    read_started, release = Event(), Event()
    original = dbs[22].list_enabled_reading_digest_schedules_page

    def slow_read(**kwargs):
        rows = original(**kwargs)
        read_started.set()
        if not release.wait(10):
            raise TimeoutError("test did not release the storage read")
        return rows

    monkeypatch.setattr(dbs[22], "list_enabled_reading_digest_schedules_page", slow_read)
    try:
        assert await asyncio.to_thread(read_started.wait, 5)
        await asyncio.wait_for(scheduler.stop(), timeout=1)
        assert scheduler._rescan_task is None
    finally:
        release.set()
        await scheduler.stop()


@pytest.mark.asyncio
async def test_unreadable_sqlite_file_does_not_hide_healthy_owner(tmp_path, monkeypatch):
    directory = tmp_path / "owners"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(directory))
    monkeypatch.setitem(digests.core_settings, "USER_DB_BASE_DIR", str(directory))
    monkeypatch.setitem(digests.core_settings, "SINGLE_USER_FIXED_ID", 1)
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    digests.DatabasePaths.get_media_db_path(1).write_bytes(b"unreadable local database" * 256)
    db = CollectionsDatabase.for_user(22)
    seed(db, [("healthy", "work", True)])
    scheduler = digests._ReadingDigestScheduler()
    try:
        await scheduler.start()
        assert set(registered(scheduler)) == {(22, "healthy")}
    finally:
        await scheduler.stop()
        for cached in scheduler._db_cache.values():
            cached.close()
        db.close()


@pytest.mark.asyncio
async def test_shared_postgres_pool_timeout_keeps_existing_timers(pg_restricted_backend, monkeypatch, tmp_path):
    from psycopg_pool import PoolTimeout

    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgres")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    db = CollectionsDatabase.from_backend(1, pg_restricted_backend)
    seed(db, [("active", "other", True)])
    scheduler = digests._ReadingDigestScheduler()
    monkeypatch.setattr(scheduler, "_get_db", lambda owner: db)
    await scheduler.start()
    original = registered(scheduler)
    try:

        def pool_timeout():
            raise PoolTimeout("shared pool temporarily unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(pg_restricted_backend.get_pool(), "get_connection", pool_timeout)
            await scheduler._rescan_once()
        assert registered(scheduler) == original
        await scheduler._rescan_once()
        assert set(registered(scheduler)) == {(1, "active")}
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_recurring_rescan_preserves_digest_objects_without_history_writes(stores, monkeypatch):
    scheduler, dbs, _ = stores
    seed(dbs[22], [("digest", "research", True)])
    await scheduler.start()
    try:
        first = registered(scheduler)[22, "digest"]
        due = first.next_run_time
        writes = Mock(wraps=dbs[22].record_reading_digest_timer_page)
        monkeypatch.setattr(dbs[22], "record_reading_digest_timer_page", writes)
        await scheduler._rescan_once()
        writes.assert_not_called()
        assert registered(scheduler)[22, "digest"] is first and first.next_run_time == due
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_recurring_rescan_only_updates_changed_reminders(stores, monkeypatch):
    from tldw_Server_API.app.services import reminders_scheduler as reminders
    from tldw_Server_API.app.services.recurring_schedule_inventory import ScheduleStoreInventory

    _, dbs, _ = stores
    db = dbs[22]
    scheduler = reminders._RemindersScheduler()
    monkeypatch.setattr(scheduler, "_get_db", dbs.__getitem__)
    monkeypatch.setattr(reminders, "local_schedule_stores", lambda _: ScheduleStoreInventory({22}))

    def create(kind="recurring"):
        return db.create_reminder_task(
            title="Review", body=None, schedule_kind=kind, timezone="UTC",
            run_at="2090-05-04T09:00:00.123456Z" if kind == "one_time" else None,
            cron=CRON if kind == "recurring" else None,
        )

    recurring, once, edit, disable, delete = create(), create("one_time"), create(), create(), create()
    await scheduler.start()
    try:
        aps = scheduler._aps
        jobs = {job.id: (job, job.next_run_time) for job in aps.get_jobs()}
        assert set(jobs) == {recurring, once, edit, disable, delete}
        writes = Mock(wraps=db.update_reminder_task)
        monkeypatch.setattr(db, "update_reminder_task", writes)
        await scheduler._rescan_once()
        writes.assert_not_called()
        for sid, (job, due) in jobs.items():
            assert aps.get_job(sid) is job and job.next_run_time == due

        # APS advances recurring jobs before the callback claims the previous slot.
        # A rescan in that gap must leave the pending claim intact.
        prior = db.get_reminder_task(recurring).next_run_at
        aps.modify_job(recurring, next_run_time=datetime(2090, 1, 1, tzinfo=timezone.utc))
        await scheduler._rescan_once()
        assert db.get_reminder_task(recurring).next_run_at == prior
        writes.assert_not_called()

        db.update_reminder_task(disable, {"enabled": False})
        db.delete_reminder_task(delete)
        db.update_reminder_task(edit, {"cron": "0 9 * * *"})
        db.update_reminder_task(once, {"run_at": "2090-05-04T09:00:00.123457Z"})
        db.update_reminder_task(recurring, {"title": "Review again"})
        new = create()
        writes.reset_mock()
        await scheduler._rescan_once()
        assert {job.id for job in aps.get_jobs()} == {recurring, once, edit, new}
        assert aps.get_job(recurring) is jobs[recurring][0]
        assert aps.get_job(once).next_run_time.microsecond == 123457
        assert aps.get_job(edit).next_run_time.hour == 9
        assert sorted(call.args[0] for call in writes.call_args_list) == sorted([edit, once, new])

        db.update_reminder_task(edit, {"cron": "1-59/5 9 * * *"})
        await scheduler._rescan_once()
        original = aps.get_job(edit)
        db.update_reminder_task(edit, {"cron": "1-59/7 9 * * *"})
        await scheduler._rescan_once()
        assert aps.get_job(edit) is not original
        at = datetime(2030, 1, 1, 9, 2, tzinfo=timezone.utc)
        assert aps.get_job(edit).trigger.get_next_fire_time(None, at).minute == 8
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("advanced", [False, True])
async def test_changed_reminder_retries_failed_due_time_without_replacing_timer(stores, monkeypatch, advanced):
    """A failed edit must not leave the old due time attached to the new trigger."""
    from tldw_Server_API.app.services import reminders_scheduler as reminders
    from tldw_Server_API.app.services.recurring_schedule_inventory import ScheduleStoreInventory

    _, dbs, _ = stores
    db = dbs[22]
    scheduler = reminders._RemindersScheduler()
    monkeypatch.setattr(scheduler, "_get_db", dbs.__getitem__)
    monkeypatch.setattr(reminders, "local_schedule_stores", lambda _: ScheduleStoreInventory({22}))
    task_id = db.create_reminder_task(
        title="Review", body=None, schedule_kind="one_time", timezone="UTC",
        run_at="2090-05-04T09:00:00Z", cron=None,
    )
    await scheduler.start()
    try:
        previous = db.get_reminder_task(task_id).next_run_at
        db.update_reminder_task(task_id, {"run_at": "2090-05-03T09:00:00Z"})
        with monkeypatch.context() as patch:
            patch.setattr(db, "update_reminder_task", Mock(side_effect=DatabaseError("busy")))
            await scheduler._rescan_once()
        job = scheduler._aps.get_job(task_id)
        due = job.next_run_time.isoformat()
        assert previous != due
        assert db.get_reminder_task(task_id).next_run_at == previous
        if advanced:
            # A different worker has advanced the stored slot since the failure.
            db.update_reminder_task(task_id, {"next_run_at": STAMP})
        await scheduler._rescan_once()
        assert scheduler._aps.get_job(task_id) is job
        assert db.get_reminder_task(task_id).next_run_at == (STAMP if advanced else due)
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_digest_owner_read_count_does_not_grow_with_user_count(stores, monkeypatch):
    """Only the actor store is consulted, once each for auth and any saved result."""
    scheduler, dbs, directory = stores
    for owner in range(100, 140):
        (directory / str(owner)).mkdir()
    seed(dbs[22], [("owned", "research", False)])
    seed(dbs[33], [("foreign", "research", False)])
    app = mounted(scheduler, dbs, [22, "research"], monkeypatch)
    reads = []
    original = CollectionsDatabase.get_reading_digest_schedule

    def measured(db, sid):
        reads.append((db, sid))
        return original(db, sid)

    monkeypatch.setattr(CollectionsDatabase, "get_reading_digest_schedule", measured)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for method, sid, status, count in (
            ("GET", "owned", 200, 1),
            ("GET", "foreign", 404, 1),
            ("PATCH", "missing", 404, 1),
            ("PATCH", "owned", 200, 2),
            ("DELETE", "foreign", 404, 1),
            ("DELETE", "owned", 200, 1),
        ):
            reads.clear()
            response = await client.request(method, f"{URL}/{sid}", json={"name": "Changed"})
            assert response.status_code == status, response.text
            if method == "PATCH" and status == 200:
                assert response.json()["name"] == "Changed"
            assert reads == [(dbs[22], sid)] * count
