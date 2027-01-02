from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timezone

import psycopg
import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.Jobs.event_stream import emit_job_event
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services.jobs_notifications_service import JobsNotificationsService

pytestmark = pytest.mark.unit


@pytest.fixture()
def jobs_notifications_env(monkeypatch, tmp_path):
    base_dir = tmp_path / "test_jobs_notifications_service"
    base_dir.mkdir(parents=True, exist_ok=True)
    prev_base_dir = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("JOBS_DB_PATH", str(base_dir / "jobs.db"))
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "true")
    try:
        yield
    finally:
        if prev_base_dir is not None:
            settings.USER_DB_BASE_DIR = prev_base_dir
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass


@pytest.mark.asyncio
async def test_job_completed_event_creates_notification(jobs_notifications_env):
    user_id = 991
    service = JobsNotificationsService(bridge_state_user_id=user_id, lease_owner_id="bridge-test")
    event = {
        "id": 10,
        "event_type": "job.completed",
        "job_id": 55,
        "domain": "chatbooks",
        "queue": "default",
        "job_type": "export",
        "owner_user_id": str(user_id),
        "attrs_json": "{}",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    row = await service.process_event(event)

    assert row is not None
    assert row.kind == "job_completed"
    assert row.source_job_id == "55"


@pytest.mark.asyncio
async def test_run_once_advances_cursor_and_creates_failed_notification(bridge_db):
    user_id = 992
    cdb = CollectionsDatabase.for_user(user_id=user_id)
    cdb.update_notification_preferences(job_failed_enabled=True)
    service = JobsNotificationsService(
        bridge_state_user_id=user_id,
        lease_owner_id="bridge-run-once",
        consumer_name="jobs_notifications_test",
        poll_batch_size=50,
    )

    jm = JobManager()
    job = jm.create_job(
        domain="chatbooks",
        queue="default",
        job_type="export",
        payload={},
        owner_user_id=str(user_id),
    )
    emit_job_event(
        "job.failed",
        job={
            "id": int(job["id"]),
            "domain": "chatbooks",
            "queue": "default",
            "job_type": "export",
            "owner_user_id": str(user_id),
        },
        attrs={"error_code": "boom"},
    )

    summary = await service.run_once()

    assert summary["processed"] >= 1
    assert summary["notifications_created"] >= 1
    rows = cdb.list_user_notifications(limit=20, offset=0)
    assert any(r.kind == "job_failed" and r.source_job_id == str(job["id"]) for r in rows)

    state = cdb.get_notification_bridge_state(consumer_name="jobs_notifications_test")
    assert state.last_event_id > 0


@pytest.fixture(params=["sqlite", "postgres"])
def bridge_db(request, monkeypatch, tmp_path, jobs_notifications_env):
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
        monkeypatch.setenv("JOBS_DB_URL", request.getfixturevalue("pg_temp_db")["dsn"])
    else:
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "bridge.db"))
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
    backend = DatabaseBackendFactory.create_backend(config)
    monkeypatch.setattr(
        CollectionsDatabase, "for_user", lambda user_id: CollectionsDatabase.from_backend(user_id, backend)
    )
    try:
        yield CollectionsDatabase.from_backend(21, backend)
    finally:
        CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(backend))
        backend.get_pool().close_all()


def _events(*ids):
    return [
        {
            "id": i,
            "event_type": "job.completed" if i % 2 else "job.failed",
            "job_id": i,
            "owner_user_id": "21",
            "domain": "documents",
            "job_type": "archive",
        }
        for i in ids
    ]


@pytest.mark.parametrize("configured", [None, "notification-pod"])
def test_independent_services_have_distinct_lease_ids_even_with_the_same_pid(
    monkeypatch, configured, jobs_notifications_env
):
    from tldw_Server_API.app.services import jobs_notifications_service as jobs_bridge

    monkeypatch.setattr(jobs_bridge.os, "getpid", lambda: 777)
    first = JobsNotificationsService(lease_owner_id=configured)
    other = JobsNotificationsService(lease_owner_id=configured)
    assert first.lease_owner_id != other.lease_owner_id
    if configured:
        assert configured in first.lease_owner_id


@pytest.mark.asyncio
@pytest.mark.parametrize("label", [None, "same-pod"])
async def test_slow_worker_loses_checkpoint_to_same_label_replacement(bridge_db, monkeypatch, label):
    monkeypatch.setattr("os.getpid", lambda: 777)
    first, other = (
        JobsNotificationsService(consumer_name="takeover", lease_owner_id=label, bridge_state_user_id=21)
        for _ in range(2)
    )
    bridge_db.update_notification_preferences(job_completed_enabled=True, job_failed_enabled=True)
    monkeypatch.setattr(first, "_fetch_events_after", lambda **kwargs: _events(1, 2))
    monkeypatch.setattr(other, "_fetch_events_after", lambda **kwargs: _events(1, 2, 3))
    from tldw_Server_API.app.services import jobs_notifications_service as bridge_module

    elapsed = [0.0]
    monkeypatch.setattr(bridge_module, "monotonic", lambda: elapsed[0])
    ready, resume = asyncio.Event(), asyncio.Event()
    process = first.process_event
    visited = []

    async def slow(event):
        visited.append(event["id"])
        result = await process(event)
        if event["id"] == 1:
            ready.set()
            await resume.wait()
        return result

    monkeypatch.setattr(first, "process_event", slow)
    pending = asyncio.create_task(first.run_once())
    try:
        await asyncio.wait_for(ready.wait(), 5)
        before = bridge_db.get_notification_bridge_state(consumer_name="takeover")
        assert (await other.run_once())["claimed"] is False
        # Advance the recorded deadline beyond expiry while the first delivery is in flight.
        bridge_db.backend.execute(
            "UPDATE notification_bridge_state SET lease_expires_at = ? WHERE consumer_name = ?",
            ("2001-01-01T00:00:00+00:00", "takeover"),
        )
        elapsed[0] += first.lease_seconds + 1
        replacement = await other.run_once()
        assert replacement["cursor"] == 3
        owned = bridge_db.get_notification_bridge_state(consumer_name="takeover")
        assert owned.lease_owner_id != before.lease_owner_id
    finally:
        resume.set()
        stale = await asyncio.wait_for(pending, 5)
    assert visited == [1]
    assert stale["claimed"] and stale["checkpointed"] is False and stale["cursor"] == 3
    assert bridge_db.get_notification_bridge_state(consumer_name="takeover") == owned
    assert sorted(row.dedupe_key for row in bridge_db.list_user_notifications()) == [
        "jobs-event:1",
        "jobs-event:2",
        "jobs-event:3",
    ]


@pytest.mark.parametrize("error", [RuntimeError, psycopg.OperationalError])
@pytest.mark.asyncio
async def test_notification_retry_preserves_order_and_preferences_after_partial_delivery(bridge_db, monkeypatch, error):
    service = JobsNotificationsService(consumer_name="retry", bridge_state_user_id=21)
    bridge_db.update_notification_preferences(job_completed_enabled=False, job_failed_enabled=True)
    source = _events(1, 2, 3, 4)
    fetched, visited = [], []

    def fetch(after_id, limit):
        fetched.append(after_id)
        return [row for row in source if row["id"] > after_id][:limit]

    monkeypatch.setattr(service, "_fetch_events_after", fetch)
    original = service.process_event

    async def interrupted(row):
        visited.append(row["id"])
        result = await original(row)
        if visited == [1, 2]:
            raise error("interrupted after notification insert")
        return result

    monkeypatch.setattr(service, "process_event", interrupted)
    first = await service.run_once()
    assert (first["cursor"], first["failed"]) == (1, 1)
    second = await service.run_once()
    assert second["cursor"] == 4
    assert visited == [1, 2, 2, 3, 4] and fetched == [0, 1]
    assert sorted(row.dedupe_key for row in bridge_db.list_user_notifications()) == ["jobs-event:2", "jobs-event:4"]


def test_checkpoint_requires_live_owner_and_monotonic_cursor(bridge_db):
    key = {"consumer_name": "fundamentals", "lease_owner_id": "unique-worker", "lease_seconds": 10}
    assert bridge_db.update_notification_bridge_state(last_event_id=7, **key) is None
    assert bridge_db.try_claim_notification_bridge_lease(**key).last_event_id == 0
    accepted = bridge_db.update_notification_bridge_state(last_event_id=7, **key)
    assert accepted.last_event_id == 7
    assert bridge_db.update_notification_bridge_state(last_event_id=6, **key) is None
    assert bridge_db.update_notification_bridge_state(last_event_id=11, **{**key, "lease_owner_id": "other"}) is None
    assert bridge_db.get_notification_bridge_state(consumer_name="fundamentals") == accepted
    bridge_db.backend.execute(
        "UPDATE notification_bridge_state SET lease_expires_at = ? WHERE consumer_name = ?",
        ("2001-01-01T00:00:00+00:00", "fundamentals"),
    )
    assert bridge_db.update_notification_bridge_state(last_event_id=11, **key) is None
    assert bridge_db.try_claim_notification_bridge_lease(**{**key, "lease_owner_id": "other"}).last_event_id == 7


@pytest.mark.asyncio
async def test_cancelled_poller_replays_notification_after_takeover(bridge_db, monkeypatch):
    first, replacement = (
        JobsNotificationsService(consumer_name="cancelled", bridge_state_user_id=21) for _ in range(2)
    )
    bridge_db.update_notification_preferences(job_failed_enabled=True)

    def search(*, after_id, limit):
        return _events(2)[:limit] if after_id == 0 else []

    monkeypatch.setattr(first, "_fetch_events_after", search)
    monkeypatch.setattr(replacement, "_fetch_events_after", search)
    inserted, never = asyncio.Event(), asyncio.Event()
    process = first.process_event

    async def pause_after_insert(row):
        await process(row)
        inserted.set()
        await never.wait()

    monkeypatch.setattr(first, "process_event", pause_after_insert)
    active = asyncio.create_task(first.run_once())
    try:
        await asyncio.wait_for(inserted.wait(), 5)
    finally:
        active.cancel()
        with pytest.raises(asyncio.CancelledError):
            await active
    assert bridge_db.get_notification_bridge_state(consumer_name="cancelled").last_event_id == 0
    assert not (await replacement.run_once())["claimed"]
    bridge_db.backend.execute(
        "UPDATE notification_bridge_state SET lease_expires_at = ? WHERE consumer_name = ?",
        ("2001-01-01T00:00:00+00:00", "cancelled"),
    )
    result = await replacement.run_once()
    assert result["checkpointed"] and result["cursor"] == 2
    assert [row.dedupe_key for row in bridge_db.list_user_notifications()] == ["jobs-event:2"]


@pytest.mark.asyncio
async def test_long_healthy_poll_renews_and_commits_ordered_prefix(bridge_db, monkeypatch):
    from tldw_Server_API.app.services import jobs_notifications_service as module

    service = JobsNotificationsService(consumer_name="renew", lease_seconds=10, bridge_state_user_id=21)
    elapsed = [0.0]
    monkeypatch.setattr(module, "monotonic", lambda: elapsed[0])
    monkeypatch.setattr(service, "_fetch_events_after", lambda **kwargs: _events(1, 2, 3))
    prefixes = []

    async def process(row):
        prefixes.append(bridge_db.get_notification_bridge_state(consumer_name="renew").last_event_id)
        elapsed[0] += 6.0

    monkeypatch.setattr(service, "process_event", process)
    result = await service.run_once()
    assert prefixes == [0, 1, 2]
    assert result["checkpointed"] and result["cursor"] == 3


@pytest.mark.asyncio
async def test_older_poll_token_cannot_write_after_the_same_service_claims_again(bridge_db, monkeypatch):
    service = JobsNotificationsService(consumer_name="generations", bridge_state_user_id=21)
    monkeypatch.setattr(service, "_fetch_events_after", lambda **kwargs: [])
    assert (await service.run_once())["checkpointed"]
    prior = bridge_db.get_notification_bridge_state(consumer_name="generations").lease_owner_id
    assert (await service.run_once())["checkpointed"]
    current = bridge_db.get_notification_bridge_state(consumer_name="generations")
    assert current.lease_owner_id != prior
    assert (
        bridge_db.update_notification_bridge_state(
            consumer_name="generations", lease_owner_id=prior, lease_seconds=30, last_event_id=8
        )
        is None
    )
    assert bridge_db.get_notification_bridge_state(consumer_name="generations") == current


def test_independent_claims_of_an_empty_consumer_have_one_winner(bridge_db):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    ready = Barrier(2)

    def claim(token):
        with CollectionsDatabase.for_user(user_id=21) as db:
            ready.wait(timeout=5)
            return db.try_claim_notification_bridge_lease(consumer_name="race", lease_owner_id=token, lease_seconds=10)

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(claim, ("first", "second")))
    winners = [row for row in results if row is not None]
    assert len(winners) == 1
    assert bridge_db.get_notification_bridge_state(consumer_name="race") == winners[0]


@pytest.mark.asyncio
async def test_bridge_database_work_stays_off_event_loop(jobs_notifications_env, monkeypatch):
    """Claim, fetch, deliver and checkpoint without blocking the request loop."""
    service = JobsNotificationsService(bridge_state_user_id=21)
    with CollectionsDatabase.for_user(user_id=21) as db:
        db.update_notification_preferences(job_completed_enabled=True)
    loop_thread = threading.get_ident()
    calls = {}
    open_db = CollectionsDatabase.for_user

    def observe(name, method):
        def record(*args, **kwargs):
            calls.setdefault(name, set()).add(threading.get_ident())
            return method(*args, **kwargs)

        return record

    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(observe("open", open_db)))
    for method in (
        "try_claim_notification_bridge_lease",
        "update_notification_bridge_state",
        "get_notification_preferences",
        "create_user_notification",
    ):
        monkeypatch.setattr(CollectionsDatabase, method, observe(method, getattr(CollectionsDatabase, method)))

    def fetch(**kwargs):
        assert JobManager._RLS_IS_ADMIN.get()
        return _events(1)

    monkeypatch.setattr(service, "_fetch_events_after", observe("fetch", fetch))
    with JobManager.scoped_rls_context(is_admin=False, owner_user_id="77", domain_allowlist=None):
        summary = await service.run_once()
        assert summary["cursor"] == 1
        assert set(calls) == {
            "open",
            "try_claim_notification_bridge_lease",
            "fetch",
            "get_notification_preferences",
            "create_user_notification",
            "update_notification_bridge_state",
        }
        assert not [name for name, threads in calls.items() if loop_thread in threads]
        assert JobManager._RLS_OWNER_USER_ID.get() == "77"


@pytest.mark.asyncio
async def test_cancelled_poll_drains_in_flight_fetch_before_reuse(jobs_notifications_env, monkeypatch):
    """An in-flight worker must leave the batch before a new poll reuses its lease."""
    service = JobsNotificationsService(bridge_state_user_id=21)
    entered = asyncio.Event()
    resume = threading.Event()
    loop = asyncio.get_running_loop()

    def fetch(**kwargs):
        loop.call_soon_threadsafe(entered.set)
        if not resume.wait(timeout=5):
            raise TimeoutError("test did not release the fetch")
        return []

    monkeypatch.setattr(service, "_fetch_events_after", fetch)
    pending = asyncio.create_task(service.run_once())
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        pending.cancel()
        await asyncio.sleep(0)
        assert service._poll_lock.locked()
    finally:
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert (await service.run_once())["checkpointed"]


@pytest.mark.asyncio
async def test_bridge_keeps_running_after_a_database_error(monkeypatch):
    """A PostgreSQL restart during a poll must not end the bridge: nothing restarts it."""
    stop, polls = asyncio.Event(), []
    service = object.__new__(JobsNotificationsService)
    service.poll_interval_seconds = 0.01

    async def run_once():
        polls.append(1)
        if len(polls) == 1:
            raise psycopg.OperationalError("the database system is shutting down")
        stop.set()
        return {}

    monkeypatch.setattr(service, "run_once", run_once)

    await asyncio.wait_for(service.run_forever(stop), timeout=5)

    assert len(polls) == 2


@pytest.mark.asyncio
async def test_bridge_claims_its_lease_off_the_event_loop(monkeypatch):
    """The claim waits up to the pool timeout while the database is down; the server must keep answering."""
    claimed_on = []

    class StateDb:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def try_claim_notification_bridge_lease(self, **_lease):
            claimed_on.append(threading.get_ident())

    service = JobsNotificationsService(bridge_state_user_id="1", lease_owner_id="off-loop")
    monkeypatch.setattr(CollectionsDatabase, "for_user", lambda **_kwargs: StateDb())

    assert (await service.run_once())["claimed"] is False
    assert claimed_on and claimed_on[0] != threading.get_ident()
