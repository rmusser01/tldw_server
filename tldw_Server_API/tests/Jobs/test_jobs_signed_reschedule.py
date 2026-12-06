"""Signed rescheduling must keep stored and actionable queue state consistent."""

from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.tests.Jobs.test_jobs_admin_uuid_detail import admin_app
from tldw_Server_API.tests.Jobs.test_jobs_dependency_acquire_counter_regressions import (
    _BACKENDS,
    _counter,
    _counter_row_count,
    _delete_counter,
    _FailCounterConnection,
    _manager,
    _set_available_at,
)
from tldw_Server_API.tests.Jobs.test_jobs_owned_status_api import principal

pytestmark = pytest.mark.unit
DOMAIN = "signed-reschedule"


@pytest.fixture(params=_BACKENDS)
def manager(request, tmp_path, monkeypatch):
    monkeypatch.setenv("JOBS_COUNTERS_ENABLED", "true")
    if request.param == "sqlite":
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
    db = _manager(request.param, request=request, tmp_path=tmp_path, name="signed-reschedule")
    if request.param == "sqlite":
        monkeypatch.setenv("JOBS_DB_PATH", str(db.db_path))
    return db


def _create(db, when=None, kind="work"):
    return db.create_job(
        domain=DOMAIN,
        queue="default",
        job_type=kind,
        owner_user_id="1",
        payload={},
        available_at=when,
    )["id"]


def _utc(value):
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _database_now(db):
    with closing(db._connect()) as conn:
        if db.backend == "postgres":
            with db._pg_cursor(conn) as cur:
                cur.execute("SELECT NOW() AS now")
                return _utc(cur.fetchone()["now"])
        return _utc(conn.execute("SELECT DATETIME('now')").fetchone()[0])


def _buckets(db, kind="work"):
    (stats,) = db.get_queue_stats(domain=DOMAIN, queue="default", job_type=kind)
    persisted = _counter(db, domain=DOMAIN, job_type=kind)
    assert persisted == (stats["queued"], stats["scheduled"], stats["processing"])  # nosec B101
    return persisted


@pytest.mark.parametrize("delta", [-30, 0, 30])
def test_mounted_signed_shift_honors_deadline_and_ready_bucket(manager, delta):
    future = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(days=2)
    scheduled = _create(manager, future)
    ready = _create(manager)
    untouched = _create(manager, future, "other")
    payload = {
        "domain": DOMAIN,
        "queue": "default",
        "job_type": "work",
        "status": "queued",
        "set_now": False,
        "delta_seconds": delta,
    }
    with TestClient(admin_app(principal(roles=["admin"]))) as client:
        dry = client.post("/api/v1/jobs/reschedule", json={**payload, "dry_run": True})
        assert dry.status_code == 200 and dry.json() == {"affected": 2}  # nosec B101
        assert _utc(manager.get_job(scheduled)["available_at"]) == future  # nosec B101
        assert manager.get_job(ready)["available_at"] is None  # nosec B101
        assert _buckets(manager) == (1, 1, 0)  # nosec B101
        before = _database_now(manager)
        changed = client.post("/api/v1/jobs/reschedule", json=payload)
        after = _database_now(manager)
    assert changed.status_code == 200 and changed.json() == {"affected": 2}  # nosec B101
    assert _utc(manager.get_job(scheduled)["available_at"]) == future + timedelta(seconds=delta)  # nosec B101
    assert _utc(manager.get_job(untouched)["available_at"]) == future  # nosec B101
    assert _buckets(manager, "other") == (0, 1, 0)  # nosec B101
    deadline = manager.get_job(ready)["available_at"]
    if delta <= 0:
        assert deadline is None  # nosec B101
        assert _buckets(manager) == (1, 1, 0)  # nosec B101
    else:
        assert before <= _utc(deadline) - timedelta(seconds=delta) <= after  # nosec B101
        assert _buckets(manager) == (0, 2, 0)  # nosec B101
    acquired = manager.acquire_next_job(
        domain=DOMAIN, queue="default", job_type="work", worker_id="reader", lease_seconds=30
    )
    assert (acquired["id"] if acquired else None) == (ready if delta <= 0 else None)  # nosec B101


def test_backward_crossing_moves_only_newly_ready_jobs(manager):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    near = _create(manager, now + timedelta(hours=1))
    far = _create(manager, now + timedelta(days=2))
    assert manager.reschedule_jobs(domain=DOMAIN, set_now=False, delta_seconds=-7200) == 2  # nosec B101
    assert manager.get_job(near)["available_at"] is None  # nosec B101
    assert _utc(manager.get_job(far)["available_at"]) == now + timedelta(days=2, hours=-2)  # nosec B101
    assert _buckets(manager) == (1, 1, 0)  # nosec B101
    acquired = manager.acquire_next_job(domain=DOMAIN, queue="default", worker_id="reader", lease_seconds=30)
    assert acquired["id"] == near  # nosec B101
    assert _buckets(manager) == (0, 1, 1)  # nosec B101


@pytest.mark.parametrize("missing_counter", [False, True])
def test_opposing_transitions_share_one_counter_group(manager, missing_counter):
    future = datetime.now(timezone.utc) + timedelta(days=2)
    mature = _create(manager, future)
    _set_available_at(manager, mature, future=False)
    ready = _create(manager)
    if missing_counter:
        _delete_counter(manager, domain=DOMAIN, job_type="work")
    assert manager.reschedule_jobs(domain=DOMAIN, set_now=False, delta_seconds=30) == 2  # nosec B101
    assert manager.get_job(mature)["available_at"] is None  # nosec B101
    assert manager.get_job(ready)["available_at"] is not None  # nosec B101
    assert _buckets(manager) == (1, 1, 0)  # nosec B101


def test_due_normalization_without_counters_preserves_nonqueued_dates(manager, monkeypatch):
    monkeypatch.setenv("JOBS_COUNTERS_ENABLED", "false")
    when = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(hours=1)
    queued, cancelled = _create(manager, when), _create(manager, when)
    assert manager.cancel_job(cancelled)  # nosec B101
    assert manager.reschedule_jobs(domain=DOMAIN, set_now=False, delta_seconds=-7200) == 2  # nosec B101
    assert manager.get_job(queued)["available_at"] is None  # nosec B101
    assert _utc(manager.get_job(cancelled)["available_at"]) == when - timedelta(hours=2)  # nosec B101
    assert _counter_row_count(manager, domain=DOMAIN, job_type="work") == 0  # nosec B101


def test_backward_crossing_restores_deadline_on_counter_failure(manager, monkeypatch):
    when = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(hours=1)
    job = _create(manager, when)
    connect = manager._connect
    with monkeypatch.context() as patch:
        patch.setattr(manager, "_connect", lambda: _FailCounterConnection(connect()))
        with pytest.raises(RuntimeError, match="forced jobs counter adapter failure"):
            manager.reschedule_jobs(domain=DOMAIN, set_now=False, delta_seconds=-7200)
    assert _utc(manager.get_job(job)["available_at"]) == when  # nosec B101
    assert _buckets(manager) == (0, 1, 0)  # nosec B101
