"""Lease renewal must release its SQLite writer before the outbox writes."""

import json
import sqlite3
from contextlib import closing

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager


@pytest.mark.parametrize("enforce", [False, True])
def test_renewal_persists_one_outbox_event_without_waiting_for_its_writer(tmp_path, monkeypatch, enforce):
    db_path = tmp_path / "jobs.db"
    monkeypatch.setenv("JOBS_DB_PATH", str(db_path))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "false")
    monkeypatch.setenv("JOBS_EVENTS_RATE_LIMIT_HZ", "0")
    jm = JobManager(db_path)
    job = jm.create_job(domain="test", job_type="lease-check", queue="default", payload={}, owner_user_id="1")
    acquired = jm.acquire_next_job(domain="test", queue="default", lease_seconds=10, worker_id="worker")
    assert acquired["id"] == job["id"]

    connect = JobManager._connect

    def connect_without_waiting(manager):
        conn = connect(manager)
        conn.execute("PRAGMA busy_timeout=0")
        return conn

    monkeypatch.setattr(JobManager, "_connect", connect_without_waiting)
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "true")
    assert jm.renew_job_lease(
        job["id"],
        seconds=90,
        enforce=enforce,
        worker_id="worker",
        lease_id=acquired["lease_id"],
        progress_percent=45.5,
        progress_message="checkpoint",
    )
    assert not jm.renew_job_lease(
        job["id"],
        seconds=120,
        enforce=True,
        worker_id="other",
        lease_id=acquired["lease_id"],
        progress_percent=99.0,
        progress_message="rejected",
    )

    with closing(sqlite3.connect(db_path)) as reader:
        events = reader.execute(
            "SELECT attrs_json FROM job_events WHERE job_id=? AND event_type='job.lease_renewed'", (job["id"],)
        ).fetchall()
    assert [json.loads(row[0]) for row in events] == [{"seconds": 90}]
    stored = jm.get_job(job["id"])
    assert stored["leased_until"] > acquired["leased_until"]
    assert (stored["progress_percent"], stored["progress_message"]) == (45.5, "checkpoint")
