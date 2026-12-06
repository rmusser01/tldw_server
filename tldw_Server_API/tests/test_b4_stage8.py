"""Tests for Batch 4 Stage 8 (TASK-13516): jobs aggregation pushdown.

1. Metrics reconcile computes per-group counters with ONE aggregate query
   (was three COUNT scans per group).
2. ingest batch detail is served by the indexed batch_group filter; the
   compatibility scan for jobs that carry their batch only in the payload
   (created before that column existed) reads just those rows instead of
   paging through every ingest job.
3. Audio owner-strict selection counts per-owner processing jobs with one
   aggregate (was one COUNT + connection per candidate).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest


pytestmark = [pytest.mark.unit, pytest.mark.performance]


def _jobs_db(tmp_path: Path, name: str) -> sqlite3.Connection:
    conn = sqlite3.connect(tmp_path / name)
    conn.execute(
        """CREATE TABLE jobs (
            id INTEGER PRIMARY KEY, domain TEXT, queue TEXT, job_type TEXT,
            status TEXT, available_at TEXT, owner_user_id TEXT, priority INTEGER,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    return conn


def test_reconcile_single_aggregate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The SQLite reconcile branch issues one COUNT-less aggregate for groups."""
    from tldw_Server_API.app.services import jobs_metrics_service as svc

    conn = _jobs_db(tmp_path, "jobs.db")
    rows = [
        ("media_ingest", "default", "ingest", "queued", None),
        ("media_ingest", "default", "ingest", "queued", "2099-01-01"),
        ("media_ingest", "default", "ingest", "processing", None),
        ("chatbooks", "default", "build", "processing", None),
    ]
    for domain, queue, job_type, status, available_at in rows:
        conn.execute(
            "INSERT INTO jobs (domain, queue, job_type, status, available_at) VALUES (?,?,?,?,?)",
            (domain, queue, job_type, status, available_at),
        )
    conn.commit()

    # Drive reconcile_once on the SQLite branch via a stub JobManager whose
    # _connect returns the seeded connection.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS job_counters ("
        "domain TEXT, queue TEXT, job_type TEXT, ready_count INTEGER,"
        " scheduled_count INTEGER, processing_count INTEGER, quarantined_count INTEGER,"
        " updated_at TEXT, PRIMARY KEY (domain, queue, job_type))"
    )
    conn.commit()

    db_path = tmp_path / "jobs.db"
    statements: list[str] = []

    class _FakeJM:
        backend = "sqlite"

        @staticmethod
        def _connect():
            fresh = sqlite3.connect(db_path)
            fresh.set_trace_callback(statements.append)
            return fresh

        @staticmethod
        def _update_gauges(**kwargs: Any) -> None:
            return None

    service = svc.JobsMetricsService.__new__(svc.JobsMetricsService)
    service.jm = _FakeJM()
    service.group_cap = 100
    with monkeypatch.context() as m:
        m.setattr(svc, "_JOBS_METRICS_BEST_EFFORT_EXCEPTIONS", (Exception,))
        reconciled = service.reconcile_once(limit_groups=100)
    assert reconciled == 2

    aggregate_selects = [
        s for s in statements
        if "SUM(CASE WHEN" in s and "GROUP BY domain, queue, job_type" in s
    ]
    assert len(aggregate_selects) == 1, "one aggregate for all groups"
    assert not any("COUNT(*) FROM jobs WHERE domain=" in s for s in statements), "no per-group COUNT scans"

    counters = {
        (r[0], r[1], r[2]): (r[3], r[4], r[5])
        for r in conn.execute(
            "SELECT domain, queue, job_type, ready_count, scheduled_count, processing_count FROM job_counters"
        ).fetchall()
    }
    # NOTE: job_counters table is created by the service under test; if the
    # helper did not create it the dict is empty and the counts assert below
    # would fail — assert explicitly.
    assert counters.get(("media_ingest", "default", "ingest")) == (1, 1, 1)
    assert counters.get(("chatbooks", "default", "build")) == (0, 0, 1)


def _recording_jm(indexed: list[dict[str, Any]], legacy_pages: list[list[dict[str, Any]]]):
    """A JobManager stand-in: the indexed query answers ``indexed``; each scan for jobs
    without a batch group answers the next page of ``legacy_pages``."""
    from tldw_Server_API.app.api.v1.endpoints.media import ingest_jobs

    calls: list[dict[str, Any]] = []

    class _FakeJM:
        def list_jobs(self, **kwargs: Any) -> list[dict[str, Any]]:
            calls.append(kwargs)
            if kwargs.get("missing_batch_group"):
                return legacy_pages.pop(0) if legacy_pages else []
            return indexed

    return ingest_jobs, _FakeJM(), calls


def test_ingest_batch_is_served_by_the_index() -> None:
    """A batch with a full page of indexed jobs is answered by that one query."""
    ingest_jobs, jm, calls = _recording_jm(indexed=[{"id": i} for i in range(500)], legacy_pages=[])

    jobs = ingest_jobs._collect_jobs_for_batch(jm=jm, batch_id="b-1", owner_filter=None, limit=500)

    assert [job["id"] for job in jobs] == list(range(500))
    assert len(calls) == 1 and calls[0]["batch_group"] == "b-1"


def test_ingest_batch_scan_reads_only_jobs_without_a_batch_group() -> None:
    """Below the limit, one further query looks for jobs the index cannot reach.

    It must be restricted to rows with no batch group: an unfiltered page would
    walk the whole ingest table for every small batch.
    """
    ingest_jobs, jm, calls = _recording_jm(indexed=[{"id": 1}], legacy_pages=[])

    jobs = ingest_jobs._collect_jobs_for_batch(jm=jm, batch_id="b-1", owner_filter=None, limit=500)

    assert jobs == [{"id": 1}]
    assert len(calls) == 2, calls
    assert calls[1]["missing_batch_group"] is True
    assert not calls[1].get("batch_group"), calls[1]
    assert calls[1]["limit"] <= 500


def test_ingest_batch_finds_jobs_that_carry_their_batch_only_in_the_payload() -> None:
    """Jobs created before the batch_group column exist for the batch and are still cancelled with it."""
    ingest_jobs, jm, calls = _recording_jm(
        indexed=[],
        legacy_pages=[
            # One page holds every job the index cannot reach; a page shorter than
            # its limit ends the scan.
            [
                {"id": 10, "payload": {"batch_id": "other"}},
                {"id": 11, "payload": {"batch_id": "b-1"}},
                {"id": 12, "payload": {"batch_id": "b-1"}},
                {"id": 13, "payload": {}},
            ],
        ],
    )

    jobs = ingest_jobs._collect_jobs_for_batch(jm=jm, batch_id="b-1", owner_filter="7", limit=500)

    assert [job["id"] for job in jobs] == [11, 12]
    assert all(call["owner_user_id"] == "7" for call in calls)
    assert all(call["domain"] == "media_ingest" for call in calls)


def test_ingest_batch_stops_at_the_limit() -> None:
    ingest_jobs, jm, _calls = _recording_jm(
        indexed=[{"id": 1}], legacy_pages=[[{"id": n, "payload": {"batch_id": "b-1"}} for n in range(2, 30)]]
    )

    jobs = ingest_jobs._collect_jobs_for_batch(jm=jm, batch_id="b-1", owner_filter=None, limit=3)

    assert [job["id"] for job in jobs] == [1, 2, 3]



def test_listing_jobs_without_a_batch_group_returns_only_those(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The manager filter behind the compatibility scan, on a real SQLite job table."""
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    monkeypatch.setenv("JOBS_BACKEND", "sqlite")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    manager = JobManager(db_path=str(tmp_path / "jobs.db"))
    indexed = manager.create_job(domain="media_ingest", queue="default", job_type="media_ingest_item",
                                 payload={"batch_id": "b-1"}, batch_group="b-1", owner_user_id="1")
    legacy = manager.create_job(domain="media_ingest", queue="default", job_type="media_ingest_item",
                                payload={"batch_id": "b-1"}, owner_user_id="1")
    blank = manager.create_job(domain="media_ingest", queue="default", job_type="media_ingest_item",
                               payload={"batch_id": "b-1"}, batch_group="", owner_user_id="1")
    other_domain = manager.create_job(domain="chatbooks", queue="default", job_type="build", payload={}, owner_user_id="1")

    def ids(rows: list[dict[str, Any]]) -> set[int]:
        return {int(row["id"]) for row in rows}

    assert ids(manager.list_jobs(domain="media_ingest", batch_group="b-1")) == {int(indexed["id"])}
    ungrouped = manager.list_jobs(domain="media_ingest", missing_batch_group=True)
    assert ids(ungrouped) == {int(legacy["id"]), int(blank["id"])}
    # A domain filter still applies, and the two batch filters never both match a row.
    assert ids(manager.list_jobs(missing_batch_group=True)) == {
        int(legacy["id"]), int(blank["id"]), int(other_domain["id"])
    }
    assert manager.list_jobs(domain="media_ingest", batch_group="b-1", missing_batch_group=True) == []
