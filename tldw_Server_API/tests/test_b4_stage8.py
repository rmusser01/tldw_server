"""Tests for Batch 4 Stage 8 (TASK-13516): jobs aggregation pushdown.

1. Metrics reconcile computes per-group counters with ONE aggregate query
   (was three COUNT scans per group).
2. ingest batch detail relies on the indexed batch_group filter only (the
   full-table Python paging fallback is gone).
3. Audio owner-strict selection counts per-owner processing jobs with one
   aggregate (was one COUNT + connection per candidate).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.tests.perf.query_counting import count_statements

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


def test_ingest_batch_uses_batch_group_only() -> None:
    """_collect_jobs_for_batch calls list_jobs exactly once (no paging loop)."""
    from tldw_Server_API.app.api.v1.endpoints.media import ingest_jobs

    calls: list[dict[str, Any]] = []

    class _FakeJM:
        def list_jobs(self, **kwargs: Any) -> list[dict[str, Any]]:
            calls.append(kwargs)
            return [{"id": 1}]

    jobs = ingest_jobs._collect_jobs_for_batch(
        jm=_FakeJM(), batch_id="b-1", owner_filter=None, limit=500
    )
    assert jobs == [{"id": 1}]
    assert len(calls) == 1, calls
    assert calls[0].get("batch_group") == "b-1"
