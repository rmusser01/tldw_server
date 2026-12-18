import os
from typing import Dict, Tuple

import pytest

psycopg = pytest.importorskip("psycopg")
pytestmark = pytest.mark.pg_jobs

from tldw_Server_API.app.core.Jobs.manager import JobManager


@pytest.fixture(autouse=True)
def _setup(jobs_pg_dsn):
     # Temp database + schema ensured by jobs_pg_dsn fixture
    return


def _map_by_key(rows):


    out: Dict[Tuple[str, str, str], Dict] = {}
    for r in rows:
        out[(r["domain"], r["queue"], r["job_type"])] = r
    return out


def test_jobs_stats_shape_and_filters_postgres(monkeypatch, jobs_pg_dsn):


     # Configure env for single-user and Postgres backend
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.delenv("SINGLE_USER_API_KEY", raising=False)
    jm = JobManager(None, backend="postgres", db_url=jobs_pg_dsn)

    # Seed chatbooks/default/export: 2 queued -> acquire 1 (processing)
    jm.create_job(domain="chatbooks", queue="default", job_type="export", payload={}, owner_user_id="1")
    jm.create_job(domain="chatbooks", queue="default", job_type="export", payload={}, owner_user_id="1")
    got = jm.acquire_next_job(domain="chatbooks", queue="default", lease_seconds=30, worker_id="w1")
    assert got is not None

    # Seed chatbooks/high/export: 1 queued
    jm.create_job(domain="chatbooks", queue="high", job_type="export", payload={}, owner_user_id="1")

    # Seed other/default/import: 1 queued -> acquire 1 (processing)
    jm.create_job(domain="other", queue="default", job_type="import", payload={}, owner_user_id="2")
    got2 = jm.acquire_next_job(domain="other", queue="default", lease_seconds=30, worker_id="w2")
    assert got2 is not None

    # Completed job should not count
    jc = jm.create_job(domain="chatbooks", queue="default", job_type="export", payload={}, owner_user_id="1")
    jm.complete_job(int(jc["id"]))

    from fastapi.testclient import TestClient
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
    reset_settings()
    from tldw_Server_API.app.main import app

    headers = {"X-API-KEY": get_settings().SINGLE_USER_API_KEY}
    with TestClient(app, headers=headers) as client:
        # No filters
        r = client.get("/api/v1/jobs/stats")
        assert r.status_code == 200, r.text
        m = _map_by_key(r.json())
        g = m[("chatbooks", "default", "export")]
        assert g["queued"] == 1  # 2 created - 1 acquired
        assert g["processing"] == 1
        g2 = m[("chatbooks", "high", "export")]
        assert g2["queued"] == 1
        assert g2["processing"] == 0
        g3 = m[("other", "default", "import")]
        assert g3["queued"] == 0
        assert g3["processing"] == 1

        # Filters
        r_dom = client.get("/api/v1/jobs/stats", params={"domain": "chatbooks"})
        assert r_dom.status_code == 200
        assert {row["domain"] for row in r_dom.json()} == {"chatbooks"}

        r_q = client.get("/api/v1/jobs/stats", params={"queue": "high"})
        assert r_q.status_code == 200
        items = r_q.json()
        assert len(items) == 1
        assert items[0]["queue"] == "high"

        r_t = client.get("/api/v1/jobs/stats", params={"job_type": "export"})
        assert r_t.status_code == 200
        assert {row["job_type"] for row in r_t.json()} == {"export"}

        r_all = client.get(
            "/api/v1/jobs/stats",
            params={"domain": "chatbooks", "queue": "default", "job_type": "export"},
        )
        assert r_all.status_code == 200
        rows = r_all.json()
        assert len(rows) == 1
        only = rows[0]
        assert only["domain"] == "chatbooks"
        assert only["queue"] == "default"
        assert only["job_type"] == "export"


def test_daily_throughput_respects_scope_and_duration_samples_postgres(jobs_pg_dsn):
    import psycopg

    from tldw_Server_API.app.core.DB_Management.jobs_queue_stats_repository import JobsQueueStatsRepository

    with psycopg.connect(jobs_pg_dsn) as connection:
        connection.execute("""
            INSERT INTO jobs (domain,queue,job_type,status,completed_at,started_at)
            SELECT 'audit','batch','export','completed',now() - interval '1 hour',now() - interval '2 hours'
            FROM generate_series(1, 149)
        """)
        connection.execute("""
            INSERT INTO jobs_archive(id,uuid,domain,queue,job_type,status,completed_at)
            VALUES (999,'archived','audit','batch','export','completed',now() - interval '1 hour')
        """)
        connection.execute("""
            INSERT INTO jobs(domain,queue,job_type,status,completed_at)
            VALUES ('other','batch','export','completed',now() - interval '1 hour')
        """)
    repo = JobsQueueStatsRepository(JobManager(backend="postgres", db_url=jobs_pg_dsn))
    result = repo.daily_throughput(domain="audit", queue="batch", job_type="export")
    assert result["completed"] == 150
    assert float(result["average_processing_seconds"]) == 3600
    assert repo.daily_throughput(domain="other", queue="batch", job_type="export") == {
        "completed": 1, "average_processing_seconds": None,
    }
