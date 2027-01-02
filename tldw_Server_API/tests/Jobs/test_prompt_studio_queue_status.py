"""Owner status polling and the independent Prompt Studio metrics collector."""

from contextlib import closing
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from threading import get_ident

import pytest

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_status as status
from tldw_Server_API.app.core.DB_Management.jobs_queue_stats_repository import JobsQueueStatsRepository
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Metrics import metrics_manager
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import monitoring
from tldw_Server_API.app.services.jobs_metrics_service import JobsMetricsService

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True
pytestmark = [pytest.mark.jobs, pytest.mark.asyncio]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def service(request, monkeypatch, tmp_path):
    """Use the actual Jobs backend, regardless of the Studio projects backend."""
    if request.param == "postgres":
        monkeypatch.setenv("JOBS_DB_URL", request.getfixturevalue("jobs_pg_dsn"))
    else:
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
        monkeypatch.setenv("JOBS_BACKEND", "sqlite")
        monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.sqlite"))
    monkeypatch.setenv("PROMPT_STUDIO_JOBS_QUEUE", "high")
    return JobsMetricsService()


def _seed(manager):
    expires_at = datetime.now(UTC) + timedelta(minutes=3)
    soon = expires_at if manager.backend == "postgres" else expires_at.strftime("%Y-%m-%d %H:%M:%S")
    start = "2026-01-01 00:00:00"
    rows = [
        ("1", "evaluation", "processing", None, None, soon),
        ("1", "optimization", "processing", None, None, None),
        ("1", "evaluation", "completed", start, "2026-01-01 00:01:00", None),
        ("1", "evaluation", "completed", start, "2026-01-01 00:03:00", None),
        ("1", "optimization", "completed", start, "2026-01-01 00:05:00", None),
        ("1", "optimization", "completed", None, None, None),
        ("1", "evaluation", "failed", None, None, None),
        ("2", "generation", "queued", None, None, None),
    ] + [("1", "evaluation", "queued", None, None, None)] * 128
    insert = """INSERT INTO jobs(domain, queue, owner_user_id, job_type, status, started_at, completed_at, leased_until)
                VALUES ('prompt_studio', 'high', ?, ?, ?, ?, ?, ?)"""
    if manager.backend == "postgres":
        insert = insert.replace("?", "%s")
    with closing(manager._connect()) as conn, conn:
        conn.cursor().executemany(insert, rows)
        conn.execute("""INSERT INTO jobs(domain, queue, owner_user_id, job_type, status) VALUES
                        ('other', 'high', '1', 'generation', 'queued'),
                        ('prompt_studio', 'default', '1', 'generation', 'queued')""")


async def _poll(owner, *, warn=300):
    response = await status.get_prompt_studio_status(
        user_context={"user_id": owner, "is_admin": owner == "1"}, warn_seconds=warn
    )
    assert response.success
    return response.data


async def test_single_off_loop_grouped_read_for_many_jobs(service, monkeypatch):
    _seed(service.jm)
    # The shared app also runs unrelated pollers. asyncio.to_thread copies this request context.
    measuring = ContextVar("measuring_studio_poll", default=False)
    connections = []
    queries = []
    connect = JobManager._connect
    fetch = JobsQueueStatsRepository._fetch_all

    def track_connect(manager, **kwargs):
        if measuring.get():
            connections.append(get_ident())
        return connect(manager, **kwargs)

    def track_read(repository, sql, params):
        rows = fetch(repository, sql, params)
        if measuring.get():
            queries.append(len(rows))
        return rows

    monkeypatch.setattr(JobManager, "_connect", track_connect)
    monkeypatch.setattr(JobsQueueStatsRepository, "_fetch_all", track_read)
    token = measuring.set(True)
    try:
        data = await _poll("1")
    finally:
        measuring.reset(token)
    assert len(connections) == 1
    assert connections[0] != get_ident()
    assert queries == [6]
    assert data == {
        "queue_depth": 128,
        "processing": 2,
        "leases": {"active": 1, "stale_processing": 1, "expiring_soon": 1},
        "by_status": {"queued": 128, "processing": 2, "completed": 4, "failed": 1},
        "by_type": {"evaluation": 132, "optimization": 3},
        "avg_processing_time_seconds": pytest.approx(180, abs=0.001),
        "success_rate": 80.0,
    }
    assert (await _poll("1", warn=1))["leases"]["expiring_soon"] == 0
    assert await _poll("3") == {
        "queue_depth": 0,
        "processing": 0,
        "leases": {"active": 0, "stale_processing": 0, "expiring_soon": 0},
        "by_status": {},
        "by_type": {},
        "avg_processing_time_seconds": 0.0,
        "success_rate": 0.0,
    }


async def test_only_reconciliation_publishes_and_resets_global_counts(service, monkeypatch):
    _seed(service.jm)
    registry = metrics_manager.MetricsRegistry()
    studio = monitoring.PromptStudioMetrics()
    monkeypatch.setattr(metrics_manager, "get_metrics_registry", lambda: registry)
    monkeypatch.setattr(monitoring, "prompt_studio_metrics", studio)
    labels = {"backend": service.jm.backend}
    service.reconcile_once()
    assert registry.get_metric_stats("prompt_studio_queue_depth", labels)["latest"] == 129
    assert (await _poll("1"))["queue_depth"] == 128
    assert (await _poll("2"))["queue_depth"] == 1
    depth = registry.get_metric_stats("prompt_studio_queue_depth", labels)
    assert (depth["latest"], depth["count"]) == (129, 1)
    assert registry.get_metric_stats("prompt_studio_processing", labels)["latest"] == 2
    assert registry.get_metric_stats("prompt_studio_leases_active", labels)["latest"] == 1
    assert registry.get_metric_stats("prompt_studio_leases_expiring_soon", labels)["latest"] == 0
    assert registry.get_metric_stats("prompt_studio_leases_stale_processing", labels)["latest"] == 1
    metrics = studio.metrics_manager
    job = {"job_type": "evaluation"}
    assert metrics.get_metric_stats("jobs.queued", job)["latest"] == 128
    assert metrics.get_metric_stats("jobs.processing", job)["latest"] == 1
    assert metrics.get_metric_stats("jobs.backlog", job)["latest"] == 127
    with closing(service.jm._connect()) as conn, conn:
        conn.execute("DELETE FROM jobs WHERE domain='prompt_studio' AND queue='high'")
    service.reconcile_once()
    assert registry.get_metric_stats("prompt_studio_queue_depth", labels)["latest"] == 0
    for metric in ("jobs.queued", "jobs.processing", "jobs.backlog"):
        assert metrics.get_metric_stats(metric, job)["latest"] == 0
    assert metrics.get_metric_stats("jobs.stale_processing")["latest"] == 0
