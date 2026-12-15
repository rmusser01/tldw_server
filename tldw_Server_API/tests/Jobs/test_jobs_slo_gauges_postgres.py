import asyncio
import os

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry
from tldw_Server_API.app.services.jobs_metrics_service import run_jobs_metrics_gauges

pytestmark = pytest.mark.pg_jobs


def _latest_p50(reg):
    vals = reg.values.get("jobs.queue_latency_p50_seconds")
    return vals[-1] if vals else None


async def _run_once(reg, timeout=10.0):
    # Schema init and the read run off the event loop, so wait for the first
    # publication instead of stopping after a fixed delay.
    before = _latest_p50(reg)
    stop = asyncio.Event()
    task = asyncio.create_task(run_jobs_metrics_gauges(stop_event=stop))
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while _latest_p50(reg) is before and loop.time() < deadline and not task.done():
        await asyncio.sleep(0.01)
    stop.set()
    await task
    return _latest_p50(reg) is not before


def test_slo_gauges_postgres(monkeypatch):


    dsn = os.getenv("JOBS_DB_URL")
    if not dsn:
        pytest.skip("JOBS_DB_URL not set")
    monkeypatch.setenv("JOBS_SLO_ENABLE", "true")
    monkeypatch.setenv("JOBS_SLO_WINDOW_HOURS", "24")
    monkeypatch.setenv("JOBS_SLO_MAX_GROUPS", "10")
    monkeypatch.setenv("JOBS_METRICS_INTERVAL_SEC", "0.01")

    jm = JobManager(backend="postgres", db_url=dsn)

    for owner in ("o1", "o2"):
        for _ in range(2):
            jm.create_job(domain="chatbooks", queue="default", job_type="export", payload={}, owner_user_id=owner, priority=1)
            acq = jm.acquire_next_job(domain="chatbooks", queue="default", lease_seconds=1, worker_id="w")
            assert acq
            jm.complete_job(int(acq["id"]))

    reg = get_metrics_registry()
    assert asyncio.run(_run_once(reg)), "Expected SLO gauges to be set on PG"
    assert "owner_user_id" in _latest_p50(reg).labels
