import pytest

psycopg = pytest.importorskip("psycopg")
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry
from tldw_Server_API.tests.Jobs.parity.scenarios import run_sla_breach_metrics_scenario

pytestmark = [pytest.mark.pg_jobs]


@pytest.fixture(autouse=True)
def _setup(jobs_pg_dsn):
    return


def test_queue_flag_metrics_postgres(monkeypatch, jobs_pg_dsn):

    reg = get_metrics_registry()
    reg.values["jobs.queue_flag"].clear()
    jm = JobManager(None, backend="postgres", db_url=jobs_pg_dsn)
    flags = jm.set_queue_control("ps", "default", "pause")
    assert flags["paused"] is True
    vals = list(reg.values["jobs.queue_flag"])  # MetricValue deque
    assert any(
        v.labels.get("domain") == "ps"
        and v.labels.get("queue") == "default"
        and v.labels.get("flag") == "paused"
        and v.value == 1.0
        for v in vals
    )


def test_sla_breaches_metrics_postgres(jobs_pg_dsn: str) -> None:
    """Exercise the PostgreSQL recorder with a persisted job identity."""
    jm = JobManager(None, backend="postgres", db_url=jobs_pg_dsn)
    job = jm.create_job(domain="ps", queue="default", job_type="slow", payload={}, owner_user_id="u")
    run_sla_breach_metrics_scenario(jm, int(job["id"]), job["uuid"])
