import pytest

psycopg = pytest.importorskip("psycopg")
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry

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
    assert any(v.labels.get("domain") == "ps" and v.labels.get("queue") == "default" and v.labels.get("flag") == "paused" and v.value == 1.0 for v in vals)


def test_sla_breaches_metrics_postgres(monkeypatch, jobs_pg_dsn):


    reg = get_metrics_registry()
    reg.values["jobs.sla_breaches_total"].clear()
    jm = JobManager(None, backend="postgres", db_url=jobs_pg_dsn)
    # Directly exercise internal breach recorder (unit-level)
    job = jm.create_job(domain="ps", queue="default", job_type="slow", payload={}, owner_user_id="u")
    jm._record_sla_breach({**job, "uuid": "stale"}, "queue_latency", 10.0, 0.0)
    assert not reg.values["jobs.sla_breaches_total"]
    assert not jm.list_job_attachments(job["id"])
    jm._record_sla_breach(job, "queue_latency", 10.0, 0.0)
    jm._record_sla_breach(job, "duration", 20.0, 0.0)
    vals = list(reg.values["jobs.sla_breaches_total"])  # counters include labels
    assert len(vals) == 2
    assert len(jm.list_job_attachments(job["id"], job_uuid=job["uuid"])) == 2
