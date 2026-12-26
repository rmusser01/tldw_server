"""Check heartbeat writes and queue controls against the shared Jobs schema."""

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
pytestmark = [pytest.mark.pg_jobs, pytest.mark.integration]
USE_SHARED_JOBS_POSTGRES = True


def test_vn_heartbeat_preserves_controls_across_clients(jobs_pg_dsn: str) -> None:
    """An independent worker cannot clear pause or drain by reporting liveness."""
    worker = JobManager(backend="postgres", db_url=jobs_pg_dsn)
    operator = JobManager(backend="postgres", db_url=jobs_pg_dsn)
    scope = ("vn_assets", "generation")
    worker.record_queue_heartbeat(*scope)
    for action, flag in (("pause", "paused"), ("drain", "drain")):
        operator.set_queue_control(*scope, action)
        worker.record_queue_heartbeat(*scope)
        with operator.scoped_rls_context(is_admin=True, owner_user_id=None, domain_allowlist=scope[0]):
            row = operator.queue_diagnostics(*scope)
        assert row[flag]
        assert row["age"] >= 0
        assert (row["queued"], row["active"], row["failed"]) == (0, 0, 0)
