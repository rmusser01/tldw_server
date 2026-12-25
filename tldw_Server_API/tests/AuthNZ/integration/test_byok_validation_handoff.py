"""Exercise concurrent validation admission and handoff against isolated PostgreSQL."""

import asyncio
import os

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.exceptions import ByokValidationActiveRunError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Provider_Credentials.repos.byok_validation_runs_repo import (
    AuthnzByokValidationRunsRepo,
)
from tldw_Server_API.app.services import admin_byok_validation_jobs_worker as worker
from tldw_Server_API.app.services import admin_byok_validation_service as service


@pytest.mark.integration
@pytest.mark.asyncio
async def test_competing_sweeps_and_recovery_share_one_job(
    isolated_test_environment, monkeypatch, tmp_path,
) -> None:
    """An API process exits after admission, leaving only the committed run."""
    monkeypatch.setattr(service, "is_byok_enabled", lambda: True)
    pool = DatabasePool(Settings(DATABASE_URL=os.environ["TEST_DATABASE_URL"]))
    await pool.initialize()
    try:
        repo = AuthnzByokValidationRunsRepo(pool)
        await repo.ensure_schema()
        sweeps = service.AdminByokValidationService(repo)
        principal = AuthPrincipal(kind="user", user_id=7)
        attempts = await asyncio.gather(
            *(sweeps.create_run(principal, org_id=None, provider=None) for _ in range(3)),
            return_exceptions=True,
        )
        assert sum(isinstance(item, ByokValidationActiveRunError) for item in attempts) == 2
        run, = [item for item in attempts if isinstance(item, dict)]
        jobs = JobManager(tmp_path / "jobs.db", backend="sqlite")
        await asyncio.gather(*(worker.reconcile_queued_validation_run(repo, jobs) for _ in range(3)))
        job, = jobs.list_jobs(domain="byok")
        assert job["status"] == "queued"
        assert job["owner_user_id"] == "7"
        run_id = str(run["id"])
        await repo.mark_running(run_id, job_id=str(job["id"]))
        assert await repo.get_queued_run() is None
        await repo.mark_complete(run_id, keys_checked=1, valid_count=1, invalid_count=0, error_count=0)
        assert await repo.mark_running(run_id, job_id=str(job["id"])) is None
        assert await repo.mark_failed(run_id, error_message="late_failure") is None
        assert not await repo.has_active_run()
    finally:
        await pool.close()
