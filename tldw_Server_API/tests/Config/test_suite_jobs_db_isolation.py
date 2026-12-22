"""The suite must never open the developer's real jobs queue."""

from pathlib import Path

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.unit
def test_default_job_manager_stays_out_of_the_repository_databases() -> None:
    """Unpatched code resolves the default queue; workers under test would lease real jobs from it."""
    assert (REPO_ROOT / "Databases").resolve() not in Path(JobManager().db_path).resolve().parents
