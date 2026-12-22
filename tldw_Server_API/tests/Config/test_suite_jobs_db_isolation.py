"""The suite must never open the developer's real jobs queue or ACP databases."""

from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.ACP_Audit_DB import ACPAuditDB
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.Jobs.manager import JobManager

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.unit
def test_default_job_manager_stays_out_of_the_repository_databases() -> None:
    """Unpatched code resolves the default queue; workers under test would lease real jobs from it."""
    assert (REPO_ROOT / "Databases").resolve() not in Path(JobManager().db_path).resolve().parents


@pytest.mark.unit
def test_default_acp_databases_stay_out_of_the_repository_databases() -> None:
    """Tests would otherwise read the developer's ACP sessions and append to their audit log."""
    databases = (REPO_ROOT / "tldw_Server_API" / "Databases").resolve()
    assert databases not in Path(ACPSessionsDB()._db_path).resolve().parents
    assert databases not in Path(ACPAuditDB()._db_path).resolve().parents
