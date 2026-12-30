"""Integration tests for shared Jobs configuration and request overrides."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import auth_deps, jobs_deps
from tldw_Server_API.app.api.v1.endpoints import data_tables, study_suggestions
from tldw_Server_API.app.api.v1.endpoints.media import ingest_jobs
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Utils import Utils

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]
pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def isolated_jobs(monkeypatch, tmp_path):
    """Keep even the default SQLite file and the shared cache local to the test."""
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.delenv("JOBS_DB_PATH", raising=False)
    monkeypatch.setattr(Utils, "get_project_root", lambda: tmp_path)
    jobs_deps._build_job_manager.cache_clear()
    yield
    jobs_deps._build_job_manager.cache_clear()


def _shared_manager() -> JobManager:
    manager = jobs_deps.get_job_manager()
    assert study_suggestions.get_job_manager() is manager
    assert data_tables.get_job_manager() is manager
    assert ingest_jobs.get_job_manager() is manager
    return manager


@pytest.mark.parametrize("url", ["", "sqlite:///ignored.db", "redis://unsupported"])
@pytest.mark.parametrize("path", ["", "custom.db"])
def test_sqlite_selection_matches_workers(monkeypatch, tmp_path: Path, url: str, path: str):
    monkeypatch.setenv("JOBS_DB_URL", url)
    monkeypatch.setenv("JOBS_DB_PATH", path)
    manager = _shared_manager()
    assert manager.backend == "sqlite"
    assert manager.db_path == JobManager().db_path == tmp_path / (path or "Databases/jobs.db")
    assert manager.db_path.is_file()
    assert manager.db_url == (url if url.startswith("sqlite") else None)


def test_postgres_overrides_sqlite_path(monkeypatch, pg_temp_db, tmp_path: Path):
    sqlite_manager = jobs_deps.get_job_manager()
    monkeypatch.delenv("JOBS_PG_SKIP_SCHEMA_INIT", raising=False)
    monkeypatch.setenv("JOBS_DB_URL", pg_temp_db["dsn"])
    manager = _shared_manager()
    assert manager.backend == "postgres"
    assert manager is not sqlite_manager
    monkeypatch.setenv("JOBS_DB_PATH", "ignored.db")
    assert _shared_manager() is manager
    assert not (tmp_path / "ignored.db").exists()


def test_sqlite_path_change_under_fixed_url(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("JOBS_DB_URL", "sqlite:///ignored.db")
    first = jobs_deps.get_job_manager()
    monkeypatch.setenv("JOBS_DB_PATH", "next.db")
    second = jobs_deps.get_job_manager()
    assert first is not second
    assert second.db_path == tmp_path / "next.db"


def test_shared_cache_evicts_least_recently_used_manager(monkeypatch):
    def resolve(name: str) -> JobManager:
        monkeypatch.setenv("JOBS_DB_PATH", name)
        return jobs_deps.get_job_manager()

    first, second = resolve("1.db"), resolve("2.db")
    resolve("3.db")
    resolve("4.db")
    assert resolve("1.db") is first
    resolve("5.db")
    assert resolve("2.db") is not second


def test_only_optional_provider_suppresses_initialization_failure(monkeypatch):
    monkeypatch.setattr(jobs_deps, "JobManager", Mock(side_effect=RuntimeError("unavailable")))
    assert jobs_deps.try_get_job_manager() is None
    for module in (study_suggestions, data_tables, ingest_jobs):
        with pytest.raises(RuntimeError, match="unavailable"):
            module.get_job_manager()


@pytest.mark.parametrize(
    ("module", "path"),
    [
        (study_suggestions, "/study-suggestions/anchors/quiz_attempt/1/status"),
        (data_tables, "/data-tables/jobs/1"),
        (ingest_jobs, "/ingest/jobs/1"),
    ],
)
def test_request_override_reaches_job_routes(module, path: str):
    assert module.get_job_manager is jobs_deps.get_job_manager
    app = FastAPI()
    app.include_router(module.router)
    app.dependency_overrides[study_suggestions.get_chacha_db_for_user] = lambda: None
    app.dependency_overrides[auth_deps.get_request_user] = lambda: auth_deps.User(
        id=1, username="tester", email="t@example.com", is_active=True, roles=["admin"], is_admin=True
    )
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=1, roles=["admin"], permissions=["*"], is_admin=True
    )

    def override():
        raise HTTPException(status_code=503, detail="test override")

    app.dependency_overrides[module.get_job_manager] = override
    with TestClient(app) as client:
        response = client.get(path)
    assert response.status_code == 503
    assert response.json()["detail"] == "test override"
