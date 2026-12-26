"""API regression tests for Watchlists output version allocation error handling (#4665)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import get_watchlists_db_for_user
from tldw_Server_API.app.api.v1.endpoints import watchlists as watchlists_ep
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.DB_Management.backends import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import reset_managed_sqlite_backends
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.unit


def _build_client(tmp_path: Path):
    wl_backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "watchlists.db"))
    )
    col_backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
    )
    wl_db = WatchlistsDatabase(user_id=7, backend=wl_backend)
    col_db = CollectionsDatabase.from_backend("7", col_backend)

    job = wl_db.create_job(
        name="daily-brief",
        description=None,
        scope_json=None,
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=None,
    )
    run = wl_db.create_run(int(job.id))
    source = wl_db.create_source(
        name="Example Feed",
        url="https://example.com/feed.xml",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=None,
        group_ids=None,
    )
    wl_db.record_scraped_item(
        run_id=int(run.id),
        job_id=int(job.id),
        source_id=int(source.id),
        media_id=None,
        media_uuid=None,
        url="https://example.com/post-1",
        title="Post 1",
        summary="Summary 1",
        published_at="2026-01-01T00:00:00Z",
        tags=None,
        status="ingested",
    )

    app = FastAPI()
    app.include_router(watchlists_ep.router)
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=7, username="tester")
    app.dependency_overrides[get_watchlists_db_for_user] = lambda: wl_db
    app.dependency_overrides[get_collections_db_for_user] = lambda: col_db
    app.dependency_overrides[get_media_db_for_user] = lambda: SimpleNamespace()
    return app, wl_db, col_db, int(run.id), [wl_backend, col_backend]


def test_create_output_returns_409_when_version_range_exhausted(tmp_path: Path) -> None:
    app, _wl_db, col_db, run_id, backends = _build_client(tmp_path)
    try:
        col_db.backend.execute(
            "INSERT INTO outputs (user_id, run_id, title, type, format, storage_path, created_at, metadata_json, deleted) "
            "VALUES (?, ?, 'last', 'briefing', 'md', 'last.md', '2026-01-01', '{\"version\":\"9223372036854775807\"}', 0)",
            ("7", run_id),
        )
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post("/watchlists/outputs", json={"run_id": run_id})
        assert resp.status_code == 409
        assert resp.json()["detail"] == "output_version_exhausted"
    finally:
        reset_managed_sqlite_backends(backends=backends)


@pytest.mark.parametrize(
    "error_message",
    ["rls policy denied insert", "connection pool exhausted"],
)
def test_create_output_returns_structured_500_on_version_allocation_db_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_message: str,
) -> None:
    app, _wl_db, col_db, run_id, backends = _build_client(tmp_path)
    try:
        def _boom(_run_id: int) -> int:
            raise DatabaseError(error_message)

        monkeypatch.setattr(col_db, "allocate_watchlist_output_version", _boom)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post("/watchlists/outputs", json={"run_id": run_id})
        assert resp.status_code == 500
        assert resp.json()["detail"] == "db_version_allocation_failed"
    finally:
        reset_managed_sqlite_backends(backends=backends)
