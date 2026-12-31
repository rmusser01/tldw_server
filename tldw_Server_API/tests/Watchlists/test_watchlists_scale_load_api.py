from __future__ import annotations

import csv
import io
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.tests.Watchlists.test_folder_api import clients as clients
from tldw_Server_API.tests.Watchlists.test_folder_api import db as db
from tldw_Server_API.tests.Watchlists.test_reader_delivery import _store

pytestmark = [pytest.mark.integration, pytest.mark.performance, pytest.mark.load]


@pytest.fixture()
def client_admin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[TestClient, WatchlistsDatabase]]:
    """Run the authenticated scale tests in a fresh content database per test."""
    user_id = 9302

    async def override_user() -> User:
        return User(
            id=user_id,
            username="watch-admin",
            email=None,
            role="user",
            roles=["admin"],
            permissions=["system.configure"],
            is_admin=False,
            is_active=True,
        )

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))

    def reject_configured(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Scale fixtures cannot use configured content storage")

    monkeypatch.setattr(WatchlistsDatabase, "_resolve_backend", reject_configured)
    storage = WatchlistsDatabase(user_id, backend=_store(tmp_path / "runs.db"))
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("WATCHLISTS_RUNS_REQUIRE_ADMIN", "1")

    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.endpoints import watchlists
    from tldw_Server_API.app.core.config import API_V1_PREFIX

    app = FastAPI()
    app.include_router(watchlists.router, prefix=f"{API_V1_PREFIX}")
    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[watchlists.get_watchlists_db_for_user] = lambda: storage
    # Match mandatory production OpenAPI startup before timing admitted requests.
    app.openapi()
    with TestClient(app) as client:
        yield client, storage
    app.dependency_overrides.clear()


def _seed_scale_dataset(db: WatchlistsDatabase) -> dict[str, object]:
    """Seed only the exact disposable store served by the API fixture."""
    db.ensure_schema()

    source_count = 300
    source_ids: list[int] = []
    for idx in range(source_count):
        row = db.create_source(
            name=f"ScaleSource{idx}",
            url=f"https://example.com/scale-source-{idx}.xml",
            source_type="rss",
            active=True,
            settings_json=None,
            tags=[],
            group_ids=[],
        )
        source_ids.append(int(row.id))

    job_count = 120
    runs_per_job = 25
    job_ids: list[int] = []
    run_ids: list[int] = []
    for job_idx in range(job_count):
        scope = {"sources": [source_ids[job_idx % source_count]]}
        job = db.create_job(
            name=f"ScaleJob{job_idx}",
            description="scale-load",
            scope_json=json.dumps(scope),
            schedule_expr=None,
            schedule_timezone="UTC",
            active=True,
            max_concurrency=1,
            per_host_delay_ms=50,
            retry_policy_json=json.dumps({}),
            output_prefs_json=json.dumps({}),
            job_filters_json=None,
        )
        job_ids.append(int(job.id))

        for run_idx in range(runs_per_job):
            run = db.create_run(job.id, status="finished")
            stats = {
                "items_found": 8 + (run_idx % 7),
                "items_ingested": 4 + (run_idx % 3),
                "filters_actions": {"include": 3, "exclude": 1, "flag": 1},
                "filter_tallies": {
                    "kw:alpha": 2 + (run_idx % 2),
                    "regex:global": 1,
                    f"kw:job_{job_idx % 10}": 1,
                },
            }
            db.update_run(
                run.id,
                status="finished",
                stats_json=json.dumps(stats),
                error_msg=None,
            )
            run_ids.append(int(run.id))

    return {
        "source_count": source_count,
        "job_count": job_count,
        "run_count": int(job_count * runs_per_job),
        "job_ids": job_ids,
        "run_ids": run_ids,
    }


def test_watchlists_runs_scale_endpoints_within_budget(client_admin: tuple[TestClient, WatchlistsDatabase]) -> None:
    client, storage = client_admin
    dataset = _seed_scale_dataset(storage)
    run_count = int(dataset["run_count"])  # type: ignore[arg-type]
    first_job_id = int(dataset["job_ids"][0])  # type: ignore[index]
    first_run_id = int(dataset["run_ids"][0])  # type: ignore[index]

    # Runs global listing latency budget
    t0 = time.perf_counter()
    r = client.get("/api/v1/watchlists/runs", params={"page": 1, "size": 200})
    runs_elapsed = time.perf_counter() - t0
    assert r.status_code == 200, r.text
    payload = r.json()
    assert int(payload["total"]) >= run_count
    assert len(payload["items"]) <= 200
    assert runs_elapsed < 0.70

    # Runs by job listing latency budget
    t0 = time.perf_counter()
    r = client.get(f"/api/v1/watchlists/jobs/{first_job_id}/runs", params={"page": 1, "size": 200})
    job_runs_elapsed = time.perf_counter() - t0
    assert r.status_code == 200, r.text
    payload = r.json()
    assert int(payload["total"]) == 25
    assert len(payload["items"]) <= 200
    assert job_runs_elapsed < 0.55

    # Global CSV export latency budget
    t0 = time.perf_counter()
    r = client.get("/api/v1/watchlists/runs/export.csv", params={"scope": "global", "page": 1, "size": 1000})
    csv_elapsed = time.perf_counter() - t0
    assert r.status_code == 200, r.text
    rows = list(csv.reader(io.StringIO(r.text)))
    assert rows[0][:3] == ["id", "job_id", "status"]
    assert len(rows) > 1
    assert csv_elapsed < 1.8

    # Aggregate tallies export latency budget
    t0 = time.perf_counter()
    r = client.get(
        "/api/v1/watchlists/runs/export.csv",
        params={"scope": "global", "include_tallies": True, "tallies_mode": "aggregate"},
    )
    agg_elapsed = time.perf_counter() - t0
    assert r.status_code == 200, r.text
    rows = list(csv.reader(io.StringIO(r.text)))
    assert rows[0] == ["filter_key", "count"]
    assert any(row and row[0] == "kw:alpha" for row in rows[1:])
    assert agg_elapsed < 4.5

    # Run details latency budget
    t0 = time.perf_counter()
    r = client.get(
        f"/api/v1/watchlists/runs/{first_run_id}/details",
        params={"include_tallies": True, "filtered_sample_max": 50},
    )
    details_elapsed = time.perf_counter() - t0
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["id"] == first_run_id
    assert isinstance(body.get("stats"), dict)
    assert isinstance(body.get("filter_tallies"), dict)
    assert details_elapsed < 0.65

    # Throughput sanity for repeated runs-list requests
    loops = 10
    t0 = time.perf_counter()
    for _ in range(loops):
        rr = client.get("/api/v1/watchlists/runs", params={"page": 1, "size": 200})
        assert rr.status_code == 200
    throughput = loops / max(time.perf_counter() - t0, 1e-6)
    assert throughput >= 20.0


@pytest.mark.parametrize("n", [16, 400])
def test_smart_folder_page_budget_at_http_boundary(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient], monkeypatch: pytest.MonkeyPatch, n: int
) -> None:
    """Verify constant query count through authenticated HTTP handlers, including cursor revalidation."""
    from tldw_Server_API.app.api.v1.schemas.smart_folders import Scope
    from tldw_Server_API.app.core.Watchlists import folder_embeddings, folder_scan
    from tldw_Server_API.app.core.Watchlists.folders import FolderService
    from tldw_Server_API.tests.DB_Management._folder_rehearsal import populate
    from tldw_Server_API.tests.Watchlists.test_folder_api import FOLDERS
    from tldw_Server_API.tests.Watchlists.test_folder_grants import _claim
    from tldw_Server_API.tests.Watchlists.test_folder_scope import _draft
    from tldw_Server_API.tests.Watchlists.test_reader_identity import _source

    populate(db, [_source(db, "first"), _source(db, "second")], n)
    folder = FolderService(db).save(_draft(Scope(mode="all")), None)
    claim = _claim(db)
    page = claim.batch()
    while page.next_cursor:
        page = claim.batch()
    assert claim.publish()
    execute = db.backend.execute
    reads = []

    def count(query: str, params: Any = None, connection: Any = None) -> Any:
        if query.lstrip().upper().startswith(("SELECT", "WITH")):
            reads.append(query)
        return execute(query, params, connection=connection)

    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Reader opened the evaluator or provider")

    monkeypatch.setattr(db.backend, "execute", count)
    monkeypatch.setattr(folder_scan, "evaluate", unexpected)
    monkeypatch.setattr(folder_embeddings.FolderEmbeddings, "embed", unexpected)
    http, other = clients
    path = f"{FOLDERS}/{folder.uid}/items"
    assert other.get(path).status_code == 404
    params: dict[str, Any] = {"limit": 4}
    for _ in range(2):
        reads.clear()
        response = http.get(path, params=params)
        assert response.status_code == 200 and len(response.json()["groups"]) == 4
        assert len(reads) <= 8, [query[:60] for query in reads]
        params["cursor"] = response.json()["next_cursor"]
    reads.clear()
    assert http.get(FOLDERS).json()["folders"][0]["unread"] == n // 2
    assert len(reads) <= 4
