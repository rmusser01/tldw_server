from __future__ import annotations

from datetime import datetime, timedelta, timezone
from importlib import import_module

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.unit


@pytest.fixture()
def client_with_user(monkeypatch, tmp_path):
    async def override_user():
        return User(id=777, username="watchlist-api", email=None, is_active=True)

    base_dir = tmp_path / "watchlist_items_delete_api_user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    monkeypatch.setenv("TEST_MODE", "1")

    mod = import_module("tldw_Server_API.app.main")
    app = mod.app
    app.dependency_overrides[get_request_user] = override_user
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def _create_watchlist(client: TestClient, *, name: str, domain: str = "news") -> dict:
    response = client.post(
        "/api/v1/watchlists",
        json={
            "name": name,
            "description": f"{name} description",
            "objective": f"Track {name}",
            "domain": domain,
            "priority": "high",
            "tags": [name.lower().replace(" ", "-")],
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def _create_source(
    client: TestClient,
    *,
    label: str,
    watchlist_id: int,
    active: bool = True,
) -> dict:
    response = client.post(
        "/api/v1/watchlists/sources",
        json={
            "name": f"{label} Feed",
            "url": f"https://example.com/{label}/rss.xml",
            "source_type": "rss",
            "active": active,
            "watchlist_id": watchlist_id,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _create_job(client: TestClient, *, label: str, source_id: int, watchlist_id: int) -> dict:
    response = client.post(
        "/api/v1/watchlists/jobs",
        json={
            "name": f"{label} Monitor",
            "description": f"{label} monitor",
            "scope": {"sources": [source_id]},
            "active": True,
            "watchlist_id": watchlist_id,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _record_item(
    db: WatchlistsDatabase,
    *,
    run_id: int,
    job_id: int,
    source_id: int,
    url: str,
    title: str,
    status: str = "ingested",
    published_at: str | None = None,
    queued_for_briefing: bool = False,
):
    item = db.record_scraped_item(
        run_id=run_id,
        job_id=job_id,
        source_id=source_id,
        media_id=None,
        media_uuid=None,
        url=url,
        title=title,
        summary=f"{title} summary",
        content=f"{title} content",
        published_at=published_at,
        tags=["news"],
        status=status,
    )
    if queued_for_briefing:
        item = db.update_item_flags(int(item.id), queued_for_briefing=True)
    return item


def test_delete_single_item_preserves_seen_and_restores(client_with_user):
    client = client_with_user
    wl = _create_watchlist(client, name="Single Delete")
    wl_id = int(wl["id"])
    source = _create_source(client, label="single-del", watchlist_id=wl_id)
    job = _create_job(client, label="single-del", source_id=int(source["id"]), watchlist_id=wl_id)

    db = WatchlistsDatabase.for_user(777)
    run = db.create_run(int(job["id"]), status="finished")
    item_url = "https://example.com/single-del/story-1"
    db.mark_seen_item(int(source["id"]), item_url)
    item = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(source["id"]),
        url=item_url,
        title="Story 1",
    )
    item_id = int(item.id)

    deleted = client.delete(f"/api/v1/watchlists/items/{item_id}")
    assert deleted.status_code == 200, deleted.text
    body = deleted.json()
    assert body["success"] is True
    assert body["item_id"] == item_id
    assert body["deleted_ids"] == [item_id]
    assert body["deleted_count"] == 1
    assert body["restore_window_seconds"] >= 1
    assert body["restore_expires_at"]
    assert db.has_seen_item(int(source["id"]), item_url) is True

    second_delete = client.delete(f"/api/v1/watchlists/items/{item_id}")
    assert second_delete.status_code == 404
    assert second_delete.json()["detail"] == "item_not_found"

    missing = client.get(f"/api/v1/watchlists/items/{item_id}")
    assert missing.status_code == 404

    restored = client.post("/api/v1/watchlists/items/restore", json={"item_ids": [item_id]})
    assert restored.status_code == 200, restored.text
    assert restored.json() == {
        "restored_count": 1,
        "restored_ids": [item_id],
        "expired_ids": [],
    }

    fetched = client.get(f"/api/v1/watchlists/items/{item_id}")
    assert fetched.status_code == 200, fetched.text
    assert fetched.json()["id"] == item_id


def test_restore_items_returns_410_for_expired_and_404_for_missing(client_with_user):
    client = client_with_user
    wl = _create_watchlist(client, name="Restore Expiry")
    wl_id = int(wl["id"])
    source = _create_source(client, label="restore-exp", watchlist_id=wl_id)
    job = _create_job(client, label="restore-exp", source_id=int(source["id"]), watchlist_id=wl_id)

    db = WatchlistsDatabase.for_user(777)
    run = db.create_run(int(job["id"]), status="finished")
    item = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(source["id"]),
        url="https://example.com/restore-exp/story-1",
        title="Expired Story",
    )
    item_id = int(item.id)

    deleted = client.delete(f"/api/v1/watchlists/items/{item_id}")
    assert deleted.status_code == 200, deleted.text

    past_iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    db.backend.execute(
        "UPDATE scraped_items SET restore_expires_at = ? WHERE id = ?",
        (past_iso, item_id),
    )

    expired_resp = client.post("/api/v1/watchlists/items/restore", json={"item_ids": [item_id]})
    assert expired_resp.status_code == 410, expired_resp.text
    assert expired_resp.json()["detail"] == "item_restore_expired"

    unknown_resp = client.post("/api/v1/watchlists/items/restore", json={"item_ids": [99999999]})
    assert unknown_resp.status_code == 404, unknown_resp.text
    assert unknown_resp.json()["detail"] == "item_not_found"


def test_batch_delete_dry_run_and_execute_with_scope_filters(client_with_user):
    client = client_with_user
    wl = _create_watchlist(client, name="Batch Delete")
    wl_id = int(wl["id"])
    source = _create_source(client, label="batch-del", watchlist_id=wl_id)
    job = _create_job(client, label="batch-del", source_id=int(source["id"]), watchlist_id=wl_id)

    db = WatchlistsDatabase.for_user(777)
    run = db.create_run(int(job["id"]), status="finished")
    now = datetime.now(timezone.utc)
    old_pub = (now - timedelta(days=45)).isoformat()
    fresh_pub = (now - timedelta(days=2)).isoformat()

    old_ingested = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(source["id"]),
        url="https://example.com/batch-del/old-ingested",
        title="Old ingested",
        status="ingested",
        published_at=old_pub,
    )
    old_noise = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(source["id"]),
        url="https://example.com/batch-del/old-noise",
        title="Old noise",
        status="filtered",
        published_at=old_pub,
    )
    fresh_ingested = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(source["id"]),
        url="https://example.com/batch-del/fresh-ingested",
        title="Fresh ingested",
        status="ingested",
        published_at=fresh_pub,
    )
    old_queued = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(source["id"]),
        url="https://example.com/batch-del/old-queued",
        title="Old queued",
        status="ingested",
        published_at=old_pub,
        queued_for_briefing=True,
    )

    invalid_neither = client.post(
        "/api/v1/watchlists/items/batch-delete",
        json={"watchlist_id": wl_id},
    )
    assert invalid_neither.status_code == 422

    invalid_both = client.post(
        "/api/v1/watchlists/items/batch-delete",
        json={
            "watchlist_id": wl_id,
            "item_ids": [int(old_ingested.id)],
            "scope": {"older_than_days": 30},
        },
    )
    assert invalid_both.status_code == 422

    invalid_empty_ids_with_scope = client.post(
        "/api/v1/watchlists/items/batch-delete",
        json={
            "watchlist_id": wl_id,
            "item_ids": [],
            "scope": {"older_than_days": 30},
        },
    )
    assert invalid_empty_ids_with_scope.status_code == 422

    invalid_empty_ids = client.post(
        "/api/v1/watchlists/items/batch-delete",
        json={
            "watchlist_id": wl_id,
            "item_ids": [],
        },
    )
    assert invalid_empty_ids.status_code == 422

    missing_wl = client.post(
        "/api/v1/watchlists/items/batch-delete",
        json={"watchlist_id": 999999, "scope": {"older_than_days": 30}},
    )
    assert missing_wl.status_code == 404
    assert missing_wl.json()["detail"] == "watchlist_not_found"

    payload = {
        "watchlist_id": wl_id,
        "scope": {"older_than_days": 30, "include_noise": False},
        "exclude_queued": True,
        "dry_run": True,
    }
    dry_resp = client.post("/api/v1/watchlists/items/batch-delete", json=payload)
    assert dry_resp.status_code == 200, dry_resp.text
    assert dry_resp.json() == {
        "dry_run": True,
        "matched": 2,
        "deletable": 1,
        "deleted_count": 0,
        "skipped_queued_count": 1,
        "deleted_ids": [],
        "capped": False,
        "limit": 5000,
        "restore_window_seconds": None,
        "restore_expires_at": None,
    }
    assert client.get(f"/api/v1/watchlists/items/{old_ingested.id}").status_code == 200

    exec_resp = client.post(
        "/api/v1/watchlists/items/batch-delete",
        json={**payload, "dry_run": False},
    )
    assert exec_resp.status_code == 200, exec_resp.text
    exec_body = exec_resp.json()
    assert exec_body["dry_run"] is False
    assert exec_body["matched"] == 2
    assert exec_body["deletable"] == 1
    assert exec_body["deleted_count"] == 1
    assert exec_body["skipped_queued_count"] == 1
    assert exec_body["deleted_ids"] == [int(old_ingested.id)]
    assert exec_body["capped"] is False
    assert exec_body["limit"] == 5000
    assert exec_body["restore_window_seconds"] >= 1
    assert exec_body["restore_expires_at"]

    assert client.get(f"/api/v1/watchlists/items/{old_ingested.id}").status_code == 404
    assert client.get(f"/api/v1/watchlists/items/{old_noise.id}").status_code == 200
    assert client.get(f"/api/v1/watchlists/items/{fresh_ingested.id}").status_code == 200
    assert client.get(f"/api/v1/watchlists/items/{old_queued.id}").status_code == 200


def test_batch_update_accepts_older_than_days_and_include_noise_false(client_with_user):
    client = client_with_user
    wl = _create_watchlist(client, name="Batch Update Scope")
    wl_id = int(wl["id"])
    source = _create_source(client, label="batch-upd", watchlist_id=wl_id)
    job = _create_job(client, label="batch-upd", source_id=int(source["id"]), watchlist_id=wl_id)

    db = WatchlistsDatabase.for_user(777)
    run = db.create_run(int(job["id"]), status="finished")
    now = datetime.now(timezone.utc)
    old_pub = (now - timedelta(days=40)).isoformat()
    fresh_pub = (now - timedelta(days=2)).isoformat()

    old_ingested = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(source["id"]),
        url="https://example.com/batch-upd/old-ingested",
        title="Old ingested",
        status="ingested",
        published_at=old_pub,
    )
    old_noise = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(source["id"]),
        url="https://example.com/batch-upd/old-noise",
        title="Old noise",
        status="filtered",
        published_at=old_pub,
    )
    fresh_ingested = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(source["id"]),
        url="https://example.com/batch-upd/fresh-ingested",
        title="Fresh ingested",
        status="ingested",
        published_at=fresh_pub,
    )

    resp = client.post(
        "/api/v1/watchlists/items/batch-update",
        json={
            "watchlist_id": wl_id,
            "scope": {"older_than_days": 30, "include_noise": False},
            "reviewed": True,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["matched"] == 1
    assert body["changed"] == 1
    assert body["changed_ids"] == [int(old_ingested.id)]
    assert bool(db.get_item(int(old_ingested.id)).reviewed) is True
    assert bool(db.get_item(int(old_noise.id)).reviewed) is False
    assert bool(db.get_item(int(fresh_ingested.id)).reviewed) is False


def test_check_now_all_watchlist_sources_and_excludes_system_refresh_job(client_with_user, monkeypatch):
    client = client_with_user
    captured_overrides: list[list[int]] = []

    async def fake_run_watchlist_job(_user_id, _job_id, **kwargs):
        captured_overrides.append(list(kwargs.get("source_ids_override") or []))
        return {"run_id": 42, "items_ingested": 3}

    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.pipeline.run_watchlist_job", fake_run_watchlist_job)

    wl = _create_watchlist(client, name="Check All")
    wl_id = int(wl["id"])
    src_active_1 = _create_source(client, label="active-1", watchlist_id=wl_id, active=True)
    src_active_2 = _create_source(client, label="active-2", watchlist_id=wl_id, active=True)
    _create_source(client, label="inactive-1", watchlist_id=wl_id, active=False)
    _create_job(client, label="user-monitor", source_id=int(src_active_1["id"]), watchlist_id=wl_id)

    missing_wl_resp = client.post(
        "/api/v1/watchlists/sources/check-now",
        json={"all_watchlist_sources": True},
    )
    assert missing_wl_resp.status_code == 422

    empty_req_resp = client.post("/api/v1/watchlists/sources/check-now", json={})
    assert empty_req_resp.status_code == 422

    unknown_wl_resp = client.post(
        "/api/v1/watchlists/sources/check-now",
        json={"all_watchlist_sources": True, "watchlist_id": 999999},
    )
    assert unknown_wl_resp.status_code == 404

    resp = client.post(
        "/api/v1/watchlists/sources/check-now",
        json={"all_watchlist_sources": True, "watchlist_id": wl_id},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total"] == 2
    assert body["success"] == 2
    assert body["failed"] == 0
    assert body["ingested"] == 3
    assert body["truncated"] is False
    assert set(captured_overrides[0]) == {int(src_active_1["id"]), int(src_active_2["id"])}

    # Internal "[System] Manual Source Refresh (...)" job must be excluded from user monitor counts and listings.
    db = WatchlistsDatabase.for_user(777)
    overview = db.get_overview_summary(watchlist_id=wl_id)
    assert overview["jobs"]["total"] == 1
    summaries = db.get_watchlist_summaries([wl_id])
    assert summaries[wl_id]["monitors"] == 1
    jobs_resp = client.get("/api/v1/watchlists/jobs", params={"watchlist_id": wl_id})
    assert jobs_resp.status_code == 200, jobs_resp.text
    jobs_body = jobs_resp.json()
    assert jobs_body["total"] == 1
    assert [job["name"] for job in jobs_body["items"]] == ["user-monitor Monitor"]

    # Watchlist with 0 active feeds returns cleanly without triggering a run.
    empty_wl = _create_watchlist(client, name="Empty Check All")
    empty_wl_id = int(empty_wl["id"])
    _create_source(client, label="only-inactive", watchlist_id=empty_wl_id, active=False)
    empty_resp = client.post(
        "/api/v1/watchlists/sources/check-now",
        json={"all_watchlist_sources": True, "watchlist_id": empty_wl_id},
    )
    assert empty_resp.status_code == 200, empty_resp.text
    assert empty_resp.json() == {
        "items": [],
        "total": 0,
        "success": 0,
        "failed": 0,
        "ingested": 0,
        "truncated": False,
    }
    assert len(captured_overrides) == 1


def test_check_now_all_watchlist_sources_filters_inactive_and_truncates_at_200(client_with_user, monkeypatch):
    client = client_with_user
    captured_overrides: list[list[int]] = []

    async def fake_run_watchlist_job(_user_id, _job_id, **kwargs):
        captured_overrides.append(list(kwargs.get("source_ids_override") or []))
        return {"run_id": 99, "items_ingested": 5}

    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.pipeline.run_watchlist_job", fake_run_watchlist_job)

    wl = _create_watchlist(client, name="Truncate Check All")
    wl_id = int(wl["id"])
    db = WatchlistsDatabase.for_user(777)

    for idx in range(201):
        db.create_source(
            name=f"Active {idx}",
            url=f"https://example.com/trunc/active-{idx}.xml",
            source_type="rss",
            active=True,
            tags=[],
            watchlist_id=wl_id,
        )
    # Create newer inactive feeds; SQL-side s.active = 1 filter must prevent them from crowding out active feeds.
    for idx in range(5):
        db.create_source(
            name=f"Inactive {idx}",
            url=f"https://example.com/trunc/inactive-{idx}.xml",
            source_type="rss",
            active=False,
            tags=[],
            watchlist_id=wl_id,
        )

    assert len(db.list_active_watchlist_source_ids(wl_id, limit=201)) == 201

    resp = client.post(
        "/api/v1/watchlists/sources/check-now",
        json={"all_watchlist_sources": True, "watchlist_id": wl_id},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total"] == 200
    assert body["success"] == 200
    assert body["failed"] == 0
    assert body["ingested"] == 5
    assert body["truncated"] is True
    assert len(captured_overrides[0]) == 200
