import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from importlib import import_module

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import AudioBriefingTriggerResult


pytestmark = pytest.mark.unit


@pytest.fixture()
def client_with_user(monkeypatch, tmp_path):
    async def override_user():
        return User(id=555, username="wluser", email=None, is_active=True)

    # Route user DB base dir into an isolated temp directory per test.
    base_dir = tmp_path / "test_user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    # Keep this suite focused on watchlists API behavior; seeding behavior is covered separately.
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")

    mod = import_module("tldw_Server_API.app.main")
    app = getattr(mod, "app")
    app.dependency_overrides[get_request_user] = override_user
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


@pytest.fixture()
def client_with_mutable_user(monkeypatch, tmp_path):
    user_state: dict[str, int] = {"id": 555}

    async def override_user():
        current_id = int(user_state["id"])
        return User(id=current_id, username=f"wluser{current_id}", email=None, is_active=True)

    base_dir = tmp_path / "test_user_dbs_mutable"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")

    mod = import_module("tldw_Server_API.app.main")
    app = getattr(mod, "app")
    app.dependency_overrides[get_request_user] = override_user
    with TestClient(app) as client:
        yield client, user_state
    app.dependency_overrides.clear()


def test_sources_crud_and_tags(client_with_user):

    c = client_with_user

    # Create groups for source membership updates
    r = c.post("/api/v1/watchlists/groups", json={"name": "Group A", "description": "A"})
    assert r.status_code == 200, r.text
    group_a = r.json()
    r = c.post("/api/v1/watchlists/groups", json={"name": "Group B", "description": "B"})
    assert r.status_code == 200, r.text
    group_b = r.json()

    # Create source with tags
    body = {
        "name": "Example RSS",
        "url": "https://example.com/feed.xml",
        "source_type": "rss",
        "tags": ["News", "Tech"],
        "settings": {"top_n": 10},
        "group_ids": [group_a["id"]],
    }
    r = c.post("/api/v1/watchlists/sources", json=body)
    assert r.status_code == 200, r.text
    src = r.json()
    sid = src["id"]
    assert set(src.get("tags", [])) == {"News", "Tech"}  # first-seen display casing

    # List sources filtered by tag
    r = c.get("/api/v1/watchlists/sources", params={"tags": ["tech"]})
    assert r.status_code == 200
    data = r.json()
    assert data["total"] >= 1
    assert data["pagination"]["total"] >= 1
    assert data["pagination"]["limit"] == 50
    assert data["pagination"]["offset"] == 0
    assert data["pagination"]["has_more"] is False
    assert data["has_more"] is False
    assert data["next_offset"] is None
    assert any(it["id"] == sid for it in data["items"])

    # Get source
    r = c.get(f"/api/v1/watchlists/sources/{sid}")
    assert r.status_code == 200

    # Update source: replace tags
    r = c.patch(f"/api/v1/watchlists/sources/{sid}", json={"tags": ["updates", "tech"]})
    assert r.status_code == 200
    up = r.json()
    assert set(up.get("tags", [])) == {"updates", "Tech"}  # "tech" reuses the stored "Tech"

    # Update source: replace group membership
    r = c.patch(f"/api/v1/watchlists/sources/{sid}", json={"group_ids": [group_b["id"]]})
    assert r.status_code == 200
    db = WatchlistsDatabase.for_user(555)
    in_group_b = db.list_sources_by_group_ids([int(group_b["id"])])
    assert any(src.id == sid for src in in_group_b)
    in_group_a = db.list_sources_by_group_ids([int(group_a["id"])])
    assert not any(src.id == sid for src in in_group_a)

    # Tags list
    r = c.get("/api/v1/watchlists/tags")
    assert r.status_code == 200
    tags_payload = r.json()
    tags = tags_payload.get("items", [])
    pagination = tags_payload["pagination"]
    assert pagination["total"] >= 2
    assert pagination["limit"] == 50
    assert pagination["offset"] == 0
    assert tags_payload["has_more"] == pagination["has_more"]
    assert tags_payload["next_offset"] == pagination["next_offset"]
    names = {t["name"] for t in tags}
    assert {"News", "Tech", "updates"}.issubset(names)

    # Delete source
    r = c.delete(f"/api/v1/watchlists/sources/{sid}")
    assert r.status_code == 200
    delete_payload = r.json()
    assert delete_payload["success"] is True
    assert int(delete_payload["source_id"]) == sid
    assert int(delete_payload["restore_window_seconds"]) >= 1
    assert delete_payload.get("restore_expires_at")

    r = c.get(f"/api/v1/watchlists/sources/{sid}")
    assert r.status_code == 404

    # Restore source
    r = c.post(f"/api/v1/watchlists/sources/{sid}/restore")
    assert r.status_code == 200, r.text
    restored = r.json()
    assert int(restored["id"]) == sid
    assert set(restored.get("tags", [])) == {"updates", "Tech"}
    assert restored.get("group_ids") == [group_b["id"]]


def test_sources_test_endpoint(client_with_user, monkeypatch):

    monkeypatch.setenv("TEST_MODE", "1")
    c = client_with_user
    r = c.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Example Site",
            "url": "https://example.com/",
            "source_type": "site",
            "settings": {
                "scrape_rules": {
                    "list_url": "https://example.com/",
                    "limit": 3,
                }
            },
        },
    )
    assert r.status_code == 200, r.text
    sid = r.json()["id"]

    r = c.post(f"/api/v1/watchlists/sources/{sid}/test", params={"limit": 2})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["total"] >= 1
    assert data["ingestable"] == data["total"]
    assert data["filtered"] == 0
    assert all(it["source_id"] == sid for it in data["items"])


def test_sources_test_draft_endpoint_create_mode(client_with_user, monkeypatch):
    monkeypatch.setenv("TEST_MODE", "1")
    c = client_with_user

    r = c.post(
        "/api/v1/watchlists/sources/test",
        params={"limit": 3},
        json={
            "url": "https://example.com/draft-source",
            "source_type": "site",
        },
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["total"] >= 1
    assert data["ingestable"] == data["total"]
    assert data["filtered"] == 0
    assert all(int(it["source_id"]) == 0 for it in data["items"])
    assert all(str(it["source_type"]) == "site" for it in data["items"])


def test_sources_test_draft_endpoint_forum_disabled(client_with_user, monkeypatch):
    monkeypatch.delenv("WATCHLIST_FORUMS_ENABLED", raising=False)
    c = client_with_user

    r = c.post(
        "/api/v1/watchlists/sources/test",
        json={
            "url": "https://forum.example.com/thread/1",
            "source_type": "forum",
        },
    )
    assert r.status_code == 400, r.text
    assert "forum_sources_disabled" in r.text


def test_sources_check_now_endpoint_triggers_runs_and_items(client_with_user, monkeypatch):
    monkeypatch.setenv("TEST_MODE", "1")
    c = client_with_user
    source_resp = c.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Check RSS",
            "url": "https://example.com/check-rss.xml",
            "source_type": "rss",
        },
    )
    assert source_resp.status_code == 200, source_resp.text
    source_id = int(source_resp.json()["id"])

    check_resp = c.post(
        "/api/v1/watchlists/sources/check-now",
        json={"source_ids": [source_id, source_id]},
    )
    assert check_resp.status_code == 200, check_resp.text
    payload = check_resp.json()
    assert payload["total"] == 1
    assert payload["success"] == 1
    assert payload["failed"] == 0
    assert payload["items"][0]["source_id"] == source_id
    assert payload["items"][0]["status"] == "ok"
    assert payload["items"][0].get("last_scraped_at")
    run_id = payload["items"][0].get("run_id")
    assert isinstance(run_id, int) and run_id > 0

    runs_resp = c.get("/api/v1/watchlists/runs", params={"page": 1, "size": 20})
    assert runs_resp.status_code == 200, runs_resp.text
    runs_payload = runs_resp.json()
    assert runs_payload["pagination"]["total"] >= 1
    assert runs_payload["pagination"]["limit"] == 20
    assert runs_payload["pagination"]["offset"] == 0
    assert runs_payload["has_more"] == runs_payload["pagination"]["has_more"]
    assert runs_payload["next_offset"] == runs_payload["pagination"]["next_offset"]
    run_ids = [int(run["id"]) for run in runs_payload.get("items", [])]
    assert run_id in run_ids

    items_resp = c.get("/api/v1/watchlists/items", params={"source_id": source_id, "page": 1, "size": 20})
    assert items_resp.status_code == 200, items_resp.text
    items_payload = items_resp.json()
    assert int(items_payload.get("total", 0)) >= 1
    assert items_payload["has_more"] == items_payload["pagination"]["has_more"]
    assert items_payload["next_offset"] == items_payload["pagination"]["next_offset"]
    assert any(int(item.get("source_id", -1)) == source_id for item in items_payload.get("items", []))


def test_sources_check_now_reports_run_errors_and_missing_sources(client_with_user, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import watchlists as watchlists_endpoints

    async def _raise_run_error(*_args, **_kwargs):
        raise RuntimeError("run_failed")

    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.pipeline.run_watchlist_job", _raise_run_error)

    c = client_with_user
    src_resp = c.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Broken RSS",
            "url": "https://example.com/broken-rss.xml",
            "source_type": "rss",
        },
    )
    assert src_resp.status_code == 200, src_resp.text
    source_id = int(src_resp.json()["id"])

    check_resp = c.post(
        "/api/v1/watchlists/sources/check-now",
        json={"source_ids": [source_id, 999999]},
    )
    assert check_resp.status_code == 200, check_resp.text
    payload = check_resp.json()
    assert payload["total"] == 2
    assert payload["success"] == 0
    assert payload["failed"] == 2

    by_source = {int(item["source_id"]): item for item in payload["items"]}
    assert by_source[source_id]["status"] == "error"
    assert by_source[source_id]["detail"] == "run_trigger_failed"
    assert by_source[999999]["status"] == "not_found"


@pytest.mark.parametrize("source_status", ["error:403", "error:extraction", "partial:extraction", "error"])
def test_sources_check_now_preserves_source_failure_status(client_with_user, monkeypatch, source_status):
    from tldw_Server_API.app.api.v1.endpoints import watchlists as endpoints

    async def failed_run(user_id, _job_id, **kwargs):
        db = WatchlistsDatabase.for_user(user_id)
        for source_id in kwargs["source_ids_override"]:
            db.update_source_scrape_meta(source_id, status=source_status)
        return {"run_id": None, "status": "failed"}

    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.pipeline.run_watchlist_job", failed_run)
    response = client_with_user.post("/api/v1/watchlists/sources", json={
        "name": "Failed source", "url": "https://example.com/failure.xml", "source_type": "rss",
    })
    assert response.status_code == 200  # nosec B101 - Pytest source-failure regression assertion.
    checked = client_with_user.post("/api/v1/watchlists/sources/check-now", json={"source_ids": [response.json()["id"]]})
    assert checked.status_code == 200  # nosec B101 - Pytest source-failure regression assertion.
    payload = checked.json()
    assert payload["success"] == 0 and payload["failed"] == 1  # nosec B101 - Pytest source-failure regression assertion.
    assert payload["items"][0]["status"] == "error"  # nosec B101 - Pytest source-failure regression assertion.


def test_sources_check_now_respects_watchlist_id_scope(client_with_user):
    c = client_with_user
    wl1 = c.post("/api/v1/watchlists", json={"name": "Watchlist One", "domain": "general"})
    assert wl1.status_code == 201, wl1.text
    wl1_id = int(wl1.json()["id"])

    wl2 = c.post("/api/v1/watchlists", json={"name": "Watchlist Two", "domain": "cti_osint"})
    assert wl2.status_code == 201, wl2.text
    wl2_id = int(wl2.json()["id"])

    src2 = c.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Second Watchlist Feed",
            "url": "https://example.com/wl2-feed.xml",
            "source_type": "rss",
            "watchlist_id": wl2_id,
        },
    )
    assert src2.status_code == 200, src2.text
    src2_id = int(src2.json()["id"])

    checked = c.post(
        "/api/v1/watchlists/sources/check-now",
        json={"source_ids": [src2_id], "watchlist_id": wl2_id},
    )
    assert checked.status_code == 200, checked.text
    assert checked.json()["success"] == 1

    wl2_items = c.get("/api/v1/watchlists/items", params={"watchlist_id": wl2_id, "source_id": src2_id})
    assert wl2_items.status_code == 200, wl2_items.text
    assert wl2_items.json()["total"] >= 1
    assert any(int(item["source_id"]) == src2_id for item in wl2_items.json()["items"])

    wl1_items = c.get("/api/v1/watchlists/items", params={"watchlist_id": wl1_id, "source_id": src2_id})
    assert wl1_items.status_code == 200, wl1_items.text
    assert wl1_items.json()["total"] == 0


def test_source_group_validation_and_idempotent_create(client_with_user):

    c = client_with_user

    r = c.post("/api/v1/watchlists/groups", json={"name": "Group C", "description": "C"})
    assert r.status_code == 200, r.text
    group_c = r.json()
    r = c.post("/api/v1/watchlists/groups", json={"name": "Group D", "description": "D"})
    assert r.status_code == 200, r.text
    group_d = r.json()

    # Invalid group id on create should fail
    r = c.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Bad Group Source",
            "url": "https://example.com/invalid-group.xml",
            "source_type": "rss",
            "group_ids": [999999],
        },
    )
    assert r.status_code == 400
    assert "group_not_found" in r.text

    # Create source in Group C
    r = c.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Group Source",
            "url": "https://example.com/group-source.xml",
            "source_type": "rss",
            "group_ids": [group_c["id"]],
        },
    )
    assert r.status_code == 200, r.text
    sid = r.json()["id"]

    # Idempotent create should replace group membership when group_ids provided
    r = c.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Group Source",
            "url": "https://example.com/group-source.xml",
            "source_type": "rss",
            "group_ids": [group_d["id"]],
        },
    )
    assert r.status_code == 200, r.text

    db = WatchlistsDatabase.for_user(555)
    in_group_d = db.list_sources_by_group_ids([int(group_d["id"])])
    assert any(src.id == sid for src in in_group_d)
    in_group_c = db.list_sources_by_group_ids([int(group_c["id"])])
    assert not any(src.id == sid for src in in_group_c)

    # Invalid group id on update should fail
    r = c.patch(f"/api/v1/watchlists/sources/{sid}", json={"group_ids": [999998]})
    assert r.status_code == 400
    assert "group_not_found" in r.text


def test_source_restore_expired_window_returns_gone(client_with_user):
    c = client_with_user

    create_resp = c.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Expiring Source",
            "url": "https://example.com/expiring-source.xml",
            "source_type": "rss",
            "tags": ["expiring"],
            "group_ids": [],
        },
    )
    assert create_resp.status_code == 200, create_resp.text
    sid = int(create_resp.json()["id"])

    delete_resp = c.delete(f"/api/v1/watchlists/sources/{sid}")
    assert delete_resp.status_code == 200, delete_resp.text

    db = WatchlistsDatabase.for_user(555)
    db.backend.execute(
        "UPDATE deleted_sources SET expires_at = ? WHERE user_id = ? AND source_id = ?",
        ("2000-01-01T00:00:00+00:00", "555", sid),
    )

    restore_resp = c.post(f"/api/v1/watchlists/sources/{sid}/restore")
    assert restore_resp.status_code == 410, restore_resp.text
    assert restore_resp.json().get("detail") == "source_restore_expired"

    # Expired tombstones are purged on first restore attempt.
    restore_again_resp = c.post(f"/api/v1/watchlists/sources/{sid}/restore")
    assert restore_again_resp.status_code == 404, restore_again_resp.text


def test_restore_requires_original_user_context(client_with_mutable_user):
    c, user_state = client_with_mutable_user

    create_resp = c.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Scoped Source",
            "url": "https://example.com/scoped-source.xml",
            "source_type": "rss",
        },
    )
    assert create_resp.status_code == 200, create_resp.text
    sid = int(create_resp.json()["id"])

    delete_resp = c.delete(f"/api/v1/watchlists/sources/{sid}")
    assert delete_resp.status_code == 200, delete_resp.text

    user_state["id"] = 777
    unauthorized_restore = c.post(f"/api/v1/watchlists/sources/{sid}/restore")
    assert unauthorized_restore.status_code == 404, unauthorized_restore.text
    assert unauthorized_restore.json().get("detail") == "source_restore_not_found"

    user_state["id"] = 555
    authorized_restore = c.post(f"/api/v1/watchlists/sources/{sid}/restore")
    assert authorized_restore.status_code == 200, authorized_restore.text
    assert int(authorized_restore.json()["id"]) == sid


def test_job_delete_and_restore_fidelity(client_with_user):
    c = client_with_user

    source_resp = c.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Source For Job Restore",
            "url": "https://example.com/job-restore-source.xml",
            "source_type": "rss",
            "tags": ["restore-tag"],
        },
    )
    assert source_resp.status_code == 200, source_resp.text
    source_id = int(source_resp.json()["id"])

    group_resp = c.post(
        "/api/v1/watchlists/groups",
        json={"name": "Restore Group", "description": "for restore"},
    )
    assert group_resp.status_code == 200, group_resp.text
    group_id = int(group_resp.json()["id"])

    job_body = {
        "name": "Restore Fidelity Job",
        "description": "Ensure restored jobs preserve payload fields",
        "scope": {"sources": [source_id], "groups": [group_id], "tags": ["restore-tag"]},
        "schedule_expr": "*/15 * * * *",
        "timezone": "UTC",
        "active": False,
        "max_concurrency": 2,
        "per_host_delay_ms": 500,
        "retry_policy": {"retries": 3, "backoff_seconds": 10},
        "output_prefs": {"template_name": "daily-brief", "delivery_config": {"create_chatbook": True}},
        "job_filters": {"filters": [{"type": "keyword", "action": "include", "value": {"keywords": ["ai"]}}]},
    }
    create_job_resp = c.post("/api/v1/watchlists/jobs", json=job_body)
    assert create_job_resp.status_code == 200, create_job_resp.text
    created_job = create_job_resp.json()
    job_id = int(created_job["id"])

    delete_job_resp = c.delete(f"/api/v1/watchlists/jobs/{job_id}")
    assert delete_job_resp.status_code == 200, delete_job_resp.text
    delete_payload = delete_job_resp.json()
    assert delete_payload["success"] is True
    assert int(delete_payload["job_id"]) == job_id
    assert int(delete_payload["restore_window_seconds"]) >= 1
    assert delete_payload.get("restore_expires_at")

    get_deleted = c.get(f"/api/v1/watchlists/jobs/{job_id}")
    assert get_deleted.status_code == 404, get_deleted.text

    restore_job_resp = c.post(f"/api/v1/watchlists/jobs/{job_id}/restore")
    assert restore_job_resp.status_code == 200, restore_job_resp.text
    restored_job = restore_job_resp.json()

    assert int(restored_job["id"]) == job_id
    assert restored_job["name"] == job_body["name"]
    assert restored_job["description"] == job_body["description"]
    assert restored_job["scope"] == job_body["scope"]
    assert restored_job["schedule_expr"] == job_body["schedule_expr"]
    assert restored_job["timezone"] == job_body["timezone"]
    assert restored_job["active"] is job_body["active"]
    assert restored_job["max_concurrency"] == job_body["max_concurrency"]
    assert restored_job["per_host_delay_ms"] == job_body["per_host_delay_ms"]
    assert restored_job["retry_policy"] == job_body["retry_policy"]
    assert restored_job["output_prefs"] == created_job["output_prefs"]
    restored_contract = restored_job["output_prefs"]["briefing_pipeline"]
    assert restored_contract["text"]["template_name"] == "daily-brief"
    assert restored_contract["delivery"]["chatbook"]["enabled"] is True
    restored_filters = restored_job.get("job_filters") or {}
    assert restored_filters.get("require_include") is None
    assert isinstance(restored_filters.get("filters"), list) and len(restored_filters["filters"]) == 1
    assert restored_filters["filters"][0]["type"] == "keyword"
    assert restored_filters["filters"][0]["action"] == "include"
    assert restored_filters["filters"][0]["value"] == {"keywords": ["ai"]}


def test_bulk_sources_and_groups_and_jobs(client_with_user):

    c = client_with_user

    # Bulk create two sources
    payload = {
        "sources": [
            {"name": "Site A", "url": "https://a.example.com/", "source_type": "site", "tags": ["alpha"]},
            {"name": "RSS B", "url": "https://b.example.com/feed", "source_type": "rss", "tags": ["beta"]},
        ]
    }
    r = c.post("/api/v1/watchlists/sources/bulk", json=payload)
    assert r.status_code == 200, r.text
    lst = r.json()
    assert lst["total"] == 2

    # Groups
    r = c.post("/api/v1/watchlists/groups", json={"name": "Top", "description": "Root"})
    assert r.status_code == 200
    g = r.json()
    gid = g["id"]
    r = c.get("/api/v1/watchlists/groups")
    assert r.status_code == 200
    groups_payload = r.json()
    assert groups_payload["pagination"]["total"] >= 1
    assert groups_payload["pagination"]["limit"] == 50
    assert groups_payload["pagination"]["offset"] == 0
    assert groups_payload["has_more"] == groups_payload["pagination"]["has_more"]
    assert groups_payload["next_offset"] == groups_payload["pagination"]["next_offset"]
    assert any(x["id"] == gid for x in groups_payload.get("items", []))
    r = c.patch(f"/api/v1/watchlists/groups/{gid}", json={"description": "Updated"})
    assert r.status_code == 200
    assert r.json()["description"] == "Updated"

    # Jobs
    job_body = {
        "name": "Morning Brief",
        "scope": {"tags": ["alpha", "beta"]},
        "schedule_expr": "0 8 * * *",
        "timezone": "UTC",
        "active": True,
    }
    r = c.post("/api/v1/watchlists/jobs", json=job_body)
    assert r.status_code == 200, r.text
    job = r.json()
    jid = job["id"]
    r = c.get("/api/v1/watchlists/jobs")
    assert r.status_code == 200
    jobs_payload = r.json()
    assert jobs_payload["pagination"]["total"] >= 1
    assert jobs_payload["pagination"]["limit"] == 50
    assert jobs_payload["pagination"]["offset"] == 0
    assert jobs_payload["has_more"] == jobs_payload["pagination"]["has_more"]
    assert jobs_payload["next_offset"] == jobs_payload["pagination"]["next_offset"]
    assert any(x["id"] == jid for x in jobs_payload.get("items", []))
    r = c.get(f"/api/v1/watchlists/jobs/{jid}")
    assert r.status_code == 200
    # Update job
    r = c.patch(f"/api/v1/watchlists/jobs/{jid}", json={"active": False})
    assert r.status_code == 200
    assert r.json()["active"] is False

    # Trigger run (stub)
    r = c.post(f"/api/v1/watchlists/jobs/{jid}/run")
    assert r.status_code == 200
    run = r.json()
    rid = run["id"]
    r = c.get(f"/api/v1/watchlists/jobs/{jid}/runs")
    assert r.status_code == 200
    assert any(x["id"] == rid for x in r.json().get("items", []))
    r = c.get(f"/api/v1/watchlists/runs/{rid}")
    assert r.status_code == 200


def _assert_watchlists_validation_error(resp, *, rule: str, message_key: str) -> dict:
    assert resp.status_code == 422, resp.text
    payload = resp.json()
    detail = payload.get("detail")
    assert isinstance(detail, dict), payload
    assert detail.get("code") == "watchlists_validation_error"
    assert detail.get("rule") == rule
    assert detail.get("message_key") == message_key
    assert isinstance(detail.get("message"), str) and detail.get("message")
    assert isinstance(detail.get("remediation"), str) and detail.get("remediation")
    return detail


def test_create_job_scope_validation_returns_structured_detail(client_with_user):
    c = client_with_user
    r = c.post(
        "/api/v1/watchlists/jobs",
        json={
            "name": "Invalid Scope Job",
            "scope": {"sources": [], "groups": [], "tags": []},
            "schedule_expr": None,
            "timezone": "UTC",
            "active": True,
        },
    )
    _assert_watchlists_validation_error(
        r,
        rule="scope_required",
        message_key="watchlists:jobs.form.scopeRequired",
    )


def test_create_job_schedule_validation_returns_structured_detail(client_with_user):
    c = client_with_user
    r = c.post(
        "/api/v1/watchlists/jobs",
        json={
            "name": "Too Frequent Job",
            "scope": {"tags": ["alpha"]},
            "schedule_expr": "* * * * *",
            "timezone": "UTC",
            "active": True,
        },
    )
    detail = _assert_watchlists_validation_error(
        r,
        rule="schedule_too_frequent",
        message_key="watchlists:jobs.form.scheduleTooFrequent",
    )
    meta = detail.get("meta")
    assert isinstance(meta, dict)
    assert int(meta.get("minimum_minutes", 0)) >= 1
    assert float(meta.get("detected_interval_minutes", 0)) <= 1.0


def test_create_job_email_validation_returns_structured_detail(client_with_user):
    c = client_with_user
    r = c.post(
        "/api/v1/watchlists/jobs",
        json={
            "name": "Invalid Email Job",
            "scope": {"tags": ["alpha"]},
            "schedule_expr": None,
            "timezone": "UTC",
            "active": True,
            "output_prefs": {"deliveries": {"email": {"recipients": ["valid@example.com", "bad-email", "also bad"]}}},
        },
    )
    detail = _assert_watchlists_validation_error(
        r,
        rule="invalid_email_recipients",
        message_key="watchlists:jobs.form.emailRecipientsInvalidSubmit",
    )
    meta = detail.get("meta")
    assert isinstance(meta, dict)
    assert int(meta.get("count", 0)) == 2
    assert "bad-email" in (meta.get("invalid_recipients") or [])


def test_create_job_validates_legacy_delivery_config_before_normalizing(client_with_user):
    response = client_with_user.post(
        "/api/v1/watchlists/jobs",
        json={
            "name": "Invalid legacy delivery",
            "scope": {"tags": ["alpha"]},
            "schedule_expr": None,
            "timezone": "UTC",
            "active": True,
            "output_prefs": {
                "delivery_config": {
                    "email_enabled": True,
                    "email_recipients": "reader@example.com",
                }
            },
        },
    )

    _assert_watchlists_validation_error(
        response,
        rule="invalid_email_recipients",
        message_key="watchlists:jobs.form.emailRecipientsInvalidSubmit",
    )


def test_update_job_email_validation_returns_structured_detail(client_with_user):
    c = client_with_user
    create_resp = c.post(
        "/api/v1/watchlists/jobs",
        json={
            "name": "Updatable Job",
            "scope": {"tags": ["alpha"]},
            "schedule_expr": None,
            "timezone": "UTC",
            "active": True,
        },
    )
    assert create_resp.status_code == 200, create_resp.text
    job_id = int(create_resp.json()["id"])

    update_resp = c.patch(
        f"/api/v1/watchlists/jobs/{job_id}",
        json={"output_prefs": {"deliveries": {"email": {"recipients": ["not-an-email"]}}}},
    )
    detail = _assert_watchlists_validation_error(
        update_resp,
        rule="invalid_email_recipients",
        message_key="watchlists:jobs.form.emailRecipientsInvalidSubmit",
    )
    meta = detail.get("meta")
    assert isinstance(meta, dict)
    assert int(meta.get("count", 0)) == 1
    assert "not-an-email" in (meta.get("invalid_recipients") or [])


@pytest.mark.parametrize(
    ("delivery", "rule"),
    [
        ({"email": {"enabled": True, "recipients": []}}, "email_recipients_required"),
        ({"email": {"enabled": True, "recipients": [None]}}, "invalid_email_recipients"),
        (
            {"email": {"enabled": True, "recipients": [f"user-{index}@example.com" for index in range(51)]}},
            "too_many_email_recipients",
        ),
        ({"chatbook": {"enabled": True, "metadata": []}}, "invalid_chatbook_delivery"),
        ({"chatbook": {"enabled": True, "conversation_id": True}}, "invalid_chatbook_delivery"),
        ({"chatbook": {"enabled": True, "title": "x" * 256}}, "invalid_chatbook_delivery"),
    ],
)
def test_create_job_rejects_invalid_delivery_contract(client_with_user, delivery, rule):
    response = client_with_user.post(
        "/api/v1/watchlists/jobs",
        json={
            "name": f"Invalid delivery {rule}",
            "scope": {"tags": ["alpha"]},
            "schedule_expr": None,
            "timezone": "UTC",
            "active": True,
            "output_prefs": {"briefing_pipeline": {"delivery": delivery}},
        },
    )

    detail = response.json().get("detail")
    assert response.status_code == 422, response.text
    assert isinstance(detail, dict)
    assert detail["rule"] == rule


def test_cancel_run_endpoint_marks_running_run_cancelled(client_with_user):
    c = client_with_user
    db = WatchlistsDatabase.for_user(555)
    job = db.create_job(
        name="Cancelable Job",
        description=None,
        scope_json=json.dumps({"sources": []}),
        schedule_expr=None,
        schedule_timezone=None,
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=None,
    )
    run = db.create_run(job_id=job.id, status="running")

    cancel_resp = c.post(f"/api/v1/watchlists/runs/{run.id}/cancel")
    assert cancel_resp.status_code == 200, cancel_resp.text
    payload = cancel_resp.json()
    assert payload["run_id"] == run.id
    assert payload["cancelled"] is True
    assert payload["status"] == "cancelled"

    run_resp = c.get(f"/api/v1/watchlists/runs/{run.id}")
    assert run_resp.status_code == 200, run_resp.text
    assert run_resp.json()["status"] == "cancelled"


def test_cancel_run_endpoint_rejects_terminal_runs(client_with_user):
    c = client_with_user
    db = WatchlistsDatabase.for_user(555)
    job = db.create_job(
        name="Terminal Job",
        description=None,
        scope_json=json.dumps({"sources": []}),
        schedule_expr=None,
        schedule_timezone=None,
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=None,
    )
    run = db.create_run(job_id=job.id, status="completed")

    cancel_resp = c.post(f"/api/v1/watchlists/runs/{run.id}/cancel")
    assert cancel_resp.status_code == 200, cancel_resp.text
    payload = cancel_resp.json()
    assert payload["run_id"] == run.id
    assert payload["cancelled"] is False
    assert payload["status"] == "completed"
    assert payload["message"] == "run_not_cancellable"


def test_forum_sources_feature_flag(client_with_user, monkeypatch):
    c = client_with_user

    monkeypatch.delenv("WATCHLIST_FORUMS_ENABLED", raising=False)
    r = c.post(
        "/api/v1/watchlists/sources",
        json={"name": "Forum Source", "url": "https://forum.example.com/", "source_type": "forum"},
    )
    assert r.status_code == 400
    assert "forum_sources_disabled" in r.text

    monkeypatch.setenv("WATCHLIST_FORUMS_ENABLED", "1")
    r = c.post(
        "/api/v1/watchlists/sources",
        json={"name": "Forum Source", "url": "https://forum.example.com/", "source_type": "forum"},
    )
    assert r.status_code == 200, r.text


def test_watchlists_run_stream_ws(client_with_user, tmp_path):
    """The socket authenticates itself through the core resolver, not get_request_user. A browser
    sends the single-user key in the bearer subprotocol, which must be echoed (TASK-13950.7)."""
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    settings = get_settings()
    db = WatchlistsDatabase.for_user(settings.SINGLE_USER_FIXED_ID)
    job = db.create_job(
        name="Job",
        description=None,
        scope_json=json.dumps({"sources": []}),
        schedule_expr=None,
        schedule_timezone=None,
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=None,
    )
    run = db.create_run(job_id=job.id, status="running")
    log_path = tmp_path / "run.log"
    log_path.write_text("first line\n", encoding="utf-8")
    db.update_run(run.id, stats_json=json.dumps({"items_found": 1}), log_path=str(log_path))

    with client_with_user.websocket_connect(
        f"/api/v1/watchlists/runs/{run.id}/stream", subprotocols=["bearer", settings.SINGLE_USER_API_KEY]
    ) as ws:
        assert ws.accepted_subprotocol == "bearer"
        message = ws.receive_json()
        assert message["type"] == "snapshot"
        assert message["run"]["id"] == run.id
        assert "log_tail" in message


def test_items_and_outputs_flow(client_with_user, monkeypatch):

    c = client_with_user
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("WATCHLIST_OUTPUT_DEFAULT_TTL_SECONDS", "0")
    monkeypatch.setenv("WATCHLIST_OUTPUT_TEMP_TTL_SECONDS", "90")

    # Create RSS source
    src_body = {
        "name": "Daily Feed",
        "url": "https://example.com/feed.xml",
        "source_type": "rss",
        "tags": ["daily"],
    }
    r = c.post("/api/v1/watchlists/sources", json=src_body)
    assert r.status_code == 200, r.text
    source_id = r.json()["id"]

    # Job covering tag
    job_body = {
        "name": "Daily Digest",
        "scope": {"tags": ["daily"]},
        "schedule_expr": None,
        "timezone": "UTC",
        "active": True,
    }
    r = c.post("/api/v1/watchlists/jobs", json=job_body)
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]

    # Trigger run
    r = c.post(f"/api/v1/watchlists/jobs/{job_id}/run")
    assert r.status_code == 200, r.text
    run = r.json()
    run_id = run["id"]

    # List items
    r = c.get("/api/v1/watchlists/items", params={"run_id": run_id})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["total"] >= 1
    assert data["pagination"]["total"] >= 1
    assert data["pagination"]["limit"] == 50
    assert data["pagination"]["offset"] == 0
    assert data["has_more"] == data["pagination"]["has_more"]
    assert data["next_offset"] == data["pagination"]["next_offset"]
    first_item = data["items"][0]
    item_id = first_item["id"]
    assert first_item["status"] in {"ingested", "error", "duplicate"}
    assert "content" in first_item
    assert first_item.get("queued_for_briefing") is False

    # Item detail should also expose content for feed-reader style rendering.
    r = c.get(f"/api/v1/watchlists/items/{item_id}")
    assert r.status_code == 200, r.text
    item_detail = r.json()
    assert "content" in item_detail

    # Search should match content text as well as title/summary.
    if item_detail.get("content"):
        term = str(item_detail["content"]).split()[0]
        r = c.get("/api/v1/watchlists/items", params={"run_id": run_id, "q": term})
        assert r.status_code == 200, r.text
        matches = r.json().get("items", [])
        assert any(it["id"] == item_id for it in matches)

    # Mark reviewed
    r = c.patch(f"/api/v1/watchlists/items/{item_id}", json={"reviewed": True})
    assert r.status_code == 200, r.text
    updated = r.json()
    assert updated["reviewed"] is True

    # Queue item for briefing-driven report generation.
    r = c.patch(
        f"/api/v1/watchlists/items/{item_id}",
        json={"queued_for_briefing": True},
    )
    assert r.status_code == 200, r.text
    updated = r.json()
    assert updated["queued_for_briefing"] is True

    # Filter reviewed items
    r = c.get("/api/v1/watchlists/items", params={"run_id": run_id, "reviewed": True})
    assert r.status_code == 200, r.text
    filt = r.json()
    assert any(it["id"] == item_id for it in filt["items"])

    # Filter queued items
    r = c.get(
        "/api/v1/watchlists/items",
        params={"run_id": run_id, "queued_for_briefing": True},
    )
    assert r.status_code == 200, r.text
    queued = r.json()
    assert any(it["id"] == item_id for it in queued["items"])

    # Smart counts endpoint should aggregate the same scoped item set.
    r = c.get("/api/v1/watchlists/items/smart-counts", params={"run_id": run_id})
    assert r.status_code == 200, r.text
    counts = r.json()
    for field in ("all", "today", "today_unread", "unread", "reviewed", "queued"):
        assert field in counts
        assert isinstance(counts[field], int)
        assert counts[field] >= 0
    assert counts["all"] >= 1
    assert counts["reviewed"] >= 1
    assert counts["queued"] >= 1
    assert counts["today"] >= counts["today_unread"]

    # Search-scoped smart counts should return zero for a guaranteed miss.
    r = c.get(
        "/api/v1/watchlists/items/smart-counts",
        params={"run_id": run_id, "q": "__watchlists_unmatched_search_token__"},
    )
    assert r.status_code == 200, r.text
    missing = r.json()
    assert missing["all"] == 0
    assert missing["today"] == 0
    assert missing["today_unread"] == 0
    assert missing["unread"] == 0
    assert missing["reviewed"] == 0
    assert missing["queued"] == 0

    # Generate output
    out_payload = {
        "run_id": run_id,
        "title": "Daily Briefing",
        "format": "md",
        "retention_seconds": 3600,
    }
    r = c.post("/api/v1/watchlists/outputs", json=out_payload)
    assert r.status_code == 200, r.text
    output = r.json()
    output_id = output["id"]
    assert "Daily Briefing" in (output.get("content") or "")
    assert output["version"] == 1
    assert output["expires_at"] is not None
    expires_at = datetime.fromisoformat(output["expires_at"])
    assert expires_at > datetime.now(timezone.utc)

    # Generate output with no expiry (retention_seconds=0)
    r = c.post("/api/v1/watchlists/outputs", json={"run_id": run_id, "retention_seconds": 0})
    assert r.status_code == 200, r.text
    no_expiry = r.json()
    assert no_expiry["version"] == 2
    assert no_expiry["expires_at"] is None

    # Generate a temporary output without specifying title to trigger default naming
    r = c.post("/api/v1/watchlists/outputs", json={"run_id": run_id, "temporary": True})
    assert r.status_code == 200, r.text
    temp_output = r.json()
    assert temp_output["version"] == 3
    assert temp_output["title"].startswith("Daily Digest-Output-3")
    assert temp_output["expires_at"] is not None

    # Outputs listing (should include both)
    r = c.get("/api/v1/watchlists/outputs", params={"run_id": run_id})
    assert r.status_code == 200, r.text
    outputs = r.json()
    assert outputs["total"] >= 2
    assert outputs["pagination"]["total"] >= 2
    assert outputs["pagination"]["limit"] == 50
    assert outputs["pagination"]["offset"] == 0
    assert outputs["has_more"] == outputs["pagination"]["has_more"]
    assert outputs["next_offset"] == outputs["pagination"]["next_offset"]
    assert any(o["id"] == output_id for o in outputs["items"])

    # Output metadata
    r = c.get(f"/api/v1/watchlists/outputs/{output_id}")
    assert r.status_code == 200, r.text
    meta = r.json()
    assert meta["version"] == 1

    # Download output
    r = c.get(f"/api/v1/watchlists/outputs/{output_id}/download")
    assert r.status_code == 200, r.text

    # Output templates (DB-backed)
    unique_suffix = uuid.uuid4().hex[:8]
    db_template_name = f"db_daily_md_{unique_suffix}"
    db_template_payload = {
        "name": db_template_name,
        "type": "briefing_markdown",
        "format": "md",
        "body": "DB TEMPLATE {{ title }}",
        "description": "DB-backed template",
    }
    r = c.post("/api/v1/outputs/templates", json=db_template_payload)
    assert r.status_code == 200, r.text
    db_template = r.json()
    assert db_template["name"] == db_template_name

    r = c.post(
        "/api/v1/watchlists/outputs", json={"run_id": run_id, "template_name": db_template_name, "temporary": True}
    )
    assert r.status_code == 200, r.text
    db_output = r.json()
    assert db_output["version"] == 4
    assert db_output["metadata"].get("template_source") == "outputs_templates"
    assert db_output["metadata"].get("template_id") == db_template["id"]
    assert "DB TEMPLATE" in (db_output.get("content") or "")
    r = c.delete(f"/api/v1/outputs/templates/{db_template['id']}")
    assert r.status_code == 200, r.text

    # Template management
    legacy_template_name = f"daily_md_{unique_suffix}"
    template_payload = {
        "name": legacy_template_name,
        "format": "md",
        "content": "{{ title }}\\n{% for item in items %}- {{ loop.index }}. {{ item.title }}{% endfor %}",
        "description": "Markdown summary template",
    }
    r = c.post("/api/v1/watchlists/templates", json=template_payload)
    assert r.status_code == 200, r.text
    # Duplicate without overwrite should fail
    r = c.post("/api/v1/watchlists/templates", json=template_payload)
    assert r.status_code == 409

    # List templates
    r = c.get("/api/v1/watchlists/templates")
    assert r.status_code == 200
    templates = r.json()["items"]
    assert any(t["name"] == legacy_template_name for t in templates)

    # Get template detail
    r = c.get(f"/api/v1/watchlists/templates/{legacy_template_name}")
    assert r.status_code == 200
    template_detail = r.json()
    assert "Markdown summary template" in template_detail["description"]

    # Generate output using stored template
    r = c.post(
        "/api/v1/watchlists/outputs", json={"run_id": run_id, "template_name": legacy_template_name, "temporary": True}
    )
    assert r.status_code == 200, r.text
    templated = r.json()
    assert templated["version"] == 5
    assert templated["format"] == "md"
    assert templated["metadata"].get("template_name") == legacy_template_name
    assert templated["metadata"].get("template_source") == "watchlists_templates"
    assert templated["content"].startswith("Daily Digest-Output-5") or "Daily Digest" in templated["content"]

    # When both stores have the same template name, DB-backed outputs template wins.
    collision_payload = {
        "name": legacy_template_name,
        "type": "briefing_markdown",
        "format": "md",
        "body": "DB OVERRIDE {{ title }}",
        "description": "DB-backed collision template",
    }
    r = c.post("/api/v1/outputs/templates", json=collision_payload)
    assert r.status_code == 200, r.text
    colliding_db_template = r.json()

    r = c.post(
        "/api/v1/watchlists/outputs", json={"run_id": run_id, "template_name": legacy_template_name, "temporary": True}
    )
    assert r.status_code == 200, r.text
    collision_output = r.json()
    assert collision_output["version"] == 6
    assert collision_output["metadata"].get("template_source") == "outputs_templates"
    assert collision_output["metadata"].get("template_id") == colliding_db_template["id"]
    assert "DB OVERRIDE" in (collision_output.get("content") or "")

    r = c.delete(f"/api/v1/outputs/templates/{colliding_db_template['id']}")
    assert r.status_code == 200, r.text

    # Delete template and confirm removal
    r = c.delete(f"/api/v1/watchlists/templates/{legacy_template_name}")
    assert r.status_code == 200
    r = c.get(f"/api/v1/watchlists/templates/{legacy_template_name}")
    assert r.status_code == 404
    r = c.get("/api/v1/watchlists/templates")
    assert all(t["name"] != legacy_template_name for t in r.json().get("items", []))


def test_watchlists_outputs_variants_and_ingest(client_with_user, monkeypatch):

    c = client_with_user
    monkeypatch.setenv("TEST_MODE", "1")

    class DummyTTS:
        async def generate_speech(self, req, **_kwargs):  # noqa: ARG002 - signature used by TTS service
            yield b"FAKEAUDIO"

    async def _fake_get_tts_service_v2(*args, **kwargs):  # noqa: ARG002
        return DummyTTS()

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.tts_service_v2.get_tts_service_v2",
        _fake_get_tts_service_v2,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.services.outputs_service.get_tts_service_v2",
        _fake_get_tts_service_v2,
    )

    # Create RSS source
    src_body = {
        "name": "Variants Feed",
        "url": "https://example.com/variants-feed.xml",
        "source_type": "rss",
        "tags": ["variants"],
    }
    r = c.post("/api/v1/watchlists/sources", json=src_body)
    assert r.status_code == 200, r.text
    source_id = r.json()["id"]

    # Job scoped to source
    job_body = {
        "name": "Variants Digest",
        "scope": {"sources": [source_id]},
        "schedule_expr": None,
        "timezone": "UTC",
        "active": True,
    }
    r = c.post("/api/v1/watchlists/jobs", json=job_body)
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]

    # Trigger run
    r = c.post(f"/api/v1/watchlists/jobs/{job_id}/run")
    assert r.status_code == 200, r.text
    run_id = r.json()["id"]

    # Create variant templates
    mece_name = f"mece_watchlists_{run_id}"
    mece_payload = {
        "name": mece_name,
        "type": "mece_markdown",
        "format": "md",
        "body": "# MECE\\n{{ items|length }} items",
        "description": "Watchlists MECE template",
        "is_default": False,
    }
    r = c.post("/api/v1/outputs/templates", json=mece_payload)
    assert r.status_code == 200, r.text
    mece_id = r.json()["id"]

    tts_name = f"tts_watchlists_{run_id}"
    tts_payload = {
        "name": tts_name,
        "type": "tts_audio",
        "format": "mp3",
        "body": "Audio briefing for {{ items|length }} items.",
        "description": "Watchlists TTS template",
        "is_default": False,
    }
    r = c.post("/api/v1/outputs/templates", json=tts_payload)
    assert r.status_code == 200, r.text
    tts_id = r.json()["id"]

    # Generate output variants + ingest
    out_payload = {
        "run_id": run_id,
        "title": "Variants Briefing",
        "format": "md",
        "generate_mece": True,
        "mece_template_name": mece_name,
        "generate_tts": True,
        "tts_template_name": tts_name,
        "ingest_to_media_db": True,
    }
    r = c.post("/api/v1/watchlists/outputs", json=out_payload)
    assert r.status_code == 200, r.text
    base_output = r.json()
    assert base_output["media_item_id"] is not None

    r = c.get("/api/v1/watchlists/outputs", params={"run_id": run_id})
    assert r.status_code == 200, r.text
    outputs = r.json()["items"]
    mece_outputs = [o for o in outputs if o.get("type") == "mece_markdown"]
    tts_outputs = [o for o in outputs if o.get("type") == "tts_audio"]
    assert mece_outputs
    assert tts_outputs
    assert {o["version"] for o in [base_output, *mece_outputs, *tts_outputs]} == {1}
    next_request = c.post("/api/v1/watchlists/outputs", json={"run_id": run_id, "title": "Next independent output"})
    assert next_request.status_code == 200, next_request.text
    assert next_request.json()["version"] == 2
    assert all(o.get("media_item_id") for o in mece_outputs)
    assert all(o.get("media_item_id") for o in tts_outputs)

    tts_output = tts_outputs[0]
    assert tts_output.get("format") == "mp3"
    assert tts_output.get("storage_path")
    r = c.get(f"/api/v1/watchlists/outputs/{tts_output['id']}/download")
    assert r.status_code == 200, r.text

    # Cleanup templates
    r = c.delete(f"/api/v1/outputs/templates/{mece_id}")
    assert r.status_code == 200, r.text
    r = c.delete(f"/api/v1/outputs/templates/{tts_id}")
    assert r.status_code == 200, r.text


def test_watchlists_outputs_pagination_excludes_mixed_origin_rows(client_with_user):
    c = client_with_user
    cdb = CollectionsDatabase.for_user(555)
    suffix = uuid.uuid4().hex[:8]
    job_id = int(f"91{suffix[:6]}", 16) % 1_000_000
    run_id = job_id + 1

    wl_old = cdb.create_output_artifact(
        type_="briefing_markdown",
        title=f"wl-old-{suffix}",
        format_="md",
        storage_path=f"wl-old-{suffix}.md",
        metadata_json=json.dumps({"origin": "watchlists"}),
        job_id=job_id,
        run_id=run_id,
    )
    wl_new = cdb.create_output_artifact(
        type_="briefing_markdown",
        title=f"wl-new-{suffix}",
        format_="md",
        storage_path=f"wl-new-{suffix}.md",
        metadata_json=json.dumps({"origin": "watchlists"}),
        job_id=job_id,
        run_id=run_id,
    )
    nw_1 = cdb.create_output_artifact(
        type_="briefing_markdown",
        title=f"non-watch-1-{suffix}",
        format_="md",
        storage_path=f"non-watch-1-{suffix}.md",
        metadata_json=json.dumps({"origin": "outputs"}),
        job_id=job_id,
        run_id=run_id,
    )
    nw_2 = cdb.create_output_artifact(
        type_="briefing_markdown",
        title=f"non-watch-2-{suffix}",
        format_="md",
        storage_path=f"non-watch-2-{suffix}.md",
        metadata_json=json.dumps({"origin": "outputs"}),
        job_id=job_id,
        run_id=run_id,
    )

    r = c.get("/api/v1/watchlists/outputs", params={"job_id": job_id, "page": 1, "size": 1})
    assert r.status_code == 200, r.text
    page1 = r.json()
    assert page1["total"] == 2
    assert page1["pagination"]["total"] == 2
    assert page1["pagination"]["limit"] == 1
    assert page1["pagination"]["offset"] == 0
    assert page1["pagination"]["has_more"] is True
    assert page1["has_more"] is True
    assert page1["next_offset"] == page1["pagination"]["next_offset"]
    assert len(page1["items"]) == 1
    assert page1["items"][0]["id"] == wl_new.id

    r = c.get("/api/v1/watchlists/outputs", params={"job_id": job_id, "page": 2, "size": 1})
    assert r.status_code == 200, r.text
    page2 = r.json()
    assert page2["total"] == 2
    assert page2["pagination"]["total"] == 2
    assert page2["pagination"]["limit"] == 1
    assert page2["pagination"]["offset"] == 1
    assert page2["pagination"]["has_more"] is False
    assert page2["has_more"] is False
    assert page2["next_offset"] is None
    assert len(page2["items"]) == 1
    assert page2["items"][0]["id"] == wl_old.id

    returned_ids = {page1["items"][0]["id"], page2["items"][0]["id"]}
    assert returned_ids == {wl_old.id, wl_new.id}
    assert nw_1.id not in returned_ids
    assert nw_2.id not in returned_ids


def test_preview_site_sources_returns_items(client_with_user, monkeypatch):

    c = client_with_user
    monkeypatch.delenv("TEST_MODE", raising=False)

    async def _fake_fetch(base_url, rules, *, tenant_id="default", timeout=10.0):
        return [{"title": "Stub Item", "url": "https://example.com/x", "summary": "Stub summary"}]

    from tldw_Server_API.app.api.v1.endpoints import watchlists as watchlists_endpoints

    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.fetchers.fetch_site_items_with_rules", _fake_fetch)

    # Create site source
    src_body = {
        "name": "Preview Site",
        "url": "https://example.com/",
        "source_type": "site",
        "tags": ["preview"],
    }
    r = c.post("/api/v1/watchlists/sources", json=src_body)
    assert r.status_code == 200, r.text
    source_id = r.json()["id"]

    # Job scoped to source
    job_body = {
        "name": "Preview Job",
        "scope": {"sources": [source_id]},
        "schedule_expr": None,
        "timezone": "UTC",
        "active": True,
    }
    r = c.post("/api/v1/watchlists/jobs", json=job_body)
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]

    r = c.post(f"/api/v1/watchlists/jobs/{job_id}/preview", params={"limit": 10, "per_source": 5})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["total"] >= 1


def test_output_deliveries_email_and_chatbook(client_with_user, monkeypatch, tmp_path):

    c = client_with_user
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("EMAIL_PROVIDER", "mock")

    src_body = {
        "name": "Daily Feed",
        "url": "https://example.com/feed.xml",
        "source_type": "rss",
        "tags": ["daily"],
    }
    r = c.post("/api/v1/watchlists/sources", json=src_body)
    assert r.status_code == 200, r.text

    job_body = {
        "name": "Daily Digest",
        "scope": {"tags": ["daily"]},
        "output_prefs": {
            "retention": {"default_seconds": 7200, "temporary_seconds": 600},
            "deliveries": {
                "email": {"recipients": ["digest@example.com"], "attach_file": False},
                "chatbook": {"enabled": True, "metadata": {"category": "digest"}},
            },
        },
    }
    r = c.post("/api/v1/watchlists/jobs", json=job_body)
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]

    r = c.post(f"/api/v1/watchlists/jobs/{job_id}/run")
    assert r.status_code == 200, r.text
    run_id = r.json()["id"]

    payload = {
        "run_id": run_id,
        "title": "Digest",
        "deliveries": {
            "email": {"subject": "Daily Digest", "recipients": ["alt@example.com"], "attach_file": True},
            "chatbook": {"title": "Digest Document", "description": "Auto", "metadata": {"origin": "test"}},
        },
    }
    r = c.post("/api/v1/watchlists/outputs", json=payload)
    assert r.status_code == 200, r.text
    output = r.json()

    deliveries = output.get("metadata", {}).get("deliveries", [])
    assert len(deliveries) == 2
    channels = {d["channel"] for d in deliveries}
    assert {"email", "chatbook"} == channels
    email_result = next(d for d in deliveries if d["channel"] == "email")
    assert email_result["status"] in {"sent", "partial"}
    chat_result = next(d for d in deliveries if d["channel"] == "chatbook")
    assert chat_result["status"] in {"stored", "failed"}

    chatbook_id = output.get("metadata", {}).get("chatbook_document_id")
    if chat_result["status"] == "stored":
        assert isinstance(chatbook_id, int)
        assert output.get("chatbook_path") == f"generated_document:{chatbook_id}"

        db_path = DatabasePaths.get_chacha_db_path(555)
        with sqlite3.connect(db_path) as conn:
            row = conn.execute("SELECT metadata FROM generated_documents WHERE id = ?", (chatbook_id,)).fetchone()
            assert row is not None
            stored_meta = json.loads(row[0])
            assert stored_meta.get("job_id") == job_id
            assert stored_meta.get("run_id") == run_id
            assert stored_meta.get("origin") == "test"


def test_output_reports_only_default_omits_external_delivery_plan(client_with_user, monkeypatch):
    c = client_with_user
    monkeypatch.setenv("TEST_MODE", "1")

    source = c.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Reports-only Feed",
            "url": "https://example.com/reports-only.xml",
            "source_type": "rss",
            "tags": ["reports-only"],
        },
    )
    assert source.status_code == 200, source.text

    job = c.post(
        "/api/v1/watchlists/jobs",
        json={
            "name": "Reports-only Digest",
            "scope": {"tags": ["reports-only"]},
        },
    )
    assert job.status_code == 200, job.text

    run = c.post(f"/api/v1/watchlists/jobs/{job.json()['id']}/run")
    assert run.status_code == 200, run.text

    output = c.post(
        "/api/v1/watchlists/outputs",
        json={"run_id": run.json()["id"], "title": "Reports-only Digest"},
    )
    assert output.status_code == 200, output.text
    assert "delivery_plan" not in output.json().get("metadata", {})


@pytest.mark.parametrize("queue_engine", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_output_creation_schedules_pending_enrichment(client_with_user, monkeypatch, tmp_path, queue_engine, request):
    c = client_with_user
    monkeypatch.setenv("TEST_MODE", "1")
    import asyncio
    from urllib.parse import quote

    from tldw_Server_API.app.core.Scheduler import SchedulerConfig, TaskStatus, create_scheduler
    from tldw_Server_API.app.services import outputs_service
    from tldw_Server_API.app.services import watchlist_output_enrichment_recovery as recovery

    queue_url = f"sqlite:///{tmp_path / 'scheduler.db'}"
    if queue_engine == "postgres":
        pg = request.getfixturevalue("pg_temp_db")
        monkeypatch.setenv("PGPASSWORD", pg["password"])
        queue_url = f"postgresql://{quote(pg['user'])}@{pg['host']}:{pg['port']}/{pg['database']}"

    async def unavailable():
        raise RuntimeError("Scheduler offline")

    monkeypatch.setattr("tldw_Server_API.app.core.Scheduler.get_global_scheduler", unavailable)
    r = c.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Enrichment Feed",
            "url": "https://example.com/enrichment-feed.xml",
            "source_type": "rss",
            "tags": ["enrichment"],
        },
    )
    assert r.status_code == 200, r.text
    source_id = r.json()["id"]

    r = c.post(
        "/api/v1/watchlists/jobs",
        json={
            "name": "Enrichment Job",
            "scope": {"sources": [source_id]},
            "active": True,
        },
    )
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]

    r = c.post(f"/api/v1/watchlists/jobs/{job_id}/run")
    assert r.status_code == 200, r.text
    run_id = r.json()["id"]

    r = c.post(
        "/api/v1/watchlists/outputs",
        json={
            "run_id": run_id,
            "title": "Enriched Digest",
            "grouping": {"group_by": "source", "sort_groups_by": "item_count", "ungrouped_label": "Other"},
            "briefing_summary": {
                "enabled": True,
                "llm_provider": "mock",
                "llm_model": "mock-model",
            },
        },
    )

    assert r.status_code == 200, r.text
    output = r.json()
    metadata = output.get("metadata") or {}
    assert metadata["enrichment_status"] == "pending"
    assert metadata["summary_status"] == "pending"
    assert metadata["_enrichment_summary_config"]["llm_provider"] == "mock"
    assert c.get(f"/api/v1/watchlists/outputs/{output['id']}").status_code == 200

    summaries = []
    async def summary(items, **kwargs):
        summaries.append(([item["id"] for item in items], [group["name"] for group in kwargs["groups"]]))
        return "Recovered enrichment"

    monkeypatch.setattr(outputs_service, "generate_briefing_summary", summary)
    async def recover():
        config = SchedulerConfig(database_url=queue_url, base_path=tmp_path)
        queue = await create_scheduler(config)
        try:
            await recovery.redrive_pending_output_enrichments(queue)
            await recovery.redrive_pending_output_enrichments(queue)
            await queue.write_buffer.flush()
            key = f"watchlists-output-enrichment:555:{output['id']}"
            task_id = await queue.backend.get_task_by_idempotency_key(key)
            assert task_id
            finished = await queue.wait_for_task(task_id, timeout=15)
            assert finished.status == TaskStatus.COMPLETED
            assert finished.handler == "watchlists_enrich_output"
        finally:
            await queue.stop()

    asyncio.run(recover())
    assert summaries == [(metadata["item_ids"], ["Enrichment Feed"])]
    recovered = c.get(f"/api/v1/watchlists/outputs/{output['id']}").json()["metadata"]
    assert recovered["briefing_summary_text"] == "Recovered enrichment"
    assert recovered["enrichment_status"] == "completed"


def test_outputs_generate_audio_payload_triggers_workflow_and_updates_run_stats(client_with_user, monkeypatch):

    c = client_with_user
    monkeypatch.setenv("TEST_MODE", "1")

    src_body = {
        "name": "Audio Feed",
        "url": "https://example.com/audio.xml",
        "source_type": "rss",
        "tags": ["audio"],
    }
    r = c.post("/api/v1/watchlists/sources", json=src_body)
    assert r.status_code == 200, r.text

    job_body = {
        "name": "Audio Digest",
        "scope": {"tags": ["audio"]},
        "schedule_expr": None,
        "timezone": "UTC",
        "active": True,
    }
    r = c.post("/api/v1/watchlists/jobs", json=job_body)
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]

    r = c.post(f"/api/v1/watchlists/jobs/{job_id}/run")
    assert r.status_code == 200, r.text
    run_id = r.json()["id"]
    audio_cast = {
        "speaker_count": 2,
        "speakers": [
            {
                "id": "host",
                "label": "Host",
                "role": "anchor",
                "voice": "af_bella",
            },
            {
                "id": "analyst",
                "label": "Analyst",
                "voice": "am_adam",
            },
        ],
    }

    with patch(
        "tldw_Server_API.app.core.Watchlists.audio_briefing_workflow.trigger_audio_briefing",
        new=AsyncMock(return_value=AudioBriefingTriggerResult(status="submitted", task_id="task_output_audio")),
    ) as mock_trigger:
        r = c.post(
            "/api/v1/watchlists/outputs",
            json={
                "run_id": run_id,
                "title": "Audio Briefing Output",
                "generate_audio": True,
                "target_audio_minutes": 5,
                "audio_model": "tts-1",
                "audio_voice": "nova",
                "audio_speed": 1.2,
                "background_audio_uri": "file:///tmp/background.mp3",
                "background_volume": 0.25,
                "background_delay_ms": 750,
                "background_fade_seconds": 2.5,
                "audio_language": "fr",
                "llm_provider": "openai",
                "llm_model": "gpt-4o-mini",
                "persona_summarize": True,
                "persona_id": "analyst",
                "persona_provider": "openai",
                "persona_model": "gpt-4o-mini",
                "voice_map": {"HOST": "af_bella"},
                "audio_cast": audio_cast,
            },
        )
    assert r.status_code == 200, r.text
    output = r.json()
    metadata = output.get("metadata", {})
    assert metadata.get("audio_briefing_requested") is True
    assert metadata.get("audio_briefing_task_id") == "task_output_audio"
    assert metadata.get("audio_briefing_status") == "queued"

    assert mock_trigger.await_count == 1
    kwargs = mock_trigger.await_args.kwargs
    assert kwargs["user_id"] == 555
    assert kwargs["job_id"] == job_id
    assert kwargs["run_id"] == run_id
    assert kwargs["output_prefs"]["generate_audio"] is True
    assert kwargs["output_prefs"]["target_audio_minutes"] == 5
    assert kwargs["output_prefs"]["audio_model"] == "tts-1"
    assert kwargs["output_prefs"]["audio_voice"] == "nova"
    assert kwargs["output_prefs"]["audio_speed"] == 1.2
    assert kwargs["output_prefs"]["background_audio_uri"] == "file:///tmp/background.mp3"
    assert kwargs["output_prefs"]["background_volume"] == 0.25
    assert kwargs["output_prefs"]["background_delay_ms"] == 750
    assert kwargs["output_prefs"]["background_fade_seconds"] == 2.5
    assert kwargs["output_prefs"]["audio_language"] == "fr"
    assert kwargs["output_prefs"]["llm_provider"] == "openai"
    assert kwargs["output_prefs"]["llm_model"] == "gpt-4o-mini"
    assert kwargs["output_prefs"]["persona_summarize"] is True
    assert kwargs["output_prefs"]["persona_id"] == "analyst"
    assert kwargs["output_prefs"]["persona_provider"] == "openai"
    assert kwargs["output_prefs"]["persona_model"] == "gpt-4o-mini"
    assert kwargs["output_prefs"]["voice_map"] == {"HOST": "af_bella"}
    assert kwargs["output_prefs"]["audio_cast"] == audio_cast

    r = c.get(f"/api/v1/watchlists/runs/{run_id}")
    assert r.status_code == 200, r.text
    run_payload = r.json()
    assert run_payload.get("stats", {}).get("audio_briefing_task_id") == "task_output_audio"


def test_outputs_generate_audio_false_does_not_trigger_workflow(client_with_user, monkeypatch):

    c = client_with_user
    monkeypatch.setenv("TEST_MODE", "1")

    src_body = {
        "name": "No Audio Feed",
        "url": "https://example.com/no-audio.xml",
        "source_type": "rss",
        "tags": ["silent"],
    }
    r = c.post("/api/v1/watchlists/sources", json=src_body)
    assert r.status_code == 200, r.text

    job_body = {
        "name": "No Audio Digest",
        "scope": {"tags": ["silent"]},
        "schedule_expr": None,
        "timezone": "UTC",
        "active": True,
    }
    r = c.post("/api/v1/watchlists/jobs", json=job_body)
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]

    r = c.post(f"/api/v1/watchlists/jobs/{job_id}/run")
    assert r.status_code == 200, r.text
    run_id = r.json()["id"]

    with patch(
        "tldw_Server_API.app.core.Watchlists.audio_briefing_workflow.trigger_audio_briefing",
        new=AsyncMock(return_value="task_should_not_exist"),
    ) as mock_trigger:
        r = c.post(
            "/api/v1/watchlists/outputs",
            json={
                "run_id": run_id,
                "title": "No Audio Output",
                "generate_audio": False,
            },
        )
    assert r.status_code == 200, r.text
    output = r.json()
    metadata = output.get("metadata", {})
    assert "audio_briefing_requested" not in metadata
    assert "audio_briefing_task_id" not in metadata
    assert mock_trigger.await_count == 0


def test_outputs_generate_audio_trigger_returns_none_marks_skipped_metadata(
    client_with_user: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mark audio briefing metadata as skipped when enqueue returns no task id."""
    c = client_with_user
    monkeypatch.setenv("TEST_MODE", "1")

    src_body = {
        "name": "Audio Skip Feed",
        "url": "https://example.com/audio-skip.xml",
        "source_type": "rss",
        "tags": ["audio-skip"],
    }
    r = c.post("/api/v1/watchlists/sources", json=src_body)
    assert r.status_code == 200, r.text

    job_body = {
        "name": "Audio Skip Digest",
        "scope": {"tags": ["audio-skip"]},
        "schedule_expr": None,
        "timezone": "UTC",
        "active": True,
    }
    r = c.post("/api/v1/watchlists/jobs", json=job_body)
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]

    r = c.post(f"/api/v1/watchlists/jobs/{job_id}/run")
    assert r.status_code == 200, r.text
    run_id = r.json()["id"]
    WatchlistsDatabase.for_user(555).update_run(
        run_id,
        stats_json=json.dumps(
            {
                "audio_briefing_status": "queued",
                "audio_briefing_task_id": "stale-task",
                "audio_briefing_reason": "old_reason",
            }
        ),
    )

    with patch(
        "tldw_Server_API.app.core.Watchlists.audio_briefing_workflow.trigger_audio_briefing",
        new=AsyncMock(
            return_value=AudioBriefingTriggerResult(
                status="skipped_no_items",
                reason="no_ingested_items",
            )
        ),
    ) as mock_trigger:
        r = c.post(
            "/api/v1/watchlists/outputs",
            json={
                "run_id": run_id,
                "title": "Audio Skipped Output",
                "generate_audio": True,
            },
        )

    assert r.status_code == 200, r.text
    output = r.json()
    metadata = output.get("metadata", {})
    assert metadata.get("audio_briefing_requested") is True
    assert metadata.get("audio_briefing_status") == "skipped_no_items"
    assert metadata.get("audio_briefing_reason") == "no_ingested_items"
    assert "audio_briefing_task_id" not in metadata
    assert mock_trigger.await_count == 1

    r = c.get(f"/api/v1/watchlists/runs/{run_id}")
    assert r.status_code == 200, r.text
    run_payload = r.json()
    assert run_payload.get("stats", {}).get("audio_briefing_task_id") is None
    assert run_payload.get("stats", {}).get("audio_briefing_reason") == "no_ingested_items"


def test_outputs_generate_audio_trigger_failure_marks_enqueue_failed_metadata(
    client_with_user: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persist enqueue failure metadata when workflow trigger raises an exception."""
    c = client_with_user
    monkeypatch.setenv("TEST_MODE", "1")

    src_body = {
        "name": "Audio Failure Feed",
        "url": "https://example.com/audio-failure.xml",
        "source_type": "rss",
        "tags": ["audio-failure"],
    }
    r = c.post("/api/v1/watchlists/sources", json=src_body)
    assert r.status_code == 200, r.text

    job_body = {
        "name": "Audio Failure Digest",
        "scope": {"tags": ["audio-failure"]},
        "schedule_expr": None,
        "timezone": "UTC",
        "active": True,
    }
    r = c.post("/api/v1/watchlists/jobs", json=job_body)
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]

    r = c.post(f"/api/v1/watchlists/jobs/{job_id}/run")
    assert r.status_code == 200, r.text
    run_id = r.json()["id"]

    with patch(
        "tldw_Server_API.app.core.Watchlists.audio_briefing_workflow.trigger_audio_briefing",
        new=AsyncMock(side_effect=RuntimeError("scheduler unavailable")),
    ) as mock_trigger:
        r = c.post(
            "/api/v1/watchlists/outputs",
            json={
                "run_id": run_id,
                "title": "Audio Failure Output",
                "generate_audio": True,
            },
        )

    assert r.status_code == 200, r.text
    output = r.json()
    metadata = output.get("metadata", {})
    assert metadata.get("audio_briefing_requested") is True
    assert metadata.get("audio_briefing_status") == "enqueue_failed"
    assert metadata.get("audio_briefing_error") == "RuntimeError"
    assert "audio_briefing_task_id" not in metadata
    assert mock_trigger.await_count == 1

    r = c.get(f"/api/v1/watchlists/runs/{run_id}")
    assert r.status_code == 200, r.text
    run_payload = r.json()
    assert run_payload.get("stats", {}).get("audio_briefing_task_id") is None


def test_output_summaries_return_a_quota_refusal_as_402(client_with_user, monkeypatch):
    """A refused summary call is not swallowed as a non-critical summarization failure (TASK-13636)."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
    from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summarization

    c = client_with_user
    monkeypatch.setenv("TEST_MODE", "1")

    class _RefusingAdapter:
        def chat(self, request, timeout=None):
            raise LLMQuotaExceededError(
                category="llm_tokens_month", current=12, limit=10, message="over", retry_after=60
            )

    monkeypatch.setattr(summarization, "get_registry", lambda: SimpleNamespace(get_adapter=lambda _p: _RefusingAdapter()))

    r = c.post(
        "/api/v1/watchlists/sources",
        json={"name": "Quota Feed", "url": "https://example.com/quota.xml", "source_type": "rss", "tags": ["quota"]},
    )
    assert r.status_code == 200, r.text
    r = c.post("/api/v1/watchlists/jobs", json={"name": "Quota Digest", "scope": {"tags": ["quota"]}})
    assert r.status_code == 200, r.text
    r = c.post(f"/api/v1/watchlists/jobs/{r.json()['id']}/run")
    assert r.status_code == 200, r.text
    run_id = r.json()["id"]

    r = c.post(
        "/api/v1/watchlists/outputs",
        json={"run_id": run_id, "summarize": True, "llm_provider": "openai", "llm_model": "test-model"},
    )
    assert r.status_code == 402, r.text
    assert r.json()["detail"]["error"] == "limit_exceeded"
    # The refusal comes before the output is written: no output with fallback summaries is left behind.
    r = c.get("/api/v1/watchlists/outputs", params={"run_id": run_id})
    assert r.status_code == 200, r.text
    assert r.json()["total"] == 0


@pytest.mark.parametrize("layout", ["template", "grouped", "formatted", "md", "html"])
def test_output_renders_article_fallback_then_an_uncached_provider_answer(client_with_user, monkeypatch, layout):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summarization

    source = "Markets {today} and {text}."
    captured = []

    def chat(request, timeout=None):
        captured.append((request["model"], request["messages"][0]["content"]))
        if len(captured) == 1:
            raise TimeoutError("temporary provider failure")
        return {"choices": [{"message": {"content": "Adapter answer."}}]}

    providers = {"openai": SimpleNamespace(chat=chat)}
    monkeypatch.setattr(summarization, "get_registry", lambda: SimpleNamespace(get_adapter=providers.get))
    db = WatchlistsDatabase.for_user(555)
    job = db.create_job(
        name="News",
        description=None,
        scope_json="{}",
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=None,
    )
    feed = db.create_source(
        name="Source",
        url="https://example.test/feed",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=[],
        group_ids=[],
    )
    run = db.create_run(job.id, status="finished")
    db.record_scraped_item(
        run_id=run.id,
        job_id=job.id,
        source_id=feed.id,
        media_id=None,
        media_uuid=None,
        url="https://example.test/news",
        title="News",
        content=source,
        summary="Display excerpt.",
        published_at=None,
        tags=[],
        status="ingested",
    )
    payload = {
        "run_id": run.id,
        "summarize": True,
        "summarize_prompt": "Describe: {text}",
        "llm_provider": "openai",
        "llm_model": "article-model",
    }
    if layout in {"template", "grouped", "formatted"}:
        template = "{{ items[0].llm_summary or items[0].summary }}"
        if layout == "grouped":
            payload["grouping"] = {"group_by": "tag"}
            template = "{% set row = groups[0]['items'][0] %}{{ row.llm_summary or row.summary }}"
        elif layout == "formatted":
            template = (
                "{{ items_markdown[0] }} | {{ items_html[0] }} | "
                "{{ items[0].markdown_line }} | {{ items[0].html_entry }} | {{ items[0].summary }}"
            )
        CollectionsDatabase.for_user(555).create_output_template(
            "summary-proof", "briefing", "md", template, None, False
        )
        payload["template_name"] = "summary-proof"
    else:
        payload["format"] = layout
    # A failed provider result must miss again, then a successful output is reusable.
    for expected in ("Display excerpt.", "Adapter answer.", "Adapter answer."):
        output = client_with_user.post("/api/v1/watchlists/outputs", json=payload)
        assert output.status_code == 200, output.text
        file = client_with_user.get(f"/api/v1/watchlists/outputs/{output.json()['id']}/download")
        assert file.status_code == 200, file.text
        if layout in {"template", "grouped"}:
            assert file.text == expected
        elif layout == "formatted":
            *entries, original = file.text.split(" | ")
            assert original == "Display excerpt."
            assert len(entries) == 4 and all(expected in entry for entry in entries)
        else:
            assert expected in file.text
            assert ("Display excerpt." in file.text) == (expected == "Display excerpt.")
    assert captured == [("article-model", f"Describe: {source}")] * 2


def _over_quota_run(c, monkeypatch) -> tuple[int, list[list[dict]]]:
    """A finished run for a user over an LLM quota; returns the run id and the summary calls made."""
    from tldw_Server_API.app.api.v1.endpoints import watchlists as watchlists_endpoint
    from tldw_Server_API.tests.helpers.llm_quota import refuse_llm_work

    monkeypatch.setenv("TEST_MODE", "1")
    summarized: list[list[dict]] = []

    async def _summarize(items, **_kwargs):
        summarized.append(items)
        return items

    monkeypatch.setattr("tldw_Server_API.app.services.outputs_service.summarize_items_for_output", _summarize)
    r = c.post(
        "/api/v1/watchlists/sources",
        json={"name": "Quota Feed", "url": "https://example.com/quota.xml", "source_type": "rss", "tags": ["quota"]},
    )
    assert r.status_code == 200, r.text
    r = c.post("/api/v1/watchlists/jobs", json={"name": "Quota Digest", "scope": {"tags": ["quota"]}})
    assert r.status_code == 200, r.text
    r = c.post(f"/api/v1/watchlists/jobs/{r.json()['id']}/run")
    assert r.status_code == 200, r.text
    refuse_llm_work(monkeypatch)
    return int(r.json()["id"]), summarized


@pytest.mark.parametrize("own_key", [True, False], ids=["own-key", "server-key"])
def test_output_summaries_name_their_provider_to_the_llm_quota(client_with_user, monkeypatch, own_key):
    """The summaries' boundary names the request's provider (TASK-15426): an over-limit user with their own key for
    it is served, with the handle passed to the summaries; any other is refused before any summary or output."""
    from tldw_Server_API.app.api.v1.endpoints import watchlists as watchlists_endpoint
    from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_call_context
    from tldw_Server_API.tests.helpers.llm_quota import assert_llm_quota_402, users_own_key

    c = client_with_user
    run_id, _ = _over_quota_run(c, monkeypatch)
    asked = users_own_key(monkeypatch, "openai" if own_key else "anthropic")
    seen: list[tuple] = []

    async def _summarize(items, **kwargs):
        seen.append((getattr(kwargs.get("provider_credentials"), "api_key", None), current_llm_call_context().prechecked))
        return items

    monkeypatch.setattr("tldw_Server_API.app.services.outputs_service.summarize_items_for_output", _summarize)

    r = c.post("/api/v1/watchlists/outputs", json={"run_id": run_id, "summarize": True, "llm_provider": "openai"})

    assert asked == ["openai"]
    if own_key:
        assert r.status_code == 200, r.text
        assert seen == [("sk-users-own-key", False)]
    else:
        assert_llm_quota_402(r)
        assert seen == []
        r = c.get("/api/v1/watchlists/outputs", params={"run_id": run_id})
        assert r.status_code == 200, r.text
        assert r.json()["total"] == 0


def test_output_without_summaries_is_not_refused_for_an_over_quota_user(client_with_user, monkeypatch):
    """Without summarize there is no LLM work to refuse, so the output is written (TASK-13864)."""
    c = client_with_user
    run_id, summarized = _over_quota_run(c, monkeypatch)

    r = c.post("/api/v1/watchlists/outputs", json={"run_id": run_id, "summarize": False})

    assert r.status_code == 200, r.text
    assert r.json()["run_id"] == run_id
    assert summarized == []


def test_watchlist_log_resolves_inside_owner_directory(tmp_path, monkeypatch):
    watchlists = import_module("tldw_Server_API.app.api.v1.endpoints.watchlists")
    owner = tmp_path / "owner"
    owner.mkdir()
    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", lambda user_id: owner)

    resolve = watchlists._resolve_watchlist_log_path
    assert resolve(user_id=7, log_path="jobs/run.log") == owner.resolve() / "jobs/run.log"
    assert resolve(user_id=7, log_path="../other/run.log") is None


def test_job_fetch_controls_are_validated_and_round_trip(client_with_user):
    client = client_with_user
    path = "/api/v1/watchlists/jobs"
    options = {"max_concurrency": 2, "per_host_delay_ms": 750, "retry_policy": {"retries": 2, "backoff_seconds": 1}}
    response = client.post(path, json={"name": "Controlled", "scope": {"tags": ["news"]}, **options})
    assert response.status_code == 200, response.text
    job = response.json()
    assert {key: job[key] for key in options} == options
    for invalid in (
        {"max_concurrency": 0},
        {"max_concurrency": 1000000},
        {"per_host_delay_ms": -1},
        {"retry_policy": {"retries": -1}},
        {"retry_policy": {"retries": 100}},
        {"retry_policy": {"backoff_seconds": -1}},
        {"retry_policy": {"typo": 3}},
    ):
        assert client.post(path, json={"name": "Invalid", "scope": {"tags": ["news"]}, **invalid}).status_code == 422
        assert client.patch(f"{path}/{job['id']}", json=invalid).status_code == 422
