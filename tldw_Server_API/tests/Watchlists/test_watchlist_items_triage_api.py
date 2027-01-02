from __future__ import annotations

import json
from importlib import import_module
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.watchlists import _row_to_output_preset
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.unit


@pytest.fixture()
def client_with_user(monkeypatch, tmp_path):
    async def override_user():
        return User(id=779, username="items-triage-api", email=None, is_active=True)

    base_dir = tmp_path / "watchlist_items_triage_api_user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    monkeypatch.setenv("TEST_MODE", "1")

    mod = import_module("tldw_Server_API.app.main")
    app = getattr(mod, "app")
    app.dependency_overrides[get_request_user] = override_user
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def _create_watchlist(client: TestClient) -> dict:
    response = client.post(
        "/api/v1/watchlists",
        json={
            "name": "Stage 4 API Watchlist",
            "description": "Stage 4 API description",
            "objective": "Track vulnerable products",
            "domain": "cti_osint",
            "priority": "high",
            "tags": ["cti"],
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def _create_source(client: TestClient, *, watchlist_id: int, label: str) -> dict:
    response = client.post(
        "/api/v1/watchlists/sources",
        json={
            "name": f"{label} Feed",
            "url": f"https://example.com/{label}.xml",
            "source_type": "rss",
            "tags": [label],
            "watchlist_id": watchlist_id,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _create_job(client: TestClient, *, watchlist_id: int, source_ids: list[int]) -> dict:
    response = client.post(
        "/api/v1/watchlists/jobs",
        json={
            "name": "Stage 4 API Monitor",
            "scope": {"sources": source_ids},
            "active": True,
            "watchlist_id": watchlist_id,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _seed_items_and_alert(client: TestClient, *, cutover: bool = True) -> dict:
    watchlist = _create_watchlist(client)
    first_source = _create_source(client, watchlist_id=int(watchlist["id"]), label="alpha")
    second_source = _create_source(client, watchlist_id=int(watchlist["id"]), label="beta")
    job = _create_job(
        client,
        watchlist_id=int(watchlist["id"]),
        source_ids=[int(first_source["id"]), int(second_source["id"])],
    )
    db = WatchlistsDatabase.for_user(779)
    if cutover:
        assert backfill_reader(db, limit=10) == 0
    run = db.create_run(int(job["id"]), status="finished")
    older = db.record_scraped_item(
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(second_source["id"]),
        media_id=None,
        media_uuid=None,
        url="https://example.com/beta/old",
        title="Older beta update",
        summary="Older beta summary.",
        content="Older beta content",
        published_at="2026-05-13T08:00:00+00:00",
        tags=["beta"],
        status="ingested",
    )
    newer = db.record_scraped_item(
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(first_source["id"]),
        media_id=None,
        media_uuid=None,
        url="https://example.com/alpha/new",
        title="Newer alpha update",
        summary="Active exploitation of CVE-2026-4242.",
        content="Newer alpha content",
        published_at="2026-05-15T08:00:00+00:00",
        tags=["alpha", "cve"],
        status="ingested",
    )
    db.backend.execute(
        "UPDATE scraped_items SET created_at = ? WHERE id = ?",
        ("2026-05-13T09:00:00+00:00", int(older.id)),
    )
    db.backend.execute(
        "UPDATE scraped_items SET created_at = ? WHERE id = ?",
        ("2026-05-15T09:00:00+00:00", int(newer.id)),
    )
    rule = db.create_content_alert_rule(
        watchlist_id=int(watchlist["id"]),
        name="Critical CVE",
        rule_kind="cve",
        pattern="CVE-2026-4242",
        severity="critical",
    )
    alert = db.create_content_alert(
        watchlist_id=int(watchlist["id"]),
        rule_id=int(rule.id),
        item_id=int(newer.id),
        run_id=int(run.id),
        job_id=int(job["id"]),
        source_id=int(first_source["id"]),
        severity="critical",
        title="Newer alpha update",
        snippet="Active exploitation of CVE-2026-4242.",
        matched_text="CVE-2026-4242",
        evidence={"field": "summary"},
        dedupe_key=f"{watchlist['id']}:{rule.id}:{newer.id}",
    )
    return {
        "watchlist": watchlist,
        "first_source_id": int(first_source["id"]),
        "second_source_id": int(second_source["id"]),
        "older_id": int(older.id),
        "newer_id": int(newer.id),
        "rule_id": int(rule.id),
        "alert_id": int(alert.id),
    }


def test_reader_capabilities_exclude_diagnostic_rows(client_with_user: TestClient) -> None:
    """Run and detail DTOs distinguish actionable entries from diagnostic rows with UIDs."""
    client = client_with_user
    seeded = _seed_items_and_alert(client)
    db = WatchlistsDatabase.for_user(779)
    row = db.get_item(seeded["newer_id"])
    diagnostic = db.record_scraped_item(
        run_id=row.run_id,
        job_id=row.job_id,
        source_id=row.source_id,
        media_id=None,
        media_uuid=None,
        url="https://example.com/filtered",
        title="Filtered",
        summary=None,
        content=None,
        published_at=None,
        tags=[],
        status="filtered",
    )
    path = "/api/v1/watchlists/items"
    rows = {item["id"]: item for item in client.get(path, params={"run_id": row.run_id}).json()["items"]}
    assert rows[row.id]["reader_ready"] and rows[row.id]["reader_eligible"]
    assert rows[diagnostic.id]["uid"] and not rows[diagnostic.id]["reader_eligible"]
    assert not client.get(f"{path}/{diagnostic.id}").json()["reader_eligible"]


def _versions(client: TestClient, *ids: int) -> dict[int, dict]:
    """Use only version data returned by the reader for the copies the user inspected."""
    versions = {}
    for item_id in ids:
        row = client.get(f"/api/v1/watchlists/items/{item_id}").json()
        versions[item_id] = {key: row[key] for key in ("uid", "read_version", "review_version")}
    return versions


def test_reader_rejects_missing_versions_and_live_review(client_with_user: TestClient) -> None:
    """Clients cannot silently certify arrivals or overwrite a newer decision."""
    client = client_with_user
    seeded = _seed_items_and_alert(client)
    base = "/api/v1/watchlists/items"
    older, newer = seeded["older_id"], seeded["newer_id"]
    inspected = _versions(client, older, newer)
    watchlist = {"watchlist_id": seeded["watchlist"]["id"]}
    for patch in (
        {"is_read": True},
        {"uid": inspected[older]["uid"], "is_read": True},
        {"review_version": 0, "reviewed": True},
        {"uid": inspected[older]["uid"], "is_read": True, "read_version": 0, "reviewed": True},
    ):
        assert client.patch(f"{base}/{older}", json=patch).status_code == 409
    assert client.patch(f"{base}/{older}", json={"queued_for_briefing": True}).status_code == 200
    for patch in ({"is_read": True}, {"reviewed": True}):
        missing = client.post(f"{base}/batch-update", json={**watchlist, "item_ids": [older], **patch})
        assert missing.status_code == 409
    for patch in ({"reviewed": True}, {"reviewed": True, "is_read": True}):
        live = client.post(f"{base}/batch-update", json={**watchlist, "scope": {}, "versions": inspected, **patch})
        assert live.status_code == 409
    newer_decision = client.patch(
        f"{base}/{newer}", json={"uid": inspected[newer]["uid"], "read_version": 0, "is_read": False}
    )
    assert newer_decision.status_code == 200
    for target in ({"item_ids": [older, newer]}, {"scope": {"is_read": False}}):
        stale = client.post(
            f"{base}/batch-update", json={**watchlist, **target, "versions": inspected, "is_read": True}
        )
        assert stale.status_code == 409
    assert _versions(client, older)[older] == inspected[older]
    assert not client.get(f"{base}/{newer}").json()["is_read"]


def test_legacy_review_capture_ends_at_cutover(client_with_user: TestClient) -> None:
    """Pre-upgrade clients can still submit explicit review while migration is in progress."""
    client = client_with_user
    seeded = _seed_items_and_alert(client, cutover=False)
    url = f"/api/v1/watchlists/items/{seeded['older_id']}"
    assert client.patch(url, json={"reviewed": True}).status_code == 200
    db = WatchlistsDatabase.for_user(779)
    assert backfill_reader(db, limit=10) == 1
    assert backfill_reader(db, limit=10) == 0
    assert client.patch(url, json={"reviewed": False}).status_code == 409
    item = client.get(url).json()
    assert item["is_read"] and item["reviewed"]
    updated = client.patch(url, json={"uid": item["uid"], "review_version": item["review_version"], "reviewed": False})
    assert updated.status_code == 200 and updated.json()["is_read"] and not updated.json()["reviewed"]


def test_live_read_rejects_added_or_removed_matches(client_with_user: TestClient) -> None:
    """Any change to the filtered set invalidates the displayed read confirmation."""
    client = client_with_user
    seeded = _seed_items_and_alert(client)
    older, newer = seeded["older_id"], seeded["newer_id"]
    versions = _versions(client, older, newer)
    base = "/api/v1/watchlists/items"
    query = {"watchlist_id": seeded["watchlist"]["id"], "scope": {"queued_for_briefing": False}, "is_read": True}
    added = client.post(f"{base}/batch-update", json={**query, "versions": {older: versions[older]}})
    assert added.status_code == 409
    assert client.patch(f"{base}/{newer}", json={"queued_for_briefing": True}).status_code == 200
    removed = client.post(f"{base}/batch-update", json={**query, "versions": versions})
    assert removed.status_code == 409
    assert _versions(client, older, newer) == versions


@pytest.mark.integration
def test_reader_filters_pages_and_batch_actions(client_with_user: TestClient) -> None:
    """Page, direct edit, ID and query batches must agree on read versus review."""
    client = client_with_user
    seeded = _seed_items_and_alert(client)
    base = "/api/v1/watchlists/items"
    older, newer = seeded["older_id"], seeded["newer_id"]
    watchlist = {"watchlist_id": seeded["watchlist"]["id"]}
    versions = _versions(client, older, newer)
    read = client.patch(f"{base}/{newer}", json={**versions[newer], "is_read": True}).json()
    assert read["is_read"] and not read["reviewed"] and read["uid"]
    reviewed = client.patch(f"{base}/{older}", json={**versions[older], "reviewed": True}).json()
    assert reviewed["reviewed"] and not reviewed["is_read"]
    for page, expected in [(1, older), (2, newer)]:
        body = client.get(base, params={**watchlist, "page": page, "size": 1, "sort": "unread_first"}).json()
        assert body["total"] == 2 and body["items"][0]["id"] == expected
    filtered = client.get(base, params={**watchlist, "is_read": False, "reviewed": True}).json()
    assert [row["id"] for row in filtered["items"]] == [older]
    counts = client.get(f"{base}/smart-counts", params=watchlist).json()
    assert counts["unread"] == counts["reviewed"] == 1
    response = client.post(
        f"{base}/batch-update",
        json={
            **watchlist,
            "item_ids": [newer],
            "versions": _versions(client, newer),
            "reviewed": True,
        },
    )
    assert response.json()["changed_ids"] == [newer]
    repeated = client.post(
        f"{base}/batch-update",
        json={
            **watchlist,
            "item_ids": [newer],
            "versions": _versions(client, newer),
            "is_read": True,
        },
    )
    assert repeated.json()["unchanged_ids"] == [newer]
    current = client.get(f"{base}/{newer}").json()
    assert current["read_version"] > read["read_version"] and current["reviewed"]
    stale = client.patch(
        f"{base}/{newer}", json={"uid": read["uid"], "read_version": read["read_version"], "is_read": False}
    )
    assert stale.status_code == 409
    assert client.get(f"{base}/{newer}").json()["is_read"]
    response = client.post(
        f"{base}/batch-update",
        json={
            **watchlist,
            "scope": {"is_read": False},
            "versions": _versions(client, older),
            "is_read": True,
        },
    )
    assert response.json()["changed_ids"] == [older]
    assert client.get(f"{base}/smart-counts", params=watchlist).json()["unread"] == 0


def test_push_entry_keeps_nullable_provenance(client_with_user: TestClient) -> None:
    """Reader actions on push-only entries must not require or invent a run."""
    seeded = _seed_items_and_alert(client_with_user)
    db = WatchlistsDatabase.for_user(779)
    row = db.record_scraped_item(
        run_id=None,
        job_id=None,
        source_id=seeded["first_source_id"],
        media_id=None,
        media_uuid=None,
        url="https://example.com/push-only",
        title="push",
        summary=None,
        published_at=None,
        tags=[],
        status="ingested",
    )
    response = client_with_user.patch(
        f"/api/v1/watchlists/items/{row.id}", json={"uid": row.uid, "read_version": row.read_version, "is_read": True}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["run_id"] is None and body["job_id"] is None and body["is_read"] and not body["reviewed"]


def test_items_endpoint_sorts_filters_and_returns_optional_alert_summary(client_with_user):
    client = client_with_user
    seeded = _seed_items_and_alert(client)
    watchlist_id = int(seeded["watchlist"]["id"])

    published_asc = client.get(
        "/api/v1/watchlists/items",
        params={"watchlist_id": watchlist_id, "sort": "published_asc"},
    )
    assert published_asc.status_code == 200, published_asc.text
    assert [item["id"] for item in published_asc.json()["items"]] == [
        seeded["older_id"],
        seeded["newer_id"],
    ]

    alert_items = client.get(
        "/api/v1/watchlists/items",
        params={
            "watchlist_id": watchlist_id,
            "has_alert": True,
            "alert_severity": "critical",
            "alert_rule_id": seeded["rule_id"],
            "include_alert_summary": True,
        },
    )
    assert alert_items.status_code == 200, alert_items.text
    body = alert_items.json()
    assert body["total"] == 1
    assert body["items"][0]["id"] == seeded["newer_id"]
    assert body["items"][0]["alert_summary"] == {
        "total": 1,
        "unread": 1,
        "read": 0,
        "dismissed": 0,
        "highest_severity": "critical",
        "latest_alert_id": seeded["alert_id"],
        "latest_alert_status": "unread",
        "latest_alert_created_at": body["items"][0]["alert_summary"]["latest_alert_created_at"],
        "latest_matched_text": "CVE-2026-4242",
        "rule_ids": [seeded["rule_id"]],
        "severities": ["critical"],
    }

    quiet_items = client.get(
        "/api/v1/watchlists/items",
        params={"watchlist_id": watchlist_id, "has_alert": False},
    )
    assert quiet_items.status_code == 200, quiet_items.text
    assert [item["id"] for item in quiet_items.json()["items"]] == [seeded["older_id"]]


def test_items_endpoint_rejects_unsupported_triage_sort_and_preserves_static_counts_route(client_with_user):
    client = client_with_user
    seeded = _seed_items_and_alert(client)
    watchlist_id = int(seeded["watchlist"]["id"])

    invalid_sort = client.get(
        "/api/v1/watchlists/items",
        params={"watchlist_id": watchlist_id, "sort": "novelty_desc"},
    )
    assert invalid_sort.status_code == 422

    counts = client.get(
        "/api/v1/watchlists/items/smart-counts",
        params={"watchlist_id": watchlist_id, "alert_severity": "critical"},
    )
    assert counts.status_code == 200, counts.text
    assert counts.json()["all"] == 1


def test_items_batch_update_endpoint_handles_ids_scope_and_caps(client_with_user):
    client = client_with_user
    seeded = _seed_items_and_alert(client)
    watchlist_id = int(seeded["watchlist"]["id"])
    other_watchlist = _create_watchlist(client)
    outsider_source = _create_source(client, watchlist_id=int(other_watchlist["id"]), label="outside")
    outsider_job = _create_job(
        client,
        watchlist_id=int(other_watchlist["id"]),
        source_ids=[int(outsider_source["id"])],
    )
    db = WatchlistsDatabase.for_user(779)
    outsider_run = db.create_run(int(outsider_job["id"]), status="finished")
    outsider = db.record_scraped_item(
        run_id=int(outsider_run.id),
        job_id=int(outsider_job["id"]),
        source_id=int(outsider_source["id"]),
        media_id=None,
        media_uuid=None,
        url="https://example.com/outside/item",
        title="Outside item",
        summary="Outside summary",
        content="Outside content",
        published_at="2026-05-15T09:00:00+00:00",
        tags=["outside"],
        status="ingested",
    )

    by_ids = client.post(
        "/api/v1/watchlists/items/batch-update",
        json={
            "watchlist_id": watchlist_id,
            "item_ids": [seeded["older_id"], seeded["newer_id"], int(outsider.id), 999999],
            "versions": _versions(client, seeded["older_id"], seeded["newer_id"]),
            "reviewed": True,
            "queued_for_briefing": True,
        },
    )

    assert by_ids.status_code == 200, by_ids.text
    body = by_ids.json()
    assert body["matched"] == 2
    assert body["changed"] == 2
    assert body["failed"] == 2
    assert body["changed_ids"] == [seeded["older_id"], seeded["newer_id"]]
    assert body["failed_ids"] == [int(outsider.id), 999999]
    assert body["capped"] is False
    assert body["exhausted"] is True
    assert client.get(f"/api/v1/watchlists/items/{seeded['older_id']}").json()["reviewed"] is True
    assert client.get(f"/api/v1/watchlists/items/{int(outsider.id)}").json()["queued_for_briefing"] is False

    by_scope = client.post(
        "/api/v1/watchlists/items/batch-update",
        json={
            "watchlist_id": watchlist_id,
            "scope": {"status": "ingested", "reviewed": True},
            "queued_for_briefing": False,
            "limit": 1,
        },
    )

    assert by_scope.status_code == 200, by_scope.text
    scope_body = by_scope.json()
    assert scope_body["matched"] == 1
    assert scope_body["changed"] == 1
    assert scope_body["capped"] is True
    assert scope_body["exhausted"] is False


def test_item_saved_views_endpoint_crud_and_validation(client_with_user):
    client = client_with_user
    seeded = _seed_items_and_alert(client)
    watchlist_id = int(seeded["watchlist"]["id"])
    other_watchlist = _create_watchlist(client)
    outside_source = _create_source(client, watchlist_id=int(other_watchlist["id"]), label="outside-view")

    created = client.post(
        f"/api/v1/watchlists/{watchlist_id}/item-views",
        json={
            "name": "Critical unread",
            "filters": {
                "source_id": seeded["first_source_id"],
                "smart_filter": "unread",
                "alert_severity": "critical",
            },
            "sort": "unread_first",
            "is_default": True,
        },
    )

    assert created.status_code == 201, created.text
    view = created.json()
    assert view["name"] == "Critical unread"
    assert view["filters"]["smart_filter"] == "unread"
    assert view["sort"] == "unread_first"
    assert view["is_default"] is True

    listed = client.get(f"/api/v1/watchlists/{watchlist_id}/item-views")
    assert listed.status_code == 200, listed.text
    assert [row["id"] for row in listed.json()["items"]] == [view["id"]]

    updated = client.patch(
        f"/api/v1/watchlists/{watchlist_id}/item-views/{view['id']}",
        json={"name": "Critical queue", "sort": "created_asc"},
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["name"] == "Critical queue"
    assert updated.json()["sort"] == "created_asc"

    bad_sort = client.post(
        f"/api/v1/watchlists/{watchlist_id}/item-views",
        json={"name": "Bad sort", "filters": {}, "sort": "novelty_desc"},
    )
    assert bad_sort.status_code == 422

    bad_source = client.post(
        f"/api/v1/watchlists/{watchlist_id}/item-views",
        json={
            "name": "Bad source",
            "filters": {"source_id": int(outside_source["id"])},
            "sort": "created_desc",
        },
    )
    assert bad_source.status_code == 400
    assert bad_source.json()["detail"] == "source_not_in_watchlist"

    deleted = client.delete(f"/api/v1/watchlists/{watchlist_id}/item-views/{view['id']}")
    assert deleted.status_code == 204
    assert client.get(f"/api/v1/watchlists/{watchlist_id}/item-views").json()["items"] == []


def test_output_presets_endpoint_crud_and_apply(client_with_user):
    client = client_with_user

    created = client.post(
        "/api/v1/watchlists/job-output-presets",
        json={
            "name": "Daily newsletter",
            "description": "HTML email plus audio",
            "output_prefs": {
                "template": {"default_name": "newsletter_html", "default_format": "html"},
                "deliveries": {"email": {"enabled": True, "recipients": ["ops@example.com"]}},
                "generate_audio": True,
                "audio_voice": "nova",
            },
            "is_default": True,
        },
    )

    assert created.status_code == 201, created.text
    preset = created.json()
    assert preset["name"] == "Daily newsletter"
    assert preset["description"] == "HTML email plus audio"
    assert preset["output_prefs"]["audio_voice"] == "nova"
    assert preset["is_default"] is True

    listed = client.get("/api/v1/watchlists/job-output-presets")
    assert listed.status_code == 200, listed.text
    assert [row["id"] for row in listed.json()["items"]] == [preset["id"]]

    applied = client.post(
        f"/api/v1/watchlists/job-output-presets/{preset['id']}/apply",
        json={
            "base_output_prefs": {
                "template": {"default_name": "old", "experimental_renderer": "keep"},
                "deliveries": {
                    "chatbook": {"enabled": True, "title": "Old"},
                    "webhook": {"url": "https://hooks.example.com/watchlists"},
                },
                "generate_audio": False,
                "raw_advanced": {"preserve": True},
            }
        },
    )
    assert applied.status_code == 200, applied.text
    applied_prefs = applied.json()["output_prefs"]
    assert applied_prefs["template"] == {
        "default_name": "newsletter_html",
        "default_format": "html",
        "experimental_renderer": "keep",
    }
    assert applied_prefs["deliveries"] == {
        "email": {"enabled": True, "recipients": ["ops@example.com"]},
        "webhook": {"url": "https://hooks.example.com/watchlists"},
    }
    assert applied_prefs["audio_voice"] == "nova"
    assert applied_prefs["raw_advanced"] == {"preserve": True}

    updated = client.patch(
        f"/api/v1/watchlists/job-output-presets/{preset['id']}",
        json={
            "name": "Daily executive newsletter",
            "description": None,
            "output_prefs": {"generate_audio": False},
            "is_default": False,
        },
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["name"] == "Daily executive newsletter"
    assert updated.json()["description"] is None
    assert updated.json()["output_prefs"] == {"generate_audio": False}
    assert updated.json()["is_default"] is False

    missing = client.post(
        "/api/v1/watchlists/job-output-presets/999999/apply",
        json={"base_output_prefs": {}},
    )
    assert missing.status_code == 404
    assert missing.json()["detail"] == "output_preset_not_found"

    deleted = client.delete(f"/api/v1/watchlists/job-output-presets/{preset['id']}")
    assert deleted.status_code == 204
    assert client.get("/api/v1/watchlists/job-output-presets").json()["items"] == []


def test_output_preset_apply_rejects_null_base_output_prefs(client_with_user):
    client = client_with_user

    created = client.post(
        "/api/v1/watchlists/job-output-presets",
        json={
            "name": "Null apply guard",
            "output_prefs": {"generate_audio": True},
        },
    )
    assert created.status_code == 201, created.text

    response = client.post(
        f"/api/v1/watchlists/job-output-presets/{created.json()['id']}/apply",
        json={"base_output_prefs": None},
    )

    assert response.status_code == 422


def test_output_preset_projection_rejects_corrupt_prefs():
    row = SimpleNamespace(
        id=1,
        name="Corrupt preset",
        description=None,
        output_prefs_json="{not-json",
        is_default=0,
        created_at="2026-05-23T00:00:00Z",
        updated_at="2026-05-23T00:00:00Z",
    )

    with pytest.raises(json.JSONDecodeError):
        _row_to_output_preset(row)


def test_items_group_id_filtering_smart_counts_and_batch_update(client_with_user):
    client = client_with_user
    seeded = _seed_items_and_alert(client)
    watchlist_id = int(seeded["watchlist"]["id"])
    first_source_id = int(seeded["first_source_id"])
    second_source_id = int(seeded["second_source_id"])
    newer_id = int(seeded["newer_id"])
    older_id = int(seeded["older_id"])

    group_a_resp = client.post("/api/v1/watchlists/groups", json={"name": "Alpha Group"})
    assert group_a_resp.status_code == 200, group_a_resp.text
    group_a_id = int(group_a_resp.json()["id"])

    group_b_resp = client.post("/api/v1/watchlists/groups", json={"name": "Beta Group"})
    assert group_b_resp.status_code == 200, group_b_resp.text
    group_b_id = int(group_b_resp.json()["id"])

    assert client.patch(
        f"/api/v1/watchlists/sources/{first_source_id}",
        json={"group_ids": [group_a_id]},
    ).status_code == 200
    assert client.patch(
        f"/api/v1/watchlists/sources/{second_source_id}",
        json={"group_ids": [group_b_id]},
    ).status_code == 200

    # 1. Server-side group_id filtering on /items
    list_a = client.get(
        "/api/v1/watchlists/items",
        params={"watchlist_id": watchlist_id, "group_id": group_a_id, "page": 1, "size": 25},
    )
    assert list_a.status_code == 200, list_a.text
    assert list_a.json()["total"] == 1
    assert [int(item["id"]) for item in list_a.json()["items"]] == [newer_id]

    # 2. Server-side group_id filtering on /items/smart-counts
    counts_a = client.get(
        "/api/v1/watchlists/items/smart-counts",
        params={"watchlist_id": watchlist_id, "group_id": group_a_id},
    )
    assert counts_a.status_code == 200, counts_a.text
    assert counts_a.json()["all"] == 1
    assert counts_a.json()["unread"] == 1

    # 3. Group-scoped batch update only mutates Group A items, leaving Group B unread
    batch_resp = client.post(
        "/api/v1/watchlists/items/batch-update",
        json={
            "watchlist_id": watchlist_id,
            "scope": {"group_id": group_a_id, "is_read": False},
            "versions": _versions(client, newer_id),
            "is_read": True,
        },
    )
    assert batch_resp.status_code == 200, batch_resp.text
    assert batch_resp.json()["changed_ids"] == [newer_id]

    unread_after = client.get(
        "/api/v1/watchlists/items",
        params={"watchlist_id": watchlist_id, "is_read": False},
    )
    assert unread_after.status_code == 200, unread_after.text
    assert [int(item["id"]) for item in unread_after.json()["items"]] == [older_id]

    assert not client.get(f"/api/v1/watchlists/items/{newer_id}").json()["reviewed"]

    # 4. Saved item views accept and persist group_id
    saved_view = client.post(
        f"/api/v1/watchlists/{watchlist_id}/item-views",
        json={
            "name": "Alpha group view",
            "filters": {"group_id": group_a_id, "smart_filter": "unread"},
            "sort": "created_desc",
        },
    )
    assert saved_view.status_code == 201, saved_view.text
    assert saved_view.json()["filters"]["group_id"] == group_a_id
