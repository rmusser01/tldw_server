from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path
import socket
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from fastapi.testclient import TestClient
import pytest

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.Watchlists.starter_lists import (
    STARTER_LISTS_ENV_VAR,
    clear_starter_lists_cache,
)

pytestmark = pytest.mark.unit


@pytest.fixture()
def client_with_mutable_user(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    user_state: dict[str, Any] = {
        "id": 555,
        "roles": ["user"],
        "permissions": [],
    }

    async def override_user():
        current_id = int(user_state["id"])
        return User(
            id=current_id,
            username=f"wluser{current_id}",
            email=None,
            role="user",
            roles=list(user_state.get("roles") or ["user"]),
            permissions=list(user_state.get("permissions") or []),
            is_active=True,
        )

    base_dir = tmp_path / "test_user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    sched_db = tmp_path / "workflows_scheduler.db"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(sched_db))
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_ENABLED", "false")
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    monkeypatch.delenv(STARTER_LISTS_ENV_VAR, raising=False)
    monkeypatch.setattr("tldw_Server_API.app.services.workflows_scheduler._INSTANCE", None)
    clear_starter_lists_cache()

    mod = import_module("tldw_Server_API.app.main")
    app = getattr(mod, "app")
    app.dependency_overrides[get_request_user] = override_user
    with TestClient(app) as client:
        yield client, user_state, sched_db
    app.dependency_overrides.clear()
    clear_starter_lists_cache()


def _db_counts(db: WatchlistsDatabase) -> dict[str, int]:
    return {
        "watchlists": int(
            db.backend.execute(
                "SELECT COUNT(*) AS cnt FROM watchlists WHERE user_id = ?",
                (db.user_id,),
            ).scalar
            or 0
        ),
        "sources": int(
            db.backend.execute(
                "SELECT COUNT(*) AS cnt FROM sources WHERE user_id = ?",
                (db.user_id,),
            ).scalar
            or 0
        ),
        "jobs": int(
            db.backend.execute(
                "SELECT COUNT(*) AS cnt FROM scrape_jobs WHERE user_id = ?",
                (db.user_id,),
            ).scalar
            or 0
        ),
    }


def test_watchlists_db_list_source_urls_and_find_active_by_name(tmp_path: Path) -> None:
    backend = SQLiteBackend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "shared_watchlists.db"))
    )
    try:
        db1 = WatchlistsDatabase(user_id="101", backend=backend)
        db2 = WatchlistsDatabase(user_id="202", backend=backend)

        wl1_first = db1.create_watchlist(name="Shared Name", domain="news")
        wl1_second = db1.create_watchlist(name="Shared Name", domain="general")
        wl1_other = db1.create_watchlist(name="Other List", domain="general")
        wl2_same_name = db2.create_watchlist(name="Shared Name", domain="news")

        # Empty/whitespace lookup returns None
        assert db1.find_active_watchlist_by_name("") is None
        assert db1.find_active_watchlist_by_name("   ") is None
        assert db1.find_active_watchlist_by_name("Missing") is None

        # Exact trimmed match returns lowest active ID scoped to user
        found1 = db1.find_active_watchlist_by_name("  Shared Name  ")
        assert found1 is not None
        assert found1.id == wl1_first.id

        # Soft-deleting the first falls through to the second active match; deleting both yields None
        db1.delete_watchlist(wl1_first.id)
        found1_next = db1.find_active_watchlist_by_name("Shared Name")
        assert found1_next is not None
        assert found1_next.id == wl1_second.id
        db1.delete_watchlist(wl1_second.id)
        assert db1.find_active_watchlist_by_name("Shared Name") is None

        # User 2's watchlist with the same name remains intact and isolated
        found2 = db2.find_active_watchlist_by_name("Shared Name")
        assert found2 is not None
        assert found2.id == wl2_same_name.id

        # Create >50 sources to ensure list_source_urls is untruncated and properly scoped
        expected_wl1_other_urls: list[str] = []
        for idx in range(60):
            url = f"https://feed-{idx}.example.com/rss.xml"
            src = db1.create_source(
                name=f"Feed {idx}",
                url=url,
                source_type="rss",
                watchlist_id=wl1_other.id if idx % 2 == 0 else None,
            )
            if idx % 2 == 0:
                expected_wl1_other_urls.append(src.url)
        db2.create_source(
            name="Foreign Feed",
            url="https://foreign.example.com/rss.xml",
            source_type="rss",
            watchlist_id=wl2_same_name.id,
        )

        all_u1_urls = db1.list_source_urls()
        assert len(all_u1_urls) == 60
        assert "https://foreign.example.com/rss.xml" not in all_u1_urls

        scoped_u1_urls = db1.list_source_urls(watchlist_id=wl1_other.id)
        assert scoped_u1_urls == expected_wl1_other_urls
        assert len(scoped_u1_urls) == 30
    finally:
        backend.get_pool().close_all()


def test_get_starter_lists_filtering_annotations_and_zero_network(
    client_with_mutable_user,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, user_state, _ = client_with_mutable_user

    def _fail_network(*_args: Any, **_kwargs: Any) -> None:  # pragma: no cover
        raise AssertionError("GET /starter-lists must not perform network or DNS I/O")

    # Keep the socket class itself: Windows' event loop needs it to notice finished threads.
    monkeypatch.setattr(socket.socket, "connect", _fail_network)
    monkeypatch.setattr(socket, "getaddrinfo", _fail_network)
    monkeypatch.setattr(socket, "create_connection", _fail_network)

    # Create two watchlists and pre-subscribe to two feeds using normalized-equivalent URLs
    wl_a = client.post("/api/v1/watchlists", json={"name": "Watchlist A", "domain": "news"}).json()
    wl_b = client.post("/api/v1/watchlists", json={"name": "Watchlist B", "domain": "news"}).json()

    resp_bbc = client.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "BBC Variant",
            "url": "HTTPS://FEEDS.BBCI.CO.UK:443/news/world/rss.xml/",
            "source_type": "rss",
            "watchlist_id": wl_a["id"],
        },
    )
    assert resp_bbc.status_code == 200, resp_bbc.text
    resp_guardian = client.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Guardian Variant",
            "url": "https://www.theguardian.com/world/rss/",
            "source_type": "rss",
            "watchlist_id": wl_b["id"],
        },
    )
    assert resp_guardian.status_code == 200, resp_guardian.text

    # Unfiltered listing without watchlist_id
    r_all = client.get("/api/v1/watchlists/starter-lists")
    assert r_all.status_code == 200, r_all.text
    payload_all = r_all.json()
    assert payload_all["schema_version"] == 1
    assert payload_all["total"] == 7
    assert len(payload_all["packs"]) == 7

    world_no_wl = next(p for p in payload_all["packs"] if p["id"] == "world-news")
    assert world_no_wl["feed_count"] == len(world_no_wl["feeds"])
    assert world_no_wl["subscribed_count"] == 2
    assert world_no_wl["in_watchlist_count"] == 0
    assert all(f["already_in_watchlist"] is False for f in world_no_wl["feeds"])

    # Scoped by watchlist_id=A
    r_wl_a = client.get("/api/v1/watchlists/starter-lists", params={"watchlist_id": wl_a["id"]})
    assert r_wl_a.status_code == 200, r_wl_a.text
    world_wl_a = next(p for p in r_wl_a.json()["packs"] if p["id"] == "world-news")
    assert world_wl_a["subscribed_count"] == 2
    assert world_wl_a["in_watchlist_count"] == 1
    bbc_feed = next(f for f in world_wl_a["feeds"] if "feeds.bbci.co.uk" in f["url"])
    guardian_feed = next(f for f in world_wl_a["feeds"] if "theguardian.com" in f["url"])
    npr_feed = next(f for f in world_wl_a["feeds"] if "feeds.npr.org" in f["url"])
    assert bbc_feed["already_subscribed"] is True
    assert bbc_feed["already_in_watchlist"] is True
    assert guardian_feed["already_subscribed"] is True
    assert guardian_feed["already_in_watchlist"] is False
    assert npr_feed["already_subscribed"] is False
    assert npr_feed["already_in_watchlist"] is False

    # Domain & query filtering
    r_cti = client.get("/api/v1/watchlists/starter-lists", params={"domain": "cti_osint"})
    assert r_cti.status_code == 200
    assert [p["id"] for p in r_cti.json()["packs"]] == ["cybersecurity-osint"]

    r_q = client.get("/api/v1/watchlists/starter-lists", params={"q": "ARXIV"})
    assert r_q.status_code == 200
    assert {p["id"] for p in r_q.json()["packs"]} == {"tech-ai", "science-research"}

    # Missing watchlist_id -> 404
    r_missing_wl = client.get("/api/v1/watchlists/starter-lists", params={"watchlist_id": 999999})
    assert r_missing_wl.status_code == 404
    assert r_missing_wl.json()["detail"] == "watchlist_not_found"

    # Cross-user isolation: user 556 sees 404 for user 555's watchlist_id and subscribed_count == 0
    user_state["id"] = 556
    r_foreign_wl = client.get("/api/v1/watchlists/starter-lists", params={"watchlist_id": wl_a["id"]})
    assert r_foreign_wl.status_code == 404
    assert r_foreign_wl.json()["detail"] == "watchlist_not_found"

    r_u2 = client.get("/api/v1/watchlists/starter-lists")
    assert r_u2.status_code == 200
    assert all(p["subscribed_count"] == 0 and p["in_watchlist_count"] == 0 for p in r_u2.json()["packs"])

    # Malformed override YAML -> 503 starter_lists_unavailable
    broken_yaml = tmp_path / "broken_starter.yaml"
    broken_yaml.write_text("schema_version: [broken\n", encoding="utf-8")
    monkeypatch.setenv(STARTER_LISTS_ENV_VAR, str(broken_yaml))
    clear_starter_lists_cache()
    r_broken = client.get("/api/v1/watchlists/starter-lists")
    assert r_broken.status_code == 503
    assert r_broken.json()["detail"] == "starter_lists_unavailable"


@pytest.mark.parametrize(
    "preset, expected_cron",
    [
        ("daily", "0 8 * * *"),
        ("weekdays", "0 8 * * MON-FRI"),
        ("hourly", "0 * * * *"),
        ("none", None),
    ],
)
def test_apply_starter_list_creates_new_watchlist_and_monitor_presets(
    client_with_mutable_user,
    preset: str,
    expected_cron: str | None,
) -> None:
    client, user_state, sched_db = client_with_mutable_user
    user_state["roles"] = ["admin"]
    user_state["permissions"] = ["system.configure"]

    packs = client.get("/api/v1/watchlists/starter-lists").json()["packs"]
    world_pack = next(p for p in packs if p["id"] == "world-news")

    r = client.post(
        "/api/v1/watchlists/starter-lists/world-news/apply",
        json={
            "watchlist_name": f"  World ({preset})  ",
            "objective": "Custom objective",
            "priority": "high",
            "create_monitor": True,
            "schedule_preset": preset,
            "timezone": "America/New_York",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()

    assert body["created_watchlist"] is True
    assert body["watchlist"]["name"] == f"World ({preset})"
    assert body["watchlist"]["domain"] == "news"
    assert body["watchlist"]["objective"] == "Custom objective"
    assert body["watchlist"]["priority"] == "high"
    assert body["watchlist"]["tags"] == world_pack["tags"]
    assert body["sources_created"] == len(world_pack["feeds"])
    assert body["sources_existing"] == 0
    assert len(body["sources"]) == len(world_pack["feeds"])

    job = body["monitor_job"]
    assert job is not None
    assert job["name"] == f"World ({preset}) monitor"
    assert job["watchlist_id"] == body["watchlist"]["id"]
    assert job["scope"] == {"sources": [s["id"] for s in body["sources"]]}
    assert job["schedule_expr"] == expected_cron
    assert job["timezone"] == "America/New_York"
    assert job["active"] is True

    # Admin job read confirms scheduler linkage when cron is present, and none when preset == "none"
    got_job = client.get(f"/api/v1/watchlists/jobs/{job['id']}", params={"include_internal": True}).json()
    wfdb = WorkflowsSchedulerDB(user_id=555)
    if expected_cron is not None:
        assert job["next_run_at"] is not None
        wf_id = got_job.get("wf_schedule_id")
        assert wf_id
        sched = wfdb.get_schedule(wf_id)
        assert sched is not None
        assert sched.cron == expected_cron
        assert sched.timezone == "America/New_York"
        assert json.loads(sched.inputs_json) == {"watchlist_job_id": job["id"]}
    else:
        assert got_job.get("wf_schedule_id") is None
        assert not sched_db.exists() or wfdb.list_schedules(tenant_id="default", user_id="555") == []


def test_apply_starter_list_attach_existing_partial_non_clobbering_and_reuse_by_name(
    client_with_mutable_user,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _, _ = client_with_mutable_user

    packs = client.get("/api/v1/watchlists/starter-lists").json()["packs"]
    tech_pack = next(p for p in packs if p["id"] == "tech-ai")
    first_feed = tech_pack["feeds"][0]
    second_feed = tech_pack["feeds"][1]

    grp = client.post("/api/v1/watchlists/groups", json={"name": "Existing Group"}).json()
    other_wl = client.post("/api/v1/watchlists", json={"name": "Other Watchlist"}).json()
    target_wl = client.post("/api/v1/watchlists", json={"name": "Existing Target"}).json()

    existing_src = client.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "My Custom Source Name",
            "url": first_feed["url"],
            "source_type": first_feed["source_type"],
            "tags": ["keep-custom-tag"],
            "group_ids": [grp["id"]],
            "watchlist_id": other_wl["id"],
        },
    ).json()

    # Make companion activity raise to verify best-effort handling
    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.endpoints.watchlists.record_watchlist_source_created",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("telemetry offline")),
    )

    # Partial selection with duplicate normalized URL variant (uppercase scheme/host, trailing slash) -> deduplicated cleanly
    first_parts = urlsplit(first_feed["url"])
    first_feed_upper_host = urlunsplit(
        (first_parts.scheme.upper(), first_parts.netloc.upper(), first_parts.path, first_parts.query, "")
    )
    second_url_slash = (
        second_feed["url"] if second_feed["url"].endswith("/") else second_feed["url"] + "/"
    )
    r_apply = client.post(
        "/api/v1/watchlists/starter-lists/tech-ai/apply",
        json={
            "target_watchlist_id": target_wl["id"],
            "selected_urls": [
                first_feed_upper_host,
                second_feed["url"],
                second_url_slash,
            ],
            "create_monitor": False,
        },
    )
    assert r_apply.status_code == 200, r_apply.text
    apply_body = r_apply.json()

    assert apply_body["created_watchlist"] is False
    assert apply_body["watchlist"]["id"] == target_wl["id"]
    assert apply_body["sources_existing"] == 1
    assert apply_body["sources_created"] == 1
    assert len(apply_body["sources"]) == 2
    assert apply_body["monitor_job"] is None

    reused_src = next(s for s in apply_body["sources"] if s["id"] == existing_src["id"])
    assert reused_src["name"] == "My Custom Source Name"
    assert "keep-custom-tag" in reused_src["tags"]
    for tag in first_feed["tags"]:
        assert tag in reused_src["tags"]
    assert reused_src["group_ids"] == [grp["id"]]
    assert set(reused_src["watchlist_ids"]) == {other_wl["id"], target_wl["id"]}

    # reuse_existing_watchlist_by_name=True reuses active watchlist with matching trimmed name
    r_reuse = client.post(
        "/api/v1/watchlists/starter-lists/tech-ai/apply",
        json={
            "watchlist_name": "  Existing Target  ",
            "reuse_existing_watchlist_by_name": True,
            "selected_urls": [second_feed["url"]],
        },
    )
    assert r_reuse.status_code == 200, r_reuse.text
    reuse_body = r_reuse.json()
    assert reuse_body["created_watchlist"] is False
    assert reuse_body["watchlist"]["id"] == target_wl["id"]
    assert reuse_body["sources_created"] == 0
    assert reuse_body["sources_existing"] == 1

    # Soft-deleting Existing Target means reuse_existing_watchlist_by_name creates a fresh active one
    assert client.delete(f"/api/v1/watchlists/{target_wl['id']}").status_code == 200
    r_recreate = client.post(
        "/api/v1/watchlists/starter-lists/tech-ai/apply",
        json={
            "watchlist_name": "Existing Target",
            "reuse_existing_watchlist_by_name": True,
            "selected_urls": [second_feed["url"]],
        },
    )
    assert r_recreate.status_code == 200, r_recreate.text
    assert r_recreate.json()["created_watchlist"] is True
    assert r_recreate.json()["watchlist"]["id"] != target_wl["id"]


def test_apply_starter_list_pre_mutation_validation_leaves_zero_partial_rows(
    client_with_mutable_user,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, _user_state, _ = client_with_mutable_user

    active_wl = client.post("/api/v1/watchlists", json={"name": "Active WL"}).json()
    deleted_wl = client.post("/api/v1/watchlists", json={"name": "Deleted WL"}).json()
    assert client.delete(f"/api/v1/watchlists/{deleted_wl['id']}").status_code == 200

    db = WatchlistsDatabase.for_user(555)
    # Also create a foreign-owned watchlist in User 555's shared DB so ID exists but user_id differs
    foreign_in_same_db = WatchlistsDatabase(user_id="556", backend=db.backend).create_watchlist(
        name="Foreign Shared DB WL"
    )
    baseline = _db_counts(db)

    invalid_cases: list[tuple[str, dict[str, Any], int, str]] = [
        ("missing-pack", {}, 404, "starter_pack_not_found"),
        (
            "world-news",
            {"target_watchlist_id": active_wl["id"], "watchlist_name": "Conflict"},
            400,
            "ambiguous_target_watchlist",
        ),
        ("world-news", {"target_watchlist_id": 999999}, 404, "watchlist_not_found"),
        ("world-news", {"target_watchlist_id": deleted_wl["id"]}, 404, "watchlist_not_found"),
        ("world-news", {"target_watchlist_id": foreign_in_same_db.id}, 404, "watchlist_not_found"),
        ("world-news", {"selected_urls": []}, 400, "no_feeds_selected"),
        (
            "world-news",
            {"selected_urls": ["https://not-in-pack.example.com/rss.xml"]},
            400,
            "starter_feed_not_in_pack",
        ),
        (
            "world-news",
            {"selected_urls": ["ftp://not-http.example.com/rss.xml"]},
            400,
            "starter_feed_not_in_pack",
        ),
        (
            "world-news",
            {"create_monitor": True, "timezone": "Mars/Olympus_Mons"},
            400,
            "invalid_timezone",
        ),
        (
            "world-news",
            {"create_monitor": True, "timezone": "   "},
            400,
            "invalid_timezone",
        ),
        (
            "world-news",
            {"watchlist_name": "   "},
            400,
            "invalid_watchlist_name",
        ),
    ]

    for pack_id, body, expected_status, expected_detail in invalid_cases:
        resp = client.post(f"/api/v1/watchlists/starter-lists/{pack_id}/apply", json=body)
        assert resp.status_code == expected_status, f"{pack_id} {body} -> {resp.status_code} {resp.text}"
        assert resp.json()["detail"] == expected_detail
        assert _db_counts(db) == baseline, f"Partial DB mutation occurred on {pack_id} {body}"

    # Broken override catalog -> 503 with zero DB mutations
    broken_yaml = tmp_path / "broken_apply.yaml"
    broken_yaml.write_text("schema_version: 2\npacks: []\n", encoding="utf-8")
    monkeypatch.setenv(STARTER_LISTS_ENV_VAR, str(broken_yaml))
    clear_starter_lists_cache()
    resp_503 = client.post("/api/v1/watchlists/starter-lists/world-news/apply", json={})
    assert resp_503.status_code == 503
    assert resp_503.json()["detail"] == "starter_lists_unavailable"
    assert _db_counts(db) == baseline


def test_onboarding_telemetry_accepts_starter_pack_applied_event(
    client_with_mutable_user,
) -> None:
    client, _user_state, _ = client_with_mutable_user
    db = WatchlistsDatabase.for_user(555)

    details = {
        "packId": "world-news",
        "createdWatchlist": True,
        "sourcesCreated": 3,
        "createMonitor": True,
    }
    db_result = db.record_onboarding_event(
        session_id="sess-starter-pack-db",
        event_type="starter_pack_applied",
        event_at="2026-12-08T01:00:00Z",
        details=details,
    )
    assert db_result == {"accepted": True, "code": None}

    rows = db.backend.execute(
        """
        SELECT session_id, event_type, details_json
        FROM watchlist_onboarding_events
        WHERE user_id = ? AND session_id = ?
        """,
        (db.user_id, "sess-starter-pack-db"),
    ).rows
    assert len(rows) == 1
    assert rows[0]["event_type"] == "starter_pack_applied"
    assert json.loads(rows[0]["details_json"]) == details

    api_resp = client.post(
        "/api/v1/watchlists/telemetry/onboarding",
        json={
            "session_id": "sess-starter-pack-api",
            "event_type": "starter_pack_applied",
            "event_at": "2026-12-08T01:05:00Z",
            "details": {
                "packId": "tech-ai",
                "createdWatchlist": False,
                "sourcesCreated": 2,
                "createMonitor": False,
            },
        },
    )
    assert api_resp.status_code == 200, api_resp.text
    assert api_resp.json() == {"accepted": True, "code": None}

    summary_resp = client.get("/api/v1/watchlists/telemetry/onboarding/summary")
    assert summary_resp.status_code == 200, summary_resp.text
    assert summary_resp.json()["counters"]["starter_pack_applied"] == 2
