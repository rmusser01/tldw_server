from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import watchlists as wl_endpoints
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase


pytestmark = pytest.mark.unit


@pytest.fixture()
def watchlists_test_ctx(monkeypatch, tmp_path):
    user_id = 8842
    base_dir = tmp_path / "watchlists_ux_audit_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("WATCHLIST_FORUMS_ENABLED", "true")

    user = User(id=user_id, username="watchlist-audit-user", email=None, is_active=True)

    async def override_user():
        return user

    app = FastAPI()
    app.include_router(wl_endpoints.router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = override_user

    wdb = WatchlistsDatabase.for_user(user_id)
    cdb = CollectionsDatabase.for_user(user_id)

    with TestClient(app) as client:
        yield {
            "client": client,
            "wdb": wdb,
            "cdb": cdb,
            "user_id": user_id,
            "app": app,
        }

    app.dependency_overrides.clear()


def _create_watchlist(wdb: WatchlistsDatabase, name: str) -> int:
    row = wdb.create_watchlist(
        name=name,
        description=f"{name} desc",
        objective=f"Track {name}",
        domain="general",
        status="active",
        priority="medium",
        tags=[],
    )
    return int(row.id)


def _create_source(
    wdb: WatchlistsDatabase,
    *,
    name: str,
    url: str,
    source_type: str = "rss",
    active: bool = True,
    watchlist_id: int | None = None,
) -> int:
    row = wdb.create_source(
        name=name,
        url=url,
        source_type=source_type,
        active=active,
        settings_json=None,
        tags=[],
        group_ids=[],
        watchlist_id=watchlist_id,
    )
    return int(row.id)


def _create_job(
    wdb: WatchlistsDatabase,
    *,
    name: str,
    source_ids: list[int],
    watchlist_id: int | None = None,
    active: bool = True,
    schedule_expr: str | None = None,
) -> int:
    row = wdb.create_job(
        name=name,
        description=f"{name} description",
        scope_json=json.dumps({"sources": source_ids}),
        schedule_expr=schedule_expr,
        schedule_timezone="UTC",
        active=active,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=json.dumps({}),
        watchlist_id=watchlist_id,
    )
    return int(row.id)


def test_legacy_watchlist_alert_rules_modules_removed():
    assert find_spec("tldw_Server_API.app.api.v1.endpoints.watchlist_alert_rules") is None
    assert find_spec("tldw_Server_API.app.core.DB_Management.watchlist_alert_rules_db") is None
    assert find_spec("tldw_Server_API.app.core.Watchlists.alert_rules") is None


def test_runs_exact_status_filter_and_backward_compatible_q(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]

    wl_id = _create_watchlist(wdb, "Status Filter Watchlist")
    src_id = _create_source(wdb, name="Feed A", url="https://example.test/a.xml", watchlist_id=wl_id)
    # Job name deliberately contains "failed" to verify exact status filtering does not match job names.
    job_id = _create_job(wdb, name="Monitor failed detector", source_ids=[src_id], watchlist_id=wl_id)

    r_ok = wdb.create_run(job_id=job_id, status="succeeded")
    r_partial = wdb.create_run(job_id=job_id, status="partial")
    r_failed = wdb.create_run(job_id=job_id, status="failed")
    r_pending = wdb.create_run(job_id=job_id, status="pending")

    resp_failed = client.get("/api/v1/watchlists/runs", params={"status": "failed", "watchlist_id": wl_id})
    assert resp_failed.status_code == 200, resp_failed.text
    failed_ids = [item["id"] for item in resp_failed.json()["items"]]
    assert failed_ids == [r_failed.id]
    assert resp_failed.json()["total"] == 1

    resp_multi = client.get("/api/v1/watchlists/runs", params={"status": "failed,partial", "watchlist_id": wl_id})
    assert resp_multi.status_code == 200, resp_multi.text
    multi_ids = [item["id"] for item in resp_multi.json()["items"]]
    assert multi_ids == [r_failed.id, r_partial.id]
    assert resp_multi.json()["total"] == 2

    resp_completed = client.get("/api/v1/watchlists/runs", params={"status": "completed", "watchlist_id": wl_id})
    assert resp_completed.status_code == 200, resp_completed.text
    assert [item["id"] for item in resp_completed.json()["items"]] == [r_ok.id]

    resp_q = client.get("/api/v1/watchlists/runs", params={"q": "pending", "watchlist_id": wl_id})
    assert resp_q.status_code == 200, resp_q.text
    assert [item["id"] for item in resp_q.json()["items"]] == [r_pending.id]


def test_export_runs_csv_scopes_by_watchlist_id_and_status(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]

    wl1 = _create_watchlist(wdb, "CSV Scope One")
    wl2 = _create_watchlist(wdb, "CSV Scope Two")
    s1 = _create_source(wdb, name="S1", url="https://example.test/s1.xml", watchlist_id=wl1)
    s2 = _create_source(wdb, name="S2", url="https://example.test/s2.xml", watchlist_id=wl2)
    j1 = _create_job(wdb, name="Job One", source_ids=[s1], watchlist_id=wl1)
    j2 = _create_job(wdb, name="Job Two", source_ids=[s2], watchlist_id=wl2)

    r1_ok = wdb.create_run(job_id=j1, status="succeeded")
    wdb.update_run(
        r1_ok.id,
        status="succeeded",
        stats_json=json.dumps({"items_found": 3, "items_ingested": 3, "filter_tallies": {"kw:alpha": 2}}),
    )
    r1_partial = wdb.create_run(job_id=j1, status="partial")
    wdb.update_run(
        r1_partial.id,
        status="partial",
        stats_json=json.dumps({"items_found": 2, "items_ingested": 1, "filter_tallies": {"kw:alpha": 1}}),
    )
    r2_failed = wdb.create_run(job_id=j2, status="failed")
    wdb.update_run(
        r2_failed.id,
        status="failed",
        stats_json=json.dumps({"items_found": 1, "items_ingested": 0, "filter_tallies": {"kw:beta": 5}}),
    )

    resp = client.get("/api/v1/watchlists/runs/export.csv", params={"watchlist_id": wl1})
    assert resp.status_code == 200, resp.text
    rows = list(csv.DictReader(io.StringIO(resp.text)))
    assert {int(r["id"]) for r in rows} == {r1_ok.id, r1_partial.id}

    resp_status = client.get(
        "/api/v1/watchlists/runs/export.csv",
        params={"watchlist_id": wl1, "status": "failed,partial"},
    )
    assert resp_status.status_code == 200, resp_status.text
    rows_status = list(csv.DictReader(io.StringIO(resp_status.text)))
    assert [int(r["id"]) for r in rows_status] == [r1_partial.id]

    resp_agg = client.get(
        "/api/v1/watchlists/runs/export.csv",
        params={"watchlist_id": wl1, "include_tallies": "true", "tallies_mode": "aggregate"},
    )
    assert resp_agg.status_code == 200, resp_agg.text
    agg_rows = list(csv.DictReader(io.StringIO(resp_agg.text)))
    assert {r["filter_key"]: int(r["count"]) for r in agg_rows} == {"kw:alpha": 3}


def test_watchlist_summaries_count_partial_and_failed_monitors(watchlists_test_ctx):
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]

    wl_id = _create_watchlist(wdb, "Partial Monitor Summary")
    src_id = _create_source(wdb, name="S", url="https://example.test/sum.xml", watchlist_id=wl_id)

    job_partial = _create_job(wdb, name="Partial Monitor", source_ids=[src_id], watchlist_id=wl_id, active=True)
    job_failed = _create_job(wdb, name="Failed Monitor", source_ids=[src_id], watchlist_id=wl_id, active=True)
    job_recovered = _create_job(wdb, name="Recovered Monitor", source_ids=[src_id], watchlist_id=wl_id, active=True)
    job_inactive = _create_job(wdb, name="Inactive Monitor", source_ids=[src_id], watchlist_id=wl_id, active=False)

    wdb.create_run(job_id=job_partial, status="partial")
    wdb.create_run(job_id=job_failed, status="failed")
    wdb.create_run(job_id=job_recovered, status="partial")
    wdb.create_run(job_id=job_recovered, status="succeeded")
    wdb.create_run(job_id=job_inactive, status="partial")

    summaries = wdb.get_watchlist_summaries([wl_id])
    assert summaries[wl_id]["monitors"] == 4
    assert summaries[wl_id]["failing_monitors"] == 2


def test_source_seen_stats_includes_consec_errors_and_last_success_at(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]

    src_id = _create_source(wdb, name="Health Feed", url="https://example.test/health.xml")
    wdb.update_source_scrape_meta(
        src_id,
        consec_errors=4,
        consec_not_modified=2,
        last_success_at="2026-12-01T10:00:00+00:00",
        defer_until="2026-12-06T00:00:00+00:00",
    )

    resp = client.get(f"/api/v1/watchlists/sources/{src_id}/seen")
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["consec_errors"] == 4
    assert payload["last_success_at"] == "2026-12-01T10:00:00+00:00"
    assert payload["consec_not_modified"] == 2


def test_list_sources_filters_by_source_type_and_type_alias(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]

    wl_id = _create_watchlist(wdb, "Type Filter Watchlist")
    rss_id = _create_source(wdb, name="RSS Feed", url="https://example.test/rss.xml", source_type="rss", watchlist_id=wl_id)
    site_id = _create_source(wdb, name="Site Source", url="https://example.test/blog", source_type="site", watchlist_id=wl_id)
    forum_id = _create_source(wdb, name="Forum Source", url="https://example.test/forum", source_type="forum", watchlist_id=wl_id)

    resp_type = client.get("/api/v1/watchlists/sources", params={"watchlist_id": wl_id, "type": "site"})
    assert resp_type.status_code == 200, resp_type.text
    assert resp_type.json()["total"] == 1
    assert [item["id"] for item in resp_type.json()["items"]] == [site_id]

    resp_source_type = client.get("/api/v1/watchlists/sources", params={"watchlist_id": wl_id, "source_type": "rss"})
    assert resp_source_type.status_code == 200, resp_source_type.text
    assert resp_source_type.json()["total"] == 1
    assert [item["id"] for item in resp_source_type.json()["items"]] == [rss_id]

    resp_multi = client.get("/api/v1/watchlists/sources", params={"watchlist_id": wl_id, "type": "site,forum"})
    assert resp_multi.status_code == 200, resp_multi.text
    assert resp_multi.json()["total"] == 2
    assert {item["id"] for item in resp_multi.json()["items"]} == {site_id, forum_id}


def test_overview_endpoint_aggregates_sources_jobs_runs_outputs_and_alerts(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]
    cdb: CollectionsDatabase = watchlists_test_ctx["cdb"]

    wl1 = _create_watchlist(wdb, "Overview Primary")
    wl2 = _create_watchlist(wdb, "Overview Secondary")

    # Sources in wl1: healthy, degraded, auto-paused (active=0, status="paused:404"), manually inactive
    s_ok = _create_source(wdb, name="Healthy", url="https://example.test/ok.xml", watchlist_id=wl1)
    s_err = _create_source(wdb, name="Degraded", url="https://example.test/err.xml", watchlist_id=wl1)
    s_paused = _create_source(wdb, name="Paused", url="https://example.test/paused.xml", active=False, watchlist_id=wl1)
    s_off = _create_source(wdb, name="Off", url="https://example.test/off.xml", active=False, watchlist_id=wl1)
    s_other = _create_source(wdb, name="Other", url="https://example.test/other.xml", watchlist_id=wl2)

    wdb.update_source_scrape_meta(s_ok, status="ok", active=1)
    wdb.update_source_scrape_meta(s_err, status="error:503", active=1)
    wdb.update_source_scrape_meta(s_paused, status="paused:404", active=0)
    wdb.update_source_scrape_meta(s_off, status="error:404", active=0)
    wdb.update_source_scrape_meta(s_other, status="ok", active=1)

    # Jobs in wl1: active with broken schedule (schedule_expr set, next_run_at None), active manual, inactive
    j_broken = _create_job(
        wdb, name="Scheduled Missing Next", source_ids=[s_ok], watchlist_id=wl1, active=True, schedule_expr="0 8 * * *"
    )
    j_manual = _create_job(
        wdb, name="Manual Active", source_ids=[s_ok], watchlist_id=wl1, active=True, schedule_expr=None
    )
    _create_job(
        wdb, name="Inactive Scheduled", source_ids=[s_ok], watchlist_id=wl1, active=False, schedule_expr="0 8 * * *"
    )
    j_other = _create_job(
        wdb, name="Other WL Job", source_ids=[s_other], watchlist_id=wl2, active=True, schedule_expr=None
    )

    # Runs in wl1: 1 running, 1 pending, 1 failed, 1 partial (with source errors), 1 succeeded
    wdb.create_run(job_id=j_broken, status="running")
    wdb.create_run(job_id=j_broken, status="pending")
    r_failed = wdb.create_run(job_id=j_broken, status="failed")
    wdb.update_run(
        r_failed.id,
        status="failed",
        stats_json=json.dumps({"source_errors": 1, "source_statuses": [{"source_id": s_err, "status": "error:503"}]}),
        error_msg="feed failed",
    )
    r_partial = wdb.create_run(job_id=j_manual, status="partial")
    wdb.update_run(
        r_partial.id,
        status="partial",
        stats_json=json.dumps({"source_errors": 1, "source_statuses": [{"source_id": s_err, "status": "partial:1/2"}]}),
    )
    r_ok = wdb.create_run(job_id=j_manual, status="succeeded")
    wdb.update_run(r_ok.id, status="succeeded", stats_json=json.dumps({"source_errors": 0}))
    # Run in wl2 (must be excluded when scoped to wl1)
    r_other_fail = wdb.create_run(job_id=j_other, status="failed")
    wdb.update_run(r_other_fail.id, status="failed", stats_json=json.dumps({"source_errors": 1}))

    # Outputs in Collections_DB for wl1
    past_iso = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    future_iso = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
    cdb.create_output_artifact(
        type_="briefing_markdown",
        title="Expired Delivery Issue",
        format_="md",
        storage_path="expired.md",
        metadata_json=json.dumps(
            {
                "origin": "watchlists",
                "expires_at": past_iso,
                "deliveries": {"email": {"status": "failed"}},
            }
        ),
        job_id=j_broken,
        run_id=r_partial.id,
    )
    cdb.create_output_artifact(
        type_="briefing_markdown",
        title="Audio Issue",
        format_="md",
        storage_path="audio_err.md",
        metadata_json=json.dumps(
            {
                "origin": "watchlists",
                "expires_at": future_iso,
                "audio_briefing_requested": True,
                "audio_briefing_status": "enqueue_failed",
            }
        ),
        job_id=j_manual,
        run_id=r_ok.id,
    )
    cdb.create_output_artifact(
        type_="briefing_markdown",
        title="Other WL Output",
        format_="md",
        storage_path="other.md",
        metadata_json=json.dumps({"origin": "watchlists", "expires_at": future_iso}),
        job_id=j_other,
        run_id=r_other_fail.id,
    )

    # Content alerts in wl1 (1 unread, 1 read) + wl2 (1 unread)
    rule1 = wdb.create_content_alert_rule(
        watchlist_id=wl1, name="CVE Rule", rule_kind="keyword", match_mode="contains", pattern="CVE"
    )
    item1 = wdb.record_scraped_item(
        run_id=r_ok.id,
        job_id=j_manual,
        source_id=s_ok,
        media_id=None,
        media_uuid=None,
        url="https://example.test/item-1",
        title="CVE-2026-1234",
        summary="Critical",
        published_at=None,
        tags=[],
        status="ingested",
    )
    item2 = wdb.record_scraped_item(
        run_id=r_ok.id,
        job_id=j_manual,
        source_id=s_ok,
        media_id=None,
        media_uuid=None,
        url="https://example.test/item-2",
        title="CVE-2026-5678",
        summary="High",
        published_at=None,
        tags=[],
        status="ingested",
    )
    wdb.create_content_alert(
        watchlist_id=wl1,
        rule_id=rule1.id,
        item_id=item1.id,
        run_id=r_ok.id,
        job_id=j_manual,
        source_id=s_ok,
        severity="high",
        title="Alert 1",
        snippet="CVE-2026-1234",
        matched_text="CVE",
        evidence={},
        dedupe_key="d1",
    )
    alert_read = wdb.create_content_alert(
        watchlist_id=wl1,
        rule_id=rule1.id,
        item_id=item2.id,
        run_id=r_ok.id,
        job_id=j_manual,
        source_id=s_ok,
        severity="medium",
        title="Alert 2",
        snippet="CVE-2026-5678",
        matched_text="CVE",
        evidence={},
        dedupe_key="d2",
    )
    wdb.update_content_alert(alert_read.id, watchlist_id=wl1, fields={"status": "read"})

    rule2 = wdb.create_content_alert_rule(
        watchlist_id=wl2, name="Other Rule", rule_kind="keyword", match_mode="contains", pattern="alert"
    )
    item_other = wdb.record_scraped_item(
        run_id=r_other_fail.id,
        job_id=j_other,
        source_id=s_other,
        media_id=None,
        media_uuid=None,
        url="https://example.test/other-1",
        title="Other alert",
        summary="Other",
        published_at=None,
        tags=[],
        status="ingested",
    )
    wdb.create_content_alert(
        watchlist_id=wl2,
        rule_id=rule2.id,
        item_id=item_other.id,
        run_id=r_other_fail.id,
        job_id=j_other,
        source_id=s_other,
        severity="low",
        title="Other unread",
        snippet="Other",
        matched_text="alert",
        evidence={},
        dedupe_key="d3",
    )

    resp = client.get("/api/v1/watchlists/overview", params={"watchlist_id": wl1})
    assert resp.status_code == 200, resp.text
    data = resp.json()

    assert data["sources"]["total"] == 4
    assert data["sources"]["active"] == 2
    assert data["sources"]["healthy"] == 1
    assert data["sources"]["degraded"] == 1
    assert data["sources"]["paused"] == 1
    assert data["sources"]["inactive"] == 1

    assert data["jobs"]["total"] == 3
    assert data["jobs"]["active"] == 2
    assert data["jobs"]["without_schedule"] == 1

    assert data["runs"]["total"] == 5
    assert data["runs"]["running"] == 1
    assert data["runs"]["pending"] == 1
    assert data["runs"]["failed"] == 1
    assert data["runs"]["partial"] == 1
    assert data["runs"]["source_error_runs"] == 2
    problem_ids = [r["id"] for r in data["runs"]["recent_problem_runs"]]
    assert problem_ids == [r_partial.id, r_failed.id]
    assert {r["status"] for r in data["runs"]["recent_problem_runs"]} == {"failed", "partial"}
    assert data["runs"]["recent_problem_runs"][0]["job_name"] == "Manual Active"

    assert data["outputs"]["total"] == 2
    assert data["outputs"]["expired"] == 1
    assert data["outputs"]["delivery_issues"] == 1
    assert data["outputs"]["audio_issues"] == 1

    assert data["alerts"]["unread"] == 1

    # Unscoped overview aggregates across all watchlists
    resp_all = client.get("/api/v1/watchlists/overview")
    assert resp_all.status_code == 200, resp_all.text
    all_data = resp_all.json()
    assert all_data["sources"]["total"] == 5
    assert all_data["outputs"]["total"] == 3
    assert all_data["alerts"]["unread"] == 2


def test_ws_stream_run_keeps_pending_open_until_terminal(watchlists_test_ctx, monkeypatch):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]
    user_id: int = watchlists_test_ctx["user_id"]

    src_id = _create_source(wdb, name="WS Feed", url="https://example.test/ws.xml")
    job_id = _create_job(wdb, name="WS Job", source_ids=[src_id])
    run = wdb.create_run(job_id=job_id, status="pending")

    from types import SimpleNamespace

    async def fake_resolve_ws_principal(_websocket, **_kwargs):
        return SimpleNamespace(user_id=user_id)

    monkeypatch.setattr(wl_endpoints, "resolve_ws_principal_or_deprecated_query", fake_resolve_ws_principal)
    monkeypatch.setenv("WATCHLISTS_WS_POLL_INTERVAL", "0.2")

    with client.websocket_connect(f"/api/v1/watchlists/runs/{run.id}/stream") as ws:
        snapshot = ws.receive_json()
        assert snapshot["type"] == "snapshot"
        assert snapshot["run"]["status"] == "pending"

        # First loop tick on a pending run must NOT close with complete; it must heartbeat.
        first_msg = ws.receive_json()
        assert first_msg["type"] == "heartbeat", f"pending run closed prematurely: {first_msg}"

        # Now transition run to terminal status and verify run_update + complete.
        wdb.update_run(run.id, status="succeeded", stats_json=json.dumps({"items_found": 1}))

        seen_types: list[str] = []
        complete_msg = None
        for _ in range(10):
            msg = ws.receive_json()
            seen_types.append(msg["type"])
            if msg["type"] == "complete":
                complete_msg = msg
                break
        assert "run_update" in seen_types
        assert complete_msg == {"type": "complete", "status": "succeeded"}


def test_overview_paused_sources_consec_errors_succeeded_and_recent_window(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]

    wl_id = _create_watchlist(wdb, "Overview Health Fidelity")
    s_ok = _create_source(wdb, name="Healthy Feed", url="https://example.test/h.xml", watchlist_id=wl_id)
    s_consec = _create_source(wdb, name="Retry Feed", url="https://example.test/retry.xml", watchlist_id=wl_id)
    s_defer = _create_source(wdb, name="Backoff Feed", url="https://example.test/defer.xml", watchlist_id=wl_id)
    s_paused = _create_source(wdb, name="Paused 404 Feed", url="https://example.test/p404.xml", active=False, watchlist_id=wl_id)

    future_defer = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    wdb.update_source_scrape_meta(s_ok, status="ok", active=1, consec_errors=0)
    wdb.update_source_scrape_meta(s_consec, status="ok", active=1, consec_errors=2)
    wdb.update_source_scrape_meta(s_defer, status="ok", active=1, defer_until=future_defer)
    wdb.update_source_scrape_meta(s_paused, status="paused:404", active=0, consec_errors=10)

    job_id = _create_job(wdb, name="Steady Monitor", source_ids=[s_ok], watchlist_id=wl_id)
    # 1 old partial run followed by 10 succeeded runs -> recent_partial must drop to 0
    old_partial = wdb.create_run(job_id=job_id, status="partial")
    wdb.update_run(old_partial.id, status="partial", stats_json=json.dumps({"source_errors": 1}))
    for _ in range(10):
        r = wdb.create_run(job_id=job_id, status="succeeded")
        wdb.update_run(r.id, status="succeeded", stats_json=json.dumps({"source_errors": 0}))

    resp = client.get("/api/v1/watchlists/overview", params={"watchlist_id": wl_id})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["sources"]["healthy"] == 1
    assert data["sources"]["degraded"] == 2  # consec_errors + future defer_until
    assert data["sources"]["paused"] == 1
    assert len(data["paused_sources"]) == 1
    assert data["paused_sources"][0]["id"] == s_paused
    assert data["paused_sources"][0]["status"] == "paused:404"

    assert data["runs"]["succeeded"] == 10
    assert data["runs"]["partial"] == 1
    assert data["runs"]["recent_partial"] == 0
    assert data["runs"]["recent_failed"] == 0
    assert data["runs"]["recent_source_error_runs"] == 0


def test_schedule_preview_returns_three_exact_next_runs(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]

    resp = client.post(
        "/api/v1/watchlists/schedules/preview",
        json={"schedule_expr": "0 9 1,15 * *", "timezone": "America/Los_Angeles"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert len(data["next_runs"]) == 3
    days = [datetime.fromisoformat(ts).day for ts in data["next_runs"]]
    assert all(day in {1, 15} for day in days), days
    assert data["next_runs"][0] == data["next_run_at"]
    assert data["next_runs"][1] == data["following_run_at"]


def test_list_jobs_filters_by_active_status_before_pagination(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]

    wl_id = _create_watchlist(wdb, "Jobs Active Filter Watchlist")
    src_id = _create_source(wdb, name="Jobs Feed", url="https://example.test/jobs.xml", watchlist_id=wl_id)

    inactive_1 = _create_job(wdb, name="Inactive Monitor 1", source_ids=[src_id], watchlist_id=wl_id, active=False)
    inactive_2 = _create_job(wdb, name="Inactive Monitor 2", source_ids=[src_id], watchlist_id=wl_id, active=False)
    active_1 = _create_job(wdb, name="Active Monitor 1", source_ids=[src_id], watchlist_id=wl_id, active=True)
    active_2 = _create_job(wdb, name="Active Monitor 2", source_ids=[src_id], watchlist_id=wl_id, active=True)
    active_3 = _create_job(wdb, name="Active Monitor 3", source_ids=[src_id], watchlist_id=wl_id, active=True)

    # Active jobs span 2 pages at size=2 and report true filtered total=3.
    resp_active_p1 = client.get(
        "/api/v1/watchlists/jobs",
        params={"watchlist_id": wl_id, "active": "true", "page": 1, "size": 2},
    )
    assert resp_active_p1.status_code == 200, resp_active_p1.text
    p1_data = resp_active_p1.json()
    assert p1_data["total"] == 3
    assert len(p1_data["items"]) == 2
    assert all(item["active"] is True for item in p1_data["items"])
    assert p1_data["pagination"]["has_more"] is True

    resp_active_p2 = client.get(
        "/api/v1/watchlists/jobs",
        params={"watchlist_id": wl_id, "active": "true", "page": 2, "size": 2},
    )
    assert resp_active_p2.status_code == 200, resp_active_p2.text
    p2_data = resp_active_p2.json()
    assert p2_data["total"] == 3
    assert len(p2_data["items"]) == 1
    assert p2_data["pagination"]["has_more"] is False
    assert {item["id"] for item in p1_data["items"] + p2_data["items"]} == {active_1, active_2, active_3}

    # Inactive jobs were created first (past page 1 when unfiltered at size=2) but are reachable on page 1-2.
    resp_inactive_p1 = client.get(
        "/api/v1/watchlists/jobs",
        params={"watchlist_id": wl_id, "active": "false", "page": 1, "size": 1},
    )
    assert resp_inactive_p1.status_code == 200, resp_inactive_p1.text
    in_p1 = resp_inactive_p1.json()
    assert in_p1["total"] == 2
    assert len(in_p1["items"]) == 1
    assert in_p1["items"][0]["active"] is False
    assert in_p1["pagination"]["has_more"] is True

    resp_inactive_p2 = client.get(
        "/api/v1/watchlists/jobs",
        params={"watchlist_id": wl_id, "active": "false", "page": 2, "size": 1},
    )
    assert resp_inactive_p2.status_code == 200, resp_inactive_p2.text
    in_p2 = resp_inactive_p2.json()
    assert in_p2["total"] == 2
    assert len(in_p2["items"]) == 1
    assert in_p2["pagination"]["has_more"] is False
    assert {item["id"] for item in in_p1["items"] + in_p2["items"]} == {inactive_1, inactive_2}


def test_list_content_alerts_filters_by_item_id_past_page_one(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]

    wl_id = _create_watchlist(wdb, "Alerts Item Filter Watchlist")
    src_id = _create_source(wdb, name="Alerts Feed", url="https://example.test/alerts.xml", watchlist_id=wl_id)
    job_id = _create_job(wdb, name="Alerts Monitor", source_ids=[src_id], watchlist_id=wl_id)
    run = wdb.create_run(job_id=job_id, status="succeeded")

    rules = [
        wdb.create_content_alert_rule(
            watchlist_id=wl_id,
            name=f"Rule {idx}",
            rule_kind="keyword",
            match_mode="contains",
            pattern=f"term{idx}",
        )
        for idx in range(1, 5)
    ]

    item_target = wdb.record_scraped_item(
        run_id=run.id,
        job_id=job_id,
        source_id=src_id,
        media_id=None,
        media_uuid=None,
        url="https://example.test/target-item",
        title="Target item",
        summary="Target summary",
        published_at=None,
        tags=[],
        status="ingested",
    )
    item_other = wdb.record_scraped_item(
        run_id=run.id,
        job_id=job_id,
        source_id=src_id,
        media_id=None,
        media_uuid=None,
        url="https://example.test/other-item",
        title="Other item",
        summary="Other summary",
        published_at=None,
        tags=[],
        status="ingested",
    )

    # Create 3 alerts for item_target first (so they sit behind newer alerts on later pages when unfiltered).
    target_alert_ids: set[int] = set()
    for idx in range(3):
        created = wdb.create_content_alert(
            watchlist_id=wl_id,
            rule_id=rules[idx].id,
            item_id=item_target.id,
            run_id=run.id,
            job_id=job_id,
            source_id=src_id,
            severity="high",
            title=f"Target alert {idx + 1}",
            snippet="Target snippet",
            matched_text=f"term{idx + 1}",
            evidence={},
            dedupe_key=f"target-{idx}",
        )
        target_alert_ids.add(int(created.id))

    # Create 4 newer alerts for item_other to push item_target's alerts past page 1.
    for idx in range(4):
        wdb.create_content_alert(
            watchlist_id=wl_id,
            rule_id=rules[idx].id,
            item_id=item_other.id,
            run_id=run.id,
            job_id=job_id,
            source_id=src_id,
            severity="medium",
            title=f"Other alert {idx + 1}",
            snippet="Other snippet",
            matched_text=f"term{idx + 1}",
            evidence={},
            dedupe_key=f"other-{idx}",
        )

    resp_p1 = client.get(
        f"/api/v1/watchlists/{wl_id}/alerts",
        params={"item_id": item_target.id, "page": 1, "size": 2},
    )
    assert resp_p1.status_code == 200, resp_p1.text
    p1 = resp_p1.json()
    assert p1["total"] == 3
    assert len(p1["items"]) == 2
    assert all(entry["item_id"] == item_target.id for entry in p1["items"])
    assert p1["pagination"]["has_more"] is True

    resp_p2 = client.get(
        f"/api/v1/watchlists/{wl_id}/alerts",
        params={"item_id": item_target.id, "page": 2, "size": 2},
    )
    assert resp_p2.status_code == 200, resp_p2.text
    p2 = resp_p2.json()
    assert p2["total"] == 3
    assert len(p2["items"]) == 1
    assert p2["items"][0]["item_id"] == item_target.id
    assert p2["pagination"]["has_more"] is False
    assert {entry["id"] for entry in p1["items"] + p2["items"]} == target_alert_ids


def test_list_outputs_filters_by_delivery_status_before_pagination(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]
    cdb: CollectionsDatabase = watchlists_test_ctx["cdb"]

    wl_id = _create_watchlist(wdb, "Outputs Delivery Filter Watchlist")
    src_id = _create_source(wdb, name="Outputs Feed", url="https://example.test/out.xml", watchlist_id=wl_id)
    job_id = _create_job(wdb, name="Outputs Monitor", source_ids=[src_id], watchlist_id=wl_id)
    run = wdb.create_run(job_id=job_id, status="succeeded")
    future_iso = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()

    def _add_output(title: str, metadata: dict | str) -> int:
        meta_json = metadata if isinstance(metadata, str) else json.dumps(metadata)
        row = cdb.create_output_artifact(
            type_="briefing_markdown",
            title=title,
            format_="md",
            storage_path=f"{title.lower().replace(' ', '_')}.md",
            metadata_json=meta_json,
            job_id=job_id,
            run_id=run.id,
        )
        return int(row.id)

    # Older issue outputs (both list and dict delivery shapes) placed before newer healthy outputs.
    out_failed_list = _add_output(
        "Failed List Output",
        {
            "origin": "watchlists",
            "expires_at": future_iso,
            "deliveries": [{"channel": "email", "status": "failed"}],
        },
    )
    out_partial_dict = _add_output(
        "Partial Dict Output",
        {
            "origin": "watchlists",
            "expires_at": future_iso,
            "deliveries": {"email": {"status": "partial"}, "chatbook": {"status": "stored"}},
        },
    )
    out_error_str = _add_output(
        "Error String Output",
        {
            "origin": "watchlists",
            "expires_at": future_iso,
            "deliveries": {"email": "error"},
        },
    )
    out_failed_2 = _add_output(
        "Second Failed Output",
        {
            "origin": "watchlists",
            "expires_at": future_iso,
            "deliveries": [{"channel": "webhook", "status": "FAILED"}],
        },
    )
    # Non-delivery "failed" metadata (must NOT match delivery_status=failed or issues).
    _add_output(
        "Audio Failed Only",
        {
            "origin": "watchlists",
            "expires_at": future_iso,
            "audio_briefing_status": "failed",
            "deliveries": [{"channel": "email", "status": "sent"}],
        },
    )
    # Newer sent outputs push older issue outputs past page 1 when unfiltered at size=2.
    out_sent_1 = _add_output(
        "Sent Output 1",
        {
            "origin": "watchlists",
            "expires_at": future_iso,
            "deliveries": [{"channel": "email", "status": "sent"}],
        },
    )
    out_sent_2 = _add_output(
        "Sent Output 2",
        {
            "origin": "watchlists",
            "expires_at": future_iso,
            "deliveries": {"chatbook": {"status": "stored"}},
        },
    )
    # Malformed metadata_json row must not break delivery_status queries.
    _add_output("Malformed Meta", "{not valid json deliveries failed")

    # 1. delivery_status=issues matches failed, partial, error across pages (total=4).
    resp_issues_p1 = client.get(
        "/api/v1/watchlists/outputs",
        params={"watchlist_id": wl_id, "delivery_status": "issues", "page": 1, "size": 2},
    )
    assert resp_issues_p1.status_code == 200, resp_issues_p1.text
    issues_p1 = resp_issues_p1.json()
    assert issues_p1["total"] == 4
    assert len(issues_p1["items"]) == 2
    assert issues_p1["pagination"]["has_more"] is True

    resp_issues_p2 = client.get(
        "/api/v1/watchlists/outputs",
        params={"watchlist_id": wl_id, "delivery_status": "issues", "page": 2, "size": 2},
    )
    assert resp_issues_p2.status_code == 200, resp_issues_p2.text
    issues_p2 = resp_issues_p2.json()
    assert issues_p2["total"] == 4
    assert len(issues_p2["items"]) == 2
    assert issues_p2["pagination"]["has_more"] is False
    assert {item["id"] for item in issues_p1["items"] + issues_p2["items"]} == {
        out_failed_list,
        out_partial_dict,
        out_error_str,
        out_failed_2,
    }

    # 2. Exact status delivery_status=failed matches only the 2 failed outputs (not audio_briefing_status).
    resp_failed = client.get(
        "/api/v1/watchlists/outputs",
        params={"watchlist_id": wl_id, "delivery_status": "failed", "page": 1, "size": 1},
    )
    assert resp_failed.status_code == 200, resp_failed.text
    failed_p1 = resp_failed.json()
    assert failed_p1["total"] == 2
    assert len(failed_p1["items"]) == 1
    assert failed_p1["pagination"]["has_more"] is True

    resp_failed_p2 = client.get(
        "/api/v1/watchlists/outputs",
        params={"watchlist_id": wl_id, "delivery_status": "failed", "page": 2, "size": 1},
    )
    assert resp_failed_p2.status_code == 200, resp_failed_p2.text
    failed_p2 = resp_failed_p2.json()
    assert failed_p2["total"] == 2
    assert len(failed_p2["items"]) == 1
    assert failed_p2["pagination"]["has_more"] is False
    assert {item["id"] for item in failed_p1["items"] + failed_p2["items"]} == {
        out_failed_list,
        out_failed_2,
    }

    # 3. Exact status delivery_status=stored matches only stored outputs (out_partial_dict + out_sent_2).
    resp_stored = client.get(
        "/api/v1/watchlists/outputs",
        params={"watchlist_id": wl_id, "delivery_status": "stored", "page": 1, "size": 10},
    )
    assert resp_stored.status_code == 200, resp_stored.text
    stored_data = resp_stored.json()
    assert stored_data["total"] == 2
    assert {item["id"] for item in stored_data["items"]} == {out_partial_dict, out_sent_2}

    # 4. Exact status delivery_status=sent matches both sent outputs (Audio Failed Only + Sent Output 1).
    resp_sent = client.get(
        "/api/v1/watchlists/outputs",
        params={"watchlist_id": wl_id, "delivery_status": "sent", "page": 1, "size": 10},
    )
    assert resp_sent.status_code == 200, resp_sent.text
    assert resp_sent.json()["total"] == 2
    assert out_sent_1 in {item["id"] for item in resp_sent.json()["items"]}


def test_overview_source_error_runs_exact_count_above_500_without_truncation(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]

    wl_id = _create_watchlist(wdb, "High Volume Source Errors")
    src_id = _create_source(wdb, name="Bulk Feed", url="https://example.test/bulk.xml", watchlist_id=wl_id)
    job_id = _create_job(wdb, name="High Volume Monitor", source_ids=[src_id], watchlist_id=wl_id)

    now_iso = datetime.now(timezone.utc).isoformat()
    err_count_json = json.dumps({"source_errors": 1})
    err_status_json = json.dumps({"source_statuses": [{"source_id": src_id, "status": "error:503"}]})
    partial_status_json = json.dumps({"source_statuses": [{"source_id": src_id, "status": "partial:1/2"}]})
    clean_json = json.dumps({"source_errors": 0, "source_statuses": [{"source_id": src_id, "status": "ok"}]})

    # Insert 525 runs with source errors (well above the legacy LIMIT 500 cap), 1 malformed stats row,
    # and 15 recent clean succeeded runs so the latest 10 runs have zero source errors.
    rows_to_insert: list[tuple[int, str, str, str, str]] = []
    for idx in range(525):
        if idx % 3 == 0:
            stats = err_count_json
        elif idx % 3 == 1:
            stats = err_status_json
        else:
            stats = partial_status_json
        rows_to_insert.append((job_id, "partial", now_iso, now_iso, stats))
    rows_to_insert.append((job_id, "succeeded", now_iso, now_iso, "{malformed json"))
    for _ in range(15):
        rows_to_insert.append((job_id, "succeeded", now_iso, now_iso, clean_json))

    with wdb.backend.transaction() as conn:
        wdb.backend.execute_many(
            """
            INSERT INTO scrape_runs (job_id, status, started_at, finished_at, stats_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows_to_insert,
            connection=conn,
        )

    resp = client.get("/api/v1/watchlists/overview", params={"watchlist_id": wl_id})
    assert resp.status_code == 200, resp.text
    runs_summary = resp.json()["runs"]
    assert runs_summary["total"] == 541
    assert runs_summary["source_error_runs"] == 525
    assert runs_summary["recent_source_error_runs"] == 0
    assert runs_summary["recent_partial"] == 0

    # Also verify the keyset-batched fallback path (used on PostgreSQL) yields the exact same count.
    batched_count = wdb._count_source_error_runs_batched(
        "j.user_id = ? AND j.watchlist_id = ?",
        [wdb.user_id, wl_id],
        batch_size=100,
    )
    assert batched_count == 525


def test_overview_includes_next_active_job_deduped_output_attention_and_304_health(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]
    cdb: CollectionsDatabase = watchlists_test_ctx["cdb"]

    wl_id = _create_watchlist(wdb, "Overview H0 Watchlist")
    quiet_src = _create_source(wdb, name="Quiet 304 Feed", url="https://example.test/quiet.xml", watchlist_id=wl_id)
    error_src = _create_source(wdb, name="Error 429 Feed", url="https://example.test/err.xml", watchlist_id=wl_id)

    future_defer = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()
    # Quiet 304 feed deferred with consec_errors=0 must be HEALTHY (ADR-109), NOT degraded.
    wdb.backend.execute(
        "UPDATE sources SET status = ?, defer_until = ?, consec_errors = 0, consec_not_modified = 6 WHERE id = ?",
        ("not_modified_backoff:7200", future_defer, quiet_src),
    )
    # Error-backed deferred feed with consec_errors>0 MUST be degraded.
    wdb.backend.execute(
        "UPDATE sources SET status = ?, defer_until = ?, consec_errors = 3, consec_not_modified = 0 WHERE id = ?",
        ("error:429", future_defer, error_src),
    )

    next_run_iso = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    job_id = _create_job(
        wdb,
        name="Morning Briefing Monitor",
        source_ids=[quiet_src, error_src],
        watchlist_id=wl_id,
        active=True,
        schedule_expr="0 7 * * *",
    )
    wdb.backend.execute(
        "UPDATE scrape_jobs SET next_run_at = ?, schedule_timezone = ? WHERE id = ?",
        (next_run_iso, "America/Los_Angeles", job_id),
    )

    run = wdb.create_run(job_id=job_id, status="succeeded")
    # Single output with BOTH expired + delivery_status=failed + audio_status=failed should count once in attention.
    expired_iso = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    cdb.create_output_artifact(
        job_id=job_id,
        run_id=int(run.id),
        type_="briefing_markdown",
        title="Multi-Issue Briefing",
        format_="md",
        storage_path="fake-briefing.md",
        metadata_json=json.dumps(
            {
                "origin": "watchlists",
                "expires_at": expired_iso,
                "delivery_status": "partially_delivered",
                "audio_briefing_status": "failed",
            }
        ),
    )

    resp = client.get("/api/v1/watchlists/overview", params={"watchlist_id": wl_id})
    assert resp.status_code == 200, resp.text
    body = resp.json()

    # H0.7: 304 quiet feed is healthy; only the 429 error-backoff feed is degraded.
    assert body["sources"]["healthy"] == 1
    assert body["sources"]["degraded"] == 1

    # H0.6: next_active_job is populated with id, next_run_at, and timezone.
    next_job = body["jobs"].get("next_active_job")
    assert next_job is not None
    assert int(next_job["id"]) == job_id
    assert next_job["next_run_at"] == next_run_iso
    assert next_job["timezone"] == "America/Los_Angeles"

    # H0.6: outputs.attention deduplicates multi-issue outputs and recognizes metadata.delivery_status.
    assert body["outputs"]["expired"] == 1
    assert body["outputs"]["delivery_issues"] == 1
    assert body["outputs"]["audio_issues"] == 1
    assert body["outputs"]["attention"] == 1


def test_sources_check_now_egress_failure_returns_structured_result_not_500(watchlists_test_ctx, monkeypatch):
    from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError

    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]
    wl_id = _create_watchlist(wdb, "Egress Watchlist")

    async def _raise_egress(*_args, **_kwargs):
        raise EgressPolicyError("HTTPS downgrade refused", reason_code="origin_mismatch")

    monkeypatch.setattr(wl_endpoints, "_core_build_source_preview", _raise_egress)
    resp = client.post(
        "/api/v1/watchlists/sources/test",
        json={"url": "https://arxiv.org/rss/cs.AI", "source_type": "rss"},
    )
    assert resp.status_code == 400, resp.text
    assert "HTTPS downgrade refused" in str(resp.json().get("detail", ""))

    async def _raise_network(*_args, **_kwargs):
        raise NetworkError("Upstream connection reset", classification="timeout")

    monkeypatch.setattr(wl_endpoints, "_core_build_source_preview", _raise_network)
    resp_net = client.post(
        "/api/v1/watchlists/sources/test",
        json={"url": "https://arxiv.org/rss/cs.AI", "source_type": "rss"},
    )
    assert resp_net.status_code == 502, resp_net.text
    assert wl_id > 0


def test_trigger_run_egress_policy_error_returns_structured_run_not_500(watchlists_test_ctx, monkeypatch):
    from tldw_Server_API.app.core.exceptions import EgressPolicyError
    from tldw_Server_API.app.core.Watchlists import pipeline as wl_pipeline

    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]
    wl_id = _create_watchlist(wdb, "Egress Run Watchlist")
    src_bad = wdb.create_source(
        name="Downgrade Feed",
        url="https://arxiv.org/rss/cs.AI",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=[],
        group_ids=[],
        watchlist_id=wl_id,
    )
    src_good = wdb.create_source(
        name="Healthy Feed",
        url="https://example.com/good.xml",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=[],
        group_ids=[],
        watchlist_id=wl_id,
    )
    job = wdb.create_job(
        name="Egress Resilience Monitor",
        description=None,
        scope_json=json.dumps({"sources": [int(src_bad.id), int(src_good.id)]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=None,
        job_filters_json=None,
        watchlist_id=wl_id,
    )

    monkeypatch.setattr(wl_pipeline, "is_test_mode", lambda: False)

    async def _fake_fetch(url, **_kwargs):
        if "arxiv.org" in url:
            raise EgressPolicyError("HTTPS downgrade refused", reason_code="origin_mismatch")
        return {
            "status": 200,
            "items": [
                {
                    "title": "Clean item",
                    "url": "https://example.com/item-1",
                    "summary": "Hello",
                    "content": "Full article text for offline egress resilience verification.",
                }
            ],
        }

    async def _fake_article(url, **_kwargs):
        return {"title": "Clean item", "content": "Full article text", "url": url}

    monkeypatch.setattr(wl_pipeline, "fetch_rss_feed_history", _fake_fetch)
    monkeypatch.setattr(wl_pipeline, "fetch_rss_feed", _fake_fetch)
    monkeypatch.setattr(wl_pipeline, "fetch_site_article", _fake_article)
    monkeypatch.setattr(wl_pipeline, "fetch_site_article_async", _fake_article)

    resp = client.post(f"/api/v1/watchlists/jobs/{int(job.id)}/run")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "partial"
    statuses = {int(s["source_id"]): s for s in body["stats"]["source_statuses"]}
    assert statuses[int(src_bad.id)]["status"] == "error"
    assert "HTTPS downgrade refused" in str(statuses[int(src_bad.id)].get("error") or "")
    assert statuses[int(src_good.id)]["items_ingested"] == 1


def test_h1_items_include_noise_and_today_since_contract(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]
    wl_id = _create_watchlist(wdb, "Reader Noise Watchlist")
    src = wdb.create_source(
        name="Feed",
        url="https://example.com/noise.xml",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=[],
        group_ids=[],
        watchlist_id=wl_id,
    )
    job = wdb.create_job(
        name="Reader Monitor",
        description=None,
        scope_json=json.dumps({"sources": [int(src.id)]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=None,
        job_filters_json=None,
        watchlist_id=wl_id,
    )
    run = wdb.create_run(int(job.id), status="succeeded")
    ingested = wdb.record_scraped_item(
        run_id=int(run.id),
        job_id=int(job.id),
        source_id=int(src.id),
        media_id=None,
        media_uuid=None,
        url="https://example.com/good",
        title="Readable Article",
        summary="Clean body",
        published_at=None,
        tags=[],
        status="ingested",
    )
    wdb.record_scraped_item(
        run_id=int(run.id),
        job_id=int(job.id),
        source_id=int(src.id),
        media_id=None,
        media_uuid=None,
        url="https://example.com/filtered",
        title="Filtered Noise",
        summary="Noise",
        published_at=None,
        tags=[],
        status="filtered",
    )
    wdb.record_scraped_item(
        run_id=int(run.id),
        job_id=int(job.id),
        source_id=int(src.id),
        media_id=None,
        media_uuid=None,
        url="https://example.com/dup",
        title="Duplicate Noise",
        summary="Dup",
        published_at=None,
        tags=[],
        status="duplicate",
    )

    resp_clean = client.get(
        "/api/v1/watchlists/items",
        params={"watchlist_id": wl_id, "include_noise": False},
    )
    assert resp_clean.status_code == 200, resp_clean.text
    assert resp_clean.json()["total"] == 1
    assert [int(i["id"]) for i in resp_clean.json()["items"]] == [int(ingested.id)]

    counts_clean = client.get(
        "/api/v1/watchlists/items/smart-counts",
        params={"watchlist_id": wl_id, "include_noise": False},
    )
    assert counts_clean.status_code == 200, counts_clean.text
    assert counts_clean.json()["all"] == 1
    assert counts_clean.json()["unread"] == 1

    future_since = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
    counts_future = client.get(
        "/api/v1/watchlists/items/smart-counts",
        params={"watchlist_id": wl_id, "include_noise": False, "today_since": future_since},
    )
    assert counts_future.status_code == 200, counts_future.text
    assert counts_future.json()["today"] == 0
    assert counts_future.json()["today_unread"] == 0


def test_h1_canonical_job_clusters_route_and_alias(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]
    wl_id = _create_watchlist(wdb, "Cluster Watchlist")
    job = wdb.create_job(
        name="Cluster Monitor",
        description=None,
        scope_json=json.dumps({}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=None,
        job_filters_json=None,
        watchlist_id=wl_id,
    )

    add_resp = client.post(f"/api/v1/watchlists/jobs/{int(job.id)}/clusters", json={"cluster_id": 77})
    assert add_resp.status_code == 200, add_resp.text
    assert add_resp.json()["job_id"] == int(job.id)
    assert add_resp.json()["cluster_id"] == 77

    list_resp = client.get(f"/api/v1/watchlists/jobs/{int(job.id)}/clusters")
    assert list_resp.status_code == 200, list_resp.text
    assert list_resp.json()["job_id"] == int(job.id)
    assert any(int(c["cluster_id"]) == 77 for c in list_resp.json()["clusters"])

    del_resp = client.delete(f"/api/v1/watchlists/jobs/{int(job.id)}/clusters/77")
    assert del_resp.status_code == 200, del_resp.text
    after = client.get(f"/api/v1/watchlists/jobs/{int(job.id)}/clusters")
    assert after.json()["clusters"] == []


def test_h1_honest_content_alerts_matching_rule_filters_batch_read_and_all_alerts(watchlists_test_ctx):
    from tldw_Server_API.app.core.Watchlists.content_alerts import _match_rule
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistContentAlertRuleRow

    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]

    # 1. Exact mode matches whole word/token inside article body, not only full blob equality
    exact_rule = WatchlistContentAlertRuleRow(
        id=1, user_id="1", watchlist_id=1, name="Exact ZeroDay", enabled=1,
        rule_kind="keyword", match_mode="exact", pattern="ransomware", severity="high",
        source_constraints_json=None, metadata_json=None, created_at="", updated_at="",
    )
    assert _match_rule(exact_rule, "Breaking: Healthcare ransomware incident reported") is not None
    assert _match_rule(exact_rule, "Anti-ransomwarex tool released") is None

    # 2. CVE & IOC rules require boundary-honest matching (CVE-2026-1234 != CVE-2026-12345; 10.0.0.1 != 10.0.0.10)
    cve_rule = WatchlistContentAlertRuleRow(
        id=2, user_id="1", watchlist_id=1, name="CVE Check", enabled=1,
        rule_kind="cve", match_mode="contains", pattern="CVE-2026-1234", severity="critical",
        source_constraints_json=None, metadata_json=None, created_at="", updated_at="",
    )
    assert _match_rule(cve_rule, "Patch now for cve-2026-1234 in edge router") is not None
    assert _match_rule(cve_rule, "Unrelated CVE-2026-12345 advisory") is None

    ioc_rule = WatchlistContentAlertRuleRow(
        id=3, user_id="1", watchlist_id=1, name="IOC IP", enabled=1,
        rule_kind="ioc", match_mode="contains", pattern="10.0.0.1", severity="high",
        source_constraints_json=None, metadata_json=None, created_at="", updated_at="",
    )
    assert _match_rule(ioc_rule, "Beacon observed from 10.0.0.1:443") is not None
    assert _match_rule(ioc_rule, "Host 10.0.0.10 and 110.0.0.1 clean") is None

    # 3. Server-side rule filters + batch mark-all-read + cross-watchlist GET /alerts
    wl1 = _create_watchlist(wdb, "Alerts WL 1")
    wl2 = _create_watchlist(wdb, "Alerts WL 2")
    r1 = wdb.create_content_alert_rule(
        watchlist_id=wl1, name="CVE Rule", rule_kind="cve", match_mode="contains",
        pattern="CVE-2026-1234", severity="critical", enabled=True,
    )
    wdb.create_content_alert_rule(
        watchlist_id=wl1, name="Keyword Rule", rule_kind="keyword", match_mode="contains",
        pattern="ai", severity="low", enabled=False,
    )
    filtered_rules = client.get(
        f"/api/v1/watchlists/{wl1}/content-alert-rules",
        params={"q": "CVE", "kind": "cve", "severity": "critical", "enabled": True},
    )
    assert filtered_rules.status_code == 200, filtered_rules.text
    assert filtered_rules.json()["total"] == 1
    assert int(filtered_rules.json()["items"][0]["id"]) == int(r1.id)

    src1 = wdb.create_source(
        name="S1", url="https://example.com/a1.xml", source_type="rss", active=True,
        settings_json=None, tags=[], group_ids=[], watchlist_id=wl1,
    )
    src2 = wdb.create_source(
        name="S2", url="https://example.com/a2.xml", source_type="rss", active=True,
        settings_json=None, tags=[], group_ids=[], watchlist_id=wl2,
    )
    r2 = wdb.create_content_alert_rule(
        watchlist_id=wl2, name="WL2 Rule", rule_kind="keyword", match_mode="contains",
        pattern="breach", severity="high", enabled=True,
    )
    j1 = wdb.create_job(
        name="J1", description=None, scope_json=json.dumps({"sources": [int(src1.id)]}),
        schedule_expr=None, schedule_timezone="UTC", active=True, max_concurrency=None,
        per_host_delay_ms=None, retry_policy_json=None, output_prefs_json=None,
        job_filters_json=None, watchlist_id=wl1,
    )
    j2 = wdb.create_job(
        name="J2", description=None, scope_json=json.dumps({"sources": [int(src2.id)]}),
        schedule_expr=None, schedule_timezone="UTC", active=True, max_concurrency=None,
        per_host_delay_ms=None, retry_policy_json=None, output_prefs_json=None,
        job_filters_json=None, watchlist_id=wl2,
    )
    run1 = wdb.create_run(int(j1.id), status="succeeded")
    run2 = wdb.create_run(int(j2.id), status="succeeded")
    i1 = wdb.record_scraped_item(
        run_id=int(run1.id), job_id=int(j1.id), source_id=int(src1.id), media_id=None,
        media_uuid=None, url="https://example.com/i1", title="CVE-2026-1234", summary="s",
        published_at=None, tags=[], status="ingested",
    )
    i2 = wdb.record_scraped_item(
        run_id=int(run2.id), job_id=int(j2.id), source_id=int(src2.id), media_id=None,
        media_uuid=None, url="https://example.com/i2", title="Major breach", summary="s",
        published_at=None, tags=[], status="ingested",
    )
    wdb.create_content_alert(
        watchlist_id=wl1, rule_id=int(r1.id), item_id=int(i1.id), run_id=int(run1.id),
        job_id=int(j1.id), source_id=int(src1.id), severity="critical", title="A1",
        snippet="CVE-2026-1234", matched_text="CVE-2026-1234", evidence={}, dedupe_key="d1",
    )
    wdb.create_content_alert(
        watchlist_id=wl2, rule_id=int(r2.id), item_id=int(i2.id), run_id=int(run2.id),
        job_id=int(j2.id), source_id=int(src2.id), severity="high", title="A2",
        snippet="breach", matched_text="breach", evidence={}, dedupe_key="d2",
    )

    all_alerts = client.get("/api/v1/watchlists/alerts", params={"status": "unread"})
    assert all_alerts.status_code == 200, all_alerts.text
    assert all_alerts.json()["total"] == 2

    mark_resp = client.post(f"/api/v1/watchlists/{wl1}/alerts/mark-all-read", json={})
    assert mark_resp.status_code == 200, mark_resp.text
    assert mark_resp.json()["updated"] == 1

    remaining_unread = client.get("/api/v1/watchlists/alerts", params={"status": "unread"})
    assert remaining_unread.status_code == 200
    assert remaining_unread.json()["total"] == 1
    assert int(remaining_unread.json()["items"][0]["watchlist_id"]) == wl2


def test_h1_templates_expose_read_only_and_is_published(watchlists_test_ctx, monkeypatch):
    from tldw_Server_API.app.core.Watchlists import template_store

    client: TestClient = watchlists_test_ctx["client"]
    monkeypatch.setattr(template_store, "is_single_user_mode", lambda: False)

    resp = client.get("/api/v1/watchlists/templates")
    assert resp.status_code == 200, resp.text
    items = resp.json()["items"]
    assert len(items) > 0
    published = next((t for t in items if t.get("is_published")), None)
    assert published is not None
    assert published["read_only"] is True

    detail = client.get(f"/api/v1/watchlists/templates/{published['name']}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["is_published"] is True
    assert detail.json()["read_only"] is True


def test_h1_sources_health_status_paused_count_and_group_source_count(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]
    wl_id = _create_watchlist(wdb, "Health Filter Watchlist")
    grp = wdb.create_group(name="Security Feeds", description=None, parent_group_id=None)

    s_healthy = wdb.create_source(
        name="Healthy Feed", url="https://example.com/h.xml", source_type="rss", active=True,
        settings_json=None, tags=[], group_ids=[int(grp.id)], watchlist_id=wl_id,
    )
    s_paused = wdb.create_source(
        name="Paused Feed", url="https://example.com/p.xml", source_type="rss", active=False,
        settings_json=None, tags=[], group_ids=[int(grp.id)], watchlist_id=wl_id,
    )
    wdb.update_source_scrape_meta(int(s_paused.id), status="paused:404", consec_errors=5)

    s_error = wdb.create_source(
        name="Error Feed", url="https://example.com/e.xml", source_type="rss", active=True,
        settings_json=None, tags=[], group_ids=[], watchlist_id=wl_id,
    )
    wdb.update_source_scrape_meta(int(s_error.id), status="error:timeout", consec_errors=2)

    s_inactive = wdb.create_source(
        name="Inactive Feed", url="https://example.com/i.xml", source_type="rss", active=False,
        settings_json=None, tags=[], group_ids=[], watchlist_id=wl_id,
    )

    resp_paused = client.get(
        "/api/v1/watchlists/sources",
        params={"watchlist_id": wl_id, "health_status": "paused"},
    )
    assert resp_paused.status_code == 200, resp_paused.text
    assert resp_paused.json()["total"] == 1
    assert resp_paused.json()["paused_count"] == 1
    assert [int(s["id"]) for s in resp_paused.json()["items"]] == [int(s_paused.id)]

    resp_healthy = client.get(
        "/api/v1/watchlists/sources",
        params={"watchlist_id": wl_id, "health_status": "healthy"},
    )
    assert resp_healthy.status_code == 200, resp_healthy.text
    assert resp_healthy.json()["paused_count"] == 1
    assert [int(s["id"]) for s in resp_healthy.json()["items"]] == [int(s_healthy.id)]

    resp_error = client.get(
        "/api/v1/watchlists/sources",
        params={"watchlist_id": wl_id, "health_status": "error"},
    )
    assert [int(s["id"]) for s in resp_error.json()["items"]] == [int(s_error.id)]

    resp_inactive = client.get(
        "/api/v1/watchlists/sources",
        params={"watchlist_id": wl_id, "health_status": "inactive"},
    )
    assert [int(s["id"]) for s in resp_inactive.json()["items"]] == [int(s_inactive.id)]

    resp_groups = client.get("/api/v1/watchlists/groups", params={"watchlist_id": wl_id})
    assert resp_groups.status_code == 200, resp_groups.text
    grp_item = next(g for g in resp_groups.json()["items"] if int(g["id"]) == int(grp.id))
    assert grp_item["source_count"] == 2


def test_h2_2_output_soft_delete_origin_check_and_restore(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]
    cdb: CollectionsDatabase = watchlists_test_ctx["cdb"]

    wl_id = _create_watchlist(wdb, "Output Delete Watchlist")
    src_id = _create_source(wdb, name="Out Feed", url="https://example.test/out.xml", watchlist_id=wl_id)
    job_id = _create_job(wdb, name="Out Job", source_ids=[src_id], watchlist_id=wl_id)
    run = wdb.create_run(job_id=job_id, status="succeeded")

    wl_out = cdb.create_output_artifact(
        type_="watchlist_briefing",
        title="Watchlist Brief",
        format_="md",
        storage_path="wl_brief.md",
        metadata_json=json.dumps({"origin": "watchlists", "job_id": job_id, "run_id": int(run.id)}),
        job_id=job_id,
        run_id=int(run.id),
    )
    other_out = cdb.create_output_artifact(
        type_="collection_digest",
        title="Collection Digest",
        format_="md",
        storage_path="col_digest.md",
        metadata_json=json.dumps({"origin": "collections"}),
    )

    # Origin check: non-watchlists outputs cannot be deleted via /watchlists/outputs/{id}
    blocked = client.delete(f"/api/v1/watchlists/outputs/{int(other_out.id)}")
    assert blocked.status_code == 404

    # Soft-delete watchlist output
    deleted = client.delete(f"/api/v1/watchlists/outputs/{int(wl_out.id)}")
    assert deleted.status_code == 200, deleted.text
    del_body = deleted.json()
    assert del_body["success"] is True
    assert del_body["output_id"] == int(wl_out.id)
    assert del_body["restore_window_seconds"] > 0

    # Soft-deleted output is hidden from GET and list
    assert client.get(f"/api/v1/watchlists/outputs/{int(wl_out.id)}").status_code == 404
    listed = client.get("/api/v1/watchlists/outputs")
    assert all(int(o["id"]) != int(wl_out.id) for o in listed.json()["items"])

    # Restore brings it back cleanly (and non-watchlists outputs cannot be restored via watchlists route)
    assert client.post(f"/api/v1/watchlists/outputs/{int(other_out.id)}/restore").status_code == 404
    restored = client.post(f"/api/v1/watchlists/outputs/{int(wl_out.id)}/restore")
    assert restored.status_code == 200, restored.text
    assert int(restored.json()["id"]) == int(wl_out.id)
    assert client.get(f"/api/v1/watchlists/outputs/{int(wl_out.id)}").status_code == 200


def test_h2_2_list_job_runs_supports_status_filter(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]

    wl_id = _create_watchlist(wdb, "Job Runs Status Filter")
    src_id = _create_source(wdb, name="Run Feed", url="https://example.test/runs.xml", watchlist_id=wl_id)
    job_id = _create_job(wdb, name="Run Job", source_ids=[src_id], watchlist_id=wl_id)

    r_ok = wdb.create_run(job_id=job_id, status="succeeded")
    r_fail = wdb.create_run(job_id=job_id, status="failed")
    r_part = wdb.create_run(job_id=job_id, status="partial")

    resp = client.get(f"/api/v1/watchlists/jobs/{job_id}/runs", params={"status": "failed,partial"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total"] == 2
    assert {int(r["id"]) for r in body["items"]} == {int(r_fail.id), int(r_part.id)}
    assert int(r_ok.id) not in {int(r["id"]) for r in body["items"]}


def test_h2_2_sources_export_supports_watchlist_id_filter(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]

    wl_a = _create_watchlist(wdb, "OPML Scope A")
    wl_b = _create_watchlist(wdb, "OPML Scope B")
    _create_source(wdb, name="Alpha Feed", url="https://alpha.example.test/rss.xml", watchlist_id=wl_a)
    _create_source(wdb, name="Beta Feed", url="https://beta.example.test/rss.xml", watchlist_id=wl_b)

    resp = client.get("/api/v1/watchlists/sources/export", params={"watchlist_id": wl_a})
    assert resp.status_code == 200, resp.text
    assert "alpha.example.test/rss.xml" in resp.text
    assert "beta.example.test/rss.xml" not in resp.text


def test_h2_2_delete_watchlist_pauses_active_monitors_and_restore_reenables_only_those(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]

    wl_id = _create_watchlist(wdb, "Transactional Pause Watchlist")
    src_id = _create_source(wdb, name="Pause Feed", url="https://pause.example.test/rss.xml", watchlist_id=wl_id)
    active_job = _create_job(wdb, name="Active Monitor", source_ids=[src_id], watchlist_id=wl_id, active=True)
    paused_job = _create_job(wdb, name="Already Paused Monitor", source_ids=[src_id], watchlist_id=wl_id, active=False)

    deleted = client.delete(f"/api/v1/watchlists/{wl_id}")
    assert deleted.status_code == 200, deleted.text
    assert bool(wdb.get_job(active_job).active) is False
    assert bool(wdb.get_job(paused_job).active) is False

    restored = client.post(f"/api/v1/watchlists/{wl_id}/restore")
    assert restored.status_code == 200, restored.text
    assert bool(wdb.get_job(active_job).active) is True
    assert bool(wdb.get_job(paused_job).active) is False


def test_h2_1_settings_endpoint_exposes_require_include_default(watchlists_test_ctx):
    client: TestClient = watchlists_test_ctx["client"]

    resp = client.get("/api/v1/watchlists/settings")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "require_include_default" in body
    assert isinstance(body["require_include_default"], bool)


def test_h2_preview_job_skips_source_on_network_error_without_500(watchlists_test_ctx, monkeypatch):
    from tldw_Server_API.app.core.exceptions import NetworkError

    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]
    wl_id = _create_watchlist(wdb, "Preview Network Error Watchlist")
    src_id = _create_source(wdb, name="Unreachable Feed", url="https://unreachable.example.test/feed.xml", watchlist_id=wl_id)
    job_id = _create_job(wdb, name="Preview Job", source_ids=[src_id], watchlist_id=wl_id)

    async def _raise_network_error(*_args, **_kwargs):
        raise NetworkError("DNSResolutionError")

    monkeypatch.setattr(wl_endpoints, "_is_test_mode", lambda: False)
    monkeypatch.setattr(wl_endpoints, "fetch_rss_feed", _raise_network_error)

    resp = client.post(f"/api/v1/watchlists/jobs/{job_id}/preview", params={"limit": 20, "per_source": 5})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["items"] == []
    assert body["total"] == 0


def test_overview_offers_run_now_only_for_feed_monitors(watchlists_test_ctx):
    """"Run now" starts a feed briefing, which a manual paper check never makes."""
    client: TestClient = watchlists_test_ctx["client"]
    wdb: WatchlistsDatabase = watchlists_test_ctx["wdb"]
    wl_id = _create_watchlist(wdb, "Papers and feeds")

    def add(name: str, hours: int) -> tuple[int, str]:
        job_id = _create_job(wdb, name=name, source_ids=[], watchlist_id=wl_id, schedule_expr="0 7 * * *")
        due = (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()
        wdb.backend.execute("UPDATE scrape_jobs SET next_run_at = ? WHERE id = ?", (due, job_id))
        return job_id, due

    def jobs() -> dict:
        resp = client.get("/api/v1/watchlists/overview", params={"watchlist_id": wl_id})
        assert resp.status_code == 200, resp.text
        return resp.json()["jobs"]

    papers, soonest = add("Paper monitor", 1)
    wdb.backend.execute(
        "UPDATE scrape_jobs SET scope_json = ? WHERE id = ?", (json.dumps({"academic_monitor_id": "m1"}), papers)
    )
    assert jobs()["next_active_job"] is None
    feed, _ = add("Feed monitor", 2)
    summary = jobs()
    assert summary["next_active_job"]["id"] == feed
    assert (summary["total"], summary["active"], summary["next_run_at"]) == (2, 2, soonest)
