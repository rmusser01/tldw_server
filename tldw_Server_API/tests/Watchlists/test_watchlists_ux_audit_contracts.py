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
