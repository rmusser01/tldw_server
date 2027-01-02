"""Mounted owner-scoped Reports and real Radar coverage history."""

from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.tests.Watchlists.test_radar_api import API
from tldw_Server_API.tests.Watchlists.test_radar_api import client as client
from tldw_Server_API.tests.Watchlists.test_radar_store import database as database
from tldw_Server_API.tests.Watchlists.test_radar_store import spec

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_full_fixtures"]
pytestmark = pytest.mark.integration


def seed(db: WatchlistsDatabase, name: str = "Trends") -> dict:
    """Commit a completed, current-revision provider window."""
    store = RadarStore(db)
    row = store.create(spec(db.create_watchlist(name=name).id), f"trend-check-{name}")
    db.set_job_schedule_id(row["job_id"], "test")
    row = store.activate(row["id"], 1, "test", "2026-12-15T00:00:00+00:00")
    now = datetime.now(timezone.utc)
    slot = {"trigger": "manual", "slot": "manual:compare", "generation": "test"}
    run, _ = store.admit(row, slot, now)
    papers = [
        {
            "provider": "openalex",
            "record_id": f"W{i}",
            "title": f"{name} article {i}",
            "aliases": {"openalex": f"W{i}"},
            "published_at": (now.date() - timedelta(days=1 if i < 6 else 12)).isoformat(),
        }
        for i in range(11)
    ]
    end = now.date().isoformat()
    store.save_page(row, run, "openalex", 0, {"watermark": end}, papers, baseline=False, reset=True)
    info = {"start": (now.date() - timedelta(days=14)).isoformat(), "end": end, "status": "complete", "baseline": False}
    stats = {"revision": 1, "occurrence": slot, "providers": {"openalex": info}, "status": "succeeded"}
    store.finish(row, run, stats, now, None, {})
    return row


def test_coverage_is_owner_and_revision_scoped(database):
    """SQLite and PostgreSQL must read the same topic and omit previous criteria."""
    from tldw_Server_API.app.core.DB_Management.research_radar_trends import TrendStore

    seed(database, "Earlier title")
    row = seed(database)
    store = TrendStore(database)
    papers = store.snapshot(row["id"])[0]["papers"]
    assert {paper["title"] for paper in papers} == {f"Trends article {i}" for i in range(11)}
    with pytest.raises(KeyError):
        TrendStore(WatchlistsDatabase("2", backend=database.backend)).snapshot(row["id"])
    radar = RadarStore(database)
    radar.change(row["id"], 1, {**row["spec"], "query": {"text": "rice", "providers": ["openalex"]}}, "pending")
    database.set_job_schedule_id(row["job_id"], "new")
    radar.activate(row["id"], 2, "new", "2026-12-15T00:00:00+00:00")
    fresh = store.snapshot(row["id"])[0]
    assert fresh["papers"] == fresh["runs"] == []


def test_reports_are_explicit_private_and_bounded(client, tmp_path, monkeypatch):
    """The route is optional, requires a readable monitor and never exposes abstracts."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = WatchlistsDatabase.for_user(7)
    client.app.state.db = db
    row = seed(db)
    path = API + f"/monitors/{row['id']}/trends"
    monkeypatch.delenv("RESEARCH_RADAR_TRENDS_ENABLED", raising=False)
    assert client.get(path).status_code == 404
    monkeypatch.setenv("RESEARCH_RADAR_TRENDS_ENABLED", "1")
    assert client.get(API + "/monitors").json()["settings"]["trends_enabled"]
    response = client.get(path)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    result = response.json()
    assert result["monitor_id"] == row["id"]
    assert result["relative_change"] == 0.2
    assert result["current"]["count"] == 6
    assert "abstract" not in str(result["papers"])
    assert client.get(path + "?days=30").json()["relative_change"] is None
    assert client.get(path + "?days=8").status_code == 422
    assert client.get(path + "?offset=-1").status_code == 422
    assert client.get(path, headers={"X-TLDW-Expected-User-ID": "12"}).status_code == 412
    RadarStore(db).change(row["id"], 1, row["spec"], "paused")
    assert client.get(path).status_code == 404
