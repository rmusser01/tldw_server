"""Exercise on-demand expansion through the mounted Watchlists routes."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.tests.Watchlists.test_radar_api import API
from tldw_Server_API.tests.Watchlists.test_radar_api import client as client
from tldw_Server_API.tests.Watchlists.test_radar_handoff_api import seed

pytestmark = pytest.mark.integration
BODY = {"intent": "  drought and yield  ", "mode": "similar"}
STALE = {"X-TLDW-Expected-User-ID": "12"}


@pytest.fixture
def catalog(tmp_path, monkeypatch, client):
    """Use the same retained observations as the Workspace handoff."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = WatchlistsDatabase.for_user(7)
    client.app.state.db = db
    monitor, pairs = seed(db)
    path = API + "/matches/{match_id}/observations/{observation_id}".format(**pairs[0])
    return db, monitor, path


def test_asserted_account_required_when_reading_handoff_link(client, catalog):
    _, _, path = catalog
    assert client.get(path).status_code == 200
    assert client.get(path).headers.get("cache-control") == "no-store"
    assert client.get(path, headers=STALE).status_code == 412


def test_exploration_off_is_independent_of_handoff(client, catalog, monkeypatch):
    _, _, path = catalog
    monkeypatch.delenv("RESEARCH_RADAR_FIRECRAWL_ENABLED", raising=False)
    assert client.get(API + "/monitors").json()["settings"]["exploration_enabled"] is False
    assert client.post(path + "/explore", json=BODY).status_code == 404
    assert client.get(path).status_code == 200
    assert client.get(path).headers.get("cache-control") == "no-store"


@pytest.fixture
def provider(monkeypatch):
    """Mock at the sole outbound boundary, with no provider credentials."""
    from tldw_Server_API.app.core.Third_Party import firecrawl_research

    reader = AsyncMock(
        return_value={
            "success": True,
            "truncated": False,
            "poolSize": 2,
            "results": [
                {"paperId": "100", "primaryId": "doi:10.1234/study1", "title": "Seed"},
                {"paperId": "200", "primaryId": "pmid:321", "title": "Neighbor", "score": 0.75},
            ],
        }
    )
    monkeypatch.setattr(firecrawl_research, "enabled", lambda: True)
    monkeypatch.setattr(firecrawl_research, "related_papers", reader)
    return reader


def test_directions_are_explicit_and_do_not_change_membership(client, catalog, provider):
    db, _, path = catalog
    before = RadarStore(db).matches(watchlist_id=1, run_id=None)
    assert client.get(API + "/monitors").json()["settings"]["exploration_enabled"]
    original = client.get(path).json()
    provider.assert_not_awaited()
    for mode in ("similar", "citers", "references"):
        response = client.post(path + "/explore", json={**BODY, "mode": mode})
        assert response.status_code == 200, response.text
        assert response.headers["cache-control"] == "no-store"
        result = response.json()
        assert result["observation_id"] == original["id"]
        assert result["mode"] == mode and result["status"] == "ok"
        assert result["seed_id"] == "doi:10.1234/study1"
        assert [i["primary_id"] for i in result["items"]] == ["pmid:321"]
        provider.assert_awaited_with(seed_id="doi:10.1234/study1", mode=mode, intent="drought and yield", limit=10)
    assert provider.await_count == 3
    assert client.get(path).json() == original
    assert RadarStore(db).matches(watchlist_id=1, run_id=None) == before


def test_invalid_or_unauthorized_requests_do_not_leave_server(client, catalog, provider):
    db, _, path = catalog
    endpoint = path + "/explore"
    for bad in (
        {"intent": " "},
        {"intent": "q" * 257},
        {"mode": "watch"},
        {"url": "https://example.org"},
        {"limit": True},
        {"limit": 0},
        {"limit": 21},
        {"owner_id": 7},
        {"seed_id": "pmid:123"},
    ):
        assert client.post(endpoint, json={**BODY, **bad}).status_code == 422
    assert client.post(endpoint, json=BODY, headers=STALE).status_code == 412
    client.app.state.scope = ["write"]
    assert client.post(endpoint, json=BODY).status_code == 403
    client.app.state.scope = ["read"]
    client.app.state.db = WatchlistsDatabase("8", backend=db.backend)
    assert client.post(endpoint, json=BODY).status_code == 404
    provider.assert_not_awaited()


def test_purged_during_lookup_drops_results(client, catalog, provider):
    db, monitor, path = catalog

    async def revoke(**kwargs):
        store = RadarStore(db)
        store.change(monitor["id"], 1, monitor["spec"], "deleted")
        store.purge(monitor["id"], 2)
        return provider.return_value

    provider.side_effect = revoke
    response = client.post(path + "/explore", json=BODY)
    assert response.status_code == 404 and "Neighbor" not in response.text
    assert client.post(path + "/explore", json=BODY).status_code == 404
    provider.assert_awaited_once()


def test_provider_miss_and_failure_are_distinct_from_no_results(client, catalog, provider):
    from tldw_Server_API.app.core.Third_Party.firecrawl_research import FirecrawlError

    _, _, path = catalog
    endpoint = path + "/explore"
    provider.return_value = {"success": True, "truncated": False, "poolSize": 0, "results": []}
    assert client.post(endpoint, json=BODY).json()["status"] == "ok"
    provider.side_effect = FirecrawlError(404)
    assert client.post(endpoint, json=BODY).json()["status"] == "not_indexed"
    for code in (429, 502, 503, 504):
        provider.side_effect = FirecrawlError(code)
        response = client.post(endpoint, json=BODY)
        assert response.status_code == code
        assert "drought" not in response.text


def test_frozen_card_uses_retained_aliases_outside_live_window(client, catalog, provider):
    """A newer record can introduce a higher-priority ID without replacing a frozen seed."""
    db, monitor, path = catalog
    store = RadarStore(db)
    run, _ = store.admit(
        monitor, {"trigger": "manual", "generation": "g", "slot": "manual:new"}, datetime.now(timezone.utc)
    )
    version, _ = store.progress(monitor, "openalex")
    records = [
        {
            "provider": "openalex",
            "record_id": f"rev-{i}",
            "title": f"Paper {i}",
            "aliases": {"doi": "10.1234/study1", "openalex": "W1", "arxiv": "2401.12345"},
        }
        for i in range(101)
    ]
    records.append({"provider": "openalex", "record_id": "W5", "title": "Unlinked", "aliases": {"openalex": "W5"}})
    store.save_page(monitor, run, "openalex", version, {}, records, baseline=False)
    match, frozen = path.split("/observations/")
    live = client.get(match).json()["observations"]
    assert frozen not in {row["id"] for row in live}
    provider.return_value["results"].append(
        {"paperId": "300", "primaryId": "arxiv:2401.12345", "title": "Seed via new ID"}
    )
    provider.return_value["results"].append({"paperId": "400", "primaryId": "unknown:777", "title": "Unavailable"})
    result = client.post(path + "/explore", json=BODY).json()
    assert result["seed_id"] == "doi:10.1234/study1"
    assert [item["paper_id"] for item in result["items"]] == ["200"]
    assert result["unlinked_count"] == 1 and result["truncated"]
    latest = match + "/observations/" + live[0]["id"]
    assert client.post(latest + "/explore", json=BODY).json()["seed_id"] == "arxiv:2401.12345"
    assert provider.await_count == 2

    other = next(row for row in store.matches(run_id=run, watchlist_id=None) if row["title"] == "Unlinked")
    target = API + "/matches/" + other["id"] + "/observations/"
    unsupported = target + store.match(other["id"])["observations"][0]["id"]
    assert client.post(unsupported + "/explore", json=BODY).json()["status"] == "unsupported_seed"
    assert client.post(target + frozen + "/explore", json=BODY).status_code == 404
    assert provider.await_count == 2


def test_partial_and_failed_lookups_leave_daily_selection_intact(client, tmp_path, monkeypatch, provider):
    """Read a real frozen selection across the rehearsal's two scheduled slots."""
    from tldw_Server_API.app.core.DB_Management.research_radar_briefings import BriefingStore
    from tldw_Server_API.app.core.Third_Party.firecrawl_research import FirecrawlError
    from tldw_Server_API.tests.Watchlists.radar_rehearsal import seed as daily

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = WatchlistsDatabase.for_user(1)
    client.app.state.db = db
    daily(db)
    store = BriefingStore(db)
    key = store.pending(datetime(2027, 1, 1, tzinfo=timezone.utc))[0]
    frozen = store.get(key)
    paper = frozen["selected"][0]
    path = API + f"/matches/{paper['id']}/observations/{paper['observation']['id']}/explore"
    provider.return_value["truncated"] = True
    assert client.post(path, json=BODY).json()["truncated"]
    assert store.get(key) == frozen
    provider.side_effect = FirecrawlError(504)
    assert client.post(path, json=BODY).status_code == 504
    assert store.get(key) == frozen
