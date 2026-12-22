"""A10 exercises the mounted citation API and counted daily worker against isolated data."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore
from tldw_Server_API.app.core.DB_Management.research_radar_briefings import BriefingStore
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.exceptions import ThirdPartyHTTPStatusError
from tldw_Server_API.app.core.Third_Party import OpenAlex
from tldw_Server_API.app.core.Watchlists import academic_monitor as radar
from tldw_Server_API.app.services import research_radar_monitors as service
from tldw_Server_API.tests.Watchlists.test_radar_api import API
from tldw_Server_API.tests.Watchlists.test_radar_api import client as client
from tldw_Server_API.tests.Watchlists.test_radar_exploration_api import STALE
from tldw_Server_API.tests.Watchlists.test_radar_exploration_api import catalog as catalog

pytestmark = pytest.mark.integration
FLAG = "RESEARCH_RADAR_CITATIONS_ENABLED"
BODY = {"schedule": {"local_time": "08:00", "timezone": "UTC"}, "works_per_run": 2, "initial_days": 7}


def work(number, doi=None):
    return {
        "id": f"https://openalex.org/W{number}",
        "title": f"Study {number}",
        "doi": doi or f"10.1234/work{number}",
        "publication_date": "2026-10-03",
        "referenced_works": ["https://openalex.org/W1"],
        "primary_location": {"license": "cc-by"},
    }


@pytest.fixture
def follow(client, catalog, monkeypatch):
    db, origin, path = catalog
    monkeypatch.setenv(FLAG, "1")
    state = SimpleNamespace(
        db=db,
        store=RadarStore(db),
        origin=origin,
        path=path + "/citation-watch",
        calls=[],
        data=[work(4), work(5), work(6)],
        now=datetime(2026, 10, 3, 12, tzinfo=timezone.utc),
        fault=None,
    )
    monkeypatch.setattr(radar, "now", lambda: state.now)
    monkeypatch.setattr(radar, "publish_selection", AsyncMock())

    def attach(store, row):
        if row["status"] != "pending":
            return row
        generation = f"follow-{row['revision']}"
        db.set_job_schedule_id(row["job_id"], generation)
        return store.activate(
            row["id"], row["revision"], generation, radar.next_due(row["spec"]["schedule"], state.now).isoformat()
        )

    monkeypatch.setattr(service, "attach_monitor", attach)

    def fetch(**kwargs):
        params = kwargs["params"]
        state.calls.append(params)
        if state.fault:
            return state.fault()
        size = params["per_page"]
        start = (params["page"] - 1) * size
        return {"meta": {"count": len(state.data), "page": params["page"]}, "results": state.data[start : start + size]}

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", fetch)
    return state


def preview(client, follow):
    result = client.post(follow.path + "/preview", json=BODY)
    assert result.status_code == 200, result.text
    assert result.headers["cache-control"] == "no-store"
    return result.json()


def confirm(client, follow):
    data = preview(client, follow)
    body = {**BODY, "preview_token": data["preview_token"], "confirm": True}
    result = client.post(follow.path, json=body)
    assert result.status_code == 200, result.text
    follow.calls.clear()
    return result.json()


def test_preview_confirms_only_the_counted_incoming_edge(client, follow):
    assert client.get(API + "/monitors").json()["settings"]["citations_enabled"]
    data = preview(client, follow)
    assert data["seed_id"] == "W1" and data["direction"] == "citers" and data["depth"] == 1
    assert data["watchlist_id"] == follow.origin["watchlist_id"] and data["provider"] == "openalex"
    assert data["requests_per_run"] == 1 and data["works_per_run"] == 2 and data["initial_days"] == 7
    assert data["truncated"] and data["status"] == "more" and data["next_run_at"]
    assert [r["title"] for r in data["results"]] == ["Study 4", "Study 5"]
    assert len(follow.store.list_monitors()) == 1
    (params,) = follow.calls
    assert "search" not in params and "referenced_works:W1" in params["filter"].split(",")
    body = {**BODY, "preview_token": data["preview_token"], "confirm": True}
    for change in (
        {"works_per_run": 1},
        {"initial_days": 2},
        {"schedule": {**BODY["schedule"], "local_time": "10:00"}},
        {"confirm": False},
        {"preview_token": data["preview_token"][:12]},
        {"watchlist_id": 9},
    ):
        assert client.post(follow.path, json={**body, **change}).status_code == 422
    first = client.post(follow.path, json=body).json()
    assert first["status"] == "active" and first["spec"]["citation"]["openalex_id"] == "W1"
    assert client.post(follow.path, json=body).json()["id"] == first["id"]
    assert len(follow.calls) == 1 and len(follow.store.list_monitors()) == 2
    for change in ({"query": {"providers": ["openalex"], "text": "hijack"}}, {"limits": {"works_per_run": 500}}):
        assert client.patch(API + "/monitors/" + first["id"], json={"revision": 1, **change}).status_code == 422


def test_disabled_unauthorized_or_forged_input_never_calls_provider(client, follow, monkeypatch):
    target = follow.path + "/preview"
    monkeypatch.delenv(FLAG)
    assert client.post(target, json=BODY).status_code == 404
    monkeypatch.setenv(FLAG, "1")
    for change in (
        {"provider": "firecrawl"},
        {"seed_id": "W2"},
        {"owner_id": 7},
        {"depth": 2},
        {"direction": "references"},
        {"initial_days": 0},
        {"works_per_run": 0},
        {"works_per_run": 51},
    ):
        assert client.post(target, json={**BODY, **change}).status_code == 422
    assert client.post(target, json=BODY, headers=STALE).status_code == 412
    client.app.state.scope = ["read"]
    assert (
        client.post(
            follow.path, json={**BODY, "confirm": True, "preview_token": str(follow.now.timestamp())}
        ).status_code
        == 403
    )
    client.app.state.scope = ["write"]
    assert client.post(target, json=BODY).status_code == 403
    client.app.state.scope = ["read"]
    client.app.state.db = WatchlistsDatabase("8", backend=follow.db.backend)
    assert client.post(target, json=BODY).status_code == 404
    assert not follow.calls


async def test_quiet_baseline_restart_overlap_cycles_and_daily_replay(client, follow):
    row = confirm(client, follow)
    job = row["job_id"]
    first = await radar.check_now(follow.db, job, "first")
    assert first["status"] == "partial" and first["new_count"] == 0
    assert not follow.store.progress(follow.store.get(row["id"]), "openalex")[1].get("watermark")
    reopened = WatchlistsDatabase("7", backend=follow.db.backend)
    second = await radar.check_now(reopened, job, "second")
    assert second["status"] == "succeeded" and second["new_count"] == 0
    assert [call["page"] for call in follow.calls] == [1, 2]
    assert follow.store.progress(follow.store.get(row["id"]), "openalex")[1]["watermark"] == "2026-10-03"
    follow.now += timedelta(days=1)
    follow.data = [work(1, "10.1234/study1"), work(7)]
    occurrence = {"generation": "follow-1", "slot": "2026-10-04", "trigger": "scheduled"}
    result = await radar.execute(reopened, job, occurrence)
    assert result["new_count"] == 1
    assert [r["title"] for r in BriefingStore(reopened).get(result["academic_briefing_id"])["selected"]] == ["Study 7"]
    # The overlap reaches back to the first window, but never behind it.
    assert "from_publication_date:2026-09-27" in follow.calls[-1]["filter"]
    replay = await radar.execute(reopened, job, occurrence)
    assert replay["run_id"] == result["run_id"] and len(follow.calls) == 3
    follow.data = [work(8, "10.1234/study1"), work(7)]
    assert (await radar.check_now(reopened, job, "overlap"))["new_count"] == 0
    assert all(r["title"] != "Study 8" for r in follow.store.matches(watchlist_id=row["watchlist_id"], run_id=None))


async def test_incomplete_pages_and_backoff_never_advance(client, follow):
    row = confirm(client, follow)
    job = row["job_id"]
    follow.fault = lambda: {"meta": {"count": 2}, "results": [work(8)]}
    missing = await radar.check_now(follow.db, job, "short")
    assert missing["providers"]["openalex"]["status"] == "incomplete"
    follow.fault = lambda: {"meta": {"count": 1}, "results": [{**work(8), "referenced_works": []}]}
    bad = await radar.check_now(follow.db, job, "edge")
    assert bad["status"] == "failed" and not bad["complete_empty"]

    def limited():
        raise ThirdPartyHTTPStatusError(429, retry_after="60")

    follow.fault = limited
    for key in ["quota", "backoff"]:
        stats = await radar.check_now(follow.db, job, key)
        assert stats["providers"]["openalex"]["status"] == "rate_limited"
    assert len(follow.calls) == 3 and not follow.store.progress(follow.store.get(row["id"]), "openalex")[1].get(
        "watermark"
    )


async def test_seed_purged_midflight_prevents_commit_and_further_egress(client, follow):
    row = confirm(client, follow)

    def purge():
        origin = follow.origin
        follow.store.change(origin["id"], 1, origin["spec"], "deleted")
        follow.store.purge(origin["id"], 2)
        return {"meta": {"count": 1}, "results": [work(12)]}

    follow.fault = purge
    stats = await radar.check_now(follow.db, row["job_id"], "purge")
    assert stats["status"] == "cancelled"
    assert not follow.store.matches(watchlist_id=row["watchlist_id"], run_id=None)
    next_run = await radar.check_now(follow.db, row["job_id"], "again")
    assert next_run["status"] == "failed" and len(follow.calls) == 1


async def test_disabled_watch_and_invalid_preview_never_claim_coverage(client, follow, monkeypatch):
    """Unverified responses cannot authorize a watch. A disabled worker cannot send a request."""
    follow.fault = lambda: {"meta": {"count": 1}, "results": [{**work(9), "referenced_works": ["W2"]}]}
    data = preview(client, follow)
    assert data["preview_token"] is None and data["truncated"] and data["results"] == []
    follow.fault = None
    row = confirm(client, follow)
    monkeypatch.setenv(FLAG, "0")
    result = await radar.check_now(follow.db, row["job_id"], "disabled")
    assert result["providers"]["openalex"]["status"] == "disabled" and not follow.calls
    assert client.get(API + "/monitors").json()["settings"]["citations_enabled"] is False


async def test_dense_window_recovery_honors_one_request_even_without_rows(client, follow, monkeypatch):
    """A window split is a paid page even when it emits zero records."""
    row = confirm(client, follow)
    follow.fault = lambda: {"meta": {"count": 12000}, "results": [work(8), work(9)]}
    with monkeypatch.context() as patch:

        def crash(*args):
            raise OSError("crash after page commit")

        patch.setattr(RadarStore, "finish", crash)
        with pytest.raises(OSError):
            await radar.check_now(follow.db, row["job_id"], "dense")
    assert len(follow.calls) == 1
    follow.now += timedelta(minutes=16)
    result = await radar.check_now(follow.db, row["job_id"], "dense")
    assert result["status"] == "partial" and result["items_found"] == 0
    assert len(follow.calls) == 1


async def test_pause_resume_and_purge_retain_only_independent_evidence(client, follow):
    """Ordinary lifecycle controls preserve a partial baseline and never purge the seed."""
    watch = confirm(client, follow)
    path = API + "/monitors/" + watch["id"]
    await radar.check_now(follow.db, watch["job_id"], "start")
    paused = client.patch(path, json={"revision": 1, "paused": True})
    assert paused.json()["status"] == "paused"
    with pytest.raises(RuntimeError, match="inactive_monitor"):
        await radar.check_now(follow.db, watch["job_id"], "blocked")
    assert len(follow.calls) == 1
    resumed = client.patch(path, json={"revision": 2, "paused": False})
    assert resumed.json()["status"] == "active"
    result = await radar.check_now(follow.db, watch["job_id"], "resume")
    assert result["status"] == "succeeded" and follow.calls[-1]["page"] == 2
    assert client.delete(path, params={"revision": 3}).json()["status"] == "deleted"
    assert client.post(path + "/purge", json={"revision": 4, "confirm": True}).status_code == 200
    assert client.get(path).status_code == 404
    remaining = follow.store.matches(watchlist_id=watch["watchlist_id"], run_id=None)
    assert sorted(m["title"] for m in remaining) == ["Study 1", "Study 2", "Study 3"]


def test_approval_cannot_move_between_two_retained_papers(client, follow):
    """A valid credential for one observation fails for the same owner's other paper."""
    sample = preview(client, follow)
    other = next(
        m for m in follow.store.matches(watchlist_id=sample["watchlist_id"], run_id=None) if m["title"] == "Study 2"
    )
    observation = follow.store.match(other["id"])["observations"][0]["id"]
    path = f"{API}/matches/{other['id']}/observations/{observation}/citation-watch"
    proof = {**BODY, "preview_token": sample["preview_token"], "confirm": True}
    assert client.post(path, json=proof).status_code == 422
    assert client.post(follow.path, json=proof).status_code == 200
    amended = {**BODY, "works_per_run": 3}
    again = client.post(follow.path + "/preview", json=amended).json()
    assert (
        client.post(follow.path, json={**proof, **amended, "preview_token": again["preview_token"]}).status_code == 409
    )
    assert len(follow.store.list_monitors()) == 2


async def test_unacknowledged_egress_is_never_reissued_in_same_occurrence(client, follow, monkeypatch):
    """A crash between dispatch and commit must consume the attempt but keep the window."""
    watch = confirm(client, follow)
    with monkeypatch.context() as patch:
        real_page = radar._reader

        async def interrupted(*args, **kwargs):
            raise OSError("worker crashed after dispatch")

        reader = real_page()
        patch.setattr(reader, "page", AsyncMock(side_effect=interrupted))
        patch.setattr(radar, "_reader", lambda: reader)
        with pytest.raises(OSError):
            await radar.check_now(follow.db, watch["job_id"], "abandoned")
        assert reader.page.await_count == 1
    follow.now += timedelta(minutes=16)
    result = await radar.check_now(follow.db, watch["job_id"], "abandoned")
    assert not follow.calls
    assert result["status"] == "failed" and result["providers"]["openalex"]["status"] == "incomplete"
    assert not follow.store.progress(follow.store.get(watch["id"]), "openalex")[1].get("watermark")
    next_run = await radar.check_now(follow.db, watch["job_id"], "retry")
    assert next_run["status"] == "partial" and follow.calls[0]["page"] == 1


def test_delayed_confirmation_cannot_recreate_purged_watch(client, follow):
    """Consent must be newer than purge even while the original observation remains visible."""
    approval = {**BODY, "preview_token": preview(client, follow)["preview_token"], "confirm": True}
    watch = client.post(follow.path, json=approval).json()
    path = API + "/monitors/" + watch["id"]
    assert client.delete(path, params={"revision": 1}).status_code == 200
    assert client.post(path + "/purge", json={"revision": 2, "confirm": True}).status_code == 200
    assert client.post(follow.path, json=approval).status_code == 422
    assert len(follow.store.list_monitors()) == 1
    assert confirm(client, follow)["id"] != watch["id"]


async def test_conflicting_citer_is_reviewable_without_another_alert(client, follow):
    """A changed OpenAlex ID for an existing DOI is ambiguous, not another discovery."""
    row = confirm(client, follow)
    follow.data = [work(4)]
    await radar.check_now(follow.db, row["job_id"], "baseline")
    follow.now += timedelta(days=1)
    follow.data = [work(5, "10.1234/work4")]
    result = await radar.check_now(follow.db, row["job_id"], "conflict")
    (conflict,) = follow.store.matches(watchlist_id=None, run_id=result["run_id"])
    assert conflict["review"] and not conflict["eligible"] and result["new_count"] == 0
