"""Offline daily collection through real Watchlists and provider identities."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest
from cryptography.fernet import Fernet

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Third_Party import Arxiv, OpenAlex
from tldw_Server_API.app.core.Watchlists import academic_monitor as radar
from tldw_Server_API.app.services import research_radar_monitors as monitors
from tldw_Server_API.tests.Watchlists.test_radar_store import spec


@pytest.fixture
def scenario(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "1")
    monkeypatch.setenv("RESEARCH_RADAR_CONTINUATION_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, 3, 12, tzinfo=timezone.utc))
    db = WatchlistsDatabase(
        17,
        backend=DatabaseBackendFactory.create_backend(
            DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "radar.db"))
        ),
    )
    store = RadarStore(db)
    body = spec(db.create_watchlist(name="Research").id)
    body["query"]["providers"].append("arxiv")
    row = store.create(body, "key")
    db.set_job_schedule_id(row["job_id"], "g1")
    row = store.activate(row["id"], 1, "g1", "2026-10-03T07:30:00+00:00")
    sample = [1, 2]

    def fetch(**kwargs):
        if not sample:
            raise TimeoutError
        params = kwargs["params"]
        offset = (params["page"] - 1) * params["per_page"]
        if re.findall(r"publication_date:([0-9-]+)", params["filter"])[1] < "2026-10-03":
            return {"meta": {"count": 0}, "results": []}
        return {
            "meta": {"count": len(sample)},
            "results": [
                {
                    "id": f"https://openalex.org/W{i}",
                    "doi": f"10.1234/work{i}",
                    "title": f"Record {i}",
                    "publication_date": "2026-10-03",
                    "primary_location": {"license": "cc-by"},
                    "abstract_inverted_index": {"water": [0]},
                }
                for i in sample[offset : offset + params["per_page"]]
            ],
        }

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", fetch)

    def arxiv(expression, offset, size):
        return (
            [
                {
                    "id": f"2610.0000{i}v1",
                    "title": f"Record {i}",
                    "doi": f"10.1234/work{i}",
                    "published_date": "2026-10-03",
                }
                for i in (2, 3)
            ][offset : offset + size],
            2,
        )

    monkeypatch.setattr(Arxiv, "fetch_monitoring_entries", arxiv)
    return db, store, row, sample


@pytest.fixture
def archive(scenario, monkeypatch):
    """A provider whose papers have a publication day and a later day on which searches first show them."""
    from datetime import date

    db, store, row, _ = scenario
    papers: list[dict] = []
    clock = [date(2026, 10, 3)]

    def visible(start: str, end: str) -> list[dict]:
        found = [p for p in papers if start <= p["day"] <= end and p["shown"] <= clock[0].isoformat()]
        return sorted(found, key=lambda p: (p["day"], p["n"]))

    def openalex(**kwargs):
        params = kwargs["params"]
        start, end = re.findall(r"publication_date:([0-9-]+)", params["filter"])
        rows, at = visible(start, end), (params["page"] - 1) * params["per_page"]
        return {
            "meta": {"count": len(rows)},
            "results": [
                {
                    "id": f"https://openalex.org/W{p['n']}",
                    "doi": p.get("doi", f"10.1234/work{p['n']}"),
                    "title": f"Paper {p['n']}",
                    "publication_date": p["day"],
                    "updated_date": clock[0].isoformat(),
                    "primary_location": {"license": "cc-by"},
                    "abstract_inverted_index": {"water": [0]},
                }
                for p in rows[at : at + params["per_page"]]
            ],
        }

    def arxiv(expression, offset, size):
        days = re.findall(r"([0-9]{4})([0-9]{2})([0-9]{2})(?:0000|2359)", expression)
        rows = visible(*("-".join(d) for d in days))
        return [
            {"id": f"2610.{p['n']:05}v1", "title": f"Paper {p['n']}", "published_date": p["day"]}
            for p in rows[offset : offset + size]
        ], len(rows)

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", openalex)
    monkeypatch.setattr(Arxiv, "fetch_monitoring_entries", arxiv)
    monkeypatch.setattr(
        radar, "now", lambda: datetime.combine(clock[0], datetime.min.time(), timezone.utc).replace(hour=12)
    )

    def follow(*providers, works=200):
        body = spec(row["watchlist_id"])
        body["query"]["providers"] = list(providers)
        body["limits"]["works_per_run"] = works
        monitor = store.create(body, f"archive-{providers}")
        db.set_job_schedule_id(monitor["job_id"], "a1")
        return store.activate(monitor["id"], 1, "a1", "2026-10-03T07:30:00+00:00")

    def publish(n, day, shown=None, **extra):
        papers.append({"n": n, "day": day, "shown": shown or day, **extra})

    async def check(monitor, day):
        clock[0] = date.fromisoformat(day)
        return await radar.check_now(db, monitor["job_id"], day)

    return follow, publish, check, store


@pytest.mark.parametrize(("provider", "shown"), [("arxiv", "2026-10-10"), ("openalex", "2026-10-17")])
async def test_paper_shown_late_is_found_once(archive, provider, shown):
    """arXiv announces Friday submissions on Monday. OpenAlex can index a paper weeks later."""
    follow, publish, check, _ = archive
    monitor = follow(provider)
    assert (await check(monitor, "2026-10-03"))["status"] == "succeeded"
    publish(1, "2026-10-03", shown=shown)
    found = [(await check(monitor, f"2026-10-{day:02}"))["new_count"] for day in range(4, int(shown[-2:]) + 3)]
    assert found == [0] * (len(found) - 3) + [1, 0, 0]


async def test_wider_overlap_never_alerts_on_older_history(archive):
    """The overlap may not reach behind the silent first window and present old papers as news."""
    follow, publish, check, store = archive
    publish(1, "2026-09-26")  # The first window starts on 27 September.
    monitor = follow("openalex")
    await check(monitor, "2026-10-03")
    assert (await check(monitor, "2026-10-04"))["new_count"] == 0
    store._sql(
        None,
        'UPDATE radar_progress SET state_json=\'{"watermark":"2026-10-04"}\' WHERE owner_id=? AND monitor_id=?',
        monitor["id"],
    )
    # Progress saved before the first window was recorded keeps the former two-day reach.
    assert (await check(monitor, "2026-10-05"))["providers"]["openalex"]["start"] == "2026-10-02"


async def test_busy_topic_finishes_although_its_count_changes_every_day(archive):
    """A daily late arrival restarted the window, and one run may read only 60 of these 84 papers."""
    follow, publish, check, store = archive
    number = 0
    for day in ["2026-09-27", "2026-09-28", "2026-09-29", "2026-09-30", "2026-10-01", "2026-10-02", "2026-10-03"]:
        for _ in range(12):
            number += 1
            publish(number, day)
    published = number
    monitor = follow("openalex", works=10)
    for day in range(3, 24):
        number += 1
        publish(number, "2026-09-27", shown=f"2026-10-{day:02}")
        coverage = (await check(monitor, f"2026-10-{day:02}"))["providers"]["openalex"]
        if coverage["status"] != "more":
            break
    assert coverage["status"] == "catching_up" and coverage["end"] == "2026-10-03"
    rows = store._sql(None, "SELECT evidence_json FROM radar_observations WHERE owner_id=?").rows
    found = {json.loads(row["evidence_json"])["title"] for row in rows}
    assert {f"Paper {n}" for n in range(1, published + 1)} <= found


async def test_known_papers_do_not_use_up_the_paper_limit(archive):
    """Reading the overlap again must leave the whole limit for papers that are not stored yet."""
    follow, publish, check, _ = archive
    for n in range(1, 9):
        publish(n, "2026-10-02")
    monitor = follow("openalex", works=8)
    await check(monitor, "2026-10-03")
    for n in range(9, 17):
        publish(n, "2026-10-04")
    result = await check(monitor, "2026-10-04")
    assert result["status"] == "succeeded" and result["new_count"] == 8


async def test_unchanged_paper_keeps_one_observation_when_only_its_update_date_moves(archive):
    """Every new observation pays for another analysis of the same abstract."""
    follow, publish, check, store = archive
    publish(1, "2026-10-03")
    monitor = follow("openalex")
    for day in ("2026-10-03", "2026-10-04", "2026-10-05"):
        await check(monitor, day)
    (match,) = store.matches(watchlist_id=monitor["watchlist_id"], run_id=None)
    assert len(store.match(match["id"])["observations"]) == 1
    assert store.intent_summary()["pending"] == 1


async def test_same_preprint_from_both_providers_is_one_paper(archive):
    """OpenAlex names an arXiv preprint only by its arXiv DOI."""
    follow, publish, check, store = archive
    monitor = follow("openalex", "arxiv")
    await check(monitor, "2026-10-03")
    publish(7, "2026-10-04", doi="https://doi.org/10.48550/arXiv.2610.00007")
    assert (await check(monitor, "2026-10-04"))["new_count"] == 1
    (match,) = store.matches(watchlist_id=monitor["watchlist_id"], run_id=None)
    assert len(store.match(match["id"])["observations"]) == 2 and not match["review"]


async def test_unreadable_record_is_reported_in_coverage(archive, monkeypatch):
    follow, publish, check, _ = archive
    publish(1, "2026-10-03")
    publish(2, "2026-10-03")
    real = OpenAlex.fetch_json_checked

    def untitled(**kwargs):
        data = real(**kwargs)
        data["results"][0]["title"] = None
        return data

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", untitled)
    coverage = (await check(follow("openalex"), "2026-10-03"))["providers"]["openalex"]
    assert (coverage["status"], coverage["count"], coverage["skipped"]) == ("complete", 1, 1)


async def test_optional_analysis_omitted_does_not_cancel_collection(scenario):
    """A monitor saved without the optional analysis flag still accepts abstracts."""
    db, store, row, _ = scenario
    body = spec(row["watchlist_id"])
    del body["analysis_enabled"]
    monitor = store.create(body, "no-analysis")
    db.set_job_schedule_id(monitor["job_id"], "plain")
    store.activate(monitor["id"], 1, "plain", "2026-10-03T07:30:00+00:00")
    result = await radar.check_now(db, monitor["job_id"], "baseline")
    assert result["status"] == "succeeded"
    assert len(store.matches(watchlist_id=None, run_id=result["run_id"])) == 2


async def test_shared_work_and_replay(scenario):
    db, store, row, sample = scenario
    first = await radar.check_now(db, row["job_id"], "one")
    assert first["status"] == "succeeded" and first["new_count"] == 0
    assert (await radar.check_now(db, row["job_id"], "one"))["run_id"] == first["run_id"]
    matches = store.matches(run_id=first["run_id"], watchlist_id=None)
    assert len(matches) == 3
    assert sum(len(store.match(m["id"])["observations"]) for m in matches) == 4
    sample[:] = [2, 4]
    second = await radar.check_now(db, row["job_id"], "two")
    assert second["new_count"] == 1
    assert (await radar.check_now(db, row["job_id"], "three"))["new_count"] == 0


async def test_failure_and_schedule_change(scenario, monkeypatch):
    db, store, row, sample = scenario
    sample.clear()
    result = await radar.check_now(db, row["job_id"], "partial")
    assert result["status"] == "partial"

    def timeout(*args):
        raise TimeoutError

    monkeypatch.setattr(Arxiv, "fetch_monitoring_entries", timeout)
    assert (await radar.check_now(db, row["job_id"], "failed"))["status"] == "failed"

    def pause(**kwargs):
        store.change(row["id"], 1, row["spec"], "paused")
        return {"meta": {"count": 0}, "results": []}

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", pause)
    assert (await radar.check_now(db, row["job_id"], "stale"))["status"] == "cancelled"
    assert store.get(row["id"])["status"] == "paused"


async def test_cap_resume_nonadjacent_duplicate_and_restart(scenario):
    db, store, row, sample = scenario
    sample[:] = [1, 2, 3, 4, 1, 6]
    first = await radar.check_now(db, row["job_id"], "one")
    assert first["status"] == "partial"
    assert store.progress(row, "openalex")[1]["baseline"]
    second = await radar.check_now(db, row["job_id"], "two")
    assert second["providers"]["openalex"]["status"] == "more"
    third = await radar.check_now(db, row["job_id"], "three")
    assert third["providers"]["openalex"]["status"] == "incomplete"
    assert "watermark" not in third["providers"]["openalex"]
    assert not store.progress(row, "openalex")[1]["watermark"]
    sample[:] = [1, 2, 3, 4, 5, 6]
    for index in range(3):
        result = await radar.check_now(db, row["job_id"], f"retry-{index}")
        assert result["new_count"] == 0
    assert result["status"] == "succeeded"
    assert store.progress(row, "openalex")[1]["watermark"] == "2026-10-03"


async def test_abandoned_run_reclaimed_after_health_reservation(scenario, monkeypatch):
    from datetime import timedelta

    db, store, row, sample = scenario
    frozen = radar.now()
    occurrence = {"trigger": "scheduled", "slot": "2026-10-03", "generation": "g1"}
    abandoned, _ = store.admit(row, occurrence, frozen)
    later = frozen + timedelta(minutes=20)
    assert store.reserve_overdue(row, occurrence["slot"], later)
    monkeypatch.setattr(radar, "now", lambda: later)
    retry = await radar.execute(db, row["job_id"], dict(occurrence, trigger="catchup"))
    assert retry["run_id"] != abandoned and retry["status"] == "succeeded"
    assert db.get_run(abandoned).status == "cancelled"
    assert retry["occurrence"]["slot"] == occurrence["slot"]


def test_stale_pending_snapshot_cannot_rotate_active_job(scenario, monkeypatch):
    from unittest.mock import Mock

    from tldw_Server_API.app.services import workflows_scheduler

    _, store, row, _ = scenario
    register = Mock()
    monkeypatch.setattr(workflows_scheduler, "register_watchlist_schedule", register)
    assert monitors.attach_monitor(store, {**row, "status": "pending", "generation": None})["status"] == "active"
    register.assert_not_called()


async def test_interrupted_second_provider_replays_in_reverse_order(scenario, monkeypatch):
    """A2 retains the committed page and rolls back the partial page with its progress."""
    from datetime import timedelta

    db, store, row, _ = scenario
    job = row["job_id"]
    with monkeypatch.context() as baseline:
        baseline.setattr(OpenAlex, "fetch_json_checked", lambda **_: {"meta": {"count": 0}, "results": []})
        baseline.setattr(Arxiv, "fetch_monitoring_entries", lambda *_: ([], 0))
        assert (await radar.check_now(db, job, "baseline"))["complete_empty"]

    occurrence = {"generation": row["generation"], "slot": "2026-10-03", "trigger": "scheduled"}
    observe = RadarStore._observe

    def interrupt(self, conn, monitor, run_id, record, baseline):
        added = observe(self, conn, monitor, run_id, record, baseline)
        if record["provider"] == "arxiv":
            raise InterruptedError("mid-page")
        return added

    with monkeypatch.context() as worker:
        worker.setattr(RadarStore, "_observe", interrupt)
        with pytest.raises(InterruptedError, match="mid-page"):
            await radar.execute(db, job, occurrence)
    remaining = store.matches(watchlist_id=row["watchlist_id"], run_id=None)
    assert len(remaining) == 2
    assert sum(len(store.match(m["id"])["observations"]) for m in remaining) == 2
    assert "start" in store.progress(row, "arxiv")[1]
    later = radar.now() + timedelta(hours=1)
    monkeypatch.setattr(radar, "now", lambda: later)
    assert store.reserve_overdue(row, occurrence["slot"], later)
    monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **_: pytest.fail("committed page requested again"))
    read = Arxiv.fetch_monitoring_entries

    def reversed_page(*args):
        records, total = read(*args)
        return records[::-1], total

    monkeypatch.setattr(Arxiv, "fetch_monitoring_entries", reversed_page)
    retry = await radar.execute(db, job, occurrence | {"trigger": "catchup"})
    assert retry["status"] == "succeeded" and retry["new_count"] == 3
    matches = store.matches(watchlist_id=None, run_id=retry["run_id"])
    assert len(matches) == 3
    assert sum(len(store.match(m["id"])["observations"]) for m in matches) == 4
    assert (await radar.execute(db, job, occurrence))["run_id"] == retry["run_id"]


async def test_committed_matches_survive_abandoned_occurrence(scenario, monkeypatch):
    from datetime import timedelta

    db, store, row, sample = scenario
    await radar.check_now(db, row["job_id"], "baseline")
    sample[:] = [7, 8]
    occurrence = {"trigger": "scheduled", "generation": "g1", "slot": "2026-10-03"}
    start = radar.now()
    abandoned, _ = store.admit(row, occurrence, start)
    await radar._collect(store, row, abandoned, "openalex", radar._reader(), 2, start.date())
    later = start + timedelta(minutes=20)
    assert store.reserve_overdue(row, occurrence["slot"], later)
    monkeypatch.setattr(radar, "now", lambda: later)
    sample.clear()
    result = await radar.execute(db, row["job_id"], {**occurrence, "trigger": "catchup"})
    assert result["new_count"] == 2
    assert result["status"] == "succeeded"
    assert len(store.matches(watchlist_id=None, run_id=result["run_id"])) == 4


async def test_managed_lifecycle_and_concurrent_manual_check(monkeypatch, tmp_path):
    import asyncio

    from tldw_Server_API.app.services import workflows_scheduler as schedules

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "scheduler.db"))
    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "1")
    monkeypatch.setenv("RESEARCH_RADAR_CONTINUATION_KEY", Fernet.generate_key().decode())
    scheduler = schedules._WFRecurringScheduler()
    monkeypatch.setattr(schedules, "get_workflows_scheduler", lambda: scheduler)
    db = WatchlistsDatabase.for_user(17)
    body = spec(db.create_watchlist(name="Managed").id)
    monkeypatch.setenv("RESEARCH_RADAR_CARD_PROVIDER", "local")
    monkeypatch.setenv("RESEARCH_RADAR_CARD_MODEL", "demo")
    body["analysis_target"] = {"provider": "local", "model": "demo"}
    body["confirmation_key"] = "once"
    row = await monitors.create_monitor(db, body)
    assert row["status"] == "active"
    requests = []

    def empty(**kwargs):
        requests.append(kwargs)
        return {"meta": {"count": 0}, "results": []}

    monkeypatch.setattr(OpenAlex, "fetch_json_checked", empty)
    a, b = await asyncio.gather(*(radar.check_now(db, row["job_id"], "once") for _ in range(2)))
    assert a["run_id"] == b["run_id"]
    assert len(requests) == 1
    assert (await radar.check_now(db, row["job_id"], "once"))["complete_empty"]
    paused = await monitors.patch_monitor(db, row["id"], 1, {"paused": True})
    assert paused["status"] == "paused"
    resumed = await monitors.patch_monitor(db, row["id"], 2, {"paused": False})
    assert resumed["status"] == "active" and resumed["generation"] != row["generation"]
    await monitors.delete_monitor(db, row["id"], 3)
    assert not db.get_job(row["job_id"]).wf_schedule_id
    restored = await monitors.patch_monitor(db, row["id"], 4, {"restore": True})
    assert restored["status"] == "active"
