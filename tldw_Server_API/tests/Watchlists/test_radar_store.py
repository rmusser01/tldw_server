"""Owner, migration and identity invariants on both Watchlists backends."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore, ensure_radar_schema
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.tests.Watchlists.test_watchlists_postgres_integration import _pg_backend

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_full_fixtures"]


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path: Path):
    """Use the repository's isolated PostgreSQL database or a private SQLite catalog."""
    if request.param == "postgres":
        _, name = request.getfixturevalue("isolated_test_environment")
        backend = _pg_backend(name)
    else:
        backend = DatabaseBackendFactory.create_backend(
            DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "content.db"))
        )
    return WatchlistsDatabase("1", backend=backend)


def spec(watchlist_id: int) -> dict:
    return {
        "watchlist_id": watchlist_id,
        "query": {"text": "maize", "providers": ["openalex"]},
        "schedule": {"local_time": "07:30", "timezone": "UTC"},
        "limits": {"works_per_run": 4, "initial_days": 7, "cards_per_day": 1},
        "analysis_enabled": True,
    }


def test_owner_confirmation_and_archive(database):
    db = database
    wl = db.create_watchlist(name="Daily")
    source = db.create_source(
        name="Seed", url="https://example.org/feed", source_type="rss", active=True, settings_json=None, tags=[]
    )
    ensure_radar_schema(db.backend)
    ensure_radar_schema(db.backend)
    assert db.get_source(source.id).name == "Seed"
    store = RadarStore(db)
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda _: store.create(spec(wl.id), "confirm"), range(2)))
    assert rows[0]["id"] == rows[1]["id"]
    assert rows[0]["status"] == "pending"
    with pytest.raises(RuntimeError):
        store.create({**spec(wl.id), "analysis_enabled": False}, "confirm")
    other = RadarStore(WatchlistsDatabase("2", backend=db.backend))
    with pytest.raises(KeyError):
        other.get(rows[0]["id"])
    with pytest.raises(KeyError):
        other.create(spec(wl.id), "confirm")
    mid = rows[0]["id"]
    row = store.change(mid, 1, spec(wl.id), "deleted")
    assert row["status"] == "deleted" and not db.get_job(row["job_id"]).active
    with pytest.raises(RuntimeError):
        store.change(mid, 1, spec(wl.id), "pending")
    assert store.change(mid, 2, spec(wl.id), "pending")["revision"] == 3
    with pytest.raises(RuntimeError):
        store.purge(mid, 3)
    store.change(mid, 3, spec(wl.id), "deleted")
    store.purge(mid, 4)
    with pytest.raises(KeyError):
        store.get(mid)


def test_atomic_page_and_alias_conflict(database, monkeypatch):
    from datetime import datetime, timezone

    db = database
    wl = db.create_watchlist(name="Evidence")
    store = RadarStore(db)

    def activate(key):
        row = store.create(spec(wl.id), key)
        db.set_job_schedule_id(row["job_id"], key)
        row = store.activate(row["id"], 1, key, "2026-10-03T07:30:00+00:00")
        run, _ = store.admit(
            row, {"trigger": "scheduled", "generation": key, "slot": "2026-10-03"}, datetime.now(timezone.utc)
        )
        return row, run

    row, run = activate("first")
    record = {
        "provider": "openalex",
        "aliases": {"openalex": "W1", "doi": "10.1234/a"},
        "record_id": "W1",
        "title": "Trial",
        "abstract": "Authors report A",
    }
    observe = store._observe

    def crash(*args):
        observe(*args)
        raise RuntimeError("before checkpoint")

    monkeypatch.setattr(store, "_observe", crash)
    with pytest.raises(RuntimeError, match="before checkpoint"):
        store.save_page(row, run, "openalex", 0, {"continuation": "opaque"}, [record], baseline=False)
    assert store.progress(row, "openalex") == (0, {})
    assert store.matches(watchlist_id=wl.id, run_id=None) == []
    monkeypatch.setattr(store, "_observe", observe)
    assert store.save_page(row, run, "openalex", 0, {"continuation": "opaque"}, [record], baseline=False) == 1
    with pytest.raises(RuntimeError, match="stale_progress"):
        store.save_page(row, run, "openalex", 0, {}, [record], baseline=False)
    changed = dict(record, abstract="Updated result")
    store.save_page(row, run, "openalex", 1, {}, [], baseline=False, reset=True)
    assert store.save_page(row, run, "openalex", 2, {}, [changed], baseline=False, reset=True) == 0
    match = store.matches(watchlist_id=wl.id, run_id=None)[0]
    assert len(store.match(match["id"])["observations"]) == 2
    assert store.intent_summary()["pending"] == 2
    other = RadarStore(WatchlistsDatabase("2", backend=db.backend))
    with pytest.raises(KeyError):
        other.match(match["id"])
    linked, run2 = activate("second")
    assert store.save_page(linked, run2, "openalex", 0, {}, [record], baseline=False, reset=True) == 0
    conflict = dict(record, aliases={"openalex": "W1", "doi": "10.1234/b"})
    store.save_page(linked, run2, "openalex", 1, {}, [conflict], baseline=False, reset=True)
    assert sum(m["review"] for m in store.matches(watchlist_id=wl.id, run_id=None)) == 1
    store.change(row["id"], 1, row["spec"], "deleted")
    store.purge(row["id"], 2)
    assert len(store.match(match["id"])["observations"]) == 1
    assert store.match(match["id"])["triage"] == "unread"


def test_upgrade_seeded_feed_and_output_twice(tmp_path, monkeypatch):
    """Start with a pre-Radar catalog, including its independent output store."""
    from tldw_Server_API.app.core.DB_Management import research_radar
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "old-catalog.db"))
    )
    with monkeypatch.context() as old:
        old.setattr(research_radar, "ensure_radar_schema", lambda _: None)
        db = WatchlistsDatabase("1", backend=backend)
        source = db.create_source(
            name="Old RSS", url="https://example.org/rss", source_type="rss", active=True, settings_json=None, tags=[]
        )
        job = db.create_job(
            name="Legacy",
            description=None,
            scope_json='{"sources":[1]}',
            schedule_expr=None,
            schedule_timezone=None,
            active=True,
            max_concurrency=1,
            per_host_delay_ms=None,
            retry_policy_json=None,
            output_prefs_json=None,
        )
        run = db.create_run(job.id)
        outputs = CollectionsDatabase.from_backend(user_id="1", backend=backend)
        artifact = outputs.create_output_artifact(
            run_id=run.id,
            type_="briefing_markdown",
            title="Daily",
            format_="md",
            storage_path="daily.md",
            metadata_json="{}",
        )
    db.ensure_schema()
    db.ensure_schema()
    assert db.get_source(source.id).name == "Old RSS"
    assert outputs.get_output_artifact(artifact.id).title == "Daily"
    assert db.get_job(job.id).scope_json == job.scope_json
    assert RadarStore(db).list_monitors() == []


def test_owner_daily_freeze_and_recovery(database):
    """Exercise the complete publication transaction on both supported backends."""
    from datetime import datetime, timezone

    from tldw_Server_API.app.core.DB_Management.research_radar_briefings import BriefingStore

    db = database
    store = RadarStore(db)
    row = store.create(spec(db.create_watchlist(name="Daily").id), "monitor")
    db.set_job_schedule_id(row["job_id"], "g1")
    now = datetime.now(timezone.utc)
    row = store.activate(row["id"], 1, "g1", now.isoformat())
    occurrence = {"trigger": "scheduled", "generation": "g1", "slot": now.date().isoformat()}
    run, _ = store.admit(row, occurrence, now)
    record = {"provider": "openalex", "record_id": "W1", "aliases": {"openalex": "W1"}, "title": "Trial"}
    store.save_page(row, run, "openalex", 0, {}, [record], baseline=False)
    stats = {
        "run_id": run,
        "occurrence": occurrence,
        "status": "succeeded",
        "providers": {"openalex": {"status": "complete", "baseline": False}},
    }
    store.finish(row, run, stats, now, None, {})
    briefs = BriefingStore(db)
    frozen = briefs.for_run(run)
    assert [p["title"] for p in frozen["selected"]] == ["Trial"]
    assert briefs.claim(frozen["id"], now)
    assert not briefs.claim(frozen["id"], now)
    with pytest.raises(KeyError):
        BriefingStore(WatchlistsDatabase("2", backend=db.backend)).get(frozen["id"])


def test_citation_confirmation_racing_purge_is_fenced_per_owner(database, monkeypatch):
    """A stale insert cannot reverse a purge, even after successful proof validation."""
    from cryptography.fernet import Fernet

    from tldw_Server_API.app.services.research_radar_monitors import _citation_spec
    from tldw_Server_API.tests.Watchlists.test_radar_handoff_api import seed

    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "1")
    monkeypatch.setenv("RESEARCH_RADAR_CITATIONS_ENABLED", "1")
    monkeypatch.setenv("RESEARCH_RADAR_CONTINUATION_KEY", Fernet.generate_key().decode())
    store = RadarStore(database)
    other = RadarStore(WatchlistsDatabase("2", backend=database.backend))
    _, pairs = seed(database)
    options = {"schedule": {"local_time": "07:30", "timezone": "UTC"}, "initial_days": 7, "works_per_run": 10}
    target = _citation_spec(store, **pairs[0], options=options)
    key = ["citation", pairs[0]["match_id"]]
    original = store.citation_epoch()
    unrelated = other.citation_epoch()
    watch = store.create(target, key, citation_epoch=original)
    store.change(watch["id"], 1, target, "deleted")
    store.purge(watch["id"], 2)
    with pytest.raises(ValueError, match="preview_expired"):
        store.create(target, key, citation_epoch=original)
    assert other.citation_epoch() == unrelated
    assert store.create(target, key, citation_epoch=store.citation_epoch())["id"] != watch["id"]


def test_ranking_snapshot_and_cleanup_follow_membership(database):
    """Feedback is isolated by owner and Watchlist, even for overlapping aliases."""
    from tldw_Server_API.app.core.DB_Management.research_radar_ranking import RankingStore
    from tldw_Server_API.tests.Watchlists.test_radar_handoff_api import seed

    origin, pairs = seed(database)
    second, _ = seed(database, name="Another Watchlist")
    ledger = RankingStore(database)
    wid = origin["watchlist_id"]
    match = pairs[0]["match_id"]
    ledger.vote(wid, match, "relevant")
    judged, unjudged = ledger.snapshot(wid)
    assert [r["id"] for r in judged] == [match] and len(unjudged) == 2
    assert not ledger.snapshot(second["watchlist_id"])[0]
    foreign = RankingStore(WatchlistsDatabase("2", backend=database.backend))
    with pytest.raises(KeyError):
        foreign.vote(wid, match, "irrelevant")
    with pytest.raises(KeyError):
        foreign.snapshot(wid)
    store = RadarStore(database)
    store.change(origin["id"], 1, origin["spec"], "deleted")
    assert ledger.snapshot(wid)[0] == judged
    store.purge(origin["id"], 2)
    assert ledger.reset(wid) == 0 and len(ledger.snapshot(second["watchlist_id"])[1]) == 3


def test_activity_reports_only_work_a_sweep_can_do(database, tmp_path):
    """The probe is what keeps idle accounts out of the once-a-minute sweep."""
    from datetime import datetime, timezone

    from tldw_Server_API.app.core.DB_Management.research_radar import radar_activity

    at = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    sqlite = database.backend.backend_type == BackendType.SQLITE
    place = tmp_path / "content.db" if sqlite else database.backend

    def activity():
        return radar_activity(1, place, at)

    assert activity() == (False, False)
    store = RadarStore(database)
    wl = database.create_watchlist(name="Daily").id
    row = store.create(spec(wl), "confirm")
    assert activity() == (True, True)
    database.set_job_schedule_id(row["job_id"], "g1")
    store.activate(row["id"], 1, "g1", "2026-12-20T12:00:01+00:00")
    assert activity() == (True, False)
    assert radar_activity(1, place, at.replace(second=1)) == (True, True)
    assert radar_activity(2, place, at.replace(second=1)) == (False, False)
    database.update_watchlist(wl, {"status": "archived"})
    assert radar_activity(1, place, at.replace(second=1)) == (True, False)
    database.update_watchlist(wl, {"status": "active"})
    assert radar_activity(1, place, at.replace(second=1)) == (True, True)
    database.delete_watchlist(wl)
    assert radar_activity(1, place, at.replace(second=1)) == (True, False)
    database.backend.execute(
        "INSERT INTO radar_briefings(owner_id,id,monitor_id,watchlist_id,run_id,slot,state,retry_at,snapshot_json)"
        " VALUES ('1','b','m',1,1,'2026-12-20','pending','2026-12-20T11:00:00+00:00','{}')"
    )
    assert activity() == (True, True)


def test_a_monitor_is_runnable_only_with_an_active_job_and_watchlist(database):
    store = RadarStore(database)
    wl = database.create_watchlist(name="Daily").id
    job = store.create(spec(wl), "confirm")["job_id"]

    def runnable():
        return bool(store.list_monitors()[0]["runnable"])

    database.update_job(job, {"active": True})
    assert runnable()
    database.update_job(job, {"active": False})
    assert not runnable()
    database.delete_watchlist(wl)
    database.update_job(job, {"active": True})
    assert not runnable()


def test_only_one_worker_can_skip_the_same_downtime(database):
    from datetime import datetime, timezone

    store = RadarStore(database)
    row = store.create(spec(database.create_watchlist(name="Daily").id), "confirm")
    database.set_job_schedule_id(row["job_id"], "g1")
    row = store.activate(row["id"], 1, "g1", "2026-12-14T07:30:00+00:00")
    skip = (row, ["2026-12-14"], datetime(2026, 12, 15, 12, tzinfo=timezone.utc), "2026-12-15T07:30:00+00:00")
    assert [store.skip_to(*skip), store.skip_to(*skip)] == [True, False]
    moved = store.get(row["id"])
    assert moved["next_run_at"] == "2026-12-15T07:30:00+00:00"
    assert moved["health"]["missed"] == {"slot": "2026-12-14", "reason": "downtime"}


def test_monitors_carry_their_watchlist_name(database):
    """Readers choose between searches by Watchlist, and a bare number tells them nothing."""
    store = RadarStore(database)
    wl = database.create_watchlist(name="Daily").id
    store.create(spec(wl), "confirm")
    assert store.list_monitors()[0]["watchlist_name"] == "Daily"
    database.update_watchlist(wl, {"name": "Morning", "status": "archived"})
    assert store.list_monitors()[0]["watchlist_name"] == "Morning"
