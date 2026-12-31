"""Exercise explicit reader recovery against the genuine pre-reader tables."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management import Watchlists_DB
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseBackend
from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository
from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader, reader_ready
from tldw_Server_API.app.core.DB_Management.watchlist_reader_state import ReaderConflict
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.tests.Watchlists.test_folder_api import BASE, USERS, _store
from tldw_Server_API.tests.Watchlists.test_folder_api import clients as clients

pytestmark = pytest.mark.integration


@pytest.fixture()
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> WatchlistsDatabase:
    """Use the shared pre-upgrade scenario with an isolated SQLite store."""
    return pre_reader(_store(tmp_path / "reader.db"), monkeypatch)


def pre_reader(
    backend: DatabaseBackend, monkeypatch: pytest.MonkeyPatch, *, linked: bool = False
) -> WatchlistsDatabase:
    """Populate base tables before installing any reader columns or capture triggers."""
    monkeypatch.delenv(USERS, raising=False)
    with monkeypatch.context() as context:
        for component in ("reader", "delivery", "reader_state", "smart_folder"):
            context.setattr(Watchlists_DB, f"ensure_{component}_schema", lambda _: None)
        database = WatchlistsDatabase(124, backend=backend)
    backend.create_tables("""
        INSERT INTO sources(id,user_id,name,url,source_type,created_at,updated_at)
          VALUES(1,'124','Feed','https://example.org/rss','rss','2019','2022');
        INSERT INTO groups(id,user_id,name) VALUES(2,'124','News');
        INSERT INTO source_groups(source_id,group_id) VALUES(1,2);
        INSERT INTO scrape_jobs(id,user_id,name,scope_json,created_at,updated_at)
          VALUES(3,'124','Group only','{"groups":[2]}','2019','2019');
        INSERT INTO scrape_runs(id,job_id,status,started_at) VALUES(4,3,'succeeded','2020');
        INSERT INTO scraped_items(run_id,job_id,source_id,title,status,created_at)
          VALUES(4,3,1,'Historical article','ingested','2021');
        """)
    if linked:
        backend.create_tables("""
            INSERT INTO watchlists(id,user_id,name,created_at,updated_at)
                VALUES(5,'124','Daily','2019','2022');
            INSERT INTO watchlist_sources(watchlist_id,source_id,created_at) VALUES(5,1,'2020');
            """)
    database.ensure_schema()
    return database


@pytest.mark.parametrize("decision", ["bind", "discard"])
def test_cutover_waits_for_owner_review(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient], decision: str
) -> None:
    """No inferred provenance, cross-owner recovery, hidden cutover or automatic filing."""
    http, foreign = clients
    url = BASE + "/reader-upgrade"
    assert backfill_reader(db, limit=50) == 1
    assert backfill_reader(db, limit=50) == 0
    assert not reader_ready(db)
    with pytest.raises(ReaderConflict, match="reader-upgrade"):
        db.create_run(3)
    with pytest.raises(ReaderConflict, match="reader-upgrade"), db.transaction() as conn:
        DeliveryRepository(db, conn).stage(
            db.get_source(1),
            [{}],
            subscription_uid="sub",
            monitor_uid=None,
            run_id=None,
            origin="feed",
            require_include=False,
            validators=None,
        )
    assert http.get(BASE + "/items").status_code == 409
    run = http.post(BASE + "/jobs/3/run")
    assert run.status_code == 409 and "reader-upgrade" in run.text
    assert db.list_sources_by_group_ids([2]) == []
    inventory = http.get(url).json()
    assert inventory["unresolved_groups"] == inventory["unresolved_items"] == 1
    assert inventory["history"][0]["title"] == "Historical article"
    assert foreign.get(url).json()["history"] == []
    pair = inventory["groups"][0]
    payload = {"source_uid": pair["source_uid"], "group_uid": pair["group_uid"], "decision": decision}
    assert foreign.post(url, json=payload).status_code == 409
    assert http.post(url, json=payload).status_code == 200
    assert not reader_ready(db)
    assert bool(db.list_sources_by_group_ids([2])) == (decision == "bind")
    result = http.post(url, json={"decision": "acknowledge_history", "count": 1})
    assert result.status_code == 200
    assert not result.json()["blocked"]
    assert backfill_reader(db, limit=50) == 0 and reader_ready(db)
    assert db.create_run(3)
    assert http.get(url).json()["history"] == inventory["history"]
    assert db.list_items()[1] == 0


def test_group_recovery_rejects_replacement(db: WatchlistsDatabase, clients: tuple[TestClient, TestClient]) -> None:
    """A newly created group with the same numeric ID cannot receive the old membership."""
    http, _ = clients
    url = BASE + "/reader-upgrade"
    pair = http.get(url).json()["groups"][0]
    db.delete_group(2)
    db.backend.execute("INSERT INTO groups(id,user_id,name) VALUES(2,'124','Replacement')")
    payload = {"source_uid": pair["source_uid"], "group_uid": pair["group_uid"], "decision": "bind"}
    assert http.post(url, json=payload).status_code == 409
    assert http.post(url, json={**payload, "decision": "discard"}).status_code == 200
    assert not db.list_sources_by_group_ids([2])


@pytest.mark.parametrize("decision", ["bind", "discard"])
def test_legacy_watchlist_link_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decision: str) -> None:
    """An ambiguous watchlist membership remains visible to its owner until resolved."""
    from tldw_Server_API.app.api.v1.schemas.watchlist_upgrade import GroupDecision
    from tldw_Server_API.app.core.DB_Management.watchlist_upgrade import inventory, reconcile

    db = pre_reader(_store(tmp_path / "reader.db"), monkeypatch, linked=True)
    pending = inventory(db)
    assert pending.unresolved_watchlists == 1
    assert db.list_watchlist_sources(5, limit=10, offset=0)[1] == 0
    candidate = pending.watchlists[0]
    assert candidate.watchlist_name == "Daily"
    choice = GroupDecision(decision=decision, source_uid=candidate.source_uid, watchlist_uid=candidate.watchlist_uid)
    assert reconcile(db, choice).unresolved_watchlists == 0
    assert db.list_watchlist_sources(5, limit=10, offset=0)[1] == int(decision == "bind")
    with pytest.raises(ReaderConflict, match="stale_upgrade_inventory"):
        reconcile(db, choice)


def test_unresolved_pre_reader_article_cannot_trigger_future_only_filing(
    db: WatchlistsDatabase, tmp_path: Path
) -> None:
    """A later poll may accept the article without reclassifying the old row or treating it as new."""
    from uuid import UUID

    from tldw_Server_API.app.api.v1.schemas.watchlist_upgrade import GroupDecision, HistoryDecision
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.DB_Management.watchlist_upgrade import inventory, reconcile
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db.backend.execute("UPDATE scraped_items SET url='https://example.org/previous'")
    link = inventory(db).groups[0]
    reconcile(db, GroupDecision(decision="bind", source_uid=link.source_uid, group_uid=link.group_uid))
    reconcile(db, HistoryDecision(decision="acknowledge_history", count=1))
    while backfill_reader(db, limit=5):
        pass
    collections = CollectionsDatabase.from_backend(db.user_id, _store(tmp_path / "items.db"))
    db.update_job(3, {"watchlist_id": db.ensure_default_watchlist().id})
    entry_uid = DeliveryService(db, collections).register(
        link.source_uid,
        {"guid": "prior", "url": "https://example.org/previous", "title": "Prior article"},
        monitor_uid=UUID(db.get_job(3).uid),
    )
    assert entry_uid is not None and entry_uid != inventory(db).history[0].uid
    assert db.backend.execute("SELECT is_history FROM reader_delivery_events").scalar == 1
