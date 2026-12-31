"""Push and poll must share one accepted, durable occurrence."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from fastapi import BackgroundTasks, Request
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import JobRow, ScrapedItemRow, SourceRow, WatchlistsDatabase

pytestmark = pytest.mark.unit
ARTICLE = {"title": "Article", "guid": "story", "url": "https://example.org/item", "summary": "Same"}
XML = b"<rss><channel><item><title>Article</title><guid>story</guid><link>https://example.org/item</link><description>Same</description></item></channel></rss>"


def _store(path: Path) -> Any:
    """Create an isolated store in the test's temporary directory."""
    return DatabaseBackendFactory.create_backend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))


def _feed(db: WatchlistsDatabase, name: str) -> SourceRow:
    """Subscribe a standalone feed with a unique verified callback."""
    source = db.create_source(name=name, url=f"https://example.org/{name}", source_type="rss")
    sub = db.create_websub_subscription(
        source_id=source.id,
        hub_url="https://hub.example.org/",
        topic_url=source.url,
        callback_token=name,
        secret=source.uid,
    )
    db.update_websub_subscription(sub.id, {"state": "verified"})
    return source


def _monitor(db: WatchlistsDatabase, source: SourceRow, name: str, action: str) -> JobRow:
    """Create a monitor with a deterministic outcome."""
    monitor = db.create_job(
        name=name,
        description=None,
        scope_json=json.dumps({"sources": [source.id]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=None,
        output_prefs_json=None,
    )
    return db.set_job_filters(monitor.id, [{"type": "all", "action": action}])


@pytest.fixture
def stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[WatchlistsDatabase, CollectionsDatabase, SourceRow]:
    """Route production callbacks and pipeline into isolated stores, without network."""
    from tldw_Server_API.app.api.v1.endpoints import collections_websub
    from tldw_Server_API.app.core.Watchlists import pipeline

    db = WatchlistsDatabase(124, backend=_store(tmp_path / "reader.db"))
    collections = CollectionsDatabase.from_backend(db.user_id, _store(tmp_path / "items.db"))
    source = _feed(db, "rss")
    monkeypatch.setattr(WatchlistsDatabase, "for_user", staticmethod(lambda user_id: db))
    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(lambda user_id: collections))
    monkeypatch.setattr(collections_websub, "WatchlistsDatabase", lambda user_id: db)
    monkeypatch.setattr(
        collections_websub,
        "_lookup_subscription_by_token",
        lambda callback_token, *, user_id: db.get_websub_subscription_by_token(callback_token),
    )

    async def active_owner(_: str) -> bool:
        return False

    monkeypatch.setattr(collections_websub.blocked_owners, "owner_blocked_async", active_owner)
    monkeypatch.setattr(pipeline, "is_test_mode", lambda: False)

    async def fetch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"status": 200, "items": [ARTICLE]}

    async def ignore(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(pipeline, "fetch_rss_feed", fetch)
    monkeypatch.setattr(pipeline, "fetch_rss_feed_history", fetch)
    monkeypatch.setattr(pipeline, "fetch_site_article", lambda link: dict(ARTICLE, content="Enrichment"))
    monkeypatch.setattr(pipeline, "enqueue_embeddings_job_for_item", ignore)
    return db, collections, source


async def _push(source: SourceRow, *, process: bool = True) -> None:
    """Execute a real signed callback with optional simulated interruption after ACK."""
    from tldw_Server_API.app.api.v1.endpoints.collections_websub import websub_push_callback

    signature = hmac.new(source.uid.encode(), XML, hashlib.sha256).hexdigest()

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": XML}

    request = Request({"type": "http", "headers": [(b"x-hub-signature", f"sha256={signature}".encode())]}, receive)
    background = BackgroundTasks()
    response = await websub_push_callback(request, background, int(source.user_id), source.name)
    assert response.status_code == 200
    if process:
        await background()


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["push", "poll", "race"])
async def test_push_rejected_by_one_monitor_is_accepted_by_another(stores: tuple, order: str) -> None:
    """The first monitor's exclusion cannot hide an eligible entry from the second."""
    from tldw_Server_API.app.core.Watchlists.pipeline import run_watchlist_job

    db, _, source = stores
    first = _monitor(db, source, "A", "exclude")
    other = _monitor(db, source, "B", "include")

    async def poll() -> None:
        await run_watchlist_job(int(db.user_id), first.id)
        await run_watchlist_job(int(db.user_id), other.id)

    if order == "push":
        await _push(source)
        await poll()
    elif order == "poll":
        await poll()
        await _push(source)
    else:
        await asyncio.gather(poll(), _push(source))
    entries, accepted_count = db.list_items(source_id=source.id, status="ingested")
    assert accepted_count == 1
    decisions = {
        row["name"]: row["decision"]
        for row in db.backend.execute(
            """SELECT j.name,d.decision FROM reader_delivery_decisions d JOIN scrape_jobs j
           ON j.user_id=d.user_id AND j.uid=d.monitor_uid WHERE d.user_id=?""",
            (db.user_id,),
        ).rows
    }
    assert decisions == {"A": "exclude", "B": "include"}
    unread = sum(not entry.is_read for entry in entries)
    assert unread == 1
    assert db.list_items(job_id=first.id, status="ingested")[1] == 0
    assert db.list_items(job_id=other.id, status="ingested")[1] == 1


@pytest.mark.asyncio
async def test_ack_survives_restart(stores: tuple, tmp_path: Path) -> None:
    """A successful ACK survives loss of every in-process background task."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    await _push(source, process=False)
    assert not db.has_seen_item(source.id, "story")
    reopened = WatchlistsDatabase(db.user_id, backend=_store(tmp_path / "reader.db"))
    delivery = DeliveryService(reopened, collections)
    assert delivery.recover(limit=10) == 1
    await _push(source)
    assert reopened.list_items(source_id=source.id)[1] == 1
    assert reopened.backend.execute("SELECT COUNT(*) FROM reader_delivery_events").scalar == 1
    assert reopened.backend.execute("SELECT COUNT(*) FROM reader_delivery_inbox").scalar == 0


@pytest.mark.asyncio
async def test_304_completes_pending_monitors(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop a 200 before item two, then drain with another monitor's conditional poll."""
    from tldw_Server_API.app.core.Watchlists import pipeline

    db, _, source = stores
    a = _monitor(db, source, "A", "exclude")
    b = _monitor(db, source, "B", "include")
    response = {
        "status": 200,
        "etag": "new",
        "last_modified": "now",
        "items": [dict(ARTICLE, guid=str(i), url=f"https://example.org/{i}") for i in range(3)],
    }

    async def fetch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return response

    monkeypatch.setattr(pipeline, "fetch_rss_feed_history", fetch)
    monkeypatch.setattr(pipeline, "fetch_rss_feed", fetch)
    original = pipeline.DeliveryService.consume
    calls = 0

    class PowerLoss(BaseException):
        """Unclean process exit, unlike a user-requested cancellation."""

    def interrupted(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise PowerLoss
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline.DeliveryService, "consume", interrupted)
    with pytest.raises(PowerLoss):
        await pipeline.run_watchlist_job(int(db.user_id), b.id)
    assert db.get_source(source.id).etag == "new"
    assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_inbox").scalar == 2
    response = {"status": 304}
    await pipeline.run_watchlist_job(int(db.user_id), a.id)
    rows = db.backend.execute("SELECT monitor_uid,decision,item_key FROM reader_delivery_decisions").rows
    assert {(r["monitor_uid"], r["decision"], r["item_key"]) for r in rows} == {
        (uid, action, str(i)) for uid, action in [(a.uid, "exclude"), (b.uid, "include")] for i in range(3)
    }
    assert db.list_items(status="ingested")[1] == 3


@pytest.mark.asyncio
async def test_failed_upsert_does_not_mark_seen(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed Collections write remains recoverable without a second callback."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores

    def fail(**kwargs: Any) -> None:
        raise RuntimeError("blocked")

    with monkeypatch.context() as patch:
        patch.setattr(collections, "upsert_feed_item", fail)
        await _push(source)
    assert not db.has_seen_item(source.id, "story")
    assert not db.list_items()[0]
    assert DeliveryService(db, collections).recover() == 1
    assert db.has_seen_item(source.id, "story")
    assert db.backend.execute("SELECT is_history FROM reader_delivery_events").scalar


@pytest.mark.asyncio
async def test_storage_failure_prevents_ack(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """A persistence outage must be retryable by the hub."""
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints import collections_websub

    def fail(*args: Any) -> None:
        raise RuntimeError("blocked")

    monkeypatch.setattr(collections_websub, "_stage_push", fail)
    with pytest.raises(HTTPException) as exc:
        await _push(stores[2])
    assert exc.value.status_code == 503


@pytest.mark.parametrize("action", ["paused", "exclude", "missing"])
def test_deferred_acceptance_is_history(stores: tuple, action: str) -> None:
    """A paused monitor cannot enable standalone fallback or block future acceptance."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    job = _monitor(db, source, "A", "exclude" if action == "exclude" else "include")
    if action == "paused":
        db.update_job(job.id, {"active": False})
    delivery = DeliveryService(db, collections)
    candidate = dict(ARTICLE, url=None) if action == "missing" else ARTICLE
    assert delivery.register(UUID(source.uid), candidate, monitor_uid=None) is None
    assert not db.has_seen_item(source.id, "story")
    db.update_job(job.id, {"active": True})
    db.set_job_filters(job.id, None)
    assert delivery.register(UUID(source.uid), ARTICLE, monitor_uid=UUID(job.uid)) is not None
    assert db.backend.execute("SELECT is_history FROM reader_delivery_events").scalar


@pytest.mark.parametrize("action", ["replaced", "unsubscribe", "expired", "inactive", "restored"])
@pytest.mark.asyncio
async def test_push_requires_original_live_authorization(stores: tuple, action: str) -> None:
    """An ACK never authorizes a recycled source, restored monitor or expired subscription."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    job = _monitor(db, source, "A", "include")
    sub = db.get_websub_subscription_for_source(source.id)
    await _push(source, process=False)
    if action == "replaced":
        db.update_source(source.id, {"url": "https://example.org/new"})
    elif action == "restored":
        db.delete_job_reversible(job.id, undo_window_seconds=60)
        db.restore_job(job.id)
    elif action == "inactive":
        db.update_source(source.id, {"active": False})
    elif action == "unsubscribe":
        db.update_websub_subscription(sub.id, {"state": "unsubscribed"})
    else:
        db.update_websub_subscription(sub.id, {"expires_at": "2000-01-01T00:00:00+00:00"})
    DeliveryService(db, collections).recover()
    assert not db.list_items()[0]
    assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_inbox").scalar == 0


def _personal_item(collections: CollectionsDatabase, source: SourceRow, *, historical: bool = False) -> Any:
    """Seed a read, personally annotated article under the old hashing scheme."""
    from tldw_Server_API.app.core.Collections.utils import hash_text_sha256

    return collections.upsert_content_item(
        origin="feed" if historical else "manual",
        origin_type="rss" if historical else "bookmark",
        source_id=source.id,
        origin_id=source.id,
        url=ARTICLE["url"],
        canonical_url=ARTICLE["url"],
        domain=None,
        title="Personal title",
        summary=ARTICLE["summary"],
        content_hash=hash_text_sha256(ARTICLE["summary"]),
        word_count=1,
        published_at=None,
        status="archived",
        favorite=True,
        read_at="2026-01-01T00:00:00Z",
        notes="Personal notes",
        tags=["private"],
        metadata={"websub_push": historical, "source_id": source.id},
    )


def test_refresh_never_overwrites_personal_fields_or_matches_on_hash(stores: tuple) -> None:
    """Correspondence must be established before, and after, any insert conflict."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    saved = _personal_item(collections, source)
    delivery = DeliveryService(db, collections)
    for candidate in (ARTICLE, dict(ARTICLE, url="https://example.org/distinct", guid="other")):
        assert delivery.register(UUID(source.uid), candidate, monitor_uid=None)
        original = collections.get_content_item(saved.id)
        assert original.uid == saved.uid and original.url == saved.url
        assert original.read_at == saved.read_at and original.favorite and original.status == "archived"
        assert original.notes == saved.notes and original.tags == saved.tags
    assert collections.get_content_item_by_url("https://example.org/distinct").uid != saved.uid
    assert db.backend.execute("SELECT COUNT(DISTINCT article_uid) FROM reader_delivery_links").scalar == 2


@pytest.mark.parametrize("verified", [False, True])
def test_legacy_push_reconciliation_requires_independent_evidence(stores: tuple, verified: bool) -> None:
    """A mutable source ID cannot suffice, and migration must preserve a verified read."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    saved = _personal_item(collections, source, historical=True)
    if verified:
        db.mark_seen_item(source.id, saved.url)
    delivery = DeliveryService(db, collections)
    assert not delivery.migrate(limit=1)
    assert delivery.migrate(limit=1)
    assert db.backend.execute("SELECT unresolved FROM reader_delivery_migration").scalar == int(not verified)
    entries, total = db.list_items()
    assert total == int(verified)
    if verified:
        assert entries[0].is_read and not entries[0].reviewed
        assert db.backend.execute("SELECT is_history FROM reader_delivery_events").scalar == 1


@pytest.mark.parametrize("saved", [False, True])
def test_shared_and_separate_feeds_retention(stores: tuple, saved: bool) -> None:
    """Shared Watchlists refer to one occurrence, whereas separate feeds expire independently."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, original = stores
    other = _feed(db, "elsewhere")
    shared = db.create_watchlist(name="Shared")
    db.add_source_to_watchlist(shared.id, original.id)
    if saved:
        _personal_item(collections, original)
    delivery = DeliveryService(db, collections)
    for source in (original, other):
        db.update_source(source.id, {"settings_json": json.dumps({"retention": {"max_items": 1}})})
        assert delivery.register(UUID(source.uid), ARTICLE, monitor_uid=None)
    assert db.list_items()[1] == 2
    assert db.list_items(watchlist_id=shared.id)[1] == 1
    assert db.backend.execute("SELECT COUNT(DISTINCT article_uid) FROM reader_delivery_links").scalar == 1
    article = collections.get_content_item_by_url(ARTICLE["url"])
    next_article = dict(ARTICLE, url="https://example.org/new", guid="new")
    assert delivery.register(UUID(original.uid), next_article, monitor_uid=None)
    assert collections.get_content_item(article.id).uid == article.uid
    assert delivery.register(UUID(other.uid), next_article, monitor_uid=None)
    assert bool(collections.get_content_item_by_url(ARTICLE["url"])) == saved
    assert not delivery.register(UUID(other.uid), ARTICLE, monitor_uid=None)
    assert db.list_items()[1] == 2
    assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_events").scalar == 2


@pytest.mark.asyncio
async def test_every_accepting_monitor_has_its_own_run_view(stores: tuple) -> None:
    """Report output can reference the same occurrence in two separate successful runs."""
    from tldw_Server_API.app.core.Watchlists.pipeline import run_watchlist_job

    db, _, source = stores
    first = _monitor(db, source, "A", "include")
    second = _monitor(db, source, "B", "include")
    ids = []
    for job in (first, second):
        run = await run_watchlist_job(int(db.user_id), job.id)
        rows, total = db.list_items(run_id=run["run_id"], job_id=job.id, status="ingested")
        assert total == 1 and rows[0].run_id == run["run_id"] and rows[0].job_id == job.id
        ids.append(rows[0].uid)
    assert ids[0] == ids[1]
    db.delete_job(first.id)
    assert db.list_items(job_id=second.id)[1] == 1
    assert db.list_items(source_id=source.id)[1] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["wordpress", "atom"])
async def test_mixed_page_history_needs_every_monitor_decision(strategy: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A duplicated undecided key on a mixed page must not hide a later page."""
    from tldw_Server_API.app.core.Watchlists import fetchers

    pages = iter([[ARTICLE], [dict(ARTICLE, guid="decided"), ARTICLE], [dict(ARTICLE, guid="later")]])

    async def fetch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"status": 200, "items": next(pages), "atom_links": [{"rel": "prev-archive", "href": "older"}]}

    monkeypatch.setattr(fetchers, "fetch_rss_feed", fetch)
    response = await fetchers.fetch_rss_feed_history(
        "https://example.org/feed", strategy=strategy, max_pages=3, stop_on_seen=True, seen_keys=["decided"]
    )
    assert [it["guid"] for it in response["items"]] == ["story", "decided", "later"]


def test_url_key_keeps_potentially_identifying_components() -> None:
    """Only known trackers and authority casing/default ports may collapse."""
    from tldw_Server_API.app.core.Watchlists.delivery import article_key

    assert article_key("HTTPS://WWW.Example.org:443/path;p/?x=1&utm_source=t&ref=r&x=2#f") == (
        "https://www.example.org/path;p/?x=1&ref=r&x=2#f"
    )
    urls = ["https://example.org/x" + s for s in ("", "/", "#f", ";p", "?ref=r", "?b=2&a=1", "?a=1&b=2")]
    assert len({article_key(url) for url in urls}) == len(urls)
    assert article_key("malformed") is None
    assert article_key("https://[2001:db8::1]:443/story") == "https://[2001:db8::1]/story"
    assert article_key("https://München.example/story") == "https://münchen.example/story"


@pytest.mark.parametrize("host", ["host|other", "%xx", "[::1]suffix"])
def test_url_key_rejects_malformed_authorities(host: str) -> None:
    """A parseable authority alone cannot establish article identity."""
    from tldw_Server_API.app.core.Watchlists.delivery import article_key

    assert article_key(f"https://{host}/story") is None


@pytest.mark.parametrize("url", ["http://rss_service/story", "https://%65xample.org/story"])
def test_registered_names_remain_deliverable(stores: tuple, url: str) -> None:
    """Local aliases and escaped reg-names must survive ingestion and replay unchanged."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService, article_key

    db, collections, source = stores
    service = DeliveryService(db, collections)
    item = dict(ARTICLE, url=url, guid=None)
    uid = service.register(UUID(source.uid), item, monitor_uid=None)
    assert uid is not None
    assert article_key(url) == url
    assert service.register(UUID(source.uid), item, monitor_uid=None) == uid
    assert db.list_items(status="ingested")[1] == 1
    assert db.get_item(1).url == url


@pytest.mark.asyncio
async def test_worker_recovers_immediately_and_repeatedly(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """The ordinary worker needs neither a callback nor a poll to resume."""
    from tldw_Server_API.app.services import watchlist_delivery_recovery as worker

    db, _, source = stores
    await _push(source, process=False)
    stop = asyncio.Event()
    seen = []

    async def owners() -> Any:
        seen.append(db.list_items()[1])
        if len(seen) == 2:
            stop.set()
        yield int(db.user_id)

    monkeypatch.setattr(worker, "active_reader_owners", owners)
    await asyncio.wait_for(worker.run_delivery_recovery(stop, interval=0.01), timeout=5)
    assert seen == [0, 1]


@given(st.lists(st.text(alphabet="abc123.,-~_+", min_size=1), min_size=1, max_size=12))
def test_url_keys_preserve_query_order(values: list[str]) -> None:
    """Removing a tracker never sorts or re-encodes identifying query values."""
    from tldw_Server_API.app.core.Watchlists.delivery import article_key

    pairs = "&".join("ref=" + value for value in values)
    url = f"https://example.org/page?{pairs}#section"
    key = article_key(f"HTTPS://EXAMPLE.ORG:443/page?utm_source=feed&{pairs}#section")
    assert key == url and article_key(key) == key


def test_expired_input_and_oversized_batch_are_discarded(stores: tuple) -> None:
    """Neither an expired record nor an oversized push creates a delivery."""
    from tldw_Server_API.app.core.Watchlists.delivery import MAX_PUSH_ITEMS, DeliveryService, stage_push

    db, collections, source = stores
    sub = db.get_websub_subscription_for_source(source.id)
    with pytest.raises(ValueError, match="push_too_large"):
        stage_push(db, sub, [ARTICLE] * (MAX_PUSH_ITEMS + 1))
    assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_inbox").scalar == 0
    stage_push(db, sub, [ARTICLE])
    db.backend.execute("UPDATE reader_delivery_inbox SET expires_at='2000-01-01'")
    DeliveryService(db, collections).recover()
    assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_inbox").scalar == 0
    assert not db.list_items()[0]


def test_feed_conflict_rechecks_correspondence(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """An insert loser never trusts stale lookup data or a conflicting canonical URL."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    saved = _personal_item(collections, source)
    collections.backend.execute("UPDATE content_items SET url=? WHERE uid=?", ("https://example.org/other", saved.uid))
    original = collections.backend.execute
    simulate_miss = True

    def concurrent_winner(query: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal simulate_miss
        if simulate_miss and "SELECT * FROM content_items" in query:
            simulate_miss = False
            return original("SELECT * FROM content_items WHERE 1=0", connection=kwargs["connection"])
        return original(query, *args, **kwargs)

    monkeypatch.setattr(collections.backend, "execute", concurrent_winner)
    assert DeliveryService(db, collections).register(UUID(source.uid), ARTICLE, monitor_uid=None)
    assert not simulate_miss
    actual = collections.get_content_item(saved.id)
    assert actual.url == "https://example.org/other" and actual.favorite and actual.read_at == saved.read_at
    assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_links").scalar == 0


@pytest.mark.asyncio
async def test_304_exposes_other_monitors_first_run(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """A source-wide ETag cannot suppress the other accepting monitor's first report."""
    from tldw_Server_API.app.core.Watchlists import pipeline

    db, _, source = stores
    first = _monitor(db, source, "A", "exclude")
    other = _monitor(db, source, "B", "include")
    await pipeline.run_watchlist_job(int(db.user_id), first.id)

    async def unchanged(*args: Any, **kwargs: Any) -> dict[str, int]:
        return {"status": 304}

    monkeypatch.setattr(pipeline, "fetch_rss_feed", unchanged)
    monkeypatch.setattr(pipeline, "fetch_rss_feed_history", unchanged)
    report = await pipeline.run_watchlist_job(int(db.user_id), other.id)
    assert db.list_items(run_id=report["run_id"], status="ingested")[1] == 1
    assert report["items_ingested"] == 1
    again = await pipeline.run_watchlist_job(int(db.user_id), other.id)
    assert again["items_ingested"] == 0


@pytest.mark.asyncio
async def test_recovery_owner_inventory_and_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    """The configured single owner or paged active users are each visited once."""
    from types import SimpleNamespace

    from tldw_Server_API.app.services import watchlist_delivery_recovery as worker

    monkeypatch.setattr(worker, "is_single_user_mode", lambda: True)
    monkeypatch.setattr(worker, "get_settings", lambda: SimpleNamespace(SINGLE_USER_FIXED_ID=71))
    assert [uid async for uid in worker.active_reader_owners()] == [71]
    monkeypatch.setattr(worker, "is_single_user_mode", lambda: False)

    async def from_pool() -> Any:
        async def page(*, offset: int, limit: int, is_active: bool) -> tuple[list[dict[str, int]], int]:
            assert is_active
            return [{"id": offset + 1}], 2

        return SimpleNamespace(list_users=page)

    monkeypatch.setattr(worker.AuthnzUsersRepo, "from_pool", from_pool)
    assert [uid async for uid in worker.active_reader_owners(page_size=1)] == [1, 2]
    stop = asyncio.Event()
    calls = []

    def recover(uid: int) -> int:
        calls.append(uid)
        if uid == 1:
            raise RuntimeError("owner unavailable")
        return 0

    monkeypatch.setattr(worker, "recover_owner", recover)

    async def owners() -> Any:
        yield 1
        yield 2
        stop.set()

    monkeypatch.setattr(worker, "active_reader_owners", owners)
    await asyncio.wait_for(worker.run_delivery_recovery(stop), timeout=2)
    assert calls == [1, 2]


def test_unrelated_owner_cannot_stage_a_push(stores: tuple) -> None:
    """Lookups and consumption cannot cross owners sharing the same backend."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService, stage_push

    db, collections, source = stores
    other = WatchlistsDatabase("125", backend=db.backend)
    assert other.get_websub_subscription_by_token(source.name) is None
    with pytest.raises(ValueError, match="owner"):
        DeliveryService(other, collections)
    with pytest.raises(KeyError):
        stage_push(other, db.get_websub_subscription_for_source(source.id), [ARTICLE])


@pytest.mark.asyncio
async def test_feed_owned_refresh_keeps_user_fields(stores: tuple) -> None:
    """A feed-owned row remains safe after a person archives, annotates and reads it."""
    db, collections, source = stores
    await _push(source)
    row = collections.get_content_item_by_url(ARTICLE["url"])
    saved = collections.update_content_item(
        row.id, status="archived", favorite=True, tags=["saved"], notes="Keep", read_at="2026-01-01T00:00:00Z"
    )
    await _push(source)
    refreshed = collections.get_content_item(row.id)
    assert refreshed.read_at == saved.read_at and refreshed.status == "archived"
    assert refreshed.tags == ["saved"] and refreshed.favorite and refreshed.notes == "Keep"
    assert refreshed.uid == row.uid and refreshed.url == row.url


@pytest.mark.parametrize("change", ["cancel", "delete", "restore"])
def test_surviving_monitor_owns_staged_obligation(stores: tuple, change: str) -> None:
    """A cancelled initiator cannot swallow another monitor's work after a 200."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    first = _monitor(db, source, "A", "include")
    other = _monitor(db, source, "B", "include")
    run = db.create_run(first.id, status="running")
    service = DeliveryService(db, collections)
    service.stage_poll(
        source,
        [ARTICLE],
        monitor_uid=first.uid,
        run_id=run.id,
        origin="feed",
        require_include=False,
        response={"etag": "new"},
    )
    assert db.get_source(source.id).etag == "new"
    if change == "cancel":
        db.update_run(run.id, status="cancelled")
    elif change == "delete":
        db.delete_job(first.id)
    else:
        db.delete_job_reversible(first.id, undo_window_seconds=60)
        db.restore_job(first.id)

    current = db.create_run(other.id, status="running")
    items = service.conditional_poll(source, monitor_uid=other.uid, job_id=other.id, run_id=current.id)
    assert len(items) == 1 and items[0].job_id == other.id
    assert db.backend.execute("SELECT monitor_uid FROM reader_delivery_decisions").rows == [{"monitor_uid": other.uid}]
    assert db.backend.execute("SELECT run_id FROM reader_delivery_runs").rows == [{"run_id": current.id}]


@pytest.mark.parametrize("reference", ["media_collection", "highlight"])
def test_retention_preserves_personal_references(stores: tuple, reference: str) -> None:
    """Retiring the last feed copy cannot orphan an independent personal reference."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    service = DeliveryService(db, collections)
    db.update_source(source.id, {"settings_json": json.dumps({"retention": {"max_items": 1}})})
    service.register(UUID(source.uid), ARTICLE, monitor_uid=None)
    article = collections.get_content_item_by_url(ARTICLE["url"])
    if reference == "media_collection":
        saved = collections.create_media_collection(name="Personal", kind="playlist")
        collections.add_media_collection_item(
            collection_id=saved.id, source_url=article.url, content_item_id=article.id
        )
    else:
        # Legacy stores may contain highlights created before the reading-only write guard.
        collections.backend.execute(
            "INSERT INTO reading_highlights(user_id,item_id,quote,created_at) VALUES(?,?,?,?)",
            (collections.user_id, article.id, "Same", article.created_at),
        )
    service.register(UUID(source.uid), dict(ARTICLE, url="https://example.org/new", guid="new"), monitor_uid=None)
    assert db.list_items()[1] == 1
    assert collections.get_content_item_by_url(ARTICLE["url"]).uid == article.uid


@pytest.mark.parametrize("strategy", ["wordpress", "atom"])
@pytest.mark.asyncio
async def test_archive_event_is_history_regardless_of_publication(
    stores: tuple, strategy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only explicit archive navigation makes a first observation historical."""
    from tldw_Server_API.app.core.Watchlists import fetchers, pipeline

    db, _, source = stores
    db.update_source(source.id, {"settings_json": json.dumps({"history": {"strategy": strategy, "max_pages": 2}})})
    monitor = _monitor(db, source, "A", "include")
    pages = iter(
        [
            [dict(ARTICLE, published="2000-01-01")],
            [dict(ARTICLE, guid="archive", url="https://example.org/archive", published="2030-01-01")],
        ]
    )

    async def fetch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"status": 200, "items": next(pages), "atom_links": [{"rel": "prev-archive", "href": "older"}]}

    monkeypatch.setattr(fetchers, "fetch_rss_feed", fetch)
    monkeypatch.setattr(pipeline, "fetch_rss_feed_history", fetchers.fetch_rss_feed_history)
    await pipeline.run_watchlist_job(int(db.user_id), monitor.id)
    rows = db.backend.execute(
        "SELECT i.url,e.is_history FROM reader_delivery_events e JOIN scraped_items i ON i.uid=e.entry_uid"
    ).rows
    assert {r["url"]: r["is_history"] for r in rows} == {ARTICLE["url"]: 0, "https://example.org/archive": 1}


def _migrated_poll(stores: tuple, guid: str | None) -> tuple[JobRow, ScrapedItemRow]:
    """Migrate a reviewed poll article before its first live delivery."""
    from datetime import datetime, timezone

    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    job = _monitor(db, source, "A", "include")
    run = db.create_run(job.id, status="finished")
    item_id = db.backend.execute(
        """INSERT INTO scraped_items(run_id,job_id,source_id,url,status,reviewed,created_at)
           VALUES(?,?,?,?,'ingested',1,?) RETURNING id""",
        (run.id, job.id, source.id, ARTICLE["url"], datetime.now(timezone.utc).isoformat()),
    ).scalar
    db.mark_seen_item(source.id, guid or ARTICLE["url"])
    service = DeliveryService(db, collections)
    assert not service.migrate() and service.migrate()
    original = db.get_item(item_id)
    assert original.is_read
    return job, original


@pytest.mark.parametrize("guid", [None, "story"])
def test_migrated_poll_replay_preserves_uid_and_read(stores: tuple, guid: str | None) -> None:
    """Only a unique, verified legacy occurrence of this endpoint may be reused."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    job, original = _migrated_poll(stores, guid)
    service = DeliveryService(db, collections)
    current = db.create_run(job.id, status="running")
    pending = service.stage_poll(
        source,
        [dict(ARTICLE, guid=guid)],
        monitor_uid=job.uid,
        run_id=current.id,
        origin="feed",
        require_include=False,
        response={},
    )
    result = service.consume(pending[0])
    assert result.entry_uid == UUID(original.uid) and result.item is None
    assert db.list_items(run_id=original.run_id, status="ingested")[1] == 1
    assert db.list_items(run_id=current.id, status="ingested")[1] == 0
    for _ in range(2):
        assert service.register(UUID(source.uid), dict(ARTICLE, guid=guid), monitor_uid=UUID(job.uid)) == UUID(
            original.uid
        )
    assert db.list_items(status="ingested")[1] == 1 and db.get_item(original.id).is_read
    assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_events WHERE is_history=0").scalar == 0


def test_recycled_guid_preserves_both_deliveries(stores: tuple) -> None:
    """A second URL under one GUID is distinct, repeatable and never relinks the first."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    service = DeliveryService(db, collections)
    original = service.register(UUID(source.uid), ARTICLE, monitor_uid=None)
    another = dict(ARTICLE, url="https://example.org/different")
    second = service.register(UUID(source.uid), another, monitor_uid=None)
    assert second and original and second != original
    assert service.register(UUID(source.uid), another, monitor_uid=None) == second
    assert service.register(UUID(source.uid), ARTICLE, monitor_uid=None) == original
    assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_decisions").scalar == 2
    assert db.backend.execute("SELECT entry_uid FROM reader_delivery_links").rows == [{"entry_uid": str(original)}]


@pytest.mark.asyncio
async def test_history_key_distinguishes_guid_and_url(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """A known GUID spelling cannot end traversal for a new URL-only entry or a recycled GUID."""
    from tldw_Server_API.app.core.Watchlists import fetchers
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    service = DeliveryService(db, collections)
    job = _monitor(db, source, "A", "include")
    known = dict(ARTICLE, guid="https://example.org/collision")
    service.register(UUID(source.uid), known, monitor_uid=UUID(job.uid))
    decided = service.seen_keys(source.uid, job.uid, 25)
    pages = iter(
        [
            [known],
            [dict(ARTICLE, guid=None, url=known["guid"]), dict(known, url="https://example.org/second")],
            [known],
        ]
    )

    async def fetch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"status": 200, "items": next(pages)}

    monkeypatch.setattr(fetchers, "fetch_rss_feed", fetch)
    response = await fetchers.fetch_rss_feed_history(
        "https://example.org/feed", strategy="wordpress", max_pages=3, stop_on_seen=True, seen_keys=decided
    )
    assert len(response["items"]) == 3 and response["stop_on_seen_triggered"]


@pytest.mark.parametrize("route", ["callback", "register", "poll"])
@pytest.mark.asyncio
async def test_owner_policy_persisted_for_every_path(
    stores: tuple, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Apply one include-only default before staging and keep it through recovery."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.Watchlists import pipeline
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    job = _monitor(db, source, "A", "include")
    db.set_job_filters(
        job.id, [{"type": "keyword", "action": "include", "value": {"keywords": ["NoMatch"], "match": "any"}}]
    )
    service = DeliveryService(db, collections)

    async def fetchone(sql: str, org_id: int) -> dict[str, Any]:
        assert org_id == 731
        return {"metadata": {"watchlists": {"require_include_default": True}}}

    async def pool() -> Any:
        return SimpleNamespace(fetchone=fetchone, pool=None)

    monkeypatch.setattr(pipeline, "get_db_pool", pool)
    monkeypatch.delenv("WATCHLISTS_REQUIRE_INCLUDE_DEFAULT", raising=False)
    with scoped_context(user_id=int(db.user_id), org_ids=[731]):
        if route == "poll":
            await pipeline.run_watchlist_job(int(db.user_id), job.id)
        elif route == "callback":
            await _push(source, process=False)
            assert db.backend.execute("SELECT require_include FROM reader_delivery_inbox").scalar == 1
        else:
            await asyncio.to_thread(service.register, UUID(source.uid), ARTICLE, monitor_uid=UUID(job.uid))
    service.recover()
    assert db.list_items(status="ingested")[1] == 0
    assert db.backend.execute("SELECT decision FROM reader_delivery_decisions").scalar == "exclude"


def test_periodic_retention_reaps_idle_standalone_feed(stores: tuple) -> None:
    """No new poll or subscription push is needed to expire an old occurrence."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService
    from tldw_Server_API.app.services.watchlist_delivery_recovery import recover_owner

    db, collections, source = stores
    db.update_source(source.id, {"settings_json": json.dumps({"retention": {"retention_days": 1}})})
    DeliveryService(db, collections).register(UUID(source.uid), ARTICLE, monitor_uid=None)
    db.backend.execute("UPDATE scraped_items SET created_at='2000-01-01'")
    assert recover_owner(int(db.user_id), limit=1) == 0
    assert db.list_items()[1] == 0
    assert not collections.get_content_item_by_url(ARTICLE["url"])


@pytest.mark.parametrize("reverse", [False, True])
def test_retention_uses_batch_order_not_processing_order(stores: tuple, reverse: bool) -> None:
    """Keep the feed head even when retries finish in an arbitrary order."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService, stage_push

    db, collections, source = stores
    db.update_source(source.id, {"settings_json": json.dumps({"retention": {"max_items": 1}})})
    items = [dict(ARTICLE, guid=str(i), url=f"https://example.org/{i}") for i in range(3)]
    ids = stage_push(db, db.get_websub_subscription_for_source(source.id), items)
    service = DeliveryService(db, collections)
    for uid in reversed(ids) if reverse else ids:
        service.consume(uid)
    assert [row.url for row in db.list_items()[0]] == [items[0]["url"]]


@pytest.mark.asyncio
async def test_batch_order_survives_live_poll_reporting(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """An item outside the cap gets no report and cannot abort the remaining batch."""
    from tldw_Server_API.app.core.Watchlists import pipeline

    db, _, source = stores
    monitor = _monitor(db, source, "A", "include")
    db.update_source(source.id, {"settings_json": json.dumps({"retention": {"max_items": 1}})})
    items = [dict(ARTICLE, guid=str(i), url=f"https://example.org/{i}") for i in range(3)]

    async def fetch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"status": 200, "items": items}

    monkeypatch.setattr(pipeline, "fetch_rss_feed_history", fetch)
    monkeypatch.setattr(pipeline, "fetch_rss_feed", fetch)
    report = await pipeline.run_watchlist_job(int(db.user_id), monitor.id)
    assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_inbox").scalar == 0
    assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_expired").scalar == 2
    assert report["items_ingested"] == 1
    assert [row.url for row in db.list_items(run_id=report["run_id"])[0]] == [items[0]["url"]]


@pytest.mark.asyncio
async def test_owner_policy_callback_ignores_foreign_scope(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unauthenticated WebSub callback must use the verified subscription owner's membership."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.Watchlists import pipeline

    db, _, source = stores
    job = _monitor(db, source, "A", "include")
    db.set_job_filters(job.id, [{"type": "keyword", "action": "include", "value": {"keywords": ["absent"]}}])

    async def lookup(sql: str, owner: int) -> dict[str, Any]:
        assert owner == int(db.user_id) and "org_members" in sql
        return {"metadata": json.dumps({"watchlists_require_include_default": True})}

    async def pool() -> Any:
        return SimpleNamespace(fetchone=lookup)

    monkeypatch.setattr(pipeline, "get_db_pool", pool)
    monkeypatch.setattr(pipeline, "is_single_user_mode", lambda: False)
    with scoped_context(user_id=int(db.user_id) + 1, org_ids=[999]):
        await _push(source)
    assert db.backend.execute("SELECT decision FROM reader_delivery_decisions").scalar == "exclude"


def test_periodic_retention_advances_past_live_source(stores: tuple) -> None:
    """One source per tick still reaches the next idle standalone feed."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService
    from tldw_Server_API.app.services.watchlist_delivery_recovery import recover_owner

    db, collections, source = stores
    other = _feed(db, "second")
    for feed in (source, other):
        db.update_source(feed.id, {"settings_json": json.dumps({"retention": {"retention_days": 1}})})
        DeliveryService(db, collections).register(UUID(feed.uid), ARTICLE, monitor_uid=None)
    db.backend.execute("UPDATE scraped_items SET created_at='2000-01-01' WHERE source_uid=?", (other.uid,))
    recover_owner(int(db.user_id), limit=1)
    assert db.list_items()[1] == 2
    recover_owner(int(db.user_id), limit=1)
    assert [row.source_uid for row in db.list_items()[0]] == [source.uid]
    assert collections.get_content_item_by_url(ARTICLE["url"])


def _stage_page(stores: tuple, job: JobRow, items: list[dict[str, Any]]) -> list[str]:
    """Stage a fresh, verified poll response without choosing a completion order."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    run = db.create_run(job.id, status="running")
    return DeliveryService(db, collections).stage_poll(
        source, items, monitor_uid=job.uid, run_id=run.id, origin="feed", require_include=False, response={}
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("tail", ["new", "excluded", "replay"])
def test_retention_legacy_head_on_first_poll(stores: tuple, reverse: bool, tail: str) -> None:
    """Only a new live tail can publish the legacy head's position, in either completion order."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    job, head = _migrated_poll(stores, ARTICLE["guid"])
    service = DeliveryService(db, collections)
    db.update_source(source.id, {"settings_json": json.dumps({"retention": {"max_items": 1}})})
    older = dict(ARTICLE, title="Older", guid="older", url="https://example.org/older")
    if tail == "excluded":
        db.set_job_filters(job.id, [{"type": "keyword", "action": "exclude", "value": {"keywords": ["Older"]}}])
    ids = _stage_page(stores, job, [ARTICLE, ARTICLE if tail == "replay" else older])
    assert db.get_item(head.id).delivery_key == f"legacy:{head.uid}"
    for uid in reversed(ids) if reverse else ids:
        service.consume(uid)
    retained = db.list_items(status="ingested")[0]
    assert [(row.uid, row.is_read) for row in retained] == [(head.uid, True)]
    assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_pending_positions").scalar == 0
    positions = db.backend.execute("SELECT entry_uid,ordinal FROM reader_delivery_positions").rows
    assert positions == ([{"entry_uid": head.uid, "ordinal": 0}] if tail == "new" else [])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("transport", "archive", "rejected"),
    [
        ("poll", False, False),
        ("poll", True, False),
        ("poll", False, True),
        ("push", False, False),
        ("push", False, True),
    ],
)
def test_retention_repeated_head_survives_older_tail(
    stores: tuple, reverse: bool, transport: str, archive: bool, rejected: bool
) -> None:
    """A prior rejection does not make the tail an accepted occurrence in either transport."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService, stage_push

    db, collections, source = stores
    job = _monitor(db, source, "A", "include")
    db.update_source(source.id, {"settings_json": json.dumps({"retention": {"max_items": 1}})})
    service = DeliveryService(db, collections)
    head = service.register(UUID(source.uid), ARTICLE, monitor_uid=UUID(job.uid))
    event = db.backend.execute("SELECT * FROM reader_delivery_events").first
    older = dict(ARTICLE, guid="older", url="https://example.org/older", is_history=archive)
    if rejected:
        db.set_job_filters(job.id, [{"type": "all", "action": "exclude"}])
        assert service.register(UUID(source.uid), older, monitor_uid=UUID(job.uid)) is None
        assert (
            db.backend.execute("SELECT decision FROM reader_delivery_decisions WHERE item_key='older'").scalar
            == "exclude"
        )
        db.set_job_filters(job.id, None)
    if transport == "push":
        ids = stage_push(db, db.get_websub_subscription_for_source(source.id), [ARTICLE, older])
    else:
        ids = _stage_page(stores, job, [ARTICLE, older])
    for uid in reversed(ids) if reverse else ids:
        service.consume(uid)
    assert [row.uid for row in db.list_items(status="ingested")[0]] == [str(head)]
    assert db.backend.execute("SELECT * FROM reader_delivery_events").rows == [event]
    assert service.register(UUID(source.uid), older, monitor_uid=UUID(job.uid)) is None


@pytest.mark.parametrize("replay", ["retry", "archive", "push", "page", "full_page", "excluded_push", "excluded_poll"])
def test_retention_replay_cannot_promote_old_entry(stores: tuple, replay: str) -> None:
    """A replay must accept a new live entry before it can reorder the retained page."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService, stage_push

    db, collections, source = stores
    job = _monitor(db, source, "A", "include")
    service = DeliveryService(db, collections)
    db.update_source(source.id, {"settings_json": json.dumps({"retention": {"max_items": 2}})})
    old = dict(ARTICLE, guid="old", url="https://example.org/old")
    earlier = [old, ARTICLE] if replay == "full_page" else [old]
    pending = _stage_page(stores, job, earlier)
    for uid in _stage_page(stores, job, [ARTICLE, old]):
        service.consume(uid)
    if replay == "archive":
        service.consume(_stage_page(stores, job, [dict(old, is_history=True)])[0])
    if replay == "push":
        service.register(UUID(source.uid), old, monitor_uid=None)
    if replay in {"page", "full_page"}:
        for uid in _stage_page(stores, job, earlier):
            service.consume(uid)
    if replay in {"excluded_push", "excluded_poll"}:
        rejected = dict(ARTICLE, title="Rejected", guid="rejected", url="https://example.org/rejected")
        db.set_job_filters(job.id, [{"type": "keyword", "action": "exclude", "value": {"keywords": ["Rejected"]}}])
        assert service.register(UUID(source.uid), rejected, monitor_uid=UUID(job.uid)) is None
        if replay == "excluded_push":
            ids = stage_push(db, db.get_websub_subscription_for_source(source.id), [old, rejected])
        else:
            ids = _stage_page(stores, job, [old, rejected])
        for uid in ids:
            service.consume(uid)
        assert (
            db.backend.execute("SELECT decision FROM reader_delivery_decisions WHERE item_key='rejected'").scalar
            == "exclude"
        )
        assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_pending_positions").scalar == 0
    for uid in pending:
        service.consume(uid, recovery=True)
    newest = dict(ARTICLE, guid="latest", url="https://example.org/latest")
    service.register(UUID(source.uid), newest, monitor_uid=None)
    assert {row.url for row in db.list_items(status="ingested")[0]} == {ARTICLE["url"], newest["url"]}


@pytest.mark.asyncio
async def test_retention_malformed_feed_does_not_stop_recovery(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """An invalid settings object must leave the next feed, owner and tick available."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService
    from tldw_Server_API.app.services import watchlist_delivery_recovery as worker

    db, collections, source = stores
    other = _feed(db, "valid")
    service = DeliveryService(db, collections)
    for feed in (source, other):
        service.register(UUID(feed.uid), ARTICLE, monitor_uid=None)
    db.update_source(source.id, {"settings_json": json.dumps({"retention": True})})
    db.update_source(other.id, {"settings_json": json.dumps({"retention": {"retention_days": 1}})})
    db.backend.execute("UPDATE scraped_items SET created_at='2000-01-01'")
    stop = asyncio.Event()
    calls = []
    original = worker.recover_owner

    async def owners() -> Any:
        yield int(db.user_id)
        yield int(db.user_id) + 1
        if len(calls) >= 4:
            stop.set()

    def recover(owner: int) -> int:
        calls.append(owner)
        return original(owner) if owner == int(db.user_id) else 0

    monkeypatch.setattr(worker, "active_reader_owners", owners)
    monkeypatch.setattr(worker, "recover_owner", recover)
    await asyncio.wait_for(worker.run_delivery_recovery(stop, interval=0.01), timeout=5)
    assert calls == [int(db.user_id), int(db.user_id) + 1] * 2
    assert [row.source_uid for row in db.list_items(status="ingested")[0]] == [source.uid]


@pytest.mark.parametrize("policy", [{"max_items": True}, {"retention_days": True}, {"max_items": []}])
def test_retention_malformed_limits_never_trigger_deletion(stores: tuple, policy: dict[str, Any]) -> None:
    """JSON booleans are not integer retention policies."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService
    from tldw_Server_API.app.services.watchlist_delivery_recovery import recover_owner

    db, collections, source = stores
    service = DeliveryService(db, collections)
    service.register(UUID(source.uid), ARTICLE, monitor_uid=None)
    service.register(UUID(source.uid), dict(ARTICLE, guid="second", url="https://example.org/second"), monitor_uid=None)
    db.backend.execute("UPDATE scraped_items SET created_at='2000-01-01'")
    db.update_source(source.id, {"settings_json": json.dumps({"retention": policy})})
    recover_owner(int(db.user_id))
    assert db.list_items(status="ingested")[1] == 2


@pytest.mark.parametrize("guid", [None, "story"])
def test_retention_legacy_expiry_before_first_replay(stores: tuple, guid: str | None) -> None:
    """An expired legacy row's verified source and URL must outlive the row."""
    from datetime import datetime, timezone

    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService
    from tldw_Server_API.app.services.watchlist_delivery_recovery import recover_owner

    db, collections, source = stores
    job = _monitor(db, source, "A", "include")
    run = db.create_run(job.id, status="finished")
    db.backend.execute(
        """INSERT INTO scraped_items(run_id,job_id,source_id,url,status,reviewed,created_at)
           VALUES(?,?,?,?,'ingested',1,?)""",
        (run.id, job.id, source.id, ARTICLE["url"], datetime.now(timezone.utc).isoformat()),
    )
    db.mark_seen_item(source.id, guid or ARTICLE["url"])
    service = DeliveryService(db, collections)
    assert not service.migrate() and service.migrate()
    assert db.list_items(status="ingested")[1] == 1
    db.update_source(source.id, {"settings_json": json.dumps({"retention": {"retention_days": 1}})})
    db.backend.execute("UPDATE scraped_items SET created_at='2000-01-01'")
    recover_owner(int(db.user_id))
    assert db.list_items(status="ingested")[1] == 0
    candidate = dict(ARTICLE, guid=guid)
    assert service.register(UUID(source.uid), candidate, monitor_uid=UUID(job.uid)) is None
    assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_events").scalar == 0
    other = _feed(db, "other")
    assert service.register(UUID(other.uid), candidate, monitor_uid=None)
    distinct = dict(ARTICLE, guid="never-seen")
    new_uid = service.register(UUID(source.uid), distinct, monitor_uid=UUID(job.uid))
    assert new_uid
    assert service.register(UUID(source.uid), distinct, monitor_uid=UUID(job.uid)) == new_uid
    assert service.register(UUID(source.uid), candidate, monitor_uid=UUID(job.uid)) is None
    assert (
        db.backend.execute("SELECT COUNT(*) FROM reader_delivery_links WHERE entry_uid=?", (str(new_uid),)).scalar == 0
    )
    assert db.list_items(source_id=source.id, status="ingested")[1] == 1
    assert service.register(
        UUID(source.uid), dict(candidate, url="https://example.org/different"), monitor_uid=UUID(job.uid)
    )


@pytest.mark.parametrize("proof", ["unchanged", "changed", "late"])
def test_delivery_captures_original_counterpart_before_delayed_scan(
    stores: tuple, proof: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retry may refresh the live article, but only delivery can supply its original decision version."""
    from tldw_Server_API.app.api.v1.schemas.smart_folders import FolderDraft, Scope
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService
    from tldw_Server_API.app.core.Watchlists.folder_scan import FolderScanner
    from tldw_Server_API.app.core.Watchlists.folders import FolderService
    from tldw_Server_API.tests.Watchlists.test_folder_scan import _request
    from tldw_Server_API.tests.Watchlists.test_folder_scope import _rule

    db, collections, source = stores
    deliveries = DeliveryService(db, collections)
    assert deliveries.migrate()
    folder = FolderService(db).save(
        FolderDraft(name="New", scope=Scope(mode="all"), rule=_rule("Article"), file_on_match=True), None
    )
    with monkeypatch.context() as patch:
        if proof == "late":
            patch.setattr(collections, "upsert_feed_item", lambda **fields: None)
        entry = deliveries.register(UUID(source.uid), ARTICLE, monitor_uid=None)
    if proof == "changed":
        collections.update_content_item(collections.list_content_items()[0][0].id, clear_read_at=True)
    assert deliveries.register(UUID(source.uid), ARTICLE, monitor_uid=None) == entry
    article = collections.list_content_items()[0][0]
    scanner = FolderScanner(db, collections)
    build = scanner.scan(_request(folder, "incremental"), None, 2)
    assert scanner.publish(build.scan_uid)
    match = db.backend.execute(
        "SELECT * FROM smart_folder_memberships WHERE user_id=? AND entry_uid=?", (db.user_id, str(entry))
    ).first
    assert not match["is_history"]
    assert match["article_uid"] == article.uid
    assert match["article_version"] == article.read_version
    assert match["original_article_uid"] == (None if proof == "late" else article.uid)
    assert match["original_article_version"] == (None if proof == "late" else 0)
    assert bool(match["original_counterpart"]) == (proof == "unchanged")


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", ["periodic", "conditional"])
async def test_live_enrichment_survives_recovery(stores: tuple, monkeypatch: pytest.MonkeyPatch, recover: str) -> None:
    """Hold a real poll at the article fetch while another consumer tries to drain it."""
    from tldw_Server_API.app.core.Watchlists import pipeline
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    first = _monitor(db, source, "A", "include")
    second = _monitor(db, source, "B", "include")
    service = DeliveryService(db, collections)
    started, release = asyncio.Event(), asyncio.Event()
    queued = []

    async def fetch(link: str) -> dict[str, str]:
        started.set()
        await release.wait()
        return dict(ARTICLE, content="full text")

    async def enqueue(**kwargs: Any) -> None:
        queued.append(kwargs["content"])

    monkeypatch.setattr(pipeline, "fetch_site_article", fetch)
    monkeypatch.setattr(pipeline, "enqueue_embeddings_job_for_item", enqueue)
    task = asyncio.create_task(pipeline.run_watchlist_job(int(db.user_id), first.id))
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        if recover == "periodic":
            await asyncio.to_thread(service.recover)
        else:
            run = db.create_run(second.id, status="running")
            await asyncio.to_thread(
                service.conditional_poll, source, monitor_uid=second.uid, job_id=second.id, run_id=run.id
            )
        pending = db.backend.execute("SELECT COUNT(*) FROM reader_delivery_inbox").scalar
    finally:
        release.set()
        report = await task
    assert pending == 1 and report["items_ingested"] == 1
    assert queued == ["full text"]
    assert db.backend.execute("SELECT is_history FROM reader_delivery_events").scalar == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("repeat_monitor", [False, True])
@pytest.mark.parametrize("initial_failure,inline", [(False, None), (True, None), (False, "snippet")])
async def test_complete_repeated_poll_skips_fetch_and_persistence(
    stores: tuple, monkeypatch: pytest.MonkeyPatch, initial_failure: bool, inline: str | None, repeat_monitor: bool
) -> None:
    """Retry missing enrichment once and preserve it across monitor reports and duplicates."""
    from contextlib import nullcontext

    from tldw_Server_API.app.core.Watchlists import pipeline

    db, collections, source = stores
    jobs = [_monitor(db, source, name, "include") for name in ("A", "B")]
    for job in jobs:
        db.update_job(job.id, {"output_prefs_json": '{"persist_to_media_db":true}'})
    fetched, persisted, queued = [], [], []

    async def feed(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"status": 200, "items": [dict(ARTICLE, content=inline) if inline else ARTICLE]}

    async def fetch(link: str) -> dict[str, str] | None:
        fetched.append(link)
        if initial_failure and len(fetched) == 1:
            return None
        return dict(ARTICLE, title="Enriched headline", content="complete")

    async def enqueue(**kwargs: Any) -> None:
        queued.append(kwargs["content"])

    def ingest(**kwargs: Any) -> tuple[int, str, str]:
        persisted.append(kwargs["content"])
        return 8, "media", "ok"

    monkeypatch.setattr(pipeline, "fetch_rss_feed", feed)
    monkeypatch.setattr(pipeline, "fetch_rss_feed_history", feed)
    monkeypatch.setattr(pipeline, "fetch_site_article", fetch)
    monkeypatch.setattr(pipeline, "enqueue_embeddings_job_for_item", enqueue)
    monkeypatch.setattr(pipeline, "managed_media_database", lambda **kwargs: nullcontext(object()))
    monkeypatch.setattr(pipeline.DatabasePaths, "get_media_db_path", lambda _: "unused")
    monkeypatch.setattr(pipeline, "_ingest_watchlist_media", ingest)
    reports = []
    for index, job in enumerate([jobs[0], jobs[0] if repeat_monitor else jobs[1], jobs[1]]):
        reports.append(await pipeline.run_watchlist_job(int(db.user_id), job.id))
        if initial_failure and index == 0:
            assert queued == ["Same"]
            continue
        article = collections.get_content_item_by_url(ARTICLE["url"])
        assert article is not None
        assert (article.title, article.summary) == ("Enriched headline", "complete")
        assert collections.list_content_items(q="Enriched")[1] == 1
        assert collections.list_content_items(q="complete")[1] == 1
        assert collections.list_content_items(q="Same")[1] == 0
        assert queued == (["Same", "complete"] if initial_failure else ["complete"])
    assert len(fetched) == 1 + int(initial_failure)
    assert persisted == ["complete"]
    assert [r["items_ingested"] for r in reports] == ([1, 0, 1] if repeat_monitor else [1, 1, 0])
    assert db.backend.execute("SELECT COUNT(*) FROM reader_delivery_decisions").scalar == 2
    assert db.backend.execute("SELECT media_id FROM scraped_items WHERE ingestion_outcome='ingested'").scalar == 8


def test_repeated_poll_with_fresh_enrichment_refreshes_collections(stores: tuple) -> None:
    """A real article revision still updates the searchable fields on a duplicate report."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    monitor = _monitor(db, source, "A", "include")
    delivery = DeliveryService(db, collections)
    for text in ("original", "revised"):
        (uid,) = _stage_page(stores, monitor, [ARTICLE])
        result = delivery.consume(uid, enrichment={"title": f"{text} headline", "summary": text, "content": text})
        assert result.article is not None
        assert (result.article.title, result.article.summary) == (f"{text} headline", text)
    assert result.item is None
    assert result.article.content_changed
    assert collections.list_content_items(q="revised")[1] == 1
    assert collections.list_content_items(q="original")[1] == 0


def test_expired_poll_claim_recovered_after_restart(stores: tuple) -> None:
    """Discovery plus takeover both honor renewal. Expiry allows one conservative replay."""
    from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    monitor = _monitor(db, source, "A", "include")
    (uid,) = _stage_page(stores, monitor, [ARTICLE])
    repo = DeliveryRepository(db, None)
    assert repo.pending(1) == [uid]
    run = db.backend.execute("SELECT run_id FROM reader_delivery_inbox").scalar
    repo.claim_poll(run, monitor.uid)
    assert not repo.pending(1)
    assert not DeliveryService(db, collections).consume(uid, recovery=True).entry_uid
    db.backend.execute("UPDATE scrape_runs SET delivery_claim=0 WHERE id=?", (run,))
    reopened = WatchlistsDatabase(124, backend=db.backend)
    assert DeliveryService(reopened, collections).recover() == 1
    assert DeliveryService(reopened, collections).recover() == 0
    assert db.backend.execute("SELECT is_history FROM reader_delivery_events").scalar == 1


@pytest.mark.parametrize("mode", ["manual", "health", "delete", "replace", "expired"])
def test_retirement_cascades_while_paused(
    stores: tuple, mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Physical occurrences and derived vectors expire independently of processing and polling."""
    from tldw_Server_API.app.api.v1.schemas.smart_folders import Scope
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService
    from tldw_Server_API.app.core.Watchlists.folder_scan import FolderScanner
    from tldw_Server_API.app.core.Watchlists.folders import FolderService
    from tldw_Server_API.app.services.watchlist_delivery_recovery import recover_owner
    from tldw_Server_API.tests.Watchlists.test_folder_scan import _request
    from tldw_Server_API.tests.Watchlists.test_folder_scope import _draft

    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    db, collections, source = stores
    delivery = DeliveryService(db, collections)
    uid = str(delivery.register(UUID(source.uid), dict(ARTICLE, title="Physics"), monitor_uid=None))
    other = _feed(db, "copy")
    copy = str(delivery.register(UUID(other.uid), ARTICLE, monitor_uid=None))
    saved = dict(ARTICLE, url="https://example.org/saved", guid="saved")
    delivery.register(UUID(source.uid), saved, monitor_uid=None)
    personal = collections.get_content_item_by_url(saved["url"])
    collections.update_content_item(personal.id, favorite=True)
    folders = FolderService(db, collections)
    folder = folders.save(_draft(Scope(mode="all")), None)
    scanner = FolderScanner(db, collections)
    request = _request(folder, "rebuild")
    scanner.scan(request, None, 200)
    assert scanner.publish(request.scan_uid)
    db.backend.execute(
        """INSERT INTO smart_folder_vectors(user_id,scan_uid,entry_uid,vector_json)
      VALUES(?,?,?,'[1,0]')""",
        (db.user_id, str(request.scan_uid), uid),
    )
    folders.pause(folder.uid, "processing", 1)
    if mode in {"manual", "health"}:
        db.update_source(source.id, {"settings_json": json.dumps({"retention": {"retention_days": 1}})})
        if mode == "manual":
            db.update_source(source.id, {"active": False})
        else:
            db.update_source_scrape_meta(source.id, active=0)
        db.backend.execute("UPDATE scraped_items SET created_at='2000-01-01' WHERE source_uid=?", (source.uid,))
    elif mode == "delete":
        db.delete_source(source.id)
    elif mode == "replace":
        db.update_source(source.id, {"url": "https://example.org/changed"})
    else:
        db.delete_source_reversible(source.id, undo_window_seconds=60)
        recover_owner(int(db.user_id))
        assert db.backend.execute("SELECT COUNT(*) FROM scraped_items WHERE uid=?", (uid,)).scalar == 1
        db.backend.execute("UPDATE deleted_sources SET expires_at='2000-01-01'")
    recover_owner(int(db.user_id))
    assert db.backend.execute("SELECT uid FROM scraped_items").rows == [{"uid": copy}]
    assert db.backend.execute("SELECT entry_uid FROM reader_delivery_links").rows == [{"entry_uid": copy}]
    assert not db.backend.execute("SELECT 1 FROM smart_folder_vectors WHERE entry_uid=?", (uid,)).scalar
    assert not db.backend.execute("SELECT 1 FROM smart_folder_results WHERE entry_uid=?", (uid,)).scalar
    assert collections.get_content_item(personal.id).favorite
    assert collections.get_content_item_by_url(ARTICLE["url"])


@pytest.mark.parametrize("replace", [False, True])
def test_repeat_delivery_does_not_resurrect_or_rebind_deleted_article(stores: tuple, replace: bool) -> None:
    """Reingestion may fill absent evidence, never replace an established article."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    service = DeliveryService(db, collections)
    uid = service.register(UUID(source.uid), ARTICLE, monitor_uid=None)
    original = collections.get_content_item_by_url(ARTICLE["url"])
    collections.delete_content_item(original.id)
    if replace:
        _personal_item(collections, source)
    assert service.register(UUID(source.uid), ARTICLE, monitor_uid=None) == uid
    assert collections.list_content_items()[1] == int(replace)
    assert (
        db.backend.execute("SELECT article_uid FROM reader_delivery_links WHERE entry_uid=?", (str(uid),)).scalar
        == original.uid
    )


@pytest.mark.asyncio
async def test_teaser_push_preserves_poll_enrichment(stores: tuple) -> None:
    """A signed teaser must not erase article text or replace its search terms."""
    from tldw_Server_API.app.core.Watchlists import pipeline

    db, collections, source = stores
    job = _monitor(db, source, "A", "include")
    await pipeline.run_watchlist_job(int(db.user_id), job.id)
    await _push(source)
    await pipeline.run_watchlist_job(int(db.user_id), job.id)
    assert collections.get_content_item_by_url(ARTICLE["url"]).summary == "Enrichment"
    assert collections.list_content_items(q="Enrichment")[1] == 1


@pytest.mark.parametrize("state", ["pending", "subscribe_failed"])
@pytest.mark.parametrize("monitored", [False, True])
@pytest.mark.asyncio
async def test_signed_current_callback_uses_monitor_before_lease_confirmation(
    stores: tuple, state: str, monitored: bool
) -> None:
    """Renewals may deliver to monitors, but standalone fallback requires verification."""
    from fastapi import HTTPException

    db, _, source = stores
    sub = db.get_websub_subscription_for_source(source.id)
    db.update_websub_subscription(sub.id, {"state": state})
    if monitored:
        _monitor(db, source, "A", "include")
        await _push(source)
    else:
        with pytest.raises(HTTPException) as error:
            await _push(source)
        assert error.value.status_code == 410
    assert db.list_items()[1] == int(monitored)


def test_previous_poll_marker_is_not_new_after_upgrade(stores: tuple) -> None:
    """A historical GUID alone is enough to suppress future-only automation."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    db.mark_seen_item(source.id, ARTICLE["guid"])
    DeliveryService(db, collections).register(UUID(source.uid), ARTICLE, monitor_uid=None)
    assert db.backend.execute("SELECT is_history FROM reader_delivery_events").scalar == 1


def test_first_push_resolves_legacy_subscription_after_upgrade(stores: tuple) -> None:
    """The read-only signature lookup can precede migration of the owner database."""
    from dataclasses import replace

    from tldw_Server_API.app.core.Watchlists.delivery import stage_push

    db, _, source = stores
    legacy = replace(db.get_websub_subscription_for_source(source.id), uid="", source_uid="")
    with pytest.raises(KeyError, match="subscription_not_active"):
        stage_push(db, replace(legacy, created_at="2000-01-01"), [ARTICLE], require_include=False)
    assert len(stage_push(db, legacy, [ARTICLE], require_include=False)) == 1


def test_normalized_tag_monitor_cannot_fall_back_to_standalone_push(stores: tuple) -> None:
    """A push must obey the same Unicode tag match and exclusions as a scheduled poll."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    db.set_source_tags(source.id, ["Café"])
    job = _monitor(db, source, "A", "exclude")
    db.update_job(job.id, {"scope_json": json.dumps({"tags": ["CAFÉ"]})})
    assert DeliveryService(db, collections).register(UUID(source.uid), ARTICLE, monitor_uid=None) is None
    assert db.backend.execute("SELECT decision FROM reader_delivery_decisions").scalar == "exclude"


@pytest.mark.asyncio
async def test_site_delivery_preserves_existing_personal_article(stores: tuple) -> None:
    """Site extraction must not turn a saved article into a disposable feed projection."""
    from tldw_Server_API.app.core.Watchlists import pipeline

    db, collections, source = stores
    saved = _personal_item(collections, source)
    site = db.create_source(name="Site", url=ARTICLE["url"], source_type="site", tags=["monitor"])
    job = _monitor(db, site, "Site monitor", "include")
    result = await pipeline.run_watchlist_job(int(db.user_id), job.id)
    assert result["items_ingested"] == 1
    current = collections.get_content_item(saved.id)
    assert current.uid == saved.uid and current.origin == saved.origin
    assert current.notes == saved.notes and current.tags == saved.tags
    assert current.favorite == saved.favorite and current.status == saved.status and current.read_at == saved.read_at


@pytest.mark.asyncio
async def test_locked_owner_is_excluded_before_opening_the_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    """The recovery worker honors the same lock snapshot as WebSub callbacks and renewals."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core.AuthNZ import blocked_owners
    from tldw_Server_API.app.services import watchlist_delivery_recovery as worker

    monkeypatch.setattr(worker, "is_single_user_mode", lambda: True)
    monkeypatch.setattr(worker, "get_settings", lambda: SimpleNamespace(SINGLE_USER_FIXED_ID=71))
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({71}))
    assert [uid async for uid in worker.active_reader_owners()] == []
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", frozenset)
    assert [uid async for uid in worker.active_reader_owners()] == [71]


def test_new_delivery_indexes_existing_collection_tag_spelling(stores: tuple) -> None:
    """One normalized tag and a searchable FTS entry survive repeated delivery."""
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    db, collections, source = stores
    collections.ensure_collection_tag_ids(["News"])
    db.set_source_tags(source.id, ["NEWS"])
    service = DeliveryService(db, collections)
    assert service.register(UUID(source.uid), ARTICLE, monitor_uid=None)
    assert service.register(UUID(source.uid), ARTICLE, monitor_uid=None)
    assert collections.get_content_item_by_url(ARTICLE["url"]).tags == ["News"]
    assert collections.list_content_items(q="News")[1] == 1
