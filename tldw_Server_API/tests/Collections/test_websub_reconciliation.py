"""Exercise WebSub management, owner discovery and hub callbacks on real stores."""

import asyncio
import contextlib
import hmac
import sqlite3
from threading import get_ident
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import collections_websub as api
from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.exceptions import NetworkError
from tldw_Server_API.app.core.Security import egress
from tldw_Server_API.app.core.Watchlists import websub
from tldw_Server_API.tests.Collections.test_websub import ATOM_FEED_WITH_HUB, _user_dbs_under


@pytest.fixture(params=["sqlite", "postgres"])
def stores(request, monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("WEBSUB_CALLBACK_BASE_URL", "https://callback.example/api/v1")
    if request.param == "postgres":
        target = request.getfixturevalue("pg_temp_db")
        monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
        monkeypatch.setenv("TLDW_CONTENT_PG_DSN", target["dsn"])
    else:
        monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset())
    monkeypatch.setattr(egress, "is_url_allowed", lambda _url: True)
    with _user_dbs_under(tmp_path, monkeypatch):
        yield tmp_path, request.param


def seeded(user, label):
    db = WatchlistsDatabase.for_user(user)
    source = db.create_source(name=label, url=f"https://feed.example/{label}", source_type="rss")
    sub = db.create_websub_subscription(
        source_id=source.id,
        hub_url="https://hub.example/",
        topic_url=source.url,
        callback_token=f"callback-{user}-{label}",
        secret=f"secret-{user}-{label}",
        lease_seconds=7200,
    )
    db.update_websub_subscription(
        sub.id,
        {
            "state": "verified",
            "verified_at": "2000-01-01T00:00:00+00:00",
            "expires_at": "2000-01-02T00:00:00+00:00",
        },
    )
    return db, sub


def age(db, sub):
    db.backend.execute(
        "UPDATE feed_websub_subscriptions SET updated_at = ? WHERE id = ? AND user_id = ?",
        ("2000-01-01T00:00:00+00:00", sub.id, db.user_id),
    )


def client(owner):
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1")
    app.include_router(api.callback_router, prefix="/api/v1")
    app.dependency_overrides[api.get_request_user] = lambda: api.User(id=owner, username="reader")
    app.dependency_overrides[api.get_watchlists_db_for_user] = lambda: WatchlistsDatabase.for_user(owner)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def confirm(http, callback, topic, mode, lease=7200):
    return await http.get(
        urlsplit(callback).path,
        params={
            "hub.mode": mode,
            "hub.topic": topic,
            "hub.challenge": "challenge",
            "hub.lease_seconds": lease,
        },
    )


@pytest.mark.asyncio
async def test_normal_worker_discovers_each_active_owner_and_keeps_inline_confirmation(stores, monkeypatch):
    base, mode = stores
    stores_by_id = {uid: seeded(uid, str(uid)) for uid in (22, 11)}
    if mode == "sqlite":
        (base / "70").mkdir()
        no_sub = base / "71"
        no_sub.mkdir()
        with sqlite3.connect(no_sub / DatabasePaths.MEDIA_DB_NAME) as conn:
            conn.execute("CREATE TABLE unrelated (id INTEGER)")
        (base / "21").mkdir()
        (base / "21" / DatabasePaths.MEDIA_DB_NAME).write_bytes(b"unavailable database")
    calls = []
    reads = []
    scan = websub._iter_user_ids_with_websub

    def scan_thread():
        reads.append(get_ident())
        return scan()

    monkeypatch.setattr(websub, "_iter_user_ids_with_websub", scan_thread)
    async with client(11) as http:

        async def accept(**kwargs):
            calls.append(kwargs["callback_url"])
            result = await confirm(http, kwargs["callback_url"], kwargs["topic_url"], "subscribe")
            assert (result.status_code, result.text) == (200, "challenge")  # nosec B101
            return {"ok": True}

        monkeypatch.setattr(websub, "send_subscribe_request", accept)
        assert await websub.renew_expiring_subscriptions(60) == 2  # nosec B101
    assert calls == [
        websub.build_callback_url(sub.callback_token, uid) for uid, (_, sub) in sorted(stores_by_id.items())
    ]  # nosec B101
    assert all(db.get_websub_subscription(sub.id).state == "verified" for db, sub in stores_by_id.values())  # nosec B101
    assert await websub.renew_expiring_subscriptions(60) == 0  # nosec B101
    assert reads and get_ident() not in reads  # nosec B101
    if mode == "sqlite":
        assert list((base / "70").iterdir()) == []  # nosec B101
        with sqlite3.connect(base / "71" / DatabasePaths.MEDIA_DB_NAME) as conn:
            assert conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall() == [("unrelated",)]  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_pending_subscription_restarts_without_new_provider_data_then_confirms(stores, monkeypatch, failed):
    owner = 15
    db = WatchlistsDatabase.for_user(owner)
    feed = db.create_source(name="Reading", url="https://example.com/feed.atom", source_type="rss")
    feed_reads = []
    sent = []

    async def fetch(**kwargs):
        feed_reads.append(kwargs["url"])
        return SimpleNamespace(status_code=200, text=ATOM_FEED_WITH_HUB, headers={})

    async def send(**kwargs):
        sent.append(kwargs)
        return {"ok": len(sent) > 1 or not failed, "status": 202 if len(sent) > 1 or not failed else 503}

    monkeypatch.setattr(http_client, "afetch", fetch)
    monkeypatch.setattr(websub, "send_subscribe_request", send)
    path = f"/api/v1/collections/feeds/{feed.id}/websub"
    async with client(owner) as http:
        first = await http.post(path + "/subscribe", json={"lease_seconds": 2000})
        assert first.status_code == 200  # nosec B101
        assert first.json()["state"] == ("subscribe_failed" if failed else "pending")  # nosec B101
        original = db.get_websub_subscription_for_source(feed.id)
        assert (await http.post(path + "/subscribe", json={})).json()["id"] == original.id  # nosec B101
        assert await websub.renew_expiring_subscriptions(60) == 0 and len(sent) == 1  # nosec B101
        age(db, original)
        assert await websub.renew_expiring_subscriptions(60) == 1  # nosec B101
        assert len(feed_reads) == 1 and sent[0] == sent[1]  # nosec B101
        item = await confirm(http, sent[0]["callback_url"], sent[0]["topic_url"], "subscribe")
        assert (item.status_code, item.text) == (200, "challenge")  # nosec B101
        before = (await http.get(path)).json()
        await confirm(http, sent[1]["callback_url"], sent[1]["topic_url"], "subscribe", lease=1)
        assert (await http.get(path)).json() == before  # nosec B101


@pytest.mark.asyncio
async def test_unsubscribe_stops_push_before_io_and_only_hub_confirmation_completes(stores, monkeypatch):
    owner = 16
    db, sub = seeded(owner, "cancel")
    path = f"/api/v1/collections/feeds/{sub.source_id}/websub"
    callback = websub.build_callback_url(sub.callback_token, owner)
    sends = []
    async with client(owner) as http:

        async def cancel(**kwargs):
            sends.append(kwargs)
            rejected = await http.post(urlsplit(callback).path, content=b"")
            assert rejected.status_code == 410  # nosec B101
            return {"ok": len(sends) > 1}

        monkeypatch.setattr(websub, "send_unsubscribe_request", cancel)
        result = await http.delete(path)
        assert result.json()["state"] == "unsubscribe_failed"  # nosec B101
        assert (await http.delete(path)).json()["state"] == "unsubscribe_failed" and len(sends) == 1  # nosec B101
        rejected = await confirm(http, callback, sub.topic_url, "subscribe")
        assert rejected.status_code == 404  # nosec B101
        age(db, sub)
        await websub.renew_expiring_subscriptions(60)
        assert len(sends) == 2 and (await http.get(path)).json()["state"] == "unsubscribing"  # nosec B101
        assert (await confirm(http, callback, sub.topic_url, "unsubscribe")).status_code == 200  # nosec B101
        assert (await http.get(path)).json()["state"] == "unsubscribed"  # nosec B101
        assert (await confirm(http, callback, sub.topic_url, "subscribe")).status_code == 404  # nosec B101


@pytest.mark.asyncio
async def test_replaced_historical_subscription_stays_retired(stores, monkeypatch):
    owner = 32
    db, old = seeded(owner, "legacy")
    # Pre-fix concurrent subscriptions could leave two verified tokens for a single feed.
    db.backend.execute(
        "INSERT INTO feed_websub_subscriptions "
        "(user_id,source_id,hub_url,topic_url,callback_token,secret,state,lease_seconds,created_at,updated_at,expires_at) "
        "SELECT user_id,source_id,hub_url,topic_url,?,secret,state,lease_seconds,created_at,updated_at,expires_at "
        "FROM feed_websub_subscriptions WHERE id=? AND user_id=?",
        ("new-callback", old.id, db.user_id),
    )
    latest = db.get_websub_subscription_for_source(old.source_id)
    sent = []

    async def accept(**kwargs):
        sent.append(kwargs["callback_url"])
        return {"ok": True}

    monkeypatch.setattr(websub, "send_subscribe_request", accept)
    async with client(owner) as http:
        assert await websub.renew_expiring_subscriptions(60) == 1  # nosec B101
        assert sent == [websub.build_callback_url(latest.callback_token, owner)]  # nosec B101
        old_callback = websub.build_callback_url(old.callback_token, owner)
        assert (await confirm(http, old_callback, old.topic_url, "subscribe")).status_code == 404  # nosec B101
        assert (await http.post(urlsplit(old_callback).path, content=b"")).status_code == 404  # nosec B101
        wrong_owner = websub.build_callback_url(latest.callback_token, owner + 1)
        assert (await confirm(http, wrong_owner, old.topic_url, "subscribe")).status_code == 404  # nosec B101
        assert (await confirm(http, sent[0], old.topic_url, "subscribe")).status_code == 200  # nosec B101
        db.update_websub_subscription(latest.id, {"state": "unsubscribed"})
        assert owner not in websub._iter_user_ids_with_websub()  # nosec B101


@pytest.mark.asyncio
async def test_late_remote_failure_cannot_undo_confirmed_or_replaced_generation(stores, monkeypatch):
    owner = 33
    db, old = seeded(owner, "replace")
    old_callback = websub.build_callback_url(old.callback_token, owner)
    path = f"/api/v1/collections/feeds/{old.source_id}/websub"
    async with client(owner) as http:

        async def subscribe(**kwargs):
            result = await http.get(
                urlsplit(kwargs["callback_url"]).path,
                params={
                    "hub.mode": "subscribe",
                    "hub.topic": kwargs["topic_url"],
                    "hub.challenge": "renewed",
                },
            )
            assert (result.status_code, result.text) == (200, "renewed")  # nosec B101
            return {"ok": False}

        async def unsubscribe(**kwargs):
            assert (await confirm(http, old_callback, old.topic_url, "unsubscribe")).status_code == 200  # nosec B101
            return {"ok": False}

        async def fetch(**kwargs):
            return SimpleNamespace(status_code=200, text=ATOM_FEED_WITH_HUB, headers={})

        monkeypatch.setattr(http_client, "afetch", fetch)
        monkeypatch.setattr(websub, "send_subscribe_request", subscribe)
        monkeypatch.setattr(websub, "send_unsubscribe_request", unsubscribe)
        result = await http.delete(path)
        assert result.json()["state"] == "unsubscribed"  # nosec B101
        fresh = (await http.post(path + "/subscribe", json={})).json()
        assert fresh["state"] == "verified" and fresh["id"] != old.id  # nosec B101
        assert fresh["lease_seconds"] == websub._DEFAULT_LEASE_SECONDS and fresh["expires_at"]  # nosec B101
        assert (await confirm(http, old_callback, old.topic_url, "unsubscribe")).status_code == 200  # nosec B101
        assert (await confirm(http, old_callback, old.topic_url, "subscribe")).status_code == 404  # nosec B101
        assert (await http.get(path)).json() == fresh  # nosec B101


@pytest.mark.asyncio
async def test_interrupted_worker_claim_is_shared_then_retries(stores, monkeypatch):
    owner = 34
    db, sub = seeded(owner, "restart")
    started = asyncio.Event()
    paused = asyncio.Event()
    callbacks = []

    async def send(**kwargs):
        callbacks.append(kwargs["callback_url"])
        started.set()
        await paused.wait()
        return {"ok": True}

    monkeypatch.setattr(websub, "send_subscribe_request", send)
    first = asyncio.create_task(websub.renew_expiring_subscriptions(60))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert db.get_websub_subscription(sub.id).state == "pending"  # nosec B101
        assert await websub.renew_expiring_subscriptions(60) == 0  # nosec B101
    finally:
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    age(db, sub)
    paused.set()
    assert await websub.renew_expiring_subscriptions(60) == 1  # nosec B101
    assert callbacks == [websub.build_callback_url(sub.callback_token, owner)] * 2  # nosec B101


@pytest.mark.asyncio
async def test_discovery_without_existing_stores_never_bootstraps(stores, monkeypatch):
    base, engine = stores
    if engine == "postgres":
        from tldw_Server_API.app.core.config import load_comprehensive_config
        from tldw_Server_API.app.core.DB_Management.content_backend import get_content_backend

        backend = get_content_backend(load_comprehensive_config())
        assert not backend.table_exists("feed_websub_subscriptions")  # nosec B101
    assert await websub.renew_expiring_subscriptions(60) == 0  # nosec B101
    if engine == "postgres":
        assert not backend.table_exists("feed_websub_subscriptions")  # nosec B101
    else:
        assert list(base.iterdir()) == []  # nosec B101
        missing = base / "missing"
        monkeypatch.setattr(DatabasePaths, "resolve_user_db_base_dir", lambda **kw: missing)
        assert websub._iter_user_ids_with_websub() == []  # nosec B101
        monkeypatch.setenv("AUTH_MODE", "single_user")
        monkeypatch.setenv("SINGLE_USER_FIXED_ID", "63")
        assert websub._iter_user_ids_with_websub() == [63]  # nosec B101
        assert await websub.renew_expiring_subscriptions(60) == 0  # nosec B101
        assert not missing.exists()  # nosec B101


@pytest.mark.asyncio
async def test_old_verified_lease_with_no_expiry_is_reconciled(stores, monkeypatch):
    db, sub = seeded(35, "unbounded")
    db.update_websub_subscription(sub.id, {"expires_at": None})
    async with client(35) as http:

        async def send(**kwargs):
            result = await confirm(http, kwargs["callback_url"], kwargs["topic_url"], "subscribe")
            assert result.status_code == 200  # nosec B101
            return {"ok": True}

        monkeypatch.setattr(websub, "send_subscribe_request", send)
        assert await websub.renew_expiring_subscriptions(60) == 1  # nosec B101
        assert db.get_websub_subscription(sub.id).expires_at  # nosec B101
        assert await websub.renew_expiring_subscriptions(60) == 0  # nosec B101


@pytest.mark.asyncio
async def test_cancellation_while_signed_push_is_waiting_refuses_new_delivery(stores, monkeypatch):
    owner = 36
    db, sub = seeded(owner, "in-flight")
    callback = urlsplit(websub.build_callback_url(sub.callback_token, owner)).path
    checking, cancelled = asyncio.Event(), asyncio.Event()

    async def check_owner(_owner):
        checking.set()
        await cancelled.wait()
        return False

    async def accept(**kwargs):
        return {"ok": True}

    monkeypatch.setattr(blocked_owners, "owner_blocked_async", check_owner)
    monkeypatch.setattr(websub, "send_unsubscribe_request", accept)
    async with client(owner) as http:
        signature = hmac.digest(sub.secret.encode(), b"", "sha256").hex()
        push = asyncio.create_task(http.post(callback, content=b"", headers={"X-Hub-Signature": f"sha256={signature}"}))
        try:
            await asyncio.wait_for(checking.wait(), timeout=5)
            removed = await http.delete(f"/api/v1/collections/feeds/{sub.source_id}/websub")
            assert removed.json()["state"] == "unsubscribing"  # nosec B101
        finally:
            cancelled.set()
        assert (await push).status_code == 410  # nosec B101
        assert db.get_websub_subscription(sub.id).last_push_at is None  # nosec B101


@pytest.mark.asyncio
async def test_concurrent_first_subscribe_reserves_one_callback(stores, monkeypatch):
    owner = 37
    db = WatchlistsDatabase.for_user(owner)
    source = db.create_source(name="Concurrent", url="https://example.com/feed.atom", source_type="rss")
    both = asyncio.Event()
    fetched = []
    sent = []

    async def fetch(**kwargs):
        fetched.append(kwargs["url"])
        if len(fetched) == 2:
            both.set()
        await asyncio.wait_for(both.wait(), timeout=5)
        return SimpleNamespace(status_code=200, text=ATOM_FEED_WITH_HUB, headers={})

    async def send(**kwargs):
        sent.append(kwargs["callback_url"])
        return {"ok": True}

    monkeypatch.setattr(http_client, "afetch", fetch)
    monkeypatch.setattr(websub, "send_subscribe_request", send)
    path = f"/api/v1/collections/feeds/{source.id}/websub/subscribe"
    async with client(owner) as http:
        responses = await asyncio.gather(http.post(path, json={}), http.post(path, json={}))
    assert responses[0].json() == responses[1].json() and responses[0].status_code == 200  # nosec B101
    assert len(sent) == 1  # nosec B101


@pytest.mark.asyncio
async def test_real_outbound_forms_and_signed_push_do_not_postpone_recovery(stores, monkeypatch):
    owner = 38
    db = WatchlistsDatabase.for_user(owner)
    source = db.create_source(name="Transport", url="https://example.com/feed.atom", source_type="rss")
    base_url = f"/api/v1/collections/feeds/{source.id}/websub"
    sent = {"subscribe": [], "unsubscribe": []}
    async with client(owner) as http:

        async def transport(**kwargs):
            if kwargs["method"] == "GET":
                return SimpleNamespace(status_code=200, text=ATOM_FEED_WITH_HUB, headers={})
            form = parse_qs(kwargs["data"].decode())
            mode = form["hub.mode"][0]
            sent[mode].append(form)
            if len(sent[mode]) == 1:
                if mode == "subscribe":
                    raise NetworkError("synthetic transport failure")
                return SimpleNamespace(status_code=503)
            response = await confirm(http, form["hub.callback"][0], form["hub.topic"][0], mode)
            assert (response.status_code, response.text) == (200, "challenge")  # nosec B101
            return SimpleNamespace(status_code=202)

        monkeypatch.setattr(http_client, "afetch", transport)
        first = await http.post(base_url + "/subscribe", json={"lease_seconds": 7200})
        assert first.json()["state"] == "subscribe_failed"  # nosec B101
        sub = db.get_websub_subscription_for_source(source.id)
        age(db, sub)
        prior = db.get_websub_subscription(sub.id)
        callback = websub.build_callback_url(prior.callback_token, owner)
        signature = hmac.digest(prior.secret.encode(), b"", "sha256").hex()
        pushed = await http.post(
            urlsplit(callback).path, content=b"", headers={"X-Hub-Signature": f"sha256={signature}"}
        )
        assert pushed.status_code == 200  # nosec B101
        current = db.get_websub_subscription(sub.id)
        assert current.updated_at == prior.updated_at and current.last_push_at  # nosec B101
        assert await websub.renew_expiring_subscriptions(60) == 1  # nosec B101
        assert (await http.get(base_url)).json()["state"] == "verified"  # nosec B101
        assert (await http.delete(base_url)).json()["state"] == "unsubscribe_failed"  # nosec B101
        age(db, sub)
        assert await websub.renew_expiring_subscriptions(60) == 0  # nosec B101
        assert (await http.get(base_url)).json()["state"] == "unsubscribed"  # nosec B101
        for mode, forms in sent.items():
            assert len(forms) == 2 and forms[0] == forms[1]  # nosec B101
            assert forms[0]["hub.mode"] == [mode] and forms[0]["hub.callback"] == [callback]  # nosec B101
            assert forms[0]["hub.secret"] == [sub.secret] and forms[0]["hub.topic"] == [sub.topic_url]  # nosec B101
        assert sent["subscribe"][0]["hub.lease_seconds"] == ["7200"]  # nosec B101


PUSH_XML = b"""<rss><channel>
<item><guid>a</guid><title>One</title><link>https://example.org/a</link><description>shared</description></item>
<item><guid>b</guid><title>Two</title><link>https://example.org/b</link><description>shared</description></item>
<item><guid>c</guid><title>Three</title></item>
<item><title>Four</title></item>
</channel></rss>"""


def push_headers(sub, data=PUSH_XML):
    digest = hmac.digest(sub.secret.encode(), data, "sha256").hex()
    return {"X-Hub-Signature": f"sha256={digest}"}


def push_path(sub):
    return urlsplit(websub.build_callback_url(sub.callback_token, sub.user_id)).path


def _delivery_keys(db: WatchlistsDatabase, source_id: int) -> set[str]:
    """Read WebSub receipts independently of scheduled poll history."""
    rows = db.backend.execute(
        "SELECT item_key FROM feed_websub_delivery_items WHERE user_id = ? AND source_id = ?",
        (db.user_id, source_id),
    ).rows
    return {row["item_key"] for row in rows}


@pytest.mark.asyncio
async def test_websub_push_committed_before_response_and_replay_after_disconnect(stores):
    owner = 48
    db, sub = seeded(owner, "durable")
    app = FastAPI()
    app.include_router(api.callback_router, prefix="/api/v1")
    headers = [(k.lower().encode(), v.encode()) for k, v in push_headers(sub).items()]
    scope = {"type": "http", "method": "POST", "path": push_path(sub), "query_string": b"", "headers": headers}

    async def receive():
        return {"type": "http.request", "body": PUSH_XML, "more_body": False}

    class LostConnection(Exception):
        pass

    async def send(message):
        if message["type"] == "http.response.start":
            assert message["status"] == 200
            raise LostConnection  # No work scheduled after response start will run.

    with pytest.raises(LostConnection):
        await app(scope, receive, send)

    with contextlib.closing(CollectionsDatabase.for_user(owner)) as reopened:
        rows, count = reopened.list_content_items(origin="feed")
        assert count == 4
        assert {r.title for r in rows} == {"One", "Two", "Three", "Four"}
        assert {r.url for r in rows if r.url} == {"https://example.org/a", "https://example.org/b"}
        assert {"a", "b", "c"} <= _delivery_keys(db, sub.source_id)
        assert not db.list_seen_item_keys(sub.source_id)
        before = {r.id: r.updated_at for r in rows}

    async with client(owner) as http:
        response = await http.post(push_path(sub), content=PUSH_XML, headers=push_headers(sub))
        assert (response.status_code, response.content) == (200, b"")
        status = (await http.get(f"/api/v1/collections/feeds/{sub.source_id}/websub")).json()
        assert status["last_push_at"] >= status["last_push_received_at"] > ""

    with contextlib.closing(CollectionsDatabase.for_user(owner)) as reopened:
        rows, count = reopened.list_content_items(origin="feed")
        assert count == 4 and {r.id: r.updated_at for r in rows} == before


@pytest.mark.asyncio
async def test_websub_push_mid_batch_failure_retry_does_not_lose_or_duplicate_entries(stores, monkeypatch):
    owner = 49
    db, sub = seeded(owner, "retry")
    upsert = CollectionsDatabase.upsert_content_item

    def fail_second(self, **kwargs):
        if kwargs["title"] == "Two":
            raise RuntimeError("temporary failure")
        return upsert(self, **kwargs)

    async with client(owner) as http:
        with monkeypatch.context() as patch:
            patch.setattr(CollectionsDatabase, "upsert_content_item", fail_second)
            failed = await http.post(push_path(sub), content=PUSH_XML, headers=push_headers(sub))
        assert failed.status_code == 503 and int(failed.headers["Retry-After"]) > 0
        assert "temporary failure" not in failed.text
        assert not db.list_seen_item_keys(sub.source_id)
        assert not _delivery_keys(db, sub.source_id)
        with contextlib.closing(CollectionsDatabase.for_user(owner)) as reopened:
            assert reopened.list_content_items(origin="feed")[1] == 0
        status = (await http.get(f"/api/v1/collections/feeds/{sub.source_id}/websub")).json()
        assert status["last_push_received_at"] and status["last_push_at"] is None
        for _ in range(2):
            result = await http.post(push_path(sub), content=PUSH_XML, headers=push_headers(sub))
            assert result.status_code == 200
    assert db.get_websub_subscription(sub.id).last_push_at
    with contextlib.closing(CollectionsDatabase.for_user(owner)) as reopened:
        assert reopened.list_content_items(origin="feed")[1] == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("known", [True, False])
async def test_websub_push_byte_limit_stops_reading_stream(stores, monkeypatch, known):
    db, sub = seeded(50, "limit")
    monkeypatch.setenv("WEBSUB_PUSH_MAX_BYTES", "8")
    reads = []

    async def stream():
        for chunk in (b"12345678", b"9", b"stop"):
            reads.append(chunk)
            yield chunk

    headers = push_headers(sub, b"123456789stop")
    if known:
        headers["Content-Length"] = "13"
    async with client(50) as http:
        result = await http.post(push_path(sub), content=stream(), headers=headers)
    assert result.status_code == 413
    assert reads == ([] if known else [b"12345678", b"9"])
    assert db.get_websub_subscription(sub.id).last_push_at is None


@pytest.mark.asyncio
async def test_websub_push_authenticates_before_bounded_off_loop_parse(stores, monkeypatch):
    db, sub = seeded(51, "parser")
    threads = []
    parse = websub.parse_push_items

    def tracked(*args, **kwargs):
        threads.append(get_ident())
        return parse(*args, **kwargs)

    monkeypatch.setattr(websub, "parse_push_items", tracked)
    monkeypatch.setenv("WEBSUB_PUSH_MAX_ITEMS", "3")
    async with client(51) as http:
        invalid = await http.post(push_path(sub), content=PUSH_XML, headers=push_headers(sub, b"other"))
        assert invalid.status_code == 403 and not threads
        excess = await http.post(push_path(sub), content=PUSH_XML, headers=push_headers(sub))
        assert excess.status_code == 413 and threads and get_ident() not in threads
        assert not db.list_seen_item_keys(sub.source_id)
        entity = b'<!DOCTYPE rss [<!ENTITY e "unsafe">]><rss><item><title>&e;</title></item></rss>'
        malformed = await http.post(push_path(sub), content=entity, headers=push_headers(sub, entity))
        assert malformed.status_code == 400 and not db.get_websub_subscription(sub.id).last_push_at
        monkeypatch.setenv("WEBSUB_PUSH_MAX_ITEMS", "4")
        payload = PUSH_XML.replace(b"shared", b"x" * 300_000)
        monkeypatch.setenv("WEBSUB_PUSH_MAX_BYTES", str(len(payload)))

        async def stream():
            for offset in range(0, len(payload), 1011):
                yield payload[offset : offset + 1011]

        valid = await http.post(push_path(sub), content=stream(), headers=push_headers(sub, payload))
        assert valid.status_code == 200 and get_ident() not in threads
        assert len(_delivery_keys(db, sub.source_id)) == 4
        assert not db.list_seen_item_keys(sub.source_id)


@pytest.mark.asyncio
async def test_websub_push_on_legacy_schema_and_overlapping_redeliveries(stores):
    owner = 52
    db, sub = seeded(owner, "migration")
    db.backend.execute("ALTER TABLE feed_websub_subscriptions DROP COLUMN last_push_received_at")
    db.backend.execute("DROP TABLE IF EXISTS feed_websub_delivery_items")
    WatchlistsDatabase._websub_receipt_schema_keys.clear()
    # A poll can precede the push. Its GUID must neither suppress nor be changed by delivery.
    db.mark_seen_item(sub.source_id, "a")
    async with client(owner) as http:
        first = await http.post(push_path(sub), content=b"", headers=push_headers(sub, b""))
        assert first.status_code == 200
        previous = db.get_websub_subscription(sub.id)
        assert previous.last_push_at >= previous.last_push_received_at > ""
        with contextlib.closing(CollectionsDatabase.for_user(owner)):
            responses = await asyncio.gather(
                *(http.post(push_path(sub), content=PUSH_XML, headers=push_headers(sub)) for _ in range(2))
            )
        assert [response.status_code for response in responses] == [200, 200]

    with contextlib.closing(CollectionsDatabase.for_user(owner)) as reopened:
        assert reopened.list_content_items(origin="feed")[1] == 4
    assert len(_delivery_keys(db, sub.source_id)) == 4
    assert db.list_seen_item_keys(sub.source_id) == ["a"]


@pytest.mark.asyncio
async def test_websub_push_cancelled_after_receipt_does_not_publish(stores, monkeypatch):
    owner = 53
    db, sub = seeded(owner, "cancel-during-preparation")
    original = api._prepare_push_item

    def cancel(source_id, item):
        db.request_websub_cancellation(source_id, websub.retry_cutoff())
        return original(source_id, item)

    monkeypatch.setattr(api, "_prepare_push_item", cancel)
    async with client(owner) as http:
        result = await http.post(push_path(sub), content=PUSH_XML, headers=push_headers(sub))
    assert result.status_code == 410
    current = db.get_websub_subscription(sub.id)
    assert current.last_push_received_at and current.last_push_at is None
    assert not db.list_seen_item_keys(sub.source_id)
    with contextlib.closing(CollectionsDatabase.for_user(owner)) as reopened:
        assert reopened.list_content_items(origin="feed")[1] == 0


@pytest.mark.parametrize("invalid", ["0", "-100", "invalid"])
def test_websub_unusable_budget_never_disables_limit(monkeypatch, invalid):
    monkeypatch.setenv("WEBSUB_PUSH_MAX_BYTES", invalid)
    assert websub.push_byte_limit() == 4 * 1024 * 1024
    monkeypatch.setenv("WEBSUB_PUSH_MAX_BYTES", "5")
    with pytest.raises(websub.PushLimitExceeded):
        websub.parse_push_items(PUSH_XML)


@pytest.mark.parametrize("algorithm", ["sha1", "sha256", "sha384", "sha512"])
def test_websub_incremental_signature_matches_direct_verification(algorithm):
    signature = hmac.digest(b"signed", PUSH_XML, algorithm).hex()
    header = f"{algorithm}={signature}"
    verifier = websub.signature_verifier(header, "signed")
    assert verifier is not None
    mac, expected = verifier
    for byte in PUSH_XML:
        mac.update(bytes([byte]))
    assert mac.hexdigest() == expected and websub.verify_hub_signature(PUSH_XML, header, "signed")
    assert not websub.verify_hub_signature(PUSH_XML, f"{algorithm}=é", "signed")


@pytest.mark.postgres
def test_delivery_receipts_enforce_owner_under_restricted_role(pg_restricted_backend, monkeypatch):
    """A verified delivery may write only its owner's receipts and restores the caller's scope."""
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
    from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context

    backend = pg_restricted_backend
    with scoped_context(user_id=9301):
        db = WatchlistsDatabase(9301, backend=backend)
        source = db.create_source(name="owner", url="https://feed.example/owner", source_type="rss")
        sub = db.create_websub_subscription(
            source_id=source.id,
            hub_url="https://hub.example/owner",
            topic_url="https://feed.example/owner",
            callback_token=websub.generate_callback_token(),
            secret=websub.generate_secret(),
            lease_seconds=7200,
        )
    flags = backend.execute(
        "SELECT relrowsecurity, relforcerowsecurity FROM pg_class "
        "WHERE oid = 'feed_websub_delivery_items'::regclass"
    ).first
    assert flags == {"relrowsecurity": True, "relforcerowsecurity": True}
    monkeypatch.setattr(WatchlistsDatabase, "existing_websub_owner", lambda uid: contextlib.nullcontext(db))
    item = {"guid": "owner-guid", "title": "Owner", "url": "https://feed.example/entry"}
    with scoped_context(user_id=9302) as other:
        assert api._process_push_items(sub, [item])
        assert get_scope() is other
        assert backend.execute("SELECT * FROM feed_websub_delivery_items").rows == []
        with pytest.raises(DatabaseError):
            backend.execute(
                "INSERT INTO feed_websub_delivery_items (source_id, user_id, item_key) VALUES (?, ?, ?)",
                (source.id, "9301", "unrelated"),
            )
    with scoped_context(user_id=None):
        assert backend.execute("SELECT * FROM feed_websub_delivery_items").rows == []
        assert api._process_push_items(sub, [item])
    with scoped_context(user_id=9301):
        assert _delivery_keys(db, source.id) == {"owner-guid"}
        assert not db.has_seen_item(source.id, "owner-guid")
