"""Exercise WebSub management, owner discovery and hub callbacks on real stores."""

import asyncio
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
