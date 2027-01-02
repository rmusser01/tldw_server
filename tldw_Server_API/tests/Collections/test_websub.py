"""
Tests for WebSub (PubSubHubbub) push support in Collections Feeds.

Covers:
- Hub discovery from Atom/RSS XML and HTTP Link headers
- Token/secret generation
- HMAC signature verification
- Push notification XML parsing
- Hub challenge verification callback
- Push notification callback with signature validation
- Database CRUD for websub subscriptions
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import importlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.config import settings

pytestmark = pytest.mark.unit


_WEBSUB_SENSITIVE_MARKERS = (
    "push-invalid-token",
    "push-inv",
    "websub processing leaked",
    "websub upsert leaked",
    "hub discovery leaked",
    "subscribe request leaked",
    "hub result leaked",
    "unsubscribe request leaked",
    "/private/websub-feed.xml",
    "/private/websub-item.db",
    "/private/websub-hub.xml",
    "/private/websub-subscribe.db",
    "/private/websub-unsubscribe.db",
    "https://private.example/item",
    "4242",
    "4243",
    "4244",
    "4245",
)


class _LoggerStub:
    def __init__(self):
        self.warnings: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        self.debugs: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def warning(self, message: str, *args: object, **kwargs: object) -> None:
        self.warnings.append((message, args, kwargs))

    def debug(self, message: str, *args: object, **kwargs: object) -> None:
        self.debugs.append((message, args, kwargs))


def _assert_sanitized_warning_log(logger_stub: _LoggerStub, expected_message: str) -> None:
    assert logger_stub.warnings == [(expected_message, (), {})]
    rendered = repr(logger_stub.warnings)
    for marker in _WEBSUB_SENSITIVE_MARKERS:
        assert marker not in rendered


def _assert_sanitized_debug_log(logger_stub: _LoggerStub, expected_message: str) -> None:
    assert logger_stub.debugs == [(expected_message, (), {})]
    rendered = repr(logger_stub.debugs)
    for marker in _WEBSUB_SENSITIVE_MARKERS:
        assert marker not in rendered


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def websub_app(monkeypatch, tmp_path):
    # The minimal router catalog includes both the authenticated and callback routes.
    monkeypatch.setenv("MINIMAL_TEST_APP", "1")
    monkeypatch.setenv("ULTRA_MINIMAL_APP", "0")
    monkeypatch.setenv("ROUTES_ENABLE", "collections-feeds,collections-websub")
    monkeypatch.setenv("WEBSUB_CALLBACK_BASE_URL", "https://test.example.com/api/v1")

    base_dir = tmp_path / "test_websub_api"
    base_dir.mkdir(parents=True, exist_ok=True)
    prev_base_dir = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))

    from tldw_Server_API.app import main as app_main

    importlib.reload(app_main)
    fastapi_app = app_main.app

    try:
        yield fastapi_app
    finally:
        fastapi_app.dependency_overrides.clear()
        if prev_base_dir is not None:
            settings.USER_DB_BASE_DIR = prev_base_dir
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass


@pytest.fixture()
def db_for_test(tmp_path, monkeypatch):
    """Create a WatchlistsDatabase for testing."""
    import uuid

    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

    with _user_dbs_under(tmp_path, monkeypatch):
        db = WatchlistsDatabase.for_user(user_id=999)
        db.ensure_schema()
        # Create a source with unique URL to avoid UNIQUE constraint conflicts
        unique_url = f"https://example.com/feed-{uuid.uuid4().hex[:8]}.xml"
        source = db.create_source(
            name="WebSub Test Feed",
            url=unique_url,
            source_type="rss",
            active=True,
        )
        yield db, source


# ---------------------------------------------------------------------------
# Hub discovery tests
# ---------------------------------------------------------------------------


ATOM_FEED_WITH_HUB = """\
<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Test Feed</title>
  <link rel="self" href="https://example.com/feed.atom" />
  <link rel="hub" href="https://hub.example.com/" />
  <entry>
    <title>Test Entry</title>
    <link rel="alternate" href="https://example.com/post/1" />
    <id>urn:uuid:1234</id>
    <updated>2025-01-01T00:00:00Z</updated>
    <summary>Test summary</summary>
  </entry>
</feed>
"""

RSS_FEED_WITH_HUB = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>Test Feed</title>
    <atom:link rel="self" href="https://example.com/feed.xml" />
    <atom:link rel="hub" href="https://hub.example.com/" />
    <item>
      <title>Test Item</title>
      <link>https://example.com/post/1</link>
      <guid>guid-1</guid>
      <description>Test description</description>
    </item>
  </channel>
</rss>
"""

RSS_FEED_NO_HUB = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Test Feed</title>
    <item>
      <title>Test Item</title>
      <link>https://example.com/post/1</link>
    </item>
  </channel>
</rss>
"""


def test_discover_hub_url_from_atom_xml():
    from tldw_Server_API.app.core.Watchlists.fetchers import discover_hub_url

    hub, self_url = discover_hub_url(ATOM_FEED_WITH_HUB)
    assert hub == "https://hub.example.com/"
    assert self_url == "https://example.com/feed.atom"


def test_discover_hub_url_from_rss_xml():
    from tldw_Server_API.app.core.Watchlists.fetchers import discover_hub_url

    hub, self_url = discover_hub_url(RSS_FEED_WITH_HUB)
    assert hub == "https://hub.example.com/"
    assert self_url == "https://example.com/feed.xml"


def test_discover_hub_url_from_link_header():
    from tldw_Server_API.app.core.Watchlists.fetchers import discover_hub_url

    headers = {
        "Link": '<https://hub.example.com/>; rel="hub", <https://example.com/feed.xml>; rel="self"'
    }
    hub, self_url = discover_hub_url(RSS_FEED_NO_HUB, response_headers=headers)
    assert hub == "https://hub.example.com/"
    assert self_url == "https://example.com/feed.xml"


def test_discover_hub_url_missing():
    from tldw_Server_API.app.core.Watchlists.fetchers import discover_hub_url

    hub, self_url = discover_hub_url(RSS_FEED_NO_HUB)
    assert hub is None
    assert self_url is None


def test_discover_hub_url_xml_takes_precedence_over_missing_header():
    """When XML has hub but no Link header, still finds it."""
    from tldw_Server_API.app.core.Watchlists.fetchers import discover_hub_url

    hub, self_url = discover_hub_url(ATOM_FEED_WITH_HUB, response_headers={})
    assert hub == "https://hub.example.com/"


@pytest.mark.asyncio
async def test_websub_subscribe_sanitizes_hub_discovery_failure_log(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import collections_websub
    from tldw_Server_API.app.core import http_client

    logger_stub = _LoggerStub()

    class _Source:
        url = "https://private.example/feed.xml"

    class _DB:
        def get_source(self, feed_id):
            return _Source()

        def get_websub_subscription_for_source(self, feed_id):
            return None

    async def _raise_fetch_failure(*args, **kwargs):
        raise OSError("hub discovery leaked /private/websub-hub.xml")

    monkeypatch.setattr(collections_websub, "logger", logger_stub)
    monkeypatch.setattr(http_client, "afetch", _raise_fetch_failure)

    with pytest.raises(HTTPException) as exc_info:
        await collections_websub.websub_subscribe(
            feed_id=4242,
            payload=collections_websub.WebSubSubscribeRequest(),
            current_user=User(id=710, username="websub", email=None, is_active=True),
            db=_DB(),
        )

    assert exc_info.value.status_code == 502
    assert exc_info.value.detail == "hub_discovery_failed"
    _assert_sanitized_warning_log(logger_stub, "WebSub hub discovery failed")


class _SubscribeSource:
    url = "https://private.example/feed.xml"


class _SubscribeRow:
    id = 11
    source_id = 4243
    hub_url = "https://hub.example.com/"
    topic_url = "https://example.com/feed.atom"
    state = "pending"
    lease_seconds = 86400
    verified_at = None
    expires_at = None
    last_push_at = None
    created_at = "2025-01-01"
    callback_token = "callback-token"  # nosec B105
    secret = "secret"  # nosec B105
    user_id = 710


class _SubscribeDB:
    def __init__(self):
        self.sub = _SubscribeRow()

    def get_source(self, feed_id):
        return _SubscribeSource()

    def get_websub_subscription_for_source(self, feed_id):
        return None

    def transition_websub_subscription(self, sub, state):
        sub.state = state
        return sub

    def create_websub_subscription(self, **kwargs):
        return self.sub

    def get_websub_subscription(self, sub_id):
        return self.sub


async def _successful_feed_fetch(*args, **kwargs):
    class _Response:
        status_code = 200
        text = ATOM_FEED_WITH_HUB
        headers = {}

    return _Response()


def _patch_subscribe_dependencies(monkeypatch):
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Security import egress
    from tldw_Server_API.app.core.Watchlists import websub as websub_core

    monkeypatch.setattr(http_client, "afetch", _successful_feed_fetch)
    monkeypatch.setattr(egress, "is_url_allowed", lambda url: True)
    monkeypatch.setattr(websub_core, "generate_callback_token", lambda: "callback-token")
    monkeypatch.setattr(websub_core, "generate_secret", lambda: "secret")
    monkeypatch.setattr(websub_core, "build_callback_url", lambda token, user_id=None: "https://callback.example")
    return websub_core


@pytest.mark.asyncio
async def test_websub_subscribe_sanitizes_non_2xx_result_log(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import collections_websub

    logger_stub = _LoggerStub()
    websub_core = _patch_subscribe_dependencies(monkeypatch)

    async def _return_failed_result(*args, **kwargs):
        return {"ok": False, "error": "hub result leaked /private/websub-subscribe.db"}

    monkeypatch.setattr(collections_websub, "logger", logger_stub)
    monkeypatch.setattr(websub_core, "send_subscribe_request", _return_failed_result)

    response = await collections_websub.websub_subscribe(
        feed_id=4243,
        payload=collections_websub.WebSubSubscribeRequest(),
        current_user=User(id=710, username="websub", email=None, is_active=True),
        db=_SubscribeDB(),
    )

    assert response.id == 11
    _assert_sanitized_warning_log(logger_stub, "WebSub: hub returned non-2xx for subscribe")


@pytest.mark.asyncio
async def test_websub_subscribe_sanitizes_request_failure_log(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import collections_websub

    logger_stub = _LoggerStub()
    websub_core = _patch_subscribe_dependencies(monkeypatch)

    async def _raise_subscribe_failure(*args, **kwargs):
        raise TimeoutError("subscribe request leaked /private/websub-subscribe.db")

    monkeypatch.setattr(collections_websub, "logger", logger_stub)
    monkeypatch.setattr(websub_core, "send_subscribe_request", _raise_subscribe_failure)

    response = await collections_websub.websub_subscribe(
        feed_id=4244,
        payload=collections_websub.WebSubSubscribeRequest(),
        current_user=User(id=710, username="websub", email=None, is_active=True),
        db=_SubscribeDB(),
    )

    assert response.id == 11
    _assert_sanitized_warning_log(logger_stub, "WebSub: subscribe request failed")


# ---------------------------------------------------------------------------
# Token / secret generation tests
# ---------------------------------------------------------------------------


def test_generate_callback_token_unique():
    from tldw_Server_API.app.core.Watchlists.websub import generate_callback_token

    t1 = generate_callback_token()
    t2 = generate_callback_token()
    assert t1 != t2
    assert len(t1) > 20


def test_generate_secret():
    from tldw_Server_API.app.core.Watchlists.websub import generate_secret

    s = generate_secret()
    assert len(s) == 64  # 32 bytes hex = 64 chars


def test_build_callback_url(monkeypatch):
    monkeypatch.setenv("WEBSUB_CALLBACK_BASE_URL", "https://myserver.com/api/v1")
    from tldw_Server_API.app.core.Watchlists.websub import build_callback_url

    # With user_id — encodes user in the URL path for multi-user per-DB routing
    url = build_callback_url("test-token-123", user_id=42)
    assert url == "https://myserver.com/api/v1/websub/callback/42/test-token-123"

    # Without user_id — backwards-compatible format
    url_legacy = build_callback_url("test-token-123")
    assert url_legacy == "https://myserver.com/api/v1/websub/callback/test-token-123"


def test_build_callback_url_no_env(monkeypatch):
    monkeypatch.delenv("WEBSUB_CALLBACK_BASE_URL", raising=False)
    # Need to reimport to pick up env change
    import importlib

    import tldw_Server_API.app.core.Watchlists.websub as ws_mod

    importlib.reload(ws_mod)
    with pytest.raises(RuntimeError, match="WEBSUB_CALLBACK_BASE_URL"):
        ws_mod.build_callback_url("test-token")


# ---------------------------------------------------------------------------
# HMAC signature verification tests
# ---------------------------------------------------------------------------


def test_verify_signature_valid():
    from tldw_Server_API.app.core.Watchlists.websub import verify_hub_signature

    body = b"<feed>test content</feed>"
    secret = "mysecret"
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    sig_header = f"sha256={digest}"

    assert verify_hub_signature(body, sig_header, secret) is True


def test_verify_signature_sha1():
    from tldw_Server_API.app.core.Watchlists.websub import verify_hub_signature

    body = b"<feed>test</feed>"
    secret = "mysecret"
    digest = hmac.new(secret.encode(), body, hashlib.sha1).hexdigest()
    sig_header = f"sha1={digest}"

    assert verify_hub_signature(body, sig_header, secret) is True


def test_verify_signature_invalid():
    from tldw_Server_API.app.core.Watchlists.websub import verify_hub_signature

    body = b"<feed>test content</feed>"
    assert verify_hub_signature(body, "sha256=wrongdigest", "mysecret") is False


def test_verify_signature_missing():
    from tldw_Server_API.app.core.Watchlists.websub import verify_hub_signature

    assert verify_hub_signature(b"data", None, "secret") is False
    assert verify_hub_signature(b"data", "", "secret") is False


def test_verify_signature_unsupported_algo():
    from tldw_Server_API.app.core.Watchlists.websub import verify_hub_signature

    assert verify_hub_signature(b"data", "md5=abc123", "secret") is False


# ---------------------------------------------------------------------------
# Push notification XML parsing tests
# ---------------------------------------------------------------------------


ATOM_PUSH_XML = b"""\
<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Push Feed</title>
  <entry>
    <title>New Post</title>
    <link rel="alternate" href="https://example.com/new-post" />
    <id>urn:uuid:5678</id>
    <updated>2025-06-01T12:00:00Z</updated>
    <summary>A new post summary</summary>
  </entry>
  <entry>
    <title>Another Post</title>
    <link rel="alternate" href="https://example.com/another-post" />
    <id>urn:uuid:9999</id>
    <updated>2025-06-01T11:00:00Z</updated>
    <summary>Another summary</summary>
  </entry>
</feed>
"""

RSS_PUSH_XML = b"""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Push RSS</title>
    <item>
      <title>RSS Item</title>
      <link>https://example.com/rss-item</link>
      <guid>rss-guid-1</guid>
      <description>RSS item description</description>
      <pubDate>Sat, 01 Jun 2025 12:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""


def test_parse_push_items_atom():
    from tldw_Server_API.app.core.Watchlists.websub import parse_push_items

    items = parse_push_items(ATOM_PUSH_XML)
    assert len(items) == 2
    assert items[0]["title"] == "New Post"
    assert items[0]["url"] == "https://example.com/new-post"
    assert items[0]["guid"] == "urn:uuid:5678"
    assert items[1]["title"] == "Another Post"


def test_parse_push_items_rss():
    from tldw_Server_API.app.core.Watchlists.websub import parse_push_items

    items = parse_push_items(RSS_PUSH_XML)
    assert len(items) == 1
    assert items[0]["title"] == "RSS Item"
    assert items[0]["url"] == "https://example.com/rss-item"
    assert items[0]["guid"] == "rss-guid-1"
    assert items[0]["published"] == "Sat, 01 Jun 2025 12:00:00 GMT"


def test_parse_push_items_invalid_xml():
    from tldw_Server_API.app.core.Watchlists.websub import parse_push_items

    items = parse_push_items(b"<not valid xml")
    assert items == []


def test_parse_push_items_empty():
    from tldw_Server_API.app.core.Watchlists.websub import parse_push_items

    items = parse_push_items(b"")
    assert items == []


# ---------------------------------------------------------------------------
# Database CRUD tests
# ---------------------------------------------------------------------------


def test_subscription_crud(db_for_test):
    import uuid

    db, source = db_for_test
    token = f"test-token-crud-{uuid.uuid4().hex[:8]}"

    # Create
    sub = db.create_websub_subscription(
        source_id=source.id,
        hub_url="https://hub.example.com/",
        topic_url=source.url,
        callback_token=token,
        secret="test-secret-crud",
        lease_seconds=86400,
    )
    assert sub.id is not None
    assert sub.state == "pending"
    assert sub.hub_url == "https://hub.example.com/"
    assert sub.callback_token == token

    # Read by token
    found = db.get_websub_subscription_by_token(token)
    assert found is not None
    assert found.id == sub.id

    # Read by source
    found_source = db.get_websub_subscription_for_source(source.id)
    assert found_source is not None
    assert found_source.id == sub.id

    # Update
    updated = db.update_websub_subscription(sub.id, {
        "state": "verified",
        "verified_at": "2025-01-01T00:00:00Z",
        "expires_at": "2025-01-11T00:00:00Z",
    })
    assert updated.state == "verified"
    assert updated.verified_at == "2025-01-01T00:00:00Z"
    assert updated.expires_at == "2025-01-11T00:00:00Z"

    # Delete
    db.delete_websub_subscription(sub.id)
    assert db.get_websub_subscription_by_token(token) is None


def test_websub_table_created(db_for_test):
    db, _source = db_for_test
    # Just verify the table exists by querying it
    rows = db.backend.execute(
        "SELECT COUNT(*) AS cnt FROM feed_websub_subscriptions WHERE user_id = ?",
        (db.user_id,),
    ).first
    assert rows is not None
    assert int(rows.get("cnt", 0)) >= 0


def test_list_expiring_subscriptions(db_for_test):
    import uuid

    db, source = db_for_test

    # Create a verified subscription that expires soon
    sub = db.create_websub_subscription(
        source_id=source.id,
        hub_url="https://hub.example.com/",
        topic_url=source.url,
        callback_token=f"test-token-expiring-{uuid.uuid4().hex[:8]}",
        secret="test-secret-expiring",
        lease_seconds=3600,
    )
    db.update_websub_subscription(sub.id, {
        "state": "verified",
        "expires_at": "2020-01-01T00:00:00+00:00",  # already expired
    })

    # List should find it
    expiring = db.list_expiring_websub_subscriptions("2025-01-01T00:00:00+00:00")
    assert len(expiring) >= 1
    assert any(s.id == sub.id for s in expiring)


def test_get_nonexistent_subscription(db_for_test):
    db, _source = db_for_test
    assert db.get_websub_subscription_by_token("nonexistent-token") is None
    assert db.get_websub_subscription_for_source(999999) is None


@pytest.mark.asyncio
async def test_websub_unsubscribe_sanitizes_request_failure_log(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import collections_websub
    from tldw_Server_API.app.core.Watchlists import websub as websub_core

    logger_stub = _LoggerStub()

    sub = SimpleNamespace(
        id=12,
        callback_token="callback-token",  # nosec B105
        user_id=711,
        hub_url="https://hub.example.com/",
        topic_url="https://example.com/feed.atom",
        secret="secret",  # nosec B105
        state="active",
    )

    class _DB:
        def __init__(self):
            self.sub = sub

        def request_websub_cancellation(self, feed_id, retry_before):
            self.sub.state = "unsubscribing"
            return self.sub, True

        def transition_websub_subscription(self, sub, state):
            sub.state = state
            return sub

        def get_websub_subscription(self, sub_id):
            return self.sub

    async def _raise_unsubscribe_failure(*args, **kwargs):
        raise TimeoutError("unsubscribe request leaked /private/websub-unsubscribe.db")

    db = _DB()
    monkeypatch.setattr(collections_websub, "logger", logger_stub)
    monkeypatch.setattr(websub_core, "build_callback_url", lambda token, user_id=None: "https://callback.example")
    monkeypatch.setattr(websub_core, "send_unsubscribe_request", _raise_unsubscribe_failure)

    response = await collections_websub.websub_unsubscribe(
        feed_id=4245,
        current_user=User(id=711, username="websub", email=None, is_active=True),
        db=db,
    )

    assert response.state == db.sub.state == "unsubscribe_failed"  # nosec B101
    _assert_sanitized_warning_log(logger_stub, "WebSub: unsubscribe request failed")


# ---------------------------------------------------------------------------
# Hub challenge verification callback tests
# ---------------------------------------------------------------------------


def test_hub_challenge_verification(websub_app, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

    async def override_user():
        return User(id=700, username="websub_test", email=None, is_active=True)

    websub_app.dependency_overrides[get_request_user] = override_user

    with TestClient(websub_app) as client:
        # First create a subscription record in DB
        db = WatchlistsDatabase.for_user(user_id=700)
        db.ensure_schema()
        source = db.create_source(
            name="Challenge Test Feed",
            url="https://example.com/challenge-feed.xml",
            source_type="rss",
        )
        sub = db.create_websub_subscription(
            source_id=source.id,
            hub_url="https://hub.example.com/",
            topic_url="https://example.com/challenge-feed.xml",
            callback_token="challenge-test-token",
            secret="challenge-test-secret",
        )

        # Mock the DB lookup to find our subscription
        with patch(
            "tldw_Server_API.app.api.v1.endpoints.collections_websub._lookup_subscription_by_token"
        ) as mock_lookup:
            mock_lookup.return_value = sub

            # GET callback with user_id in path + correct topic -> should echo challenge
            r = client.get(
                "/api/v1/websub/callback/700/challenge-test-token",
                params={
                    "hub.mode": "subscribe",
                    "hub.topic": "https://example.com/challenge-feed.xml",
                    "hub.challenge": "test-challenge-string",
                    "hub.lease_seconds": "86400",
                },
            )
            assert r.status_code == 200, r.text
            assert r.text == "test-challenge-string"


def test_hub_challenge_wrong_topic(websub_app, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WebSubRow

    async def override_user():
        return User(id=701, username="websub_test2", email=None, is_active=True)

    websub_app.dependency_overrides[get_request_user] = override_user

    with TestClient(websub_app) as client:
        mock_sub = WebSubRow(
            id=1, user_id="701", source_id=1,
            hub_url="https://hub.example.com/",
            topic_url="https://example.com/correct-topic.xml",
            callback_token="wrong-topic-token",
            secret="secret",
            state="pending",
            lease_seconds=None, verified_at=None, expires_at=None,
            last_push_at=None, created_at="2025-01-01", updated_at="2025-01-01",
        )

        with patch(
            "tldw_Server_API.app.api.v1.endpoints.collections_websub._lookup_subscription_by_token"
        ) as mock_lookup:
            mock_lookup.return_value = mock_sub

            r = client.get(
                "/api/v1/websub/callback/701/wrong-topic-token",
                params={
                    "hub.mode": "subscribe",
                    "hub.topic": "https://example.com/WRONG-topic.xml",
                    "hub.challenge": "challenge",
                },
            )
            assert r.status_code == 404


# ---------------------------------------------------------------------------
# Push notification callback tests
# ---------------------------------------------------------------------------


def test_push_notification_valid_signature(websub_app, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WebSubRow

    async def override_user():
        return User(id=702, username="websub_push", email=None, is_active=True)

    websub_app.dependency_overrides[get_request_user] = override_user

    secret = "push-test-secret"
    body = ATOM_PUSH_XML
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()

    mock_sub = WebSubRow(
        id=1, user_id="702", source_id=1,
        hub_url="https://hub.example.com/",
        topic_url="https://example.com/feed.xml",
        callback_token="push-valid-token",
        secret=secret,
        state="verified",
        lease_seconds=86400, verified_at="2025-01-01", expires_at="2025-01-11",
        last_push_at=None, created_at="2025-01-01", updated_at="2025-01-01",
    )

    with TestClient(websub_app) as client:
        with patch(
            "tldw_Server_API.app.api.v1.endpoints.collections_websub._lookup_subscription_by_token"
        ) as mock_lookup, patch(
            "tldw_Server_API.app.api.v1.endpoints.collections_websub._process_push_items"
        ) as mock_process, patch(
            "tldw_Server_API.app.api.v1.endpoints.collections_websub._stage_push", return_value=["first", "second"]
        ) as stage:
            mock_lookup.return_value = mock_sub
            mock_process.return_value = 2

            r = client.post(
                "/api/v1/websub/callback/702/push-valid-token",
                content=body,
                headers={"X-Hub-Signature": f"sha256={digest}"},
            )
            assert r.status_code == 200
            # _process_push_items is called via _process_and_record_push background task;
            # TestClient runs background tasks synchronously before returning.
            stage.assert_called_once()
            mock_process.assert_called_once_with(mock_sub, ["first", "second"])


def test_push_notification_invalid_signature(websub_app, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import collections_websub
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WebSubRow

    logger_stub = _LoggerStub()

    mock_sub = WebSubRow(
        id=1, user_id="703", source_id=1,
        hub_url="https://hub.example.com/",
        topic_url="https://example.com/feed.xml",
        callback_token="push-invalid-token",
        secret="real-secret",
        state="verified",
        lease_seconds=86400, verified_at="2025-01-01", expires_at="2025-01-11",
        last_push_at=None, created_at="2025-01-01", updated_at="2025-01-01",
    )

    with TestClient(websub_app) as client:
        with patch(
            "tldw_Server_API.app.api.v1.endpoints.collections_websub._lookup_subscription_by_token"
        ) as mock_lookup, patch.object(collections_websub, "logger", logger_stub):
            mock_lookup.return_value = mock_sub

            r = client.post(
                "/api/v1/websub/callback/703/push-invalid-token",
                content=b"<feed>fake</feed>",
                headers={"X-Hub-Signature": "sha256=totally_wrong_digest"},
            )
            assert r.status_code == 403
            _assert_sanitized_warning_log(logger_stub, "WebSub: invalid signature")


def test_push_notification_no_signature(websub_app, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WebSubRow

    mock_sub = WebSubRow(
        id=1, user_id="704", source_id=1,
        hub_url="https://hub.example.com/",
        topic_url="https://example.com/feed.xml",
        callback_token="push-nosig-token",
        secret="some-secret",
        state="verified",
        lease_seconds=86400, verified_at="2025-01-01", expires_at="2025-01-11",
        last_push_at=None, created_at="2025-01-01", updated_at="2025-01-01",
    )

    with TestClient(websub_app) as client:
        with patch(
            "tldw_Server_API.app.api.v1.endpoints.collections_websub._lookup_subscription_by_token"
        ) as mock_lookup:
            mock_lookup.return_value = mock_sub

            r = client.post(
                "/api/v1/websub/callback/704/push-nosig-token",
                content=b"<feed>data</feed>",
            )
            assert r.status_code == 403


def test_process_and_record_push_sanitizes_processing_failure_log(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import collections_websub

    logger_stub = _LoggerStub()

    class _Sub:
        user_id = 705
        source_id = 99

    def _raise_processing_failure(*args, **kwargs):
        raise RuntimeError("websub processing leaked /private/websub-feed.xml")

    monkeypatch.setattr(collections_websub, "logger", logger_stub)
    monkeypatch.setattr(collections_websub, "_process_push_items", _raise_processing_failure)

    collections_websub._process_and_record_push(_Sub(), [{"url": "https://private.example/item"}])

    _assert_sanitized_warning_log(logger_stub, "WebSub: error processing push items")


def test_process_push_items_sanitizes_upsert_failure_log(monkeypatch):
    from contextlib import nullcontext

    from tldw_Server_API.app.api.v1.endpoints import collections_websub
    from tldw_Server_API.app.core.DB_Management import Collections_DB as collections_db_module
    from tldw_Server_API.app.core.Watchlists import delivery

    logger_stub = _LoggerStub()

    class _Sub:
        user_id = 706
        source_id = 100

    def fail(*args, **kwargs):
        raise RuntimeError("websub upsert leaked /private/websub-item.db")

    monkeypatch.setattr(collections_websub, "logger", logger_stub)
    monkeypatch.setattr(
        collections_db_module.CollectionsDatabase, "for_user", staticmethod(lambda user_id: nullcontext(_Sub()))
    )
    monkeypatch.setattr(collections_websub, "WatchlistsDatabase", lambda user_id: _Sub())
    monkeypatch.setattr(delivery.DeliveryService, "consume", fail)
    count = collections_websub._process_push_items(_Sub(), ["staged"])
    assert count == 0
    _assert_sanitized_debug_log(logger_stub, "WebSub: upsert failed")


# ---------------------------------------------------------------------------
# A locked or deactivated owner (TASK-15852): a push waits at the hub, renewal waits for the unlock.
# These tests use a real subscription row: no name on the endpoint module is patched.
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _user_dbs_under(tmp_path, monkeypatch):
    """Per-user databases under ``tmp_path`` for the block.

    The settings value is put back here, before any fixture's finalizer: a monkeypatch of it would be undone after
    ``websub_app``'s finalizer and would write that fixture's directory back for the tests that follow.
    """
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    previous = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(tmp_path)
    try:
        yield
    finally:
        if previous is not None:
            settings.USER_DB_BASE_DIR = previous
        else:
            with contextlib.suppress(AttributeError):
                del settings.USER_DB_BASE_DIR


def _verified_subscription(user_id: int, *, token: str, secret: str, expires_at: str | None = None):
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

    db = WatchlistsDatabase.for_user(user_id=user_id)
    db.ensure_schema()
    source = db.create_source(
        name="Blocked owner feed", url=f"https://example.com/feed-{user_id}.xml", source_type="rss", active=True
    )
    sub = db.create_websub_subscription(
        source_id=source.id,
        hub_url="https://hub.example.com/",
        topic_url=source.url,
        callback_token=token,
        secret=secret,
        lease_seconds=86400,
    )
    patch_ = {"state": "verified"} if expires_at is None else {"state": "verified", "expires_at": expires_at}
    db.update_websub_subscription(sub.id, patch_)
    return db, sub


def test_push_of_a_blocked_owner_is_answered_503_and_not_processed(websub_app, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.AuthNZ import blocked_owners

    with _user_dbs_under(tmp_path, monkeypatch):
        db, sub = _verified_subscription(705, token="push-blocked-token", secret="push-blocked-secret")
        digest = hmac.new(b"push-blocked-secret", ATOM_PUSH_XML, hashlib.sha256).hexdigest()
        monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({705}))

        with TestClient(websub_app) as client:
            r = client.post(
                "/api/v1/websub/callback/705/push-blocked-token",
                content=ATOM_PUSH_XML,
                headers={"X-Hub-Signature": f"sha256={digest}"},
            )
            # Read before the app shuts down (it retires this handle); a processed push would have set the time
            # already, because the test client runs background tasks before it returns.
            last_push_at = db.get_websub_subscription(sub.id).last_push_at

        assert r.status_code == 503, r.text
        assert (r.headers.get("Retry-After"), r.json()["detail"]) == ("3600", "temporarily_unavailable")
        assert last_push_at is None


def test_push_with_a_bad_signature_is_refused_before_the_owner_check(websub_app, monkeypatch, tmp_path):
    # A guard on the order: an anonymous caller must not learn from the answer that the account is blocked.
    from tldw_Server_API.app.core.AuthNZ import blocked_owners

    calls: list[int] = []
    with _user_dbs_under(tmp_path, monkeypatch):
        _verified_subscription(706, token="push-order-token", secret="push-order-secret")
        monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: calls.append(1) or frozenset({706}))

        with TestClient(websub_app) as client:
            r = client.post(
                "/api/v1/websub/callback/706/push-order-token",
                content=ATOM_PUSH_XML,
                headers={"X-Hub-Signature": "sha256=wrong"},
            )

    assert (r.status_code, r.json()["detail"], calls) == (403, "invalid_signature", [])


@pytest.mark.asyncio
async def test_renewal_skips_a_blocked_owner_until_the_unlock(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from tldw_Server_API.app.core.AuthNZ import blocked_owners
    from tldw_Server_API.app.core.Watchlists import websub

    monkeypatch.setenv("WEBSUB_CALLBACK_BASE_URL", "https://test.example.com/api/v1")
    sent: list[str] = []

    async def _subscribe(**kwargs):
        sent.append(kwargs["topic_url"])
        return {"ok": True}

    with _user_dbs_under(tmp_path, monkeypatch):
        an_hour_ago = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        db, sub = _verified_subscription(7, token="renew-blocked-token", secret="renew-secret", expires_at=an_hour_ago)
        monkeypatch.setattr(websub, "send_subscribe_request", _subscribe)
        monkeypatch.setattr(websub, "_iter_user_ids_with_websub", lambda: [7])
        monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({7}))

        assert await websub.renew_expiring_subscriptions() == 0
        assert sent == [] and db.get_websub_subscription(sub.id).state == "verified"

        monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset())  # the unlock
        assert await websub.renew_expiring_subscriptions() == 1
        assert sent == [sub.topic_url] and db.get_websub_subscription(sub.id).state == "pending"


def test_process_push_items_preserves_scheduled_ingestion(tmp_path, monkeypatch):
    """A staged push cannot skip the first poll or create a second reader entry."""
    from tldw_Server_API.app.api.v1.endpoints import collections_websub
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

    with _user_dbs_under(tmp_path, monkeypatch):
        wdb, sub = _verified_subscription(711, token="tok-unpoison", secret="sec-unpoison")
        source = wdb.get_source(sub.source_id)
        candidate = {
            "guid": "guid-websub-1",
            "url": "https://example.test/articles/1",
            "title": "Pushed Article",
            "summary": "<p>Hello WebSub</p>",
            "published": "2026-12-21T08:00:00Z",
        }
        work = collections_websub._stage_push(sub, [candidate], require_include=False)
        assert not wdb.has_seen_item(source.id, candidate["guid"])
        assert not wdb.has_seen_item(source.id, candidate["url"])
        assert collections_websub._process_push_items(sub, work) == 1
        with CollectionsDatabase.for_user(711) as cdb:
            items, total = cdb.list_content_items(limit=10, offset=0)
            assert total == 1 and items[0].url == candidate["url"]
            # Acknowledged delivery evidence is shared. The monitor's history and output are its own.
            job = wdb.create_job(
                name="Scheduled", description=None, scope_json=json.dumps({"sources": [source.id]}),
                schedule_expr=None, schedule_timezone="UTC", active=True, max_concurrency=1,
                per_host_delay_ms=0, retry_policy_json=None, output_prefs_json=None,
            )
            run = wdb.create_run(job.id, status="running")
            delivery = DeliveryService(wdb, cdb)
            assert not delivery.seen_keys(source.uid, job.uid, 1)
            pending = delivery.stage_poll(
                source, [candidate], monitor_uid=job.uid, run_id=run.id, origin="feed",
                require_include=False, response={},
            )
            assert delivery.consume(pending[0]).item.run_id == run.id
            assert wdb.list_items()[1] == 1
