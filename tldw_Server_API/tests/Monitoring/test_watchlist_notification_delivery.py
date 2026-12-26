"""Boundary checks for shared operational notification output."""

import json
import os
import sqlite3
import threading
from contextlib import nullcontext

import pytest
from fastapi.testclient import TestClient
from loguru import logger

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.DB_Management.TopicMonitoring_DB import TopicMonitoringDB
from tldw_Server_API.app.core.Monitoring.notification_service import NotificationService
from tldw_Server_API.tests.Monitoring.test_monitoring_notifications_settings import _build_app_with_overrides

pytestmark = pytest.mark.unit


@pytest.fixture
def service(tmp_path, monkeypatch):
    """Use a private test sink and no external services."""
    monkeypatch.setenv("MONITORING_NOTIFY_ENABLED", "true")
    monkeypatch.setenv("MONITORING_NOTIFY_FILE", str(tmp_path / "alerts.jsonl"))
    monkeypatch.setenv("MONITORING_NOTIFY_WEBHOOK_URL", "")
    monkeypatch.setenv("MONITORING_NOTIFY_DIGEST_MODE", "immediate")
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(tmp_path / "alerts.db"))
    return NotificationService()


def _event() -> dict:
    return {"type": "watchlist_content_alert", "severity": "critical", "user_id": "17", "item_id": 8}


def test_recent_events_hide_legacy_watchlist_content_and_malformed_lines(tmp_path, monkeypatch):
    app, fake = _build_app_with_overrides(monkeypatch)
    path = tmp_path / "recent.jsonl"
    event = {**_event(), "pattern": "private", "title": "private", "matched_text": "private", "snippet": "private"}
    digest = {"type": "monitoring_digest", "recipient": "17", "items": [event]}
    path.write_text(json.dumps(event) + "\n" + json.dumps(digest) + "\nprivate broken line\n")
    fake.get_notification_file_path = lambda: str(path)
    with TestClient(app) as client:
        response = client.get("/api/v1/monitoring/notifications/recent")
    assert response.status_code == 200
    assert "private" not in response.text
    items = response.json()["items"]
    assert items[0]["item_id"] == items[1]["items"][0]["item_id"] == 8


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permissions")
def test_new_notification_file_is_private(service, tmp_path):
    assert service.notify_generic(_event()) == "logged"
    assert (tmp_path / "alerts.jsonl").stat().st_mode & 0o077 == 0


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="requires no-follow support")
def test_swapped_notification_file_is_not_followed(service, tmp_path):
    target = tmp_path / "unrelated"
    target.write_text("unchanged")
    (tmp_path / "alerts.jsonl").symlink_to(target)
    assert service.notify_generic(_event()) == "failed"
    assert target.read_text() == "unchanged"


@pytest.mark.parametrize("change", ["disabled", "destination", "file"])
def test_buffered_digest_cannot_follow_changed_settings(service, tmp_path, change):
    service.digest_mode = "daily"
    assert service.notify_or_batch(_event()) == "batched"
    if change == "disabled":
        service.update_settings(enabled=False)
        assert service.flush_digest() == 0
        assert service.get_pending_digest_count() == 1
        assert not (tmp_path / "alerts.jsonl").exists()
        return
    elif change == "destination":
        service.update_settings(webhook_url="https://example.invalid/new")
    else:
        service.update_settings(file=str(tmp_path / "other.jsonl"))
    assert service.get_pending_digest_count() == 0


def test_stale_queue_and_retries_never_redirect_to_replacement(service, monkeypatch):
    """Hold the worker until after rotation and also rotate during the first attempt."""
    calls = []
    first, second, third = (f"https://example.invalid/{number}" for number in range(3))
    service.update_settings(webhook_url=first)
    monkeypatch.setattr(http_client, "create_client", lambda **kwargs: nullcontext(object()))

    def capture(**kwargs):
        calls.append((kwargs["url"], kwargs["json"]["item_id"], kwargs.get("sensitive_observability")))
        if len(calls) == 1:
            service.update_settings(webhook_url=third)
            raise OSError("transient")

    monkeypatch.setattr(http_client, "fetch", capture)
    service.max_delivery_workers = 0
    service.notify_generic(_event())
    service.update_settings(webhook_url=second)
    service.notify_generic({**_event(), "item_id": 9})
    threading.Thread(target=service._delivery_worker, daemon=True).start()
    service._delivery_queue.join()
    service.shutdown(timeout=1)
    assert calls == [(second, 9, True)]
    assert service._delivery_queue.empty()


def test_recent_requires_log_permission(monkeypatch):
    """Reject ordinary accounts before opening any server-wide log."""
    from tldw_Server_API.app.api.v1.API_Deps import auth_deps
    from tldw_Server_API.app.api.v1.endpoints import monitoring
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

    app, _ = _build_app_with_overrides(monkeypatch)
    principal = AuthPrincipal(kind="user", user_id=17, is_admin=False, roles=["user"], permissions=[])
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: principal
    monkeypatch.setattr(monitoring, "get_notification_service", lambda: pytest.fail("opened notification service"))
    with TestClient(app) as client:
        assert client.get("/api/v1/monitoring/notifications/recent").status_code == 403


def test_flush_does_not_requeue_old_items_after_settings_change(service, monkeypatch):
    """Retain batches on an unrelated edit but discard work invalidated during flush."""
    service.digest_mode = "hourly"
    service.notify_or_batch(_event())
    service.notify_or_batch({**_event(), "user_id": "18"})
    service.update_settings(min_severity="info")
    assert service.get_pending_digest_count() == 2
    calls = []

    def rotate_on_first_attempt(payload):
        calls.append(payload["recipient"])
        service.update_settings(webhook_url="https://example.invalid/new")
        return "failed"

    monkeypatch.setattr(service, "notify_generic", rotate_on_first_attempt)
    assert service.flush_digest() == 0
    assert calls == ["17"]
    assert service.get_pending_digest_count() == 0


def test_batch_claimed_before_a_settings_change_is_not_sent(service, monkeypatch):
    """A batch already leased for the old destination must not go to the new webhook."""
    service.digest_mode = "daily"
    service.notify_or_batch(_event())
    store, sent = service._digest_store(), []
    claim_digest = store.claim_digest

    def claim_then_change(**kwargs):
        batch = claim_digest(**kwargs)
        service.update_settings(webhook_url="https://example.invalid/new")
        return batch

    monkeypatch.setattr(store, "claim_digest", claim_then_change)
    monkeypatch.setattr(service, "notify_generic", lambda payload: sent.append(payload) or "logged")
    assert (service.flush_digest(), sent) == (0, [])


def test_stored_digests_only_reach_their_own_destination(service, tmp_path, monkeypatch):
    """Neither a settings change nor a restart may redirect a stored batch."""
    service.digest_mode = "daily"
    service.notify_or_batch(_event())
    service.update_settings(file=str(tmp_path / "other.jsonl"))
    assert service.get_pending_digest_count() == service.flush_digest() == 0

    monkeypatch.setenv("MONITORING_NOTIFY_WEBHOOK_URL", "https://example.invalid/restarted")
    assert NotificationService().flush_digest() == 0
    monkeypatch.setenv("MONITORING_NOTIFY_WEBHOOK_URL", "")
    assert NotificationService().flush_digest() == 1
    assert not (tmp_path / "other.jsonl").exists()


def test_undeliverable_digests_expire_and_older_tables_gain_the_destination(tmp_path):
    path = str(tmp_path / "old.db")
    with sqlite3.connect(path) as conn:
        conn.execute(
            """CREATE TABLE monitoring_digest_items (id INTEGER PRIMARY KEY AUTOINCREMENT, recipient TEXT NOT NULL,
               due_at INTEGER NOT NULL, payload TEXT NOT NULL, claim TEXT, lease_until REAL NOT NULL DEFAULT 0)"""
        )
        conn.execute("INSERT INTO monitoring_digest_items(recipient, due_at, payload) VALUES ('a', 0, '{}')")
    db = TopicMonitoringDB(db_path=path)
    assert db.digest_count() == 1
    db.enqueue_digest("a", {}, due_at=0, limit=5, destination="old")
    week = 7 * 86400
    assert db.claim_digest(recipient=None, start="", now=week, due_only=True, destination="new") is None
    assert db.digest_count(destination="old") == 1
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        assert db.claim_digest(recipient=None, start="", now=week + 1, due_only=True, destination="new") is None
    finally:
        logger.remove(sink)
    assert db.digest_count(destination="old") == db.digest_count() == 0
    assert any("Removed 2 undelivered digest item(s)" in line for line in messages)


def test_failed_file_does_not_repeat_a_digest_the_webhook_took(service, tmp_path):
    service.digest_mode = "daily"
    service.webhook_url = "https://example.invalid/hook"
    service.file_path = str(tmp_path)  # A directory, so every file write fails.
    service.max_delivery_workers = 0
    service.notify_or_batch(_event())
    assert (service.flush_digest(), service.flush_digest()) == (1, 0)
    assert service._delivery_queue.qsize() == 1
