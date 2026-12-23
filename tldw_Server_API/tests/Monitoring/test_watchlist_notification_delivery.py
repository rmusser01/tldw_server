"""Boundary checks for shared operational notification output."""

import json
import os
from contextlib import nullcontext

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core import http_client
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
        service.update_settings(enabled=True)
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
    with monkeypatch.context() as held:
        held.setattr(service, "_start_delivery_worker", lambda: None)
        service.notify_generic(_event())
        service.update_settings(webhook_url=second)
        service.notify_generic({**_event(), "item_id": 9})
    service._start_delivery_worker()
    service._delivery_queue.join()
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
