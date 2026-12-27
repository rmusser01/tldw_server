"""
Tests for notification digest/batching functionality.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.Monitoring.notification_service import NotificationService


@pytest.fixture(autouse=True)
def _digest_database(tmp_path, monkeypatch):
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(tmp_path / "alerts.db"))


def _make_service(**overrides) -> NotificationService:
    """Create a NotificationService with test-friendly defaults."""
    env = {
        "MONITORING_NOTIFY_ENABLED": "true",
        "MONITORING_NOTIFY_MIN_SEVERITY": "info",
        "MONITORING_NOTIFY_DIGEST_MODE": overrides.pop("digest_mode", "immediate"),
        "MONITORING_NOTIFY_WEBHOOK_URL": "",
        "MONITORING_NOTIFY_EMAIL_TO": "",
        "MONITORING_NOTIFY_SMTP_HOST": "",
    }
    with patch.dict("os.environ", env, clear=False):
        svc = NotificationService()
    # Override file path to /dev/null to avoid writing files
    svc.file_path = "/dev/null"
    return svc


class TestDigestModeImmediate:
    def test_immediate_sends_now(self):
        """In immediate mode, notify_or_batch should call notify_generic."""
        svc = _make_service(digest_mode="immediate")
        payload = {"type": "test", "severity": "info", "user_id": "u1"}
        result = svc.notify_or_batch(payload)
        assert result in ("logged", "skipped", "failed")

    def test_immediate_has_no_pending(self):
        """In immediate mode, nothing should be batched."""
        svc = _make_service(digest_mode="immediate")
        payload = {"type": "test", "severity": "info", "user_id": "u1"}
        svc.notify_or_batch(payload)
        assert svc.get_pending_digest_count() == 0


class TestDigestModeHourly:
    def test_hourly_batches_alert(self):
        """In hourly mode, notify_or_batch should accumulate alerts."""
        svc = _make_service(digest_mode="hourly")
        payload = {"type": "test", "severity": "info", "user_id": "u1", "category": "test"}
        result = svc.notify_or_batch(payload)
        assert result == "batched"
        assert svc.get_pending_digest_count() == 1
        assert svc.get_pending_digest_count("u1") == 1

    def test_hourly_batches_multiple_alerts(self):
        """Multiple alerts should accumulate."""
        svc = _make_service(digest_mode="hourly")
        for i in range(5):
            svc.notify_or_batch({"type": "test", "severity": "info", "user_id": "u1", "idx": i})
        assert svc.get_pending_digest_count("u1") == 5

    def test_flush_digest_clears_buffer(self):
        """flush_digest should clear the pending buffer."""
        svc = _make_service(digest_mode="hourly")
        for i in range(3):
            svc.notify_or_batch({"type": "test", "severity": "info", "user_id": "u1"})
        assert svc.get_pending_digest_count("u1") == 3

        count = svc.flush_digest("u1")
        assert count == 3
        assert svc.get_pending_digest_count("u1") == 0

    def test_flush_digest_all_recipients(self):
        """flush_digest(None) should flush all recipients."""
        svc = _make_service(digest_mode="hourly")
        svc.notify_or_batch({"type": "test", "severity": "info", "user_id": "u1"})
        svc.notify_or_batch({"type": "test", "severity": "info", "user_id": "u2"})
        svc.notify_or_batch({"type": "test", "severity": "info", "user_id": "u2"})

        count = svc.flush_digest()
        assert count == 3
        assert svc.get_pending_digest_count() == 0

    def test_flush_empty_returns_zero(self):
        """flush_digest with no pending alerts should return 0."""
        svc = _make_service(digest_mode="hourly")
        count = svc.flush_digest()
        assert count == 0

    def test_batched_per_recipient(self):
        """Alerts should be batched per recipient."""
        svc = _make_service(digest_mode="daily")
        svc.notify_or_batch({"type": "t", "severity": "info", "user_id": "alice"})
        svc.notify_or_batch({"type": "t", "severity": "info", "user_id": "bob"})
        svc.notify_or_batch({"type": "t", "severity": "info", "user_id": "alice"})

        assert svc.get_pending_digest_count("alice") == 2
        assert svc.get_pending_digest_count("bob") == 1

        count = svc.flush_digest("alice")
        assert count == 2
        assert svc.get_pending_digest_count("alice") == 0
        assert svc.get_pending_digest_count("bob") == 1


def test_restart_keeps_only_newest_redacted_items(monkeypatch):
    monkeypatch.setenv("MONITORING_NOTIFY_MAX_DIGEST_ITEMS_PER_RECIPIENT", "2")
    first = _make_service(digest_mode="hourly")
    for idx in range(6):
        assert first.notify_or_batch(
            {"severity": "critical", "user_id": "a", "idx": idx, "snippet": "token=example"}
        ) == "batched"
    second = _make_service(digest_mode="hourly")
    with patch.object(second, "notify_generic", return_value="logged") as sink:
        assert second.flush_digest("a") == 2
    items = sink.call_args.args[0]["items"]
    assert [(item["idx"], item["snippet"]) for item in items] == [(4, "token=[REDACTED]"), (5, "token=[REDACTED]")]
    assert first.get_pending_digest_count() == 0


def test_failed_delivery_keeps_concurrent_arrivals_and_excludes_racing_flush():
    sender = _make_service(digest_mode="daily")
    other = _make_service(digest_mode="daily")
    alert = {"severity": "critical", "user_id": "a"}
    sender.notify_or_batch({**alert, "idx": 1})

    results = []

    def fail_with_concurrent_write(payload):
        results.append(other.notify_or_batch({**alert, "idx": 2}))
        results.append(other.flush_digest())
        return "failed"

    with patch.object(sender, "notify_generic", side_effect=fail_with_concurrent_write):
        assert sender.flush_digest() == 0
    assert results == ["batched", 0]
    with patch.object(sender, "notify_generic", return_value="logged") as sink:
        assert sender.flush_digest() == 2
    assert [item["idx"] for item in sink.call_args.args[0]["items"]] == [1, 2]


def test_abandoned_claim_expires_and_late_ack_cannot_clear_reclaimed_items():
    first = _make_service(digest_mode="hourly")
    first.notify_or_batch({"severity": "critical", "user_id": "a"})
    db = first._digest_store()
    target = {"destination": first._digest_destination()}
    old = db.claim_digest(recipient="a", start="", now=10, due_only=False, **target)
    assert old is not None
    recovered = _make_service(digest_mode="hourly")._digest_store()
    assert recovered.claim_digest(recipient="a", start="", now=11, due_only=False, **target) is None
    new = recovered.claim_digest(recipient="a", start="", now=311, due_only=False, **target)
    assert new is not None
    db.finish_digest("a", old[1], delivered=True, limit=1000)
    assert recovered.digest_count("a", **target) == 1
    recovered.finish_digest("a", new[1], delivered=True, limit=1000)
    assert db.digest_count("a", **target) == 0


def test_zero_guardian_id_is_distinct_from_missing_guardian():
    service = _make_service(digest_mode="hourly")
    alert = {"type": "guardian_alert", "severity": "critical", "dependent_user_id": "child"}
    service.notify_or_batch({**alert, "guardian_user_id": 0})
    service.notify_or_batch(alert)
    assert service.get_pending_digest_count("0") == 1
    assert service.get_pending_digest_count("dependent:child") == 1


def test_scheduled_retry_preserves_next_intervals_items(monkeypatch):
    from tldw_Server_API.app.core.Monitoring import notification_service

    now = 1
    monkeypatch.setattr(notification_service, "digest_time", lambda: now)
    service = _make_service(digest_mode="hourly")
    alert = {"severity": "critical", "user_id": "owner"}
    service.notify_or_batch({**alert, "idx": 1})
    now = 3600
    with patch.object(service, "notify_generic", return_value="failed"):
        assert service.flush_digest(due_only=True) == 0
    service.notify_or_batch({**alert, "idx": 2})
    now += 60
    with patch.object(service, "notify_generic", return_value="logged") as sink:
        assert service.flush_digest(due_only=True) == 1
        assert sink.call_args.args[0]["items"] == [{**alert, "idx": 1}]
    assert service.get_pending_digest_count("owner") == 1


def test_repeated_crashes_retry_the_abandoned_batch_without_absorbing_arrivals():
    """Every retry stays bounded and a stale acknowledgement cannot drop new work."""
    leases = []
    for cycle in range(4):
        db = _make_service(digest_mode="hourly")._digest_store()
        now = 3600 * (cycle + 1)
        for idx in range(2):
            db.enqueue_digest("a", {"idx": 2 * cycle + idx}, now, limit=2)
        batch = db.claim_digest(recipient="a", start="", now=now, due_only=True)
        assert batch is not None
        assert [item["idx"] for item in batch[2]] == [0, 1]
        leases.append(batch[1])
    for expired in leases[:-1]:
        db.finish_digest("a", expired, delivered=True, limit=2)
    assert db.digest_count("a") == 4
    db.finish_digest("a", leases[-1], delivered=True, limit=2)
    pending = db.claim_digest(recipient="a", start="", now=now, due_only=True)
    assert pending is not None
    assert [item["idx"] for item in pending[2]] == [6, 7]
