"""Exercise the monitoring queue with real workers and controlled sinks."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from threading import Event, Lock, current_thread
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.DB_Management.TopicMonitoring_DB import TopicAlert
from tldw_Server_API.app.core.Monitoring import notification_service as notifications
from tldw_Server_API.app.services import shutdown_post_worker_services as cleanup

pytestmark = pytest.mark.unit


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> notifications.NotificationService:
    monkeypatch.setenv("MONITORING_NOTIFY_ENABLED", "true")
    monkeypatch.setenv("MONITORING_NOTIFY_MIN_SEVERITY", "info")
    monkeypatch.setenv("MONITORING_NOTIFY_FILE", str(tmp_path / "events.jsonl"))
    monkeypatch.setenv("MONITORING_NOTIFY_WEBHOOK_URL", "https://example.org/events")
    monkeypatch.setenv("MONITORING_NOTIFY_SMTP_HOST", "smtp.example.org")
    monkeypatch.setenv("MONITORING_NOTIFY_EMAIL_TO", "to@example.org")
    monkeypatch.setenv("MONITORING_NOTIFY_EMAIL_FROM", "from@example.org")
    monkeypatch.setenv("MONITORING_NOTIFY_MAX_QUEUE", "6")
    monkeypatch.setenv("MONITORING_NOTIFY_MAX_WORKERS", "2")
    return notifications.NotificationService()


@pytest.fixture
def alert() -> TopicAlert:
    return TopicAlert(
        user_id="u1",
        scope_type="user",
        scope_id="u1",
        source="chat.input",
        watchlist_id="w",
        rule_category="custom",
        rule_severity="critical",
        pattern="match",
        text_snippet="match",
    )


def test_mixed_burst_bounds_active_and_waiting_channels(
    service: notifications.NotificationService, alert: TopicAlert, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = Event()
    both_active = Event()
    lock = Lock()
    calls = []
    workers = set()

    def blocked(item: object, _generation: int = 0) -> None:
        with lock:
            calls.append(item)
            workers.add(current_thread())
            if len(workers) == 2:
                both_active.set()
        release.wait(10)

    monkeypatch.setattr(service, "_send_webhook_safe", blocked)
    monkeypatch.setattr(service, "_send_email_safe", blocked)
    warnings = Mock()
    monkeypatch.setattr(notifications.logger, "warning", warnings)
    try:
        assert service.notify(alert) == "logged"
        assert both_active.wait(2)
        for i in range(999):
            if i % 2:
                assert service.notify(alert) == "logged"
            else:
                assert service.notify_generic({"severity": "critical"}) == "logged"
        assert len(calls) == 2
        assert service._delivery_queue.qsize() == 6
        assert service.dropped_deliveries == 1500 - 2 - 6
        assert any("queue full" in str(call) for call in warnings.call_args_list)
        assert len(Path(service.file_path).read_text().splitlines()) == 1000
    finally:
        release.set()
        service.shutdown(timeout=2)
    assert len(calls) == 8
    assert len(workers) == 2
    assert all(not worker.is_alive() for worker in workers)
    assert service._delivery_queue.unfinished_tasks == 0


def test_graceful_drain_preserves_channel_retries_and_local_failure(
    service: notifications.NotificationService,
    alert: TopicAlert,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    service.file_path = str(tmp_path)  # Local append fails even if remote delivery is accepted.
    webhook = Mock(side_effect=OSError)
    smtp = Mock(side_effect=OSError)
    webhook_waits = []
    smtp_waits = []
    monkeypatch.setattr(http_client, "create_client", lambda **kwargs: nullcontext())
    monkeypatch.setattr(http_client, "fetch", webhook)
    monkeypatch.setattr(notifications.smtplib, "SMTP", smtp)
    monkeypatch.setattr(service._send_webhook.retry, "sleep", webhook_waits.append)
    monkeypatch.setattr(service._send_email.retry, "sleep", smtp_waits.append)

    assert service.notify(alert) == "failed"
    assert service.notify_generic({"severity": "critical"}) == "failed"
    assert service.shutdown(timeout=2)
    assert webhook.call_count == 6
    assert smtp.call_count == 3
    assert sorted(webhook_waits) == [1, 1, 2, 2]
    assert smtp_waits == [1, 2]


def test_expired_drain_cancels_waiters_and_rejects_late_channels(
    service: notifications.NotificationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(notifications, "_notify_singleton", service)
    monkeypatch.setattr(notifications, "_notify_stopped", False)
    release = Event()
    active = Event()
    calls = []

    def blocked(payload: dict, _generation: int) -> None:
        calls.append(payload)
        if len(calls) == 2:
            active.set()
        release.wait(10)

    monkeypatch.setattr(service, "_send_webhook_safe", blocked)
    try:
        for _ in range(5):
            assert service.notify_generic({"severity": "info"}) == "logged"
        assert active.wait(2)
        assert not service.shutdown(timeout=0)
        # A new lifespan must not start a second pool while previous sends run.
        notifications.start_notification_service()
        assert notifications.get_notification_service() is service
        assert service._delivery_queue.empty()
        assert service.notify_generic({"severity": "info"}) == "logged"
    finally:
        release.set()
        service.shutdown(timeout=2)
    assert len(calls) == 2
    assert service._delivery_queue.unfinished_tasks == 0
    assert notifications.get_notification_service() is not service


@pytest.mark.asyncio
async def test_post_worker_cleanup_closes_singleton_until_next_startup(
    service: notifications.NotificationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(notifications, "_notify_singleton", service)
    monkeypatch.setattr(notifications, "_notify_stopped", False)
    monkeypatch.setattr(cleanup, "_close_cached_optional_workflows_db", lambda: None)
    delivered = []
    monkeypatch.setattr(service, "_send_webhook_safe", lambda payload, _generation: delivered.append(payload))
    assert service.notify_generic({"severity": "info"}) == "logged"
    await cleanup.run_shutdown_post_worker_non_worker_cleanup(
        guard_exceptions=(RuntimeError,), personalization_lifecycle_owned=True
    )
    assert notifications.get_notification_service() is service
    assert service.notify_generic({"severity": "info"}) == "logged"
    assert len(delivered) == 1
    notifications.start_notification_service()
    replacement = notifications.get_notification_service()
    assert replacement is not service
    monkeypatch.setattr(replacement, "_send_webhook_safe", lambda payload, _generation: delivered.append(payload))
    assert replacement.notify_generic({"severity": "info"}) == "logged"
    assert replacement.shutdown(timeout=2)
    assert len(delivered) == 2


def test_worker_does_not_take_new_work_after_drain_deadline(
    service: notifications.NotificationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    service.max_delivery_workers = 1
    started = Event()
    release = Event()
    owner = current_thread()
    reads = 0
    calls = []

    def slow_sink(payload: dict, _generation: int) -> None:
        calls.append(payload)
        started.set()
        release.wait(5)

    def clock() -> float:
        # The first delivery finishes after the budget, before the owner resumes.
        nonlocal reads
        if current_thread() is owner:
            reads += 1
            if reads > 1:
                release.set()
            return 0.0
        return 10.0

    monkeypatch.setattr(service, "_send_webhook_safe", slow_sink)
    assert service.notify_generic({"severity": "info"}) == "logged"
    assert started.wait(2)
    assert service.notify_generic({"severity": "info"}) == "logged"
    monkeypatch.setattr(notifications, "monotonic", clock)
    service.shutdown(timeout=2)
    assert len(calls) == 1
    assert service._delivery_queue.unfinished_tasks == 0


def test_saturation_preserves_durable_topic_alerts(
    service: notifications.NotificationService, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tldw_Server_API.app.core.DB_Management.TopicMonitoring_DB import TopicMonitoringDB
    from tldw_Server_API.app.core.Monitoring import topic_monitoring_service as topics
    from tldw_Server_API.app.core.Monitoring.monitoring_schemas import Watchlist, WatchlistRule

    db = tmp_path / "alerts.db"
    watchlists = tmp_path / "watchlists.json"
    watchlists.write_text('{"watchlists":[]}')
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(db))
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(watchlists))
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    monkeypatch.setattr(topics, "get_notification_service", lambda: service)
    monitor = topics.TopicMonitoringService()
    monitor.upsert_watchlist(
        Watchlist(
            name="Burst",
            scope_type="user",
            scope_id="u1",
            rules=[WatchlistRule(pattern=f"word{i}", severity="critical") for i in range(8)],
        )
    )
    release = Event()

    def slow_sink(item: object, _generation: int = 0) -> None:
        release.wait(10)

    monkeypatch.setattr(service, "_send_webhook_safe", slow_sink)
    monkeypatch.setattr(service, "_send_email_safe", slow_sink)
    try:
        text = " ".join(f"word{i}" for i in range(8))
        assert monitor.evaluate_and_alert(user_id="u1", text=text, source="chat.input") == 8
        assert service.dropped_deliveries >= 8
        assert len(TopicMonitoringDB(db_path=str(db)).list_alerts(user_id="u1")) == 8
        assert len(Path(service.file_path).read_text().splitlines()) == 8
    finally:
        release.set()
        service.shutdown(timeout=2)
