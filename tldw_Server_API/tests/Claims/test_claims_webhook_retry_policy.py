"""Alert and review webhooks should classify the same attempt identically."""

import json
import socket
import ssl
from contextlib import nullcontext
from unittest.mock import Mock

import httpx
import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Claims_Extraction import claims_alert_delivery, claims_notifications, claims_webhook
from tldw_Server_API.app.core.exceptions import (
    EgressPolicyError,
    NetworkError,
    ResponseTooLargeError,
    RetryExhaustedError,
)


@pytest.fixture(params=["alert", "review"])
def sender(request, monkeypatch):
    """Run either complete delivery entry point with fake transport and recording sinks."""
    metrics = Mock()
    events = Mock()
    sleeps = []
    fetch = Mock()
    monkeypatch.setattr(http_client, "create_client", lambda **kwargs: nullcontext(object()))
    monkeypatch.setattr(http_client, "fetch", fetch)
    monkeypatch.setattr(claims_webhook, "sleep", sleeps.append)
    options = {"url": "https://example.test/hook", "payload": {"message": "check"}, "channel": "webhook"}
    if request.param == "alert":
        monkeypatch.setattr(claims_alert_delivery, "record_claims_webhook_delivery", metrics)
        monkeypatch.setattr(
            claims_alert_delivery,
            "managed_media_database",
            lambda **kwargs: nullcontext(Mock(insert_claims_monitoring_event=events)),
        )
        options.update(db_path="unused", user_id="22", alert_id=41, event_id=19)
        deliver = claims_alert_delivery.deliver_claims_alert_webhook
    else:
        monkeypatch.setattr(claims_notifications, "record_claims_review_webhook_delivery", metrics)
        deliver = claims_notifications._deliver_review_webhook
    return lambda: deliver(**options), fetch, sleeps, metrics, events if request.param == "alert" else None


@pytest.mark.parametrize(
    ("outcome", "reason", "retryable"),
    [
        (204, None, False),
        (301, "other", False),
        (400, "http_4xx", False),
        (401, "http_4xx", False),
        (403, "http_4xx", False),
        (408, "http_4xx", True),
        (425, "http_4xx", True),
        (429, "http_4xx", True),
        (503, "http_5xx", True),
        (EgressPolicyError("denied"), "invalid_url", False),
        (httpx.InvalidURL("invalid"), "invalid_url", False),
        (socket.gaierror("unknown host"), "dns", False),
        (NetworkError("DNSResolutionError"), "dns", False),
        (ssl.SSLError("bad certificate"), "tls", False),
        (httpx.ConnectError("TLS handshake failed"), "tls", False),
        (OSError("network timeout"), "timeout", True),
        (NetworkError("InvalidURL"), "invalid_url", False),
        (ResponseTooLargeError("limit", status_code=200), "other", False),
        (TimeoutError(), "timeout", True),
        (httpx.ReadTimeout("read"), "timeout", True),
        (NetworkError("read", classification="timeout"), "timeout", True),
        (RetryExhaustedError("attempts"), "timeout", True),
        (ConnectionResetError(), "other", True),
        (NetworkError("ConnectError"), "other", True),
        (NetworkError("status", status_code=403), "http_4xx", False),
        (ValueError("configuration"), "other", False),
    ],
)
def test_webhook_attempt_policy(sender, outcome, reason, retryable):
    deliver, fetch, sleeps, metrics, events = sender
    first = httpx.Response(outcome) if isinstance(outcome, int) else outcome
    fetch.side_effect = [first] + [httpx.Response(200)] * 4
    assert deliver() is (reason is None or retryable)
    assert fetch.call_count == metrics.call_count == 1 + int(retryable)
    assert sleeps == ([5] if retryable else [])
    for call in fetch.call_args_list:
        assert call.kwargs["method"] == "POST"
        assert call.kwargs["sensitive_observability"] is True
        assert call.kwargs["timeout"] == 5
        assert call.kwargs["retry"].attempts == 1
        assert not call.kwargs["retry"].retry_on_unsafe
    if events is not None:
        assert events.call_count == fetch.call_count
    for index, call in enumerate(metrics.call_args_list):
        expected_reason = reason if index == 0 else None
        expected_status = "failure" if expected_reason else "success"
        assert call.kwargs["status"] == expected_status
        assert call.kwargs.get("reason") == expected_reason
        assert call.kwargs["latency_s"] >= 0
        if events is not None:
            row = events.call_args_list[index].kwargs
            assert row["user_id"] == "22"
            assert row["event_type"] == "webhook_delivery"
            payload = json.loads(row["payload_json"])
            assert (payload["channel"], payload["alert_id"], payload["event_id"]) == ("webhook", 41, 19)
            assert payload["status"] == expected_status
            assert payload["attempt"] == index + 1
            assert payload.get("reason") == expected_reason
            assert payload.get("status_code") == (200 if index else getattr(first, "status_code", None))


def test_exhausted_webhook_has_five_attempts_and_four_bounded_delays(sender):
    deliver, fetch, sleeps, metrics, events = sender
    fetch.return_value = httpx.Response(429, headers={"Retry-After": "99999"})
    assert deliver() is False
    assert fetch.call_count == metrics.call_count == 5
    assert len(sleeps) == 4
    assert all(0 < delay <= 120 for delay in sleeps)
    assert sum(sleeps) <= 185
    if events is not None:
        assert events.call_count == 5


def test_webhook_metric_failure_cannot_replay_accepted_post(sender):
    deliver, fetch, sleeps, metrics, _ = sender
    fetch.return_value = httpx.Response(204)
    metrics.side_effect = RuntimeError("metric unavailable")
    assert deliver() is True
    assert fetch.call_count == 1
    assert not sleeps


def test_webhook_retry_after_within_budget(sender):
    deliver, fetch, sleeps, _, _ = sender
    fetch.side_effect = [httpx.Response(429, headers={"Retry-After": "3"}), httpx.Response(200)]
    assert deliver() is True
    assert sleeps == [3]
