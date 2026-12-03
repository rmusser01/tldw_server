"""Tests for MCP metric-key cardinality + JWT store pruning (TASK-13517 S7)."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.MCP_unified.auth.jwt_manager import JWTManager
from tldw_Server_API.app.core.MCP_unified.monitoring.metrics import MetricsCollector

pytestmark = pytest.mark.unit


def _alpha_token(index: int) -> str:
    """Convert an integer to a purely alphabetic base-26 identifier."""
    chars: list[str] = []
    n = index
    for _ in range(5):
        chars.append(chr(ord("a") + (n % 26)))
        n //= 26
    return "".join(reversed(chars))


def test_metric_keys_bounded() -> None:
    collector = MetricsCollector(enable_prometheus=False)
    for i in range(2_000):
        collector.record_ws_session_closure(f"close reason {_alpha_token(i)} {uuid.uuid4().hex}!!")
        collector.record_connection_error(
            f"type_{_alpha_token(i)}",
            f"Exception: {uuid.uuid4()} attempt {i} failed badly",
        )
    assert len(collector._metrics) <= collector._MAX_METRIC_KEYS
    assert "ws_session_closure_other" in collector._metrics
    assert "connection_error_other" in collector._metrics


def test_prometheus_labels_sanitized_and_bounded() -> None:
    collector = MetricsCollector(enable_prometheus=True)
    if not collector.enable_prometheus:
        pytest.skip("prometheus_client not installed")

    collector.record_ws_session_closure("Idle Timeout")
    collector.record_ws_session_closure("1006")
    collector.record_connection_error("WS Client", "HTTP 429: Too Many Requests!!")

    ws_label_keys = set(collector.ws_session_closures._metrics.keys())
    conn_label_keys = set(collector.connection_errors._metrics.keys())
    assert ("idle_timeout",) in ws_label_keys
    assert ("1006",) in ws_label_keys
    assert ("ws_client", "http_429_too_many_requests") in conn_label_keys
    assert ("Idle Timeout",) not in ws_label_keys
    assert ("WS Client", "HTTP 429: Too Many Requests!!") not in conn_label_keys

    for i in range(2_000):
        collector.record_ws_session_closure(f"reason_{_alpha_token(i)}_{uuid.uuid4().hex}")
        collector.record_connection_error(
            f"conn_{_alpha_token(i)}",
            f"err_{_alpha_token(i)}_{uuid.uuid4().hex}",
        )

    assert len(collector._metrics) <= collector._MAX_METRIC_KEYS
    assert len(collector.ws_session_closures._metrics) <= collector._MAX_METRIC_KEYS
    assert len(collector.connection_errors._metrics) <= collector._MAX_METRIC_KEYS
    assert ("other",) in collector.ws_session_closures._metrics
    assert ("other", "other") in collector.connection_errors._metrics


def test_sanitize_label_shape() -> None:
    from tldw_Server_API.app.core.MCP_unified.monitoring.metrics import _sanitize_label

    assert _sanitize_label("Idle Timeout") == "idle_timeout"
    assert _sanitize_label("") == "other"
    assert _sanitize_label("x" * 100) == "x" * 32
    assert _sanitize_label("1006") == "1006"
    assert _sanitize_label("429") == "429"
    assert _sanitize_label("héllo 日本語 429") == "h_llo_429"
    assert _sanitize_label("ééé日本語") == "other"


def test_jwt_stores_prune_expired() -> None:
    manager = JWTManager.__new__(JWTManager)

    from types import SimpleNamespace

    manager.config = SimpleNamespace(jwt_refresh_token_expire_days=7)

    from tldw_Server_API.app.core.MCP_unified.auth.jwt_manager import RefreshToken

    now = datetime.now(timezone.utc)
    manager._refresh_tokens = {}
    manager._revoked_tokens = {}

    # One expired + one live refresh token.
    expired = RefreshToken(token="t1", user_id="u", expires_at=now - timedelta(hours=1), created_at=now, revoked=False)
    live = RefreshToken(token="t2", user_id="u", expires_at=now + timedelta(days=6), created_at=now, revoked=False)
    manager._refresh_tokens["expired-id"] = expired
    manager._refresh_tokens["live-id"] = live

    # Revocation with a past horizon gets pruned; a live one stays.
    manager.revoke_token("old-jti", expires_at=now - timedelta(minutes=5))
    manager.revoke_token("live-jti", expires_at=now + timedelta(hours=1))

    assert "expired-id" not in manager._refresh_tokens
    assert "live-id" in manager._refresh_tokens
    assert "old-jti" not in manager._revoked_tokens
    assert "live-jti" in manager._revoked_tokens

    # Unexpired revocation is still enforced by verify paths (membership).
    assert "live-jti" in manager._revoked_tokens


def test_jwt_revoke_token_normalizes_naive_expires_at() -> None:
    from types import SimpleNamespace

    from tldw_Server_API.app.core.MCP_unified.auth.jwt_manager import RefreshToken

    manager = JWTManager.__new__(JWTManager)
    manager.config = SimpleNamespace(jwt_refresh_token_expire_days=7)
    manager._refresh_tokens = {}
    manager._revoked_tokens = {}

    naive_now = datetime.now(timezone.utc).replace(tzinfo=None)
    naive_past = naive_now - timedelta(minutes=10)
    naive_future = naive_now + timedelta(hours=1)

    # Naive datetime directly present in stores must not crash _prune_expired.
    manager._revoked_tokens["direct-naive-past"] = naive_past
    manager._refresh_tokens["direct-naive-refresh"] = RefreshToken(
        token="t-naive",
        user_id="u",
        expires_at=naive_past,
        created_at=naive_past,
        revoked=False,
    )

    manager.revoke_token("naive-past-jti", expires_at=naive_past)
    manager.revoke_token("naive-future-jti", expires_at=naive_future)

    assert "direct-naive-past" not in manager._revoked_tokens
    assert "direct-naive-refresh" not in manager._refresh_tokens
    assert "naive-past-jti" not in manager._revoked_tokens
    assert "naive-future-jti" in manager._revoked_tokens
    assert manager._revoked_tokens["naive-future-jti"].tzinfo == timezone.utc
