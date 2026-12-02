"""Tests for MCP metric-key cardinality + JWT store pruning (TASK-13517 S7)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.MCP_unified.auth.jwt_manager import JWTManager
from tldw_Server_API.app.core.MCP_unified.monitoring.metrics import MetricsCollector

pytestmark = pytest.mark.unit


def test_metric_keys_bounded() -> None:
    collector = MetricsCollector(enable_prometheus=False)
    for i in range(10_000):
        collector.record_ws_session_closure(f"close reason {i} with punctuation!!")
        collector.record_connection_error("ws", f"Exception: attempt {i} failed badly")
    distinct = len(collector._metrics)
    assert distinct <= 600, distinct  # 10k raw reasons collapse to ~bounded keys


def test_sanitize_label_shape() -> None:
    from tldw_Server_API.app.core.MCP_unified.monitoring.metrics import _sanitize_label

    assert _sanitize_label("Idle Timeout") == "idle_timeout"
    assert _sanitize_label("") == "other"
    assert _sanitize_label("x" * 100) == "x" * 32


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
