"""Alert delivery helpers used by Claims Jobs and legacy Claims dispatch."""

from __future__ import annotations

import json
import socket
import ssl
from typing import Any

from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.core.Claims_Extraction.claims_webhook import iter_webhook_attempts
from tldw_Server_API.app.core.Claims_Extraction.monitoring import record_claims_webhook_delivery
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.exceptions import EgressPolicyError, RetryExhaustedError

_CLAIMS_ALERT_DELIVERY_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    UnicodeDecodeError,
    json.JSONDecodeError,
    socket.timeout,
    ssl.SSLError,
    HTTPException,
    EgressPolicyError,
    RetryExhaustedError,
)


def normalize_claims_alert_channels(raw_value: Any | None) -> dict[str, bool]:
    """Normalize persisted alert channel settings into boolean flags."""
    if isinstance(raw_value, dict):
        data = raw_value
    else:
        data: dict[str, Any] = {}
        if raw_value:
            try:
                parsed = json.loads(str(raw_value))
                data = parsed if isinstance(parsed, dict) else {}
            except _CLAIMS_ALERT_DELIVERY_NONCRITICAL_EXCEPTIONS:
                data = {}
    return {
        "slack": bool(data.get("slack")),
        "webhook": bool(data.get("webhook")),
        "email": bool(data.get("email")),
    }


def format_claims_alert_ratio(value: float | None) -> str:
    """Format an alert ratio as a percentage string for human-facing payloads."""
    if value is None:
        return "n/a"
    try:
        return f"{float(value) * 100:.2f}%"
    except _CLAIMS_ALERT_DELIVERY_NONCRITICAL_EXCEPTIONS:
        return "n/a"


def build_claims_alert_delivery_payload(*, channel: str, event_payload: dict[str, Any]) -> dict[str, Any]:
    """Build the outbound webhook body for one Claims alert channel."""
    normalized_channel = str(channel or "").strip().lower()
    if normalized_channel == "slack":
        return {
            "text": (
                "Claims alert: unsupported ratio "
                f"{format_claims_alert_ratio(event_payload.get('window_ratio'))} "
                f"(threshold {format_claims_alert_ratio(event_payload.get('threshold'))}, "
                f"baseline {format_claims_alert_ratio(event_payload.get('baseline_ratio'))})"
            )
        }
    return dict(event_payload)


def _record_webhook_event(
    *,
    db_path: str,
    user_id: str,
    channel: str,
    status: str,
    attempt: int,
    reason: str | None = None,
    status_code: int | None = None,
    alert_id: int | None = None,
    event_id: int | None = None,
) -> None:
    """Persist best-effort webhook delivery telemetry to the user's media DB."""
    try:
        with managed_media_database(
            client_id=str(settings.get("SERVER_CLIENT_ID", "SERVER_API_V1")),
            db_path=db_path,
            suppress_init_exceptions=_CLAIMS_ALERT_DELIVERY_NONCRITICAL_EXCEPTIONS,
            suppress_close_exceptions=_CLAIMS_ALERT_DELIVERY_NONCRITICAL_EXCEPTIONS,
        ) as db:
            payload: dict[str, Any] = {
                "channel": channel,
                "status": status,
                "attempt": int(attempt),
            }
            if reason:
                payload["reason"] = reason
            if status_code is not None:
                payload["status_code"] = int(status_code)
            if alert_id is not None:
                payload["alert_id"] = int(alert_id)
            if event_id is not None:
                payload["event_id"] = int(event_id)
            if db is None:
                logger.debug("Claims webhook delivery event was not recorded: database unavailable")
                return
            db.insert_claims_monitoring_event(
                user_id=str(user_id),
                event_type="webhook_delivery",
                severity="info" if status == "success" else "warning",
                payload_json=json.dumps(payload),
            )
    except _CLAIMS_ALERT_DELIVERY_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Claims webhook delivery event was not recorded: {}", exc)


def _record_webhook_delivery_telemetry(
    *,
    metric_status: str,
    latency_s: float,
    db_path: str,
    user_id: str,
    channel: str,
    event_status: str,
    attempt: int,
    reason: str | None = None,
    status_code: int | None = None,
    alert_id: int | None = None,
    event_id: int | None = None,
) -> None:
    """Record metrics and monitoring events without affecting delivery outcome."""
    try:
        if reason:
            record_claims_webhook_delivery(status=metric_status, reason=reason, latency_s=latency_s)
        else:
            record_claims_webhook_delivery(status=metric_status, latency_s=latency_s)
    except _CLAIMS_ALERT_DELIVERY_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Claims webhook delivery metric was not recorded: {}", exc)
    try:
        _record_webhook_event(
            db_path=db_path,
            user_id=user_id,
            channel=channel,
            status=event_status,
            attempt=attempt,
            reason=reason,
            status_code=status_code,
            alert_id=alert_id,
            event_id=event_id,
        )
    except _CLAIMS_ALERT_DELIVERY_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Claims webhook delivery event was not recorded: {}", exc)


def deliver_claims_alert_webhook(
    *,
    url: str,
    payload: dict[str, Any],
    channel: str,
    db_path: str,
    user_id: str,
    alert_id: int | None = None,
    event_id: int | None = None,
) -> bool:
    """POST a Claims alert webhook with bounded retries and telemetry."""
    for attempt in iter_webhook_attempts(url=url, payload=payload):
        if attempt.reason:
            logger.warning(
                "Claims webhook failed channel={} attempt={} status={} reason={}",
                channel,
                attempt.number,
                attempt.status_code,
                attempt.reason,
            )
        else:
            logger.info(
                "Claims webhook delivered channel={} attempt={} status={}",
                channel,
                attempt.number,
                attempt.status_code,
            )
        _record_webhook_delivery_telemetry(
            metric_status=attempt.status,
            latency_s=attempt.latency_s,
            db_path=db_path,
            user_id=user_id,
            channel=channel,
            event_status=attempt.status,
            attempt=attempt.number,
            reason=attempt.reason,
            status_code=attempt.status_code,
            alert_id=alert_id,
            event_id=event_id,
        )
        if attempt.reason is None:
            return True
    return False
