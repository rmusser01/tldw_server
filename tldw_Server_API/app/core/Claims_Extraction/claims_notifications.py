from __future__ import annotations

import asyncio
import html
import json
import threading
import time
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Claims_Extraction.claims_delivery_receipts import claim_destination
from tldw_Server_API.app.core.Claims_Extraction.claims_webhook import iter_webhook_attempts
from tldw_Server_API.app.core.Claims_Extraction.monitoring import (
    record_claims_review_email_delivery,
    record_claims_review_webhook_delivery,
)
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database

_CLAIMS_NOTIFICATION_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)
_CLAIMS_NOTIFICATION_PARSE_EXCEPTIONS = (TypeError, ValueError, json.JSONDecodeError)
_CLAIMS_NOTIFICATION_MAX_PENDING = 32
_notification_slots = threading.BoundedSemaphore(_CLAIMS_NOTIFICATION_MAX_PENDING)


def submit_claims_notification_delivery(fn, *args, **kwargs) -> bool:
    """Start a bounded background delivery callback for legacy notifications."""
    if not _notification_slots.acquire(blocking=False):
        logger.warning("Claims notification dispatch queue is full")
        return False

    def _run() -> None:
        """Release the delivery slot after the callback completes."""
        try:
            fn(*args, **kwargs)
        finally:
            _notification_slots.release()

    try:
        threading.Thread(target=_run, daemon=True).start()
    except _CLAIMS_NOTIFICATION_NONCRITICAL_EXCEPTIONS as exc:
        _notification_slots.release()
        logger.debug("Claims notification dispatch thread failed to start: {}", exc)
        return False
    return True


def record_review_assignment_notifications(
    *,
    db: Any,
    owner_user_id: str,
    assignments: list[dict[str, Any]],
) -> list[int]:
    if not assignments:
        return []
    uuids = list(dict.fromkeys(str(item["uuid"]) for item in assignments if item.get("uuid")))
    if not uuids:
        return []
    row_by_uuid: dict[str, dict[str, Any]] = {}
    for start in range(0, len(uuids), 500):
        rows = db.get_claims_by_uuid(uuids[start:start + 500])
        row_by_uuid.update((str(row["uuid"]), row) for row in rows if row.get("uuid"))
    notifications = []
    for item in assignments:
        claim_uuid = str(item.get("uuid") or "")
        row = row_by_uuid.get(claim_uuid)
        if not row:
            continue
        payload = {
            "claim_id": int(row.get("id") or 0),
            "claim_uuid": claim_uuid,
            "media_id": int(row.get("media_id") or 0),
            "chunk_index": int(row.get("chunk_index") or 0),
            "claim_text": str(row.get("claim_text") or ""),
            "reviewer_id": item.get("reviewer_id"),
            "review_group": item.get("review_group"),
        }
        notifications.append((
            str(item["reviewer_id"]) if item.get("reviewer_id") is not None else None,
            str(item["review_group"]) if item.get("review_group") else None,
            str(row.get("id") or ""),
            json.dumps(payload),
        ))
    if not notifications:
        return []
    notification_ids: list[int] = db.insert_claim_assignment_notifications(user_id=str(owner_user_id), assignments=notifications)
    return notification_ids


def record_watchlist_cluster_notifications(
    *,
    db: Any,
    owner_user_id: str,
    clusters: dict[int, dict[str, Any]],
    member_counts: dict[int, int],
    subscriptions: dict[int, list[int]],
) -> int:
    if not subscriptions:
        return 0
    inserted = 0
    for cluster_id, job_ids in subscriptions.items():
        cluster = clusters.get(int(cluster_id))
        if not cluster:
            continue
        member_count = int(member_counts.get(int(cluster_id), 0))
        if member_count <= 0:
            continue
        latest = db.get_latest_claim_notification(
            user_id=str(owner_user_id),
            kind="watchlist_cluster_update",
            resource_type="cluster",
            resource_id=str(cluster_id),
        )
        if latest:
            try:
                payload = json.loads(latest.get("payload_json") or "{}")
            except _CLAIMS_NOTIFICATION_PARSE_EXCEPTIONS:
                payload = {}
            try:
                if int(payload.get("member_count") or 0) == member_count:
                    continue
            except (TypeError, ValueError):
                pass
        payload = {
            "cluster_id": int(cluster_id),
            "canonical_claim_text": str(cluster.get("canonical_claim_text") or ""),
            "member_count": member_count,
            "watchlist_job_ids": [int(j) for j in job_ids if j is not None],
        }
        try:
            db.insert_claim_notification(
                user_id=str(owner_user_id),
                kind="watchlist_cluster_update",
                target_user_id=str(owner_user_id),
                resource_type="cluster",
                resource_id=str(cluster_id),
                payload_json=json.dumps(payload),
            )
            inserted += 1
        except _CLAIMS_NOTIFICATION_NONCRITICAL_EXCEPTIONS:
            logger.debug("Failed to insert watchlist cluster notification")
    return inserted


def _parse_email_recipients(raw_value: str | None) -> list[str]:
    if raw_value is None:
        return []
    text = str(raw_value).strip()
    if not text:
        return []
    try:
        payload = json.loads(text)
        if isinstance(payload, list):
            return [str(v).strip() for v in payload if str(v).strip()]
    except _CLAIMS_NOTIFICATION_PARSE_EXCEPTIONS:
        pass
    return [item.strip() for item in text.split(",") if item.strip()]


def _normalize_review_channels(config_row: dict[str, Any]) -> dict[str, bool]:
    slack_url = config_row.get("slack_webhook_url")
    webhook_url = config_row.get("webhook_url")
    email_recipients = _parse_email_recipients(config_row.get("email_recipients"))
    return {
        "slack": bool(slack_url),
        "webhook": bool(webhook_url),
        "email": bool(email_recipients),
    }


def _normalize_notification_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(row)
    raw = normalized.get("payload_json")
    try:
        normalized["payload"] = json.loads(raw) if raw else {}
    except _CLAIMS_NOTIFICATION_PARSE_EXCEPTIONS:
        normalized["payload"] = {}
    normalized.pop("payload_json", None)
    return normalized


def _deliver_review_webhook(
    *,
    url: str,
    payload: dict[str, Any],
    channel: str,
) -> bool:
    """Deliver a review notification and keep metrics separate from the POST outcome."""
    for attempt in iter_webhook_attempts(url=url, payload=payload):
        try:
            record_claims_review_webhook_delivery(
                status=attempt.status, reason=attempt.reason, latency_s=attempt.latency_s
            )
        except _CLAIMS_NOTIFICATION_NONCRITICAL_EXCEPTIONS:
            logger.debug("Claims review webhook metric was not recorded for channel {}", channel)
        if attempt.reason is None:
            return True
    return False


async def _deliver_review_email(
    *,
    recipient: str,
    subject: str,
    html_body: str,
    text_body: str,
) -> bool:
    try:
        from tldw_Server_API.app.core.AuthNZ.email_service import get_email_service
    except ImportError:
        return False
    service = get_email_service()
    return bool(await service.send_email(
        to_email=recipient, subject=subject, html_body=html_body, text_body=text_body,
    ))


def _deliver_review_email_sync(
    *,
    recipient: str,
    subject: str,
    html_body: str,
    text_body: str,
) -> bool:
    start_ts = time.time()
    ok = False
    try:
        ok = asyncio.run(
            _deliver_review_email(
                recipient=recipient,
                subject=subject,
                html_body=html_body,
                text_body=text_body,
            )
        )
        return ok
    except _CLAIMS_NOTIFICATION_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug(f"Claims review email delivery failed: {exc}")
        return False
    finally:
        duration = time.time() - start_ts
        status = "success" if ok else "failure"
        record_claims_review_email_delivery(status=status, latency_s=duration)


def _build_review_digest_payload(
    *,
    user_id: str,
    notifications: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "event": "claims_review_notifications",
        "user_id": str(user_id),
        "count": len(notifications),
        "notifications": notifications,
    }


def _build_review_email_bodies(notifications: list[dict[str, Any]]) -> tuple[str, str]:
    lines: list[str] = []
    html_lines: list[str] = []
    for item in notifications:
        kind = str(item.get("kind") or "notification")
        payload = item.get("payload") or {}
        claim_text = payload.get("claim_text")
        status = payload.get("new_status") or payload.get("status")
        created_at = item.get("created_at") or "unknown"
        summary = f"{kind} | status={status or 'n/a'} | {created_at}"
        if claim_text:
            summary = f"{summary} | {claim_text}"
        lines.append(f"- {summary}")
        html_lines.append(f"<li>{html.escape(summary)}</li>")
    text_body = "Claims review notifications:\n" + "\n".join(lines)
    html_body = "<h2>Claims review notifications</h2><ul>" + "".join(html_lines) + "</ul>"
    return html_body, text_body


def _normalize_notification_ids(notification_ids: list[int]) -> list[int]:
    """Return sorted positive notification IDs with duplicates removed."""
    normalized: set[int] = set()
    for raw_id in notification_ids:
        if isinstance(raw_id, bool):
            continue
        try:
            notif_id = int(raw_id)
        except (OverflowError, TypeError, ValueError):
            continue
        if notif_id > 0:
            normalized.add(notif_id)
    return sorted(normalized)


def deliver_claim_review_notifications_now(
    *,
    db_path: str,
    owner_user_id: str,
    notification_ids: list[int],
    initialize: bool = False,
) -> dict[str, Any]:
    """Deliver stored review notifications synchronously for a Jobs worker."""
    normalized_ids = _normalize_notification_ids(notification_ids)
    if not normalized_ids:
        return {"outcome": "skipped", "reason": "no_notification_ids", "notification_ids": []}

    with managed_media_database(
        client_id=str(settings.get("SERVER_CLIENT_ID", "SERVER_API_V1")),
        db_path=str(db_path),
        initialize=initialize,
        suppress_init_exceptions=_CLAIMS_NOTIFICATION_NONCRITICAL_EXCEPTIONS,
        suppress_close_exceptions=_CLAIMS_NOTIFICATION_NONCRITICAL_EXCEPTIONS,
    ) as db:
        if db is None:
            return {
                "outcome": "failed",
                "reason": "database_initialization_failed",
                "notification_ids": normalized_ids,
            }
        config_row = db.get_claims_monitoring_settings(str(owner_user_id)) or {}
        if config_row and not bool(config_row.get("enabled", True)):
            return {"outcome": "skipped", "reason": "settings_disabled", "notification_ids": normalized_ids}

        channels = _normalize_review_channels(config_row)
        if not any(channels.values()):
            return {"outcome": "skipped", "reason": "no_channels", "notification_ids": normalized_ids}

        rows = db.get_claim_notifications_by_ids(normalized_ids)
        if not rows:
            return {"outcome": "skipped", "reason": "notifications_missing", "notification_ids": normalized_ids}

        owner_rows = [row for row in rows if str(row.get("user_id")) == str(owner_user_id)]
        if not owner_rows:
            return {"outcome": "skipped", "reason": "notifications_owner_mismatch", "notification_ids": normalized_ids}

        requested = set(normalized_ids)
        notifications = {
            int(row["id"]): _normalize_notification_row(row)
            for row in owner_rows if row["id"] in requested and not row.get("delivered_at")
        }
        if not notifications:
            return {"outcome": "skipped", "reason": "already_delivered", "notification_ids": normalized_ids}

        destinations = []
        if channels["slack"]:
            destinations.append(("slack", config_row["slack_webhook_url"]))
        if channels["webhook"]:
            destinations.append(("webhook", config_row["webhook_url"]))
        for address in dict.fromkeys(_parse_email_recipients(config_row.get("email_recipients"))):
            destinations.append(("email", address))

        pending_ids = sorted(notifications)
        complete = set(pending_ids)
        for channel, address in destinations:
            with claim_destination(
                db, source="review", owner=str(owner_user_id), ids=pending_ids,
                channel=channel, address=address,
            ) as attempt:
                items = [notifications[i] for i in pending_ids if i in attempt.pending]
                if items:
                    if channel == "email":
                        html_body, text_body = _build_review_email_bodies(items)
                        attempt.accepted = _deliver_review_email_sync(
                            recipient=address, subject=f"Claims review notifications ({len(items)})",
                            html_body=html_body, text_body=text_body,
                        )
                    else:
                        payload = (
                            {"text": f"Claims review notifications: {len(items)} items"}
                            if channel == "slack" else
                            _build_review_digest_payload(user_id=str(owner_user_id), notifications=items)
                        )
                        attempt.accepted = _deliver_review_webhook(url=address, payload=payload, channel=channel)
            complete.intersection_update(attempt.delivered)
        marked = db.mark_claim_notifications_delivered(sorted(complete)) if complete else 0
        if len(complete) < len(pending_ids):
            return {"outcome": "failed", "reason": "delivery_failed", "notification_ids": normalized_ids}
        return {"outcome": "ok", "notification_ids": normalized_ids, "delivered": int(marked)}


def dispatch_claim_review_notifications(
    *,
    db_path: str,
    owner_user_id: str,
    notification_ids: list[int],
) -> None:
    if not notification_ids:
        return

    def _deliver() -> None:
        try:
            deliver_claim_review_notifications_now(
                db_path=db_path,
                owner_user_id=owner_user_id,
                notification_ids=notification_ids,
                initialize=True,
            )
        except _CLAIMS_NOTIFICATION_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"Claims review notification delivery failed: {exc}")

    submit_claims_notification_delivery(_deliver)
