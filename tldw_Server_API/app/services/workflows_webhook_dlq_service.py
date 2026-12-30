from __future__ import annotations

import asyncio
import contextlib
import json
import os
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlparse

import psycopg
from loguru import logger

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.DB_Manager import create_workflows_database, get_content_backend_instance
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError, RetryExhaustedError
from tldw_Server_API.app.core.http_client import RetryPolicy, afetch
from tldw_Server_API.app.core.Metrics import get_metrics_registry
from tldw_Server_API.app.core.testing import is_truthy

_WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    DatabaseError,
    EgressPolicyError,
    FileNotFoundError,
    ImportError,
    IndexError,
    json.JSONDecodeError,
    KeyError,
    LookupError,
    NetworkError,
    OSError,
    PermissionError,
    RetryExhaustedError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
    psycopg.Error,  # the pool's PoolTimeout escapes get_connection() unwrapped
    sqlite3.Error,
)


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name, "")
    if not v:
        return default
    return is_truthy(v.lower())


def _get_lists_for_tenant(tenant_id: str) -> tuple[list[str], list[str]]:
    """Return (allowlist, denylist) patterns for a tenant.

    Patterns are comma-separated; entries may be hostnames or wildcard like '*.example.com'.
    Tenant-specific envs override global lists if present:
      WORKFLOWS_WEBHOOK_ALLOWLIST_<TENANT>, WORKFLOWS_WEBHOOK_DENYLIST_<TENANT>
    """
    base_allow = os.getenv("WORKFLOWS_WEBHOOK_ALLOWLIST", "").strip()
    base_deny = os.getenv("WORKFLOWS_WEBHOOK_DENYLIST", "").strip()
    key_t = tenant_id.upper().replace("-", "_")
    t_allow = os.getenv(f"WORKFLOWS_WEBHOOK_ALLOWLIST_{key_t}", "").strip()
    t_deny = os.getenv(f"WORKFLOWS_WEBHOOK_DENYLIST_{key_t}", "").strip()
    allow_src = t_allow if t_allow else base_allow
    deny_src = t_deny if t_deny else base_deny
    allow = [s.strip() for s in allow_src.split(",") if s.strip()]
    deny = [s.strip() for s in deny_src.split(",") if s.strip()]
    return allow, deny


def _host_allowed(url: str, tenant_id: str) -> bool:
    """Apply centralized egress policy for webhook retries.

    Prefer tenant-aware webhook policy; fallback to generic URL policy with
    per-tenant allow/deny when available. This enforces scheme, port, and
    private/reserved IP restrictions consistently.
    """
    try:
        # Use centralized webhook policy if available
        from tldw_Server_API.app.core.Security import egress as _eg
        if hasattr(_eg, "is_webhook_url_allowed_for_tenant"):
            try:
                _allowed = bool(_eg.is_webhook_url_allowed_for_tenant(url, tenant_id))
                if _allowed:
                    return True
                # If not allowed, continue to fallback logic below for test-friendly match
            except _WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS as e:
                # Fall back to explicit evaluate_url_policy with derived lists
                logger.debug(f"DLQ: is_webhook_url_allowed_for_tenant failed, falling back: {e}")
        # Fallback path: derive allow/deny lists and evaluate via core policy
        allow, deny = _get_lists_for_tenant(tenant_id)
        # Normalize wildcard patterns to bare host suffixes for policy evaluation
        def _norm(pats: list[str]) -> list[str]:
            out: list[str] = []
            for s in pats:
                v = (s or "").strip().lower()
                if v.startswith("*."):
                    v = v[2:]
                if v.startswith('.'):
                    v = v[1:]
                if v:
                    out.append(v)
            return out
        allow = _norm(allow)
        deny = _norm(deny)
        if hasattr(_eg, "evaluate_url_policy"):
            try:
                res = _eg.evaluate_url_policy(url, allowlist=(allow or None), denylist=(deny or None))
                if bool(getattr(res, "allowed", False)):
                    return True
                return False
            except _WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"DLQ: evaluate_url_policy failed: {e}")
                return False
        # If policy module is missing, fail safe
        return False
    except _WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS as e:
        logger.warning(f"DLQ egress policy check failed for url={url}: {e}")
        try:
            get_metrics_registry().increment(
                "app_exception_events_total",
                labels={"component": "workflows_dlq", "event": "egress_policy_check_failed"},
            )
        except _WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS:
            logger.debug("metrics increment failed for workflows_dlq egress_policy_check_failed")
        return False


def _compute_next_backoff(attempts: int) -> int:
    base = int(os.getenv("WORKFLOWS_WEBHOOK_DLQ_BASE_SEC", "30"))
    cap = int(os.getenv("WORKFLOWS_WEBHOOK_DLQ_MAX_BACKOFF_SEC", "3600"))
    # Exponential with jitter: min(cap, base * 2^attempts) +/- 20%
    raw = min(cap, int(base * (2 ** max(0, attempts))))
    jitter_pct = 80 + secrets.randbelow(41)
    return max(1, int(raw * jitter_pct / 100))


def record_webhook_delivery_event(
    db: WorkflowsDatabase,
    *,
    tenant_id: str,
    run_id: str,
    url: str,
    status: str,
    code: int | None = None,
    reason: str | None = None,
    source: str | None = None,
    step_run_id: str | None = None,
    strict: bool = False,
) -> None:
    """Append webhook delivery evidence for a workflow run.

    The persisted payload stores the destination host, delivery status, optional
    HTTP code/reason/source fields, and never stores the full webhook URL. When
    ``strict`` is true, append failures are re-raised after logging; otherwise
    evidence remains best-effort so retry bookkeeping can continue.
    """
    parsed_url = urlparse(url)
    host = parsed_url.hostname or ""
    redacted_url = f"{parsed_url.scheme}://{parsed_url.netloc}/..." if parsed_url.netloc else "<invalid-url>"
    payload: dict[str, Any] = {"host": host, "status": status}
    if code is not None:
        payload["code"] = int(code)
    if reason:
        payload["reason"] = reason
    if source:
        payload["source"] = source
    try:
        db.append_event(tenant_id, run_id, "webhook_delivery", payload, step_run_id=step_run_id)
    except _WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(
            "Failed to append webhook_delivery evidence for run_id={} url={} status={}: {}",
            run_id,
            redacted_url,
            status,
            exc,
        )
        if strict:
            raise


def _delivery_exception_message(exc: BaseException) -> str:
    return "Webhook delivery timed out" if isinstance(exc, TimeoutError) else "Webhook delivery failed"


async def _attempt_delivery(url: str, payload: dict[str, Any], timeout: float) -> tuple[bool, str | None]:
    try:
        policy = RetryPolicy(attempts=1)
        resp = await afetch(method="POST", url=url, json=payload, timeout=timeout, retry=policy)
        try:
            if resp.status_code < 400:
                return True, None
            # Consume body text safely
            try:
                body_text = resp.text[:200]
            except _WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS:
                body_text = ""
            return False, f"status={resp.status_code}: {body_text}"
        finally:
            close = getattr(resp, "aclose", None)
            if callable(close):
                await close()
            else:
                close = getattr(resp, "close", None)
                if callable(close):
                    close()
    except _WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS as e:  # network or other error
        return False, _delivery_exception_message(e)


# Leaves room for a +14:00 session, which shows 9999-12-31T23:59:59+00 as year 10000.
# Exhaustion is decided by `attempts`, not this value.
# ponytail: a row exhausted with the old sentinel (`9999-12-31T23:59:59+00:00`, before this change) on such a
# server stays unreadable until moved to this value by hand (ADR 104 Known limits).
_EXHAUSTED_AT = "9999-12-30T00:00:00+00:00"


async def _retry_webhook(
    db: WorkflowsDatabase, row: dict[str, Any], *, interval: int, timeout: float, max_attempts: int,
) -> None:
    dlq_id = int(row["id"])
    attempts = int(row["attempts"])
    tenant_id, run_id, url = row["tenant_id"], row["run_id"], row["url"]
    run = db.get_run(run_id)  # an error goes to the loop, which waits one interval: no claim, no delivery
    blocked = run is not None and await blocked_owners.owner_blocked_async(run.user_id)
    exhausted = attempts >= max_attempts
    token = db.claim_webhook_dlq(
        dlq_id=dlq_id, attempts=attempts, timeout=timeout, spend_attempt=not (blocked or exhausted),
    )
    if token is None:
        return

    if blocked:
        # A locked or deactivated owner waits without spending an attempt.
        db.update_webhook_dlq_failure(
            dlq_id=dlq_id, last_error=row["last_error"] or "", attempts=attempts, lease_token=token,
            next_attempt_at_iso=(datetime.now(timezone.utc) + timedelta(seconds=interval)).isoformat(),
        )
        return

    status = "failed"
    error = None
    if exhausted:
        # A process can die after consuming its last attempt and before recording the outcome.
        error = "max_attempts_exceeded"
    else:
        attempts += 1
        if not _host_allowed(url, tenant_id):
            status, error = "blocked", "denied_by_policy"
        else:
            try:
                body = json.loads(row.get("body_json") or "{}")
            except (ValueError, TypeError) as exc:
                logger.debug("DLQ invalid body_json for id={}: {}", dlq_id, exc)
                with contextlib.suppress(*_WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS):
                    get_metrics_registry().increment(
                        "app_warning_events_total", labels={"component": "workflows_dlq", "event": "bad_body_json"},
                    )
                body = {}
            try:
                ok, error = await asyncio.wait_for(_attempt_delivery(url, body, timeout), timeout=timeout)
            except _WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS as exc:
                ok, error = False, _delivery_exception_message(exc)
            if ok:
                status = "delivered"

    if status == "delivered":
        recorded = db.delete_webhook_dlq(dlq_id=dlq_id, lease_token=token)
    else:
        if attempts >= max_attempts:
            next_at = _EXHAUSTED_AT
            last_error = f"max_attempts_exceeded:{max_attempts}"
            if error and not exhausted:
                last_error += f": {error}"
        else:
            next_at = (datetime.now(timezone.utc) + timedelta(seconds=_compute_next_backoff(attempts))).isoformat()
            last_error = error or "unknown_error"
        recorded = db.update_webhook_dlq_failure(
            dlq_id=dlq_id, attempts=attempts, last_error=last_error, next_attempt_at_iso=next_at, lease_token=token,
        )
    if recorded:
        record_webhook_delivery_event(
            db, tenant_id=tenant_id, run_id=run_id, url=url, status=status, reason=error, source="dlq_worker",
        )


async def run_workflows_webhook_dlq_worker(stop_event: asyncio.Event) -> None:
    """Background loop that retries webhook deliveries from the workflow_webhook_dlq table.

    Behavior is controlled via env:
      WORKFLOWS_WEBHOOK_DLQ_ENABLED: enable the worker (checked by caller)
      WORKFLOWS_WEBHOOK_DLQ_INTERVAL_SEC: polling interval when idle (default 15)
      WORKFLOWS_WEBHOOK_DLQ_BATCH: number of items to fetch per cycle (default 25)
      WORKFLOWS_WEBHOOK_DLQ_TIMEOUT_SEC: http timeout per request (default 10)
      WORKFLOWS_WEBHOOK_DLQ_MAX_ATTEMPTS: max retry attempts before giving up (default 8)
      WORKFLOWS_WEBHOOK_ALLOWLIST(_<TENANT>): comma-separated hostnames (supports '*.domain')
      WORKFLOWS_WEBHOOK_DENYLIST(_<TENANT>): comma-separated hostnames
    """
    backend = get_content_backend_instance()
    db: WorkflowsDatabase = create_workflows_database(backend=backend)

    interval = int(os.getenv("WORKFLOWS_WEBHOOK_DLQ_INTERVAL_SEC", "15"))
    batch = max(0, int(os.getenv("WORKFLOWS_WEBHOOK_DLQ_BATCH", "25")))
    timeout_sec = float(os.getenv("WORKFLOWS_WEBHOOK_DLQ_TIMEOUT_SEC", "10"))
    max_attempts = int(os.getenv("WORKFLOWS_WEBHOOK_DLQ_MAX_ATTEMPTS", "8"))

    logger.info(
        f"Starting Workflows webhook DLQ worker (interval={interval}s, batch={batch}, timeout={timeout_sec}s, max_attempts={max_attempts})"
    )

    while not stop_event.is_set():
        try:
            rows = db.list_webhook_dlq_due(limit=batch)
        except _WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"DLQ fetch failed: {e}")
            try:
                get_metrics_registry().increment(
                    "app_exception_events_total",
                    labels={"component": "workflows_dlq", "event": "fetch_failed"},
                )
            except _WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS:
                logger.debug("metrics increment failed for workflows_dlq fetch_failed")
            rows = []

        if not rows:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
            continue

        storage_error = False
        for row in rows:
            if stop_event.is_set():
                break
            try:
                await _retry_webhook(db, row, interval=interval, timeout=timeout_sec, max_attempts=max_attempts)
            except _WORKFLOWS_DLQ_NONCRITICAL_EXCEPTIONS as exc:
                logger.warning("DLQ retry failed for id={}: {}", row["id"], exc)
                storage_error = True
        if storage_error:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=interval)

    logger.info("Workflows webhook DLQ worker stopped")
