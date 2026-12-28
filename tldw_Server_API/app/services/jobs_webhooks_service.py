"""Deliver signed Jobs outbox events in order and persist each confirmed handoff."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import hmac
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError, RetryExhaustedError
from tldw_Server_API.app.core.http_client import RetryPolicy, afetch
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Metrics import get_metrics_registry
from tldw_Server_API.app.core.testing import env_flag_enabled, is_test_mode
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc

_EVENT_TYPES = ("job.completed", "job.failed")
_MAX_ATTEMPTS = 4
_MAX_BACKOFF_SECONDS = 30.0


def _record_failure(event: str, *, metric: str = "app_warning_events_total") -> None:
    """Keep a metrics failure from obscuring the delivery outcome."""
    try:
        get_metrics_registry().increment(metric, labels={"component": "jobs_webhooks", "event": event})
    except (AssertionError, AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Jobs webhook metric {} failed ({})", event, type(exc).__name__)


def _cursor_path() -> Path:
    """Resolve the existing integer cursor or its project-local default."""
    if configured := os.environ.get("JOBS_WEBHOOKS_CURSOR_PATH"):
        return Path(configured)
    from tldw_Server_API.app.core.Utils.Utils import get_project_root

    return Path(get_project_root()) / "Databases" / "jobs_webhooks_cursor.txt"


def _load_cursor(path: Path) -> int:
    """Honor an explicit start ID and the existing test-mode cursor isolation."""
    try:
        override = int(os.environ.get("JOBS_WEBHOOKS_AFTER_ID") or "0")
    except ValueError:
        logger.warning("Jobs webhooks ignored an invalid JOBS_WEBHOOKS_AFTER_ID")
        override = 0
    if override:
        return max(0, override)
    if is_test_mode() and not os.environ.get("JOBS_WEBHOOKS_CURSOR_PATH"):
        return 0
    try:
        return max(0, int(path.read_text(encoding="utf-8").strip() or "0"))
    except FileNotFoundError:
        return 0
    except (OSError, ValueError) as exc:
        _record_failure("read_cursor_failed")
        logger.warning("Jobs webhook cursor read failed ({}), replaying from the start", type(exc).__name__)
        return 0


def _write_cursor(path: Path, event_id: int) -> None:
    """Publish a complete, fsynced cursor in the same directory as the previous one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{path.name}.", dir=path.parent, delete=False
    )
    try:
        with temporary:
            temporary.write(str(event_id))
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary.name, path)
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            except OSError as exc:
                if exc.errno not in {errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP}:
                    raise
            finally:
                os.close(directory)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


async def _checkpoint(path: Path, event_id: int) -> None:
    """Drain an in-flight replacement before cancellation can hand the cursor to a new worker."""
    task = asyncio.create_task(asyncio.to_thread(_write_cursor, path, event_id))
    cancellation = None
    try:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                cancellation = exc
        task.result()
    except OSError as exc:
        _record_failure("persist_cursor_failed")
        logger.error("Jobs webhook checkpoint failed for event {} ({})", event_id, type(exc).__name__)
        raise
    finally:
        if cancellation is not None:
            raise cancellation


def _read_batch(manager: JobManager, after_id: int) -> list[dict[str, Any]]:
    """Read and detach the next batch with administrator scope confined to the database call."""
    with manager.scoped_rls_context(is_admin=True, domain_allowlist=None, owner_user_id=None):
        return manager.list_job_events_after(after_id=after_id, limit=200, event_types=_EVENT_TYPES)


def _event_body(row: dict[str, Any]) -> bytes:
    """Serialize only the public event envelope, consistently for TEXT and JSONB storage."""
    attrs = row["attrs_json"]
    if isinstance(attrs, str):
        try:
            attrs = json.loads(attrs)
        except ValueError:
            attrs = {}
    timestamp = parse_iso_utc(row["created_at"])
    body = {
        "event": row["event_type"],
        "attrs": attrs if attrs is not None else {},
        "job": {"id": row["job_id"], "domain": row["domain"], "queue": row["queue"], "job_type": row["job_type"]},
        "created_at": timestamp.isoformat() if timestamp else str(row["created_at"]),
    }
    return json.dumps(body, sort_keys=True).encode("utf-8")


async def _close_response(response: Any) -> None:
    if callable(close := getattr(response, "aclose", None)):
        await close()
    elif callable(close := getattr(response, "close", None)):
        close()


async def _wait(stop: asyncio.Event, seconds: float) -> None:
    """Allow a shutdown signal to interrupt an idle poll or backoff."""
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
    except TimeoutError:
        pass


async def _handoff(
    row: dict[str, Any], *, url: str, secret: bytes, timeout: float, interval: float, stop: asyncio.Event
) -> bool:
    """Deliver this event or stop with the last confirmed cursor intact."""
    event_id = row["id"]
    body = _event_body(row)
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        if stop.is_set():
            return False
        stamp = str(int(time.time()))
        signature = hmac.new(secret, stamp.encode() + b"." + body, hashlib.sha256).hexdigest()
        headers = {
            "X-Jobs-Event": row["event_type"],
            "X-Jobs-Event-Id": str(event_id),
            "X-Jobs-Timestamp": stamp,
            "X-Jobs-Signature": f"v1={signature}",
            "Content-Type": "application/json",
        }
        status: int | None
        try:
            response = await afetch(
                method="POST",
                url=url,
                headers=headers,
                data=body,
                timeout=timeout,
                allow_redirects=False,
                retry=RetryPolicy(attempts=1),
            )
            try:
                status = int(response.status_code)
            finally:
                await _close_response(response)
            if 200 <= status < 300:
                return True
            _record_failure("delivery_failed")
            reason = f"HTTP {status}"
        except EgressPolicyError:
            _record_failure("egress_policy_denied")
            message = f"Jobs webhook blocked at event {event_id} by the egress policy"
            logger.error(message)
            raise RuntimeError(message) from None
        except (NetworkError, RetryExhaustedError, OSError) as exc:
            _record_failure("send_error", metric="app_exception_events_total")
            status = getattr(exc, "status_code", None)
            reason = f"HTTP {status}" if status else type(exc).__name__
        if stop.is_set():
            return False
        transient = status is None or status in (408, 425, 429) or 500 <= status < 600
        if not transient or attempt == _MAX_ATTEMPTS:
            message = f"Jobs webhook blocked at event {event_id} after {attempt} attempt(s) ({reason})"
            logger.error(message)
            raise RuntimeError(message)
        delay = min(_MAX_BACKOFF_SECONDS, interval * 2 ** (attempt - 1))
        logger.warning("Jobs webhook event {} failed ({}), retrying in {}s", event_id, reason, delay)
        await _wait(stop, delay)
    return False


async def run_jobs_webhooks_worker(stop_event: asyncio.Event | None = None) -> None:
    """Send signed job.completed and job.failed events and resume after the last confirmed ID."""
    url = os.getenv("JOBS_WEBHOOKS_URL")
    if not (env_flag_enabled("JOBS_WEBHOOKS_ENABLED") and url):
        logger.info("Jobs webhooks worker disabled")
        return
    if not env_flag_enabled("JOBS_EVENTS_OUTBOX"):
        logger.warning("Jobs webhooks require JOBS_EVENTS_OUTBOX=true; refusing to start")
        return
    secrets = [key.strip().encode() for key in os.getenv("JOBS_WEBHOOKS_SECRET_KEYS", "").split(",") if key.strip()]
    if not secrets:
        logger.warning("Jobs webhooks enabled but no secrets configured; refusing to start")
        return
    from tldw_Server_API.app.core.Security.egress import evaluate_url_policy

    try:
        policy = await asyncio.to_thread(evaluate_url_policy, url)
    except (EgressPolicyError, OSError, RuntimeError, ValueError) as exc:
        _record_failure("egress_policy_check_failed", metric="app_exception_events_total")
        logger.warning("Jobs webhooks egress policy check failed ({}), refusing to start", type(exc).__name__)
        return
    if not policy.allowed:
        _record_failure("egress_policy_denied")
        logger.warning("Jobs webhooks disabled: URL not allowed by egress policy ({})", policy.reason)
        return

    stop = stop_event if stop_event is not None else asyncio.Event()
    interval = max(0.01, float(os.getenv("JOBS_WEBHOOKS_INTERVAL_SEC") or "1"))
    timeout = float(os.getenv("JOBS_WEBHOOKS_TIMEOUT_SEC") or "5")
    cursor = _cursor_path()
    after_id = await asyncio.to_thread(_load_cursor, cursor)
    with JobManager.scoped_rls_context(is_admin=True, domain_allowlist=None, owner_user_id=None):
        manager = await asyncio.to_thread(JobManager)
    logger.info("Starting Jobs webhooks worker")
    while not stop.is_set():
        rows = await asyncio.to_thread(_read_batch, manager, after_id)
        if not rows:
            await _wait(stop, interval)
            continue
        for row in rows:
            if not await _handoff(row, url=url, secret=secrets[0], timeout=timeout, interval=interval, stop=stop):
                return
            event_id = int(row["id"])
            await _checkpoint(cursor, event_id)
            after_id = event_id
