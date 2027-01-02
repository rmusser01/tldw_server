from __future__ import annotations

"""
Notification delivery for Topic Monitoring.

Goals:
- Provide a local-first notification hook for high-severity alerts.
- Log to a bounded JSONL sink and optionally deliver webhook/email notifications.

Configuration (env or config dict under 'monitoring.notifications'):
- MONITORING_NOTIFY_ENABLED: 'true'|'false' (default: false)
- MONITORING_NOTIFY_MIN_SEVERITY: 'info'|'warning'|'critical' (default: 'critical')
- MONITORING_NOTIFY_FILE: path for JSONL sink (default: 'Databases/monitoring_notifications.log')
- MONITORING_NOTIFY_ALLOWED_DIRS: additional absolute directories allowed for file sinks
- MONITORING_NOTIFY_WEBHOOK_URL: optional webhook URL for async delivery
- MONITORING_NOTIFY_EMAIL_TO: comma-separated emails for async SMTP delivery
- MONITORING_NOTIFY_MAX_WORKERS: concurrent webhook/email deliveries (default: 1, max: 32)
- MONITORING_NOTIFY_MAX_QUEUE: maximum pending webhook/email deliveries (default: 1000)
- MONITORING_NOTIFY_MAX_DIGEST_ITEMS_PER_RECIPIENT: per-recipient digest cap (default: 1000)
- MONITORING_NOTIFY_DIGEST_MODE: 'immediate'|'hourly'|'daily' (default: 'immediate').
  'hourly'/'daily' store generic/guardian notifications in the monitoring DB
  for per-recipient delivery by the application lifecycle worker.

The JSONL file is restricted to trusted notification directories so the recent
notifications endpoint cannot be pointed at arbitrary host files.
"""

import contextlib
import hashlib
import json
import os
import queue
import smtplib
import sqlite3
import ssl
import stat
import tempfile
import threading
from datetime import datetime, timezone
from email.mime.text import MIMEText
from pathlib import Path
from time import monotonic
from typing import Any

from loguru import logger
from tenacity import RetryError, retry, stop_after_attempt, wait_exponential

from tldw_Server_API.app.core.config import load_and_log_configs
from tldw_Server_API.app.core.DB_Management.TopicMonitoring_DB import TopicAlert, TopicMonitoringDB
from tldw_Server_API.app.core.testing import is_explicit_pytest_runtime, is_test_mode, is_truthy
from tldw_Server_API.app.core.Utils.coercion import parse_bool

_SEVERITY_ORDER = {"info": 0, "warning": 1, "critical": 2}
_REDACTED_VALUE = "[REDACTED]"
_SENSITIVE_NOTIFICATION_KEY_PARTS = (
    "api_key",
    "apikey",
    "authorization",
    "access_token",
    "refresh_token",
    "password",
    "passwd",
    "secret",
    "token",
    "credential",
    "private_key",
    "webhook_url",
)
_SENSITIVE_NOTIFICATION_TEXT_MARKERS = (
    "api_key=",
    "apikey=",
    "x-api-key=",
    "access_token=",
    "refresh_token=",
    "authorization=",
    "password=",
    "passwd=",
    "secret=",
    "token=",
    "api_key:",
    "apikey:",
    "x-api-key:",
    "authorization:",
    "password:",
    "passwd:",
    "secret:",
    "token:",
    "bearer ",
)
_SENSITIVE_NOTIFICATION_TEXT_END = set("\r\n&;,\"'<>")


def _sensitive_notification_secret_end(value: str, secret_start: int) -> int:
    """Find the end of one inline secret while keeping surrounding prose intact."""
    secret_end = secret_start
    while secret_end < len(value):
        char = value[secret_end]
        if char in _SENSITIVE_NOTIFICATION_TEXT_END:
            break
        if char in " \t":
            if value[secret_start:secret_end].casefold() == "bearer":
                secret_end += 1
                while secret_end < len(value) and value[secret_end] in " \t":
                    secret_end += 1
                continue
            break
        secret_end += 1
    return secret_end


def _safe_exception_label(exc: BaseException) -> str:
    """Return only the exception class name for public notification logs."""
    return exc.__class__.__name__


def _is_sensitive_notification_key(key: Any) -> bool:
    """Return True when a payload key name commonly carries credentials."""
    normalized = str(key).strip().replace("-", "_").lower()
    return any(part in normalized for part in _SENSITIVE_NOTIFICATION_KEY_PARTS)


def _redact_notification_text(value: str) -> str:
    """Redact inline credential-looking text while preserving surrounding content."""
    lower = value.lower()
    cursor = 0
    pieces: list[str] = []

    while cursor < len(value):
        next_marker_start = -1
        next_marker = ""
        for marker in _SENSITIVE_NOTIFICATION_TEXT_MARKERS:
            marker_start = lower.find(marker, cursor)
            if marker_start == -1:
                continue
            if next_marker_start == -1 or marker_start < next_marker_start:
                next_marker_start = marker_start
                next_marker = marker
        if next_marker_start == -1:
            pieces.append(value[cursor:])
            break

        marker_end = next_marker_start + len(next_marker)
        secret_start = marker_end
        while secret_start < len(value) and value[secret_start] in " \t":
            secret_start += 1
        secret_end = _sensitive_notification_secret_end(value, secret_start)

        pieces.append(value[cursor:secret_start])
        pieces.append(_REDACTED_VALUE)
        cursor = secret_end

    return "".join(pieces)


_WATCHLIST_FIELDS = frozenset(
    {
        "type",
        "ts",
        "user_id",
        "watchlist_id",
        "rule_id",
        "item_id",
        "run_id",
        "job_id",
        "source_id",
        "severity",
        "rule_kind",
        "route_tags",
    }
)


def notification_file_opener(path: str, flags: int) -> int:
    """Open a private regular file or the explicit system discard device."""
    if Path(path).resolve(strict=False) != Path(path).absolute():
        raise OSError("Notification file must not be a symbolic link")
    fd = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0), 0o600)
    try:
        if path != os.devnull and not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("Notification file must be a regular file")
    except OSError:
        os.close(fd)
        raise
    return fd


def sanitize_notification_payload(value: Any) -> Any:
    """Recursively sanitize notification payloads before storage or delivery."""
    if isinstance(value, dict):
        # Historical records, including nested digests, can predate the
        # metadata-only Watchlists producer. Keep evidence in the owner inbox.
        if value.get("type") == "watchlist_content_alert":
            value = {k: v for k, v in value.items() if k in _WATCHLIST_FIELDS}
        sanitized: dict[Any, Any] = {}
        for key, item in value.items():
            if _is_sensitive_notification_key(key):
                sanitized[key] = _REDACTED_VALUE
            else:
                sanitized[key] = sanitize_notification_payload(item)
        return sanitized
    if isinstance(value, (list, tuple, set)):
        return [sanitize_notification_payload(item) for item in value]
    if isinstance(value, str):
        return _redact_notification_text(value)
    return value


def _find_project_root(start: Path) -> Path | None:
    """Best-effort search for the repository root starting from a file/dir path."""
    start_dir = start if start.is_dir() else start.parent
    for candidate in (start_dir, *start_dir.parents):
        if (candidate / ".git").exists():
            return candidate
        if (candidate / "pyproject.toml").is_file() and (candidate / "tldw_Server_API").is_dir():
            return candidate
        if (candidate / "AGENTS.md").is_file() and (candidate / "tldw_Server_API").is_dir():
            return candidate
        if candidate.name != "tldw_Server_API" and (candidate / "tldw_Server_API").is_dir():
            return candidate
    return None


def digest_time() -> float:
    """Common UTC clock for scheduling, claiming and retrying digests."""
    return datetime.now(timezone.utc).timestamp()


class NotificationService:
    def __init__(self) -> None:
        cfg = load_and_log_configs() or {}
        ncfg = (cfg.get("monitoring") or {}).get("notifications") if isinstance(cfg, dict) else None
        self.enabled = is_truthy(os.getenv("MONITORING_NOTIFY_ENABLED", str((ncfg or {}).get("enabled", False))))
        self.min_severity = str(os.getenv("MONITORING_NOTIFY_MIN_SEVERITY", (ncfg or {}).get("min_severity", "critical"))).strip().lower()
        raw_file = os.getenv("MONITORING_NOTIFY_FILE", (ncfg or {}).get("file", "Databases/monitoring_notifications.log"))
        try:
            self.file_path = self._resolve_file_path(raw_file)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning("Invalid MONITORING_NOTIFY_FILE; using default ({})", _safe_exception_label(exc))
            self.file_path = str(self._default_file_path())
        self.webhook_url = os.getenv("MONITORING_NOTIFY_WEBHOOK_URL", (ncfg or {}).get("webhook_url", ""))
        self.email_to = os.getenv("MONITORING_NOTIFY_EMAIL_TO", (ncfg or {}).get("email_to", ""))
        # SMTP configuration (optional)
        self.smtp_host = os.getenv("MONITORING_NOTIFY_SMTP_HOST", (ncfg or {}).get("smtp_host", ""))
        raw_smtp_port = os.getenv("MONITORING_NOTIFY_SMTP_PORT", (ncfg or {}).get("smtp_port", "587"))
        self.smtp_port = self._coerce_int(raw_smtp_port, 587, "MONITORING_NOTIFY_SMTP_PORT")
        raw_starttls: Any = os.getenv("MONITORING_NOTIFY_SMTP_STARTTLS")
        if raw_starttls is None or (isinstance(raw_starttls, str) and not raw_starttls.strip()):
            cfg_starttls = (ncfg or {}).get("smtp_starttls")
            if isinstance(cfg_starttls, str) and not cfg_starttls.strip():
                raw_starttls = None
            else:
                raw_starttls = cfg_starttls
        self.smtp_starttls = parse_bool(
            raw_starttls,
            default=True,
            key="MONITORING_NOTIFY_SMTP_STARTTLS",
        )
        self.smtp_user = os.getenv("MONITORING_NOTIFY_SMTP_USER", (ncfg or {}).get("smtp_user", ""))
        self.smtp_password = os.getenv("MONITORING_NOTIFY_SMTP_PASSWORD", (ncfg or {}).get("smtp_password", ""))
        self.email_from = os.getenv("MONITORING_NOTIFY_EMAIL_FROM", (ncfg or {}).get("email_from", self.smtp_user or ""))
        workers = self._coerce_int(
            os.getenv("MONITORING_NOTIFY_MAX_WORKERS", (ncfg or {}).get("max_workers", 1)),
            1,
            "MONITORING_NOTIFY_MAX_WORKERS",
        )
        self.max_delivery_workers = min(32, max(1, workers))
        self.max_delivery_queue_size = max(
            1,
            self._coerce_int(
                os.getenv(
                    "MONITORING_NOTIFY_MAX_QUEUE",
                    (ncfg or {}).get("max_queue_size", 1000),
                ),
                1000,
                "MONITORING_NOTIFY_MAX_QUEUE",
            ),
        )
        self.max_digest_items_per_recipient = max(
            1,
            self._coerce_int(
                os.getenv(
                    "MONITORING_NOTIFY_MAX_DIGEST_ITEMS_PER_RECIPIENT",
                    (ncfg or {}).get("max_digest_items_per_recipient", 1000),
                ),
                1000,
                "MONITORING_NOTIFY_MAX_DIGEST_ITEMS_PER_RECIPIENT",
            ),
        )
        self.digest_mode = os.getenv(
            "MONITORING_NOTIFY_DIGEST_MODE",
            (ncfg or {}).get("digest_mode", "immediate"),
        ).strip().lower()
        self._lock = threading.RLock()
        self._delivery_generation = 0
        self._digest_db: TopicMonitoringDB | None = None
        self._delivery_queue: queue.Queue[tuple[str, Any, int]] = queue.Queue(maxsize=self.max_delivery_queue_size)
        self._delivery_ready = threading.Condition()
        self._delivery_workers: list[threading.Thread] = []
        self._drain_deadline: float | None = None
        self.dropped_deliveries = 0
        with contextlib.suppress(OSError):
            Path(self.file_path).parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _coerce_int(value: Any, default: int, label: str = "integer") -> int:
        if value is None or value == "":
            return default
        try:
            return int(value)
        except (TypeError, ValueError):
            logger.warning("Invalid {}={!r}; using {}", label, value, default)
            return default

    @staticmethod
    def _project_root() -> Path:
        try:
            from tldw_Server_API.app.core.Utils.Utils import get_project_root as _gpr
            return Path(_gpr()).resolve()
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
            root = _find_project_root(Path(__file__).resolve())
            if root is None:
                root = Path(__file__).resolve().parent
            return root.resolve()

    @classmethod
    def _default_file_path(cls) -> Path:
        return (cls._project_root() / "Databases" / "monitoring_notifications.log").resolve(strict=False)

    @staticmethod
    def _parse_allowed_dirs(raw_dirs: str | None) -> list[Path]:
        if not raw_dirs:
            return []
        parts: list[str] = []
        for chunk in str(raw_dirs).split(os.pathsep):
            parts.extend(piece.strip() for piece in chunk.split(","))
        allowed: list[Path] = []
        for part in parts:
            if not part:
                continue
            with contextlib.suppress(OSError, RuntimeError, TypeError, ValueError):
                candidate = Path(part).expanduser().resolve(strict=False)
                if candidate.is_absolute():
                    allowed.append(candidate)
        return allowed

    @classmethod
    def _allowed_file_roots(cls) -> list[Path]:
        root = cls._project_root()
        allowed = [
            (root / "Databases").resolve(strict=False),
            (root / "logs").resolve(strict=False),
        ]
        allowed.extend(cls._parse_allowed_dirs(os.getenv("MONITORING_NOTIFY_ALLOWED_DIRS")))
        if is_test_mode() or is_explicit_pytest_runtime():
            with contextlib.suppress(OSError, RuntimeError, TypeError, ValueError):
                allowed.append(Path(tempfile.gettempdir()).resolve(strict=False))
        return allowed

    @staticmethod
    def _path_is_within(path: Path, root: Path) -> bool:
        with contextlib.suppress(ValueError):
            path.relative_to(root)
            return True
        return False

    @classmethod
    def _resolve_file_path(cls, raw_file: str) -> str:
        if raw_file is None or not str(raw_file).strip():
            raise ValueError("Notification file path must be non-empty")
        try:
            fp = Path(str(raw_file))
            if not fp.is_absolute():
                fp = cls._project_root() / fp
            resolved = fp.expanduser().resolve(strict=False)
        except (OSError, RuntimeError, TypeError, ValueError):
            raise
        if not any(cls._path_is_within(resolved, root) for root in cls._allowed_file_roots()):
            raise ValueError("Notification file path is outside allowed directories")
        return str(resolved)

    def is_file_path_allowed(self, raw_file: str) -> bool:
        try:
            self._resolve_file_path(raw_file)
            return True
        except (OSError, RuntimeError, TypeError, ValueError):
            return False

    @staticmethod
    def _parse_email_recipients(raw: str | None) -> list[str]:
        if not raw:
            return []
        if isinstance(raw, (list, tuple, set)):
            return [str(addr).strip() for addr in raw if addr and str(addr).strip()]
        parts = str(raw).replace(";", ",").split(",")
        return [part.strip() for part in parts if part.strip()]

    def get_notification_file_path(self) -> str | None:
        """Return the path to the notification JSONL file."""
        return self.file_path or None

    def get_settings(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "min_severity": self.min_severity,
            "file": self.file_path,
            "webhook_url": self.webhook_url,
            "email_to": self.email_to,
            "smtp_host": self.smtp_host,
            "smtp_port": self.smtp_port,
            "smtp_starttls": self.smtp_starttls,
            "smtp_user": self.smtp_user,
            "email_from": self.email_from,
        }

    def update_settings(
        self,
        *,
        enabled: bool | None = None,
        min_severity: str | None = None,
        file: str | None = None,
        webhook_url: str | None = None,
        email_to: str | None = None,
        smtp_host: str | None = None,
        smtp_port: int | None = None,
        smtp_starttls: bool | None = None,
        smtp_user: str | None = None,
        smtp_password: str | None = None,
        email_from: str | None = None,
    ) -> dict[str, Any]:
        """Change runtime destinations atomically with respect to queued work."""
        with self._lock:
            previous = (self.enabled, self.file_path, self.webhook_url)
            if enabled is not None:
                self.enabled = bool(enabled)
            if min_severity is not None:
                self.min_severity = str(min_severity).lower()
            if file is not None:
                try:
                    resolved = self._resolve_file_path(file)
                    Path(resolved).parent.mkdir(parents=True, exist_ok=True)
                    self.file_path = resolved
                except (OSError, RuntimeError, TypeError, ValueError) as e:
                    logger.warning("Failed to update MONITORING_NOTIFY_FILE ({})", _safe_exception_label(e))
            if webhook_url is not None:
                self.webhook_url = webhook_url
            if email_to is not None:
                self.email_to = email_to
            if smtp_host is not None:
                self.smtp_host = smtp_host
            if smtp_port is not None:
                self.smtp_port = self._coerce_int(smtp_port, self.smtp_port)
            if smtp_starttls is not None:
                self.smtp_starttls = bool(smtp_starttls)
            if smtp_user is not None:
                self.smtp_user = smtp_user
            if smtp_password is not None:
                self.smtp_password = smtp_password
            if email_from is not None:
                self.email_from = email_from
            if previous != (self.enabled, self.file_path, self.webhook_url):
                # Never deliver one destination's backlog to its replacement. Queued sends are
                # cancelled here. Stored digests stay bound to their own destination.
                self._delivery_generation += 1
            return self.get_settings()

    def _meets_threshold(self, severity: str | None) -> bool:
        if not self.enabled:
            return False
        sev = (severity or "info").lower()
        try:
            return _SEVERITY_ORDER.get(sev, 0) >= _SEVERITY_ORDER.get(self.min_severity, 2)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return False

    def notify(self, alert: TopicAlert) -> str:
        """Record a topic alert locally and offer each configured channel independently."""
        if not self._meets_threshold(alert.rule_severity):
            return "skipped"
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "type": "topic_alert",
            "user_id": alert.user_id,
            "scope_type": alert.scope_type,
            "scope_id": alert.scope_id,
            "source": alert.source,
            "watchlist_id": alert.watchlist_id,
            "rule_id": alert.rule_id,
            "rule_category": alert.rule_category,
            "rule_severity": alert.rule_severity,
            "pattern": alert.pattern,
            "source_id": alert.source_id,
            "chunk_id": alert.chunk_id,
            "chunk_seq": alert.chunk_seq,
            "snippet": alert.text_snippet,
            "metadata": alert.metadata or {},
            "route_tags": {"scope_type": alert.scope_type, "scope_id": alert.scope_id},
        }
        safe_payload = sanitize_notification_payload(payload)
        # Always append to JSONL file (local-first scaffold)
        file_written = True
        try:
            with self._lock, open(self.file_path, "a", encoding="utf-8", opener=notification_file_opener) as f:
                f.write(json.dumps(safe_payload, ensure_ascii=False) + "\n")
        except (OSError, RuntimeError, TypeError, ValueError) as e:
            file_written = False
            logger.warning("Notification file sink failed ({})", _safe_exception_label(e))
        # Best-effort asynchronous sends through a bounded worker queue.
        if self.webhook_url:
            self._enqueue_delivery("webhook", safe_payload)
        try:
            # Email optional and only if SMTP configured and recipients provided
            recipients = self._parse_email_recipients(self.email_to)
            if recipients and self.smtp_host and self.email_from:
                self._enqueue_delivery("email", alert)
        except (OSError, RuntimeError) as e:
            logger.debug("Email delivery enqueue failed ({})", _safe_exception_label(e))
        return "logged" if file_written else "failed"

    def _enqueue_delivery(self, kind: str, item: Any) -> bool:
        """Admit work without waiting for a sink or for space in the queue."""
        try:
            with self._delivery_ready:
                if self._drain_deadline is not None:
                    return False
                if len(self._delivery_workers) < self.max_delivery_workers:
                    worker = threading.Thread(target=self._delivery_worker, daemon=True)
                    worker.start()
                    self._delivery_workers.append(worker)
                try:
                    self._delivery_queue.put_nowait((kind, item, self._delivery_generation))
                except queue.Full:
                    self.dropped_deliveries += 1
                    dropped = self.dropped_deliveries
                else:
                    self._delivery_ready.notify()
                    return True
            # Sample warnings so logging itself does not amplify an alert burst.
            if dropped == 1 or dropped % 100 == 0:
                logger.warning(
                    "Notification delivery queue full, dropped {} delivery ({} drops total)",
                    kind,
                    dropped,
                )
        except (OSError, RuntimeError, TypeError, ValueError) as e:
            logger.debug("{} delivery enqueue failed ({})", kind.capitalize(), _safe_exception_label(e))
        return False

    def shutdown(self, timeout: float = 5.0) -> bool:
        """Close admission, drain up to one shared deadline and cancel pending sends.

        Running SMTP and HTTP calls finish under their existing transport timeouts.
        Return True only when every delivery worker has exited.
        """
        deadline = monotonic() + max(0.0, timeout)
        with self._delivery_ready:
            if self._drain_deadline is None or deadline < self._drain_deadline:
                self._drain_deadline = deadline
            self._delivery_ready.notify_all()
        for worker in self._delivery_workers:
            worker.join(max(0.0, deadline - monotonic()))
        with self._delivery_ready:
            cancelled = self._delivery_queue.qsize()
            for _ in range(cancelled):
                self._delivery_queue.get_nowait()
                self._delivery_queue.task_done()
            active = sum(worker.is_alive() for worker in self._delivery_workers)
        if cancelled or active:
            logger.warning(
                "Notification shutdown cancelled {} pending deliveries, {} workers still active",
                cancelled,
                active,
            )
        return active == 0

    def _delivery_worker(self) -> None:
        """Drain accepted sends, waking on shutdown even if the queue is empty."""
        while True:
            with self._delivery_ready:
                while self._delivery_queue.empty() and self._drain_deadline is None:
                    self._delivery_ready.wait()
                if self._delivery_queue.empty() or (
                    self._drain_deadline is not None and monotonic() >= self._drain_deadline
                ):
                    return
                kind, item, generation = self._delivery_queue.get_nowait()
            try:
                if kind == "webhook":
                    self._send_webhook_safe(item, generation)
                elif kind == "email":
                    self._send_email_safe(item)
                else:
                    logger.debug("Unknown notification delivery kind {}", kind)
            except Exception as exc:  # defensive: safe senders should not raise
                logger.info("Notification delivery failed ({})", _safe_exception_label(exc))
            finally:
                self._delivery_queue.task_done()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=False)
    def _send_webhook(self, payload: dict[str, Any], generation: int | None = None) -> None:
        from tldw_Server_API.app.core.http_client import create_client, fetch

        # Check every retry, then release the lock before network I/O.
        with self._lock:
            if generation is not None and (not self.enabled or generation != self._delivery_generation):
                return
            destination = self.webhook_url
        if not destination:
            return
        with create_client(timeout=5.0) as client:
            headers = {"Content-Type": "application/json"}
            fetch(
                method="POST",
                url=destination,
                client=client,
                headers=headers,
                json=payload,
                timeout=5.0,
                sensitive_observability=True,
            )

    def _send_webhook_safe(self, payload: dict[str, Any], generation: int | None = None) -> None:
        try:
            self._send_webhook(payload, generation)
        except RetryError as e:
            logger.info("Webhook notify failed ({})", _safe_exception_label(e))
        except (OSError, RuntimeError, TypeError, ValueError) as e:
            logger.info("Webhook notify failed ({})", _safe_exception_label(e))

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
    def _send_email(self, alert: TopicAlert) -> None:
        recipients = self._parse_email_recipients(self.email_to)
        if not (self.smtp_host and self.email_from and recipients):
            return
        subject = f"Topic Alert: {alert.rule_category or 'topic'} ({alert.rule_severity or 'info'})"
        body = (
            f"Source: {alert.source}\n"
            f"User: {alert.user_id}\n"
            f"Watchlist: {alert.watchlist_id}\n"
            f"Category: {alert.rule_category}\n"
            f"Severity: {alert.rule_severity}\n"
            f"Pattern: {alert.pattern}\n\n"
            f"Snippet:\n{alert.text_snippet}\n"
        )
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"] = self.email_from
        msg["To"] = ", ".join(recipients)

        with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=10) as server:
            if self.smtp_starttls:
                try:
                    server.starttls(context=ssl.create_default_context())
                except (OSError, RuntimeError, smtplib.SMTPException) as exc:
                    raise RuntimeError("SMTP STARTTLS failed") from exc
            if self.smtp_user:
                server.login(self.smtp_user, self.smtp_password or "")
            server.sendmail(self.email_from, recipients, msg.as_string())

    def notify_generic(self, payload: dict[str, Any]) -> str:
        """Record a generic notification payload (not tied to TopicAlert).

        Applies severity threshold filtering and writes to JSONL sink.
        Adds ``ts`` to the recorded and delivered copy if not present.
        """
        with self._lock:
            severity = payload.get("severity") or payload.get("rule_severity")
            if not self._meets_threshold(severity):
                return "skipped"
            payload_to_record = dict(payload)
            payload_to_record.setdefault("ts", datetime.now(timezone.utc).isoformat())
            # lgtm[py/clear-text-storage-sensitive-data]: payload is redacted before notification persistence.
            safe_payload = sanitize_notification_payload(payload_to_record)
            file_written = True
            try:
                with open(self.file_path, "a", encoding="utf-8", opener=notification_file_opener) as f:
                    f.write(json.dumps(safe_payload, ensure_ascii=False) + "\n")
            except (OSError, RuntimeError, TypeError, ValueError) as e:
                file_written = False
                logger.warning("Notification file sink failed ({})", _safe_exception_label(e))
            queued = bool(self.webhook_url) and self._enqueue_delivery("webhook", safe_payload)
            if file_written:
                return "logged"
            return "queued" if queued and payload.get("type") == "monitoring_digest" else "failed"

    @staticmethod
    def _digest_recipient_key(recipient: Any) -> str:
        """Normalize digest recipient keys without collapsing falsy identifiers."""
        if recipient is None:
            return "_default"
        return str(recipient)

    def notify_or_batch(self, payload: dict[str, Any]) -> str:
        """Route to immediate send or batching depending on digest_mode."""
        severity = payload.get("severity") or payload.get("rule_severity")
        with self._lock:
            if not self._meets_threshold(severity):
                return "skipped"
            destination = self._digest_destination()
        if self.digest_mode in ("hourly", "daily"):
            target = payload.get("user_id")
            if payload.get("type") == "guardian_alert":
                if payload.get("guardian_user_id") is not None:
                    target = payload["guardian_user_id"]
                elif target is None and payload.get("dependent_user_id") is not None:
                    target = f"dependent:{payload['dependent_user_id']}"
            recipient = self._digest_recipient_key(target)
            period = 3600 if self.digest_mode == "hourly" else 86400
            due_at = (int(digest_time()) // period + 1) * period
            try:
                self._digest_store().enqueue_digest(
                    recipient,
                    sanitize_notification_payload(payload),
                    due_at,
                    self.max_digest_items_per_recipient,
                    destination,
                )
            except (sqlite3.Error, OSError, RuntimeError, TypeError, ValueError) as exc:
                logger.warning("Digest enqueue failed ({})", _safe_exception_label(exc))
                return "failed"
            return "batched"
        return self.notify_generic(payload)

    def _digest_destination(self) -> str:
        """Identify where digests go, without storing a webhook URL that may hold a secret."""
        return hashlib.sha256(json.dumps([self.file_path, self.webhook_url]).encode()).hexdigest()

    def _digest_store(self) -> TopicMonitoringDB:
        with self._lock:
            if self._digest_db is None:
                from .topic_monitoring_service import TopicMonitoringService

                self._digest_db = TopicMonitoringService.open_alerts_db()
            return self._digest_db

    @staticmethod
    def _digest_severity(items: list[dict[str, Any]]) -> str:
        """Return the highest severity present in a digest batch."""
        highest = "info"
        for item in items:
            severity = str(
                item.get("severity") or item.get("rule_severity") or "info"
            ).strip().lower()
            if _SEVERITY_ORDER.get(severity, 0) > _SEVERITY_ORDER.get(highest, 0):
                highest = severity
        return highest

    def _build_digest_payload(self, recipient: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        item_copies = [dict(item) for item in items]
        return {
            "type": "monitoring_digest",
            "severity": self._digest_severity(item_copies),
            "recipient": recipient,
            "digest_mode": self.digest_mode,
            "item_count": len(item_copies),
            "items": item_copies,
        }

    def flush_digest(self, recipient: str | None = None, *, due_only: bool = False) -> int:
        """Deliver one batch per recipient and retain failures for a later tick.

        Manual flushes include the current interval. Scheduled flushes only
        claim items whose UTC boundary has passed.
        """
        with self._lock:
            if not self.enabled:
                return 0
            generation = self._delivery_generation
            destination = self._digest_destination()
        store = self._digest_store()
        processed = 0
        start = ""
        key = self._digest_recipient_key(recipient) if recipient is not None else None
        while True:
            batch = store.claim_digest(
                recipient=key, start=start, now=digest_time(), due_only=due_only, destination=destination
            )
            if batch is None:
                break
            owner, claim, items = batch
            try:
                with self._lock:
                    # Items claimed before a settings change belong to the old destination.
                    current = generation == self._delivery_generation
                    result = self.notify_generic(self._build_digest_payload(owner, items)) if current else "failed"
            except Exception as exc:
                logger.warning("Monitoring digest delivery failed ({})", _safe_exception_label(exc))
                result = "failed"
            # Retrying a batch the webhook already took would send it again every minute.
            delivered = result in ("logged", "queued", "skipped")
            store.finish_digest(
                owner,
                claim,
                delivered=delivered,
                limit=self.max_digest_items_per_recipient,
                destination=destination,
            )
            if delivered:
                processed += len(items)
            else:
                logger.warning("Retained {} item(s) after failed digest delivery", len(items))
            if key is not None or generation != self._delivery_generation:
                break
            # Advance past this recipient even on failure, avoiding a tight retry loop.
            start = owner + "\x00"
        return processed

    def get_pending_digest_count(self, recipient: str | None = None) -> int:
        """Count pending items for one recipient or all recipients."""
        key = self._digest_recipient_key(recipient) if recipient is not None else None
        return self._digest_store().digest_count(key, self._digest_destination())

    def _send_email_safe(self, alert: TopicAlert) -> None:
        try:
            self._send_email(alert)
        except RetryError as e:
            logger.info("Email notify failed ({})", _safe_exception_label(e))
        except (OSError, RuntimeError, TypeError, ValueError, smtplib.SMTPException) as e:
            logger.info("Email notify failed ({})", _safe_exception_label(e))


_notify_singleton: NotificationService | None = None
_notify_lock = threading.Lock()
_notify_stopped = False


def start_notification_service() -> None:
    """Allow lazy delivery on the next application lifespan."""
    global _notify_stopped
    with _notify_lock:
        _notify_stopped = False


def shutdown_notification_service() -> None:
    """Stop delivery without constructing an unused service or holding the getter lock."""
    global _notify_stopped
    with _notify_lock:
        _notify_stopped = True
        service = _notify_singleton
    if service is not None:
        service.shutdown()


def get_notification_service() -> NotificationService:
    """Keep one delivery pool per process, including across a timed-out shutdown."""
    global _notify_singleton
    with _notify_lock:
        service = _notify_singleton
        if service is None or (
            not _notify_stopped
            and service._drain_deadline is not None
            and not any(worker.is_alive() for worker in service._delivery_workers)
        ):
            service = NotificationService()
            if _notify_stopped:
                service.shutdown()
            _notify_singleton = service
        return service
