# security_logger.py
"""
Security event logging for the Chunking module.
The process retains up to 1,000 events by default. Set max_events to a
nonnegative integer to change that capacity (zero disables retention).
Details are included only in memory and explicit JSON exports. The rotating
file receives the same category and message as the optional application log.
"""

import contextlib
import json
import logging
import logging.handlers
import threading
import weakref
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from loguru import logger


class SecurityEventType(Enum):
    """Types of security events."""
    XXE_ATTEMPT = "xxe_attempt"
    REDOS_ATTEMPT = "redos_attempt"
    OVERSIZED_INPUT = "oversized_input"
    MALICIOUS_PATTERN = "malicious_pattern"
    SUSPICIOUS_CONTENT = "suspicious_content"
    INVALID_INPUT = "invalid_input"
    RESOURCE_LIMIT = "resource_limit"
    CACHE_OVERFLOW = "cache_overflow"


_DEFAULT_RETENTION = 1_000
_SAMPLE_LIMIT = 500


def _bounded_details(details: dict[str, Any]) -> dict[str, Any]:
    """Detach JSON details with a shared node budget, including cyclic input."""
    remaining = 32

    def snapshot(value: Any) -> Any:
        nonlocal remaining
        remaining -= 1
        if isinstance(value, str):
            return value[:_SAMPLE_LIMIT]
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if remaining <= 0:
                    break
                if isinstance(key, str):
                    result[key[:_SAMPLE_LIMIT]] = snapshot(item)
            return result
        if isinstance(value, (list, tuple)):
            items = []
            for item in value:
                if remaining <= 0:
                    break
                items.append(snapshot(item))
            return items
        if value is None or isinstance(value, (float, bool)):
            return value
        if isinstance(value, int) and value.bit_length() <= 128:
            return value
        return "[omitted]"

    bounded: dict[str, Any] = snapshot(details)
    return bounded


class _FallbackRotatingSink:
    """Fallback isolated file sink used if private loguru._logger internals are unavailable."""

    def __init__(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fields: dict[str, Any] = {}
        self._handler = logging.handlers.RotatingFileHandler(
            path, maxBytes=100 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        self._formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(event_type)s | %(message)s")
        self._handler.setFormatter(self._formatter)

    def bind(self, **fields: Any) -> "_FallbackRotatingSink":
        self._fields = fields
        return self

    def log(self, severity: str, fmt: str, message: str) -> None:
        level = getattr(logging, severity, logging.WARNING)
        record = logging.LogRecord(
            name="chunking.security",
            level=level,
            pathname="",
            lineno=0,
            msg=fmt.format(message),
            args=(),
            exc_info=None,
        )
        record.event_type = getattr(self, "_fields", {}).get("event_type", "unknown")
        self._handler.handle(record)

    def remove(self) -> None:
        self._handler.close()


def _close_file_sink(sink: Any) -> None:
    with contextlib.suppress(OSError, RuntimeError, ValueError):
        sink.remove()


def _open_security_file(path: Path) -> Any:
    """Create an independent Loguru core so file-only events cannot reach application sinks."""
    try:
        # Loguru 0.7 has no public factory for an empty core. Copying the application
        # logger would also copy its installed handlers, including non-copyable streams.
        from loguru._logger import Core, Logger

        target = Logger(
            core=Core(), exception=None, depth=0, record=False, lazy=False, colors=False,
            raw=False, capture=True, patchers=[], extra={},
        )
        target.add(
            path,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {extra[event_type]} | {message}",
            rotation="100 MB",
            retention="30 days",
        )
        return target
    except (ImportError, TypeError, AttributeError):
        return _FallbackRotatingSink(path)


class SecurityLogger:
    """Retain a bounded recent history and own one optional rotating file."""

    def __init__(
        self, log_file: Optional[Path] = None, enable_console: bool = True, *, max_events: int = _DEFAULT_RETENTION
    ) -> None:
        self._lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque()
        self._file: Any | None = None
        self._finalizer: weakref.finalize | None = None
        self.configure(log_file, enable_console, max_events=max_events)

    def __enter__(self) -> "SecurityLogger":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def configure(self, log_file: Path | None, enable_console: bool, *, max_events: int) -> None:
        """Retarget existing chunkers in place, preserving the newest retained records."""
        if type(max_events) is not int or max_events < 0:
            raise ValueError("max_events must be a nonnegative integer")
        with self._lock:
            recent = deque(self._events, maxlen=max_events)
            target = _open_security_file(log_file) if log_file else None
            previous, self._file = self._file, target
            prev_finalizer = self._finalizer
            self._finalizer = (
                weakref.finalize(self, _close_file_sink, target) if target is not None else None
            )
            if prev_finalizer is not None:
                prev_finalizer.detach()
            self.log_file = log_file
            self.enable_console = enable_console
            self._events = recent
            if previous is not None:
                previous.remove()

    def close(self) -> None:
        """Release only this instance's file sink. Repeated calls are safe."""
        with self._lock:
            if self._finalizer is not None:
                self._finalizer.detach()
                self._finalizer = None
            if self._file is not None:
                self._file.remove()
                self._file = None
                self.log_file = None

    def log_event(
        self,
        event_type: SecurityEventType,
        message: str,
        details: Optional[dict[str, Any]] = None,
        severity: str = "WARNING",
    ) -> None:
        """Only send the event category and single-line message to configured outputs."""
        message = message[:_SAMPLE_LIMIT].replace("\r", " ").replace("\n", " ")
        event = {
            "timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "type": event_type.value,
            "message": message,
            "severity": severity[:_SAMPLE_LIMIT],
            "details": _bounded_details(details or {}),
        }
        fields = {"security": True, "event_type": event_type.value}
        with self._lock:
            self._events.append(event)
            if severity not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
                return
            if self._file is not None:
                self._file.bind(**fields).log(severity, "SECURITY EVENT: {}", message)
            console = self.enable_console
        if console:
            logger.bind(**fields).log(severity, "SECURITY EVENT: {}", message)

    def log_xxe_attempt(self, xml_content: str, source: Optional[str] = None) -> None:
        """
        Log an XXE attack attempt.

        Args:
            xml_content: The malicious XML content (truncated)
            source: Optional source identifier
        """
        self.log_event(
            SecurityEventType.XXE_ATTEMPT,
            "XML External Entity (XXE) attack attempt blocked",
            {
                "xml_sample": xml_content[:500] if xml_content else "",
                "source": source,
                "blocked_patterns": ["DOCTYPE", "ENTITY", "SYSTEM"]
            },
            severity="ERROR"
        )

    def log_redos_attempt(self, pattern: str, source: Optional[str] = None) -> None:
        """
        Log a ReDoS attack attempt.

        Args:
            pattern: The regex pattern that was blocked
            source: Optional source identifier
        """
        self.log_event(
            SecurityEventType.REDOS_ATTEMPT,
            "Regular Expression Denial of Service (ReDoS) pattern blocked",
            {
                "pattern": pattern[:200] if pattern else "",
                "source": source,
                "reason": "Pattern complexity or timeout"
            },
            severity="ERROR"
        )

    def log_oversized_input(self, size: int, limit: int, source: Optional[str] = None) -> None:
        """
        Log an oversized input attempt.

        Args:
            size: Size of the input
            limit: Maximum allowed size
            source: Optional source identifier
        """
        self.log_event(
            SecurityEventType.OVERSIZED_INPUT,
            f"Oversized input rejected: {size} bytes (limit: {limit})",
            {
                "input_size": size,
                "size_limit": limit,
                "source": source
            },
            severity="WARNING"
        )

    def log_suspicious_content(self, content_type: str, details: str, source: Optional[str] = None) -> None:
        """
        Log suspicious content detection.

        Args:
            content_type: Type of suspicious content
            details: Details about what was detected
            source: Optional source identifier
        """
        self.log_event(
            SecurityEventType.SUSPICIOUS_CONTENT,
            f"Suspicious content detected: {content_type}",
            {
                "content_type": content_type,
                "details": details,
                "source": source
            },
            severity="WARNING"
        )

    def get_events(self,
                   event_type: Optional[SecurityEventType] = None,
                   severity: Optional[str] = None,
                   limit: int = 100) -> list:
        """
        Retrieve logged security events.

        Args:
            event_type: Filter by event type
            severity: Filter by severity
            limit: Maximum number of events to return

        Returns:
            List of security events
        """
        with self._lock:
            events = list(self._events)

        if event_type:
            events = [e for e in events if e["type"] == event_type.value]

        if severity:
            events = [e for e in events if e["severity"] == severity]

        return deepcopy(events[-limit:])

    def export_events(self, output_file: Path) -> None:
        """
        Export security events to a JSON file.

        Args:
            output_file: Path to output file
        """
        with self._lock:
            events = list(self._events)
        with Path(output_file).open("w", encoding="utf-8") as stream:
            json.dump(events, stream, indent=2)

    def clear_events(self) -> None:
        """Clear stored security events."""
        with self._lock:
            self._events.clear()


# Global security logger instance with thread-safe initialization
_security_logger: Optional[SecurityLogger] = None
_security_logger_lock = threading.Lock()


def get_security_logger() -> SecurityLogger:
    """
    Get the global security logger instance.

    Uses double-checked locking pattern for thread-safe lazy initialization.

    Returns:
        SecurityLogger instance
    """
    global _security_logger
    if _security_logger is None:
        with _security_logger_lock:
            # Double-check after acquiring lock
            if _security_logger is None:
                _security_logger = SecurityLogger()
    return _security_logger


def configure_security_logging(
    log_file: Optional[Path] = None, enable_console: bool = True, *, max_events: int = _DEFAULT_RETENTION
) -> None:
    """Apply new output and retention settings to new and existing chunkers."""
    get_security_logger().configure(log_file, enable_console, max_events=max_events)
