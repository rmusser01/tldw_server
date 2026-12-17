"""Registration-local, metadata-only worker policy reload incidents."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable

from loguru import logger

from tldw_Server_API.app.core.DB_Management.Moderation_Review_DB import ModerationReviewStore

_KINDS = {"blocklist", "user_overrides", "runtime_overrides", "config"}
_REASONS = {"invalid", "missing", "unreadable", "unstable", "internal", "legacy"}
_DISPOSITIONS = {"unavailable", "retained", "legacy"}
_RETRY_SECONDS = 60


def _log(level: str, message: str, *args: str) -> None:
    """A broken diagnostic sink must not change enforcement."""
    try:
        logger.log(level, message, *args)
    except Exception:  # noqa: BLE001 - no further logging fallback.
        return


class WorkerIncidents:
    """Suppress repeated reports locally and deduplicate across workers in SQLite."""

    def __init__(
        self, *, clock: Callable[[], float] = time.monotonic, wall_clock: Callable[[], float] = time.time
    ) -> None:
        self._clock = clock
        self._wall_clock = wall_clock
        self._lock = threading.Lock()
        self._prepared = False
        self._preparing = False
        self._retry_at = float("-inf")
        self._episode: tuple[str, str, str] | None = None
        self._claimed = False

    def prepare(self) -> None:
        """Initialize the schema at bootstrap, retrying failed preparation on later calls."""
        with self._lock:
            if self._prepared or self._preparing or self._clock() < self._retry_at:
                return
            self._preparing = True
        try:
            ModerationReviewStore()
        except Exception:  # noqa: BLE001 - never include database errors or paths.
            with self._lock:
                self._preparing = False
                self._retry_at = self._clock() + _RETRY_SECONDS
            _log("ERROR", "Worker policy incident storage unavailable")
        else:
            with self._lock:
                self._prepared = True
                self._preparing = False

    def recover(self) -> None:
        """End local suppression without modifying any administrator decision."""
        with self._lock:
            recovered = self._episode is not None
            self._episode = None
            self._claimed = False
        if recovered:
            _log("INFO", "Worker policy reload recovered")
        self.prepare()

    def report(self, kind: str, reason: str, disposition: str) -> None:
        """Claim one write per episode; retry storage failures at most once a minute."""
        labels = (
            kind if type(kind) is str and kind in _KINDS else "config",
            reason if type(reason) is str and reason in _REASONS else "internal",
            disposition if type(disposition) is str and disposition in _DISPOSITIONS else "unavailable",
        )
        with self._lock:
            changed = labels != self._episode
            if changed:
                self._episode = labels
                self._claimed = False
            if self._claimed:
                return
            # Object identity distinguishes recurrence with the same labels after recovery.
            episode = self._episode
            self._claimed = True
        if changed:
            _log("WARNING", "Worker policy reload degraded: kind={} reason={} disposition={}", *labels)
        self.prepare()
        with self._lock:
            if self._episode is not episode:
                return
            if not self._prepared or self._clock() < self._retry_at:
                self._claimed = False
                return
        try:
            self._persist(*labels)
        except Exception:  # noqa: BLE001 - diagnostics must preserve enforcement.
            with self._lock:
                if self._episode is not episode:
                    return
                self._claimed = False
                self._prepared = False
                self._retry_at = self._clock() + _RETRY_SECONDS
            _log("ERROR", "Worker policy incident reporting unavailable")

    def _persist(self, kind: str, reason: str, disposition: str) -> None:
        """Use the bounded writer only after schema preparation."""
        bucket = int(self._wall_clock() // 300)
        key = f"worker-policy-v1:{kind}:{reason}:{disposition}:{bucket}"
        ModerationReviewStore(busy_timeout_ms=250).upsert_item(
            {
                "idempotency_key": hashlib.sha256(key.encode("ascii")).hexdigest(),
                "phase": "unspecified",
                "source_type": "moderation_engine",
                "category": "moderation_engine_failure",
                "severity": "high",
                "status": "needs_review",
                "recommended_action": "escalate",
                "excerpt": "[Worker moderation policy reload degraded; content withheld]",
                "context": {
                    "operation": "worker_policy_reload",
                    "kind": kind,
                    "reason": reason,
                    "disposition": disposition,
                },
                "safe_fields": {"excerpt": True, "context": True, "effective_policy": True, "matches": True},
                "effective_policy": {},
                "matches": [],
            }
        )
