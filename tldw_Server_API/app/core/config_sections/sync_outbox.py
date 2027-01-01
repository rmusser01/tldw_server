"""Env-only settings of the Sync v2 outbox drain (#3182, Wave 12 of #3101; sync doc §4.2)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve

DEFAULT_SYNC_OUTBOX_DRAIN_INTERVAL_SEC = 300
DEFAULT_SYNC_OUTBOX_DRAIN_BATCH = 200
DEFAULT_SYNC_OUTBOX_DRAIN_REQUEST_WAIT_SEC = 2.0
DEFAULT_SYNC_OUTBOX_STALE_WARN_SEC = 86400
_MIN_SYNC_OUTBOX_DRAIN_INTERVAL_SEC = 30
_MAX_SYNC_OUTBOX_DRAIN_BATCH = 1000
_MAX_SYNC_OUTBOX_DRAIN_REQUEST_WAIT_SEC = 30.0
_MIN_SYNC_OUTBOX_STALE_WARN_SEC = 60
# A year: the sweep subtracts the threshold from now, which a larger value could overflow.
MAX_SYNC_OUTBOX_STALE_WARN_SEC = 365 * 86400


@dataclass(frozen=True)
class SyncOutboxDrainConfig:
    """How the outbox is drained: after a completion's save, at a device's push or pull, and by the sweep.

    Attributes:
        enabled: ``SYNC_V2_OUTBOX_DRAIN_ENABLED``, or ``None`` when unset, so the
            caller applies its default (on, except under pytest). It governs the
            periodic sweep only.
        interval_sec: ``SYNC_V2_OUTBOX_DRAIN_INTERVAL_SEC``, seconds between
            sweeps, at least 30.
        batch_size: ``SYNC_V2_OUTBOX_DRAIN_BATCH``, 1 to 1000: rows per owner per
            sweep, and the most rows a drain after a completion's last save or
            at the start of a device's push or pull looks at.
        request_wait_sec: ``SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC``, 0 to 30:
            how long a device's push or pull waits for its drain before going
            on. A drain still running then finishes in the background, still
            holding the projection fence, which a push's own projection may
            queue behind. A completion's reply never waits for its drain.
        stale_warn_sec: ``SYNC_V2_OUTBOX_STALE_WARN_SEC``, 60 to 31536000 (a
            year): a row still pending this long after it was saved is logged
            once as a warning.
    """

    enabled: bool | None
    interval_sec: int
    batch_size: int
    request_wait_sec: float
    stale_warn_sec: int

    def job_enabled(self, *, default: bool) -> bool:
        """Return whether the sweep runs, with ``default`` for an unset flag."""
        return default if self.enabled is None else self.enabled


def _int_setting(key: str, default: int, env: Mapping[str, str] | None) -> int:
    raw = resolve((key,), env=env, default=str(default)).value
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return default


def _seconds_setting(key: str, default: float, env: Mapping[str, str] | None) -> float:
    raw = resolve((key,), env=env, default=str(default)).value
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return value if value == value else default  # NaN falls back too


def load_sync_outbox_drain_config(env: Mapping[str, str] | None = None) -> SyncOutboxDrainConfig:
    """Read the drain settings; an unparsable number falls back to its default, and every value is clamped."""
    raw_enabled = resolve(("SYNC_V2_OUTBOX_DRAIN_ENABLED",), env=env).value
    return SyncOutboxDrainConfig(
        enabled=None if raw_enabled is None else is_truthy(raw_enabled),
        interval_sec=max(
            _MIN_SYNC_OUTBOX_DRAIN_INTERVAL_SEC,
            _int_setting("SYNC_V2_OUTBOX_DRAIN_INTERVAL_SEC", DEFAULT_SYNC_OUTBOX_DRAIN_INTERVAL_SEC, env),
        ),
        batch_size=min(
            _MAX_SYNC_OUTBOX_DRAIN_BATCH,
            max(1, _int_setting("SYNC_V2_OUTBOX_DRAIN_BATCH", DEFAULT_SYNC_OUTBOX_DRAIN_BATCH, env)),
        ),
        request_wait_sec=min(
            _MAX_SYNC_OUTBOX_DRAIN_REQUEST_WAIT_SEC,
            max(
                0.0,
                _seconds_setting(
                    "SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC", DEFAULT_SYNC_OUTBOX_DRAIN_REQUEST_WAIT_SEC, env
                ),
            ),
        ),
        stale_warn_sec=min(
            MAX_SYNC_OUTBOX_STALE_WARN_SEC,
            max(
                _MIN_SYNC_OUTBOX_STALE_WARN_SEC,
                _int_setting("SYNC_V2_OUTBOX_STALE_WARN_SEC", DEFAULT_SYNC_OUTBOX_STALE_WARN_SEC, env),
            ),
        ),
    )


__all__ = [
    "DEFAULT_SYNC_OUTBOX_DRAIN_BATCH",
    "DEFAULT_SYNC_OUTBOX_DRAIN_INTERVAL_SEC",
    "DEFAULT_SYNC_OUTBOX_DRAIN_REQUEST_WAIT_SEC",
    "DEFAULT_SYNC_OUTBOX_STALE_WARN_SEC",
    "MAX_SYNC_OUTBOX_STALE_WARN_SEC",
    "SyncOutboxDrainConfig",
    "load_sync_outbox_drain_config",
]
