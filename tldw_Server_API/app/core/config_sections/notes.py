"""Env-only Notes Trash retention settings (NL-06, decision 28 of #3101; ADR-142 §5)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve

DEFAULT_NOTES_TRASH_RETENTION_DAYS = 30
DEFAULT_NOTES_TRASH_PURGE_INTERVAL_SEC = 86400
DEFAULT_NOTES_TRASH_PURGE_BATCH = 200
_MAX_NOTES_TRASH_PURGE_BATCH = 1000


@dataclass(frozen=True)
class NotesTrashPurgeConfig:
    """How long notes stay in Trash and how the retention job runs.

    Attributes:
        enabled: ``NOTES_TRASH_PURGE_ENABLED``, or ``None`` when unset, so the
            caller applies its default (on, except under pytest).
        retention_days: ``NOTES_TRASH_RETENTION_DAYS``; 0 or less turns the job off.
        interval_sec: ``NOTES_TRASH_PURGE_INTERVAL_SEC``, at least 60.
        batch_size: ``NOTES_TRASH_PURGE_BATCH``, notes per owner per query, 1 to 1000.
    """

    enabled: bool | None
    retention_days: int
    interval_sec: int
    batch_size: int

    def job_enabled(self, *, default: bool) -> bool:
        """Return whether the retention job runs, with ``default`` for an unset flag."""
        enabled = default if self.enabled is None else self.enabled
        return enabled and self.retention_days > 0


def _int_setting(key: str, default: int, env: Mapping[str, str] | None) -> int:
    raw = resolve((key,), env=env, default=str(default)).value
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return default


def load_notes_trash_purge_config(env: Mapping[str, str] | None = None) -> NotesTrashPurgeConfig:
    """Read the retention settings; an unparsable number falls back to its default."""
    raw_enabled = resolve(("NOTES_TRASH_PURGE_ENABLED",), env=env).value
    return NotesTrashPurgeConfig(
        enabled=None if raw_enabled is None else is_truthy(raw_enabled),
        retention_days=_int_setting("NOTES_TRASH_RETENTION_DAYS", DEFAULT_NOTES_TRASH_RETENTION_DAYS, env),
        interval_sec=max(
            60,
            _int_setting("NOTES_TRASH_PURGE_INTERVAL_SEC", DEFAULT_NOTES_TRASH_PURGE_INTERVAL_SEC, env),
        ),
        batch_size=min(
            _MAX_NOTES_TRASH_PURGE_BATCH,
            max(1, _int_setting("NOTES_TRASH_PURGE_BATCH", DEFAULT_NOTES_TRASH_PURGE_BATCH, env)),
        ),
    )


def notes_trash_retention_days(config: NotesTrashPurgeConfig | None = None) -> int | None:
    """Return how many days a note stays in Trash, or ``None`` when the retention job is off.

    ``None`` exactly when ``NOTES_TRASH_PURGE_ENABLED`` is false or
    ``NOTES_TRASH_RETENTION_DAYS`` is 0 or less. Otherwise this reports the
    configured policy, with an unset flag counted as on: it does not know whether
    this process runs the worker (under pytest the worker is off unless enabled,
    and the policy is still reported), and it does not count the grace period
    after upgrade (``services/notes_trash_purge_service.py``).
    """
    resolved = config if config is not None else load_notes_trash_purge_config()
    return resolved.retention_days if resolved.job_enabled(default=True) else None


__all__ = [
    "DEFAULT_NOTES_TRASH_PURGE_BATCH",
    "DEFAULT_NOTES_TRASH_PURGE_INTERVAL_SEC",
    "DEFAULT_NOTES_TRASH_RETENTION_DAYS",
    "NotesTrashPurgeConfig",
    "load_notes_trash_purge_config",
    "notes_trash_retention_days",
]
