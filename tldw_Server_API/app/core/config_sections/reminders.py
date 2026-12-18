from __future__ import annotations

from collections.abc import Mapping

from .precedence import resolve


def reminders_scheduler_tz_env(env: Mapping[str, str] | None = None) -> str | None:
    """The live ``REMINDERS_SCHEDULER_TZ`` text, blank kept, ``None`` when unset."""
    return resolve(("REMINDERS_SCHEDULER_TZ",), env=env, blank_env=True).value
