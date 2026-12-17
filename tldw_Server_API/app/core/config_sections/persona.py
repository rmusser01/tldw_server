from __future__ import annotations

from collections.abc import Mapping

from .precedence import resolve


def persona_visual_portability_worker_enabled_env(env: Mapping[str, str] | None = None) -> str | None:
    """The live ``PERSONA_VISUAL_PORTABILITY_WORKER_ENABLED`` text, blank kept, ``None`` when unset."""
    return resolve(("PERSONA_VISUAL_PORTABILITY_WORKER_ENABLED",), env=env, blank_env=True).value
