from __future__ import annotations

from collections.abc import Mapping

from .precedence import resolve


def workflows_artifact_gc_enabled_env(env: Mapping[str, str] | None = None) -> str | None:
    """The live ``WORKFLOWS_ARTIFACT_GC_ENABLED`` text, blank kept, ``None`` when unset."""
    return resolve(("WORKFLOWS_ARTIFACT_GC_ENABLED",), env=env, blank_env=True).value


def workflows_artifact_retention_days_env(env: Mapping[str, str] | None = None) -> str | None:
    """The live ``WORKFLOWS_ARTIFACT_RETENTION_DAYS`` text, blank kept, ``None`` when unset."""
    return resolve(("WORKFLOWS_ARTIFACT_RETENTION_DAYS",), env=env, blank_env=True).value
