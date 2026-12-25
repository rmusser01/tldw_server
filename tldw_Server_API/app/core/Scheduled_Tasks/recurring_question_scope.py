"""Scope normalization for Recurring Question scheduled tasks."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.Scheduled_Tasks.recurring_question_models import (
    DEFAULT_SEARCHABLE_SOURCES,
    SUPPORTED_SCOPE_FIELDS,
)

_LIMIT_FIELDS = sorted(SUPPORTED_SCOPE_FIELDS - {"mode", "sources"})


def unsupported_scope_limits(scope: dict[str, Any]) -> list[str]:
    """Return the limits that are set. The library search cannot apply any of them yet."""
    return [field for field in _LIMIT_FIELDS if _is_set(scope.get(field))]


def normalize_recurring_question_scope(
    scope: Any,
    *,
    available_sources: list[str] | tuple[str, ...] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize a Recurring Question scope without binding to source-specific UI."""
    readable_sources = list(dict.fromkeys(available_sources or DEFAULT_SEARCHABLE_SOURCES))
    raw_scope = scope if isinstance(scope, dict) else {}
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    for field in raw_scope:
        # A stored scope lists its "resolved_sources", and the editor sends it back whole.
        if field not in SUPPORTED_SCOPE_FIELDS and field != "resolved_sources":
            errors.append(
                {
                    "field": f"config.scope.{field}",
                    "code": "unsupported",
                    "message": f"Unsupported scope field: {field}",
                }
            )
    # Without this the question would silently search the whole library.
    errors.extend(
        {
            "field": f"config.scope.{field}",
            "code": "unsupported",
            "message": f"Scheduled questions cannot be limited by {field} yet.",
        }
        for field in unsupported_scope_limits(raw_scope)
    )

    mode = raw_scope.get("mode")
    if mode is not None and mode not in {"all_searchable_library", "sources"}:
        return {
            "mode": str(mode),
        }, [
            {
                "field": "config.scope.mode",
                "code": "unsupported",
                "message": f"Unsupported scope mode: {mode}",
            }
        ], warnings

    if mode == "all_searchable_library" or (mode is None and "sources" not in raw_scope):
        normalized = {
            "mode": "all_searchable_library",
            "resolved_sources": readable_sources,
        }
        if not readable_sources:
            errors.append(_scope_empty_error())
        return normalized, errors, warnings

    requested_sources = _string_list(raw_scope.get("sources"))
    resolved_sources: list[str] = []
    for source in requested_sources:
        if source in readable_sources:
            resolved_sources.append(source)
        else:
            warnings.append({"code": "source_unavailable", "source": source})

    normalized = {"mode": "sources", "sources": list(dict.fromkeys(resolved_sources))}
    if not normalized["sources"]:
        errors.append(_scope_empty_error())
    return normalized, errors, warnings


def _is_set(value: Any) -> bool:
    if isinstance(value, dict):
        return any(item not in (None, "", [], {}) for item in value.values())
    return bool(value)


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _scope_empty_error() -> dict[str, str]:
    return {
        "field": "config.scope",
        "code": "scope_empty",
        "message": "Scope must include at least one readable searchable source.",
    }
