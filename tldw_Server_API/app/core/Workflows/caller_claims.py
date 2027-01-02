"""Shared workflow caller claim and tenant normalization helpers."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.AuthNZ.permissions import WORKFLOWS_ADMIN

_CLAIM_RESOLUTION_ERRORS = (AttributeError, TypeError, ValueError, RuntimeError)


def normalize_claim_values(raw: Any) -> list[str]:
    values = raw if isinstance(raw, (list, tuple, set)) else ([raw] if raw is not None else [])
    out: list[str] = []
    for value in values:
        text = str(value).strip().lower()
        if text:
            out.append(text)
    return out


def is_workflows_admin_user(current_user: Any) -> bool:
    """Resolve workflows admin authorization from explicit role/permission claims.

    Legacy profile booleans/columns like ``is_admin`` are intentionally not
    trusted for cross-user workflows access.
    """
    try:
        if "admin" in normalize_claim_values(getattr(current_user, "roles", [])):
            return True
        permission_values = normalize_claim_values(getattr(current_user, "permissions", []))
        if WORKFLOWS_ADMIN.lower() in permission_values:
            return True
        if "*" in permission_values:
            return True
        if "system.configure" in permission_values:
            return True
    except _CLAIM_RESOLUTION_ERRORS:
        return False
    return False


def tenant_id_for_user(current_user: Any) -> str:
    """Resolve absent or blank single-user tenant claims to the default tenant."""
    tenant_id = getattr(current_user, "tenant_id", None)
    if tenant_id is None:
        return "default"
    normalized = str(tenant_id).strip()
    return normalized or "default"
