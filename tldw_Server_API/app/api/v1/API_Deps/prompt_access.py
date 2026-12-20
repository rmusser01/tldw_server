"""Authorization shared by Prompt Library and manual Sync writes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tldw_Server_API.app.core.config_sections.auth import prompts_require_admin

if TYPE_CHECKING:
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import AuthPrincipal, User


def is_prompts_admin_user(user: User | AuthPrincipal | None) -> bool:
    if user is None:
        return False
    try:
        roles = {
            str(role).strip().lower()
            for role in (getattr(user, "roles", []) or [])
            if str(role).strip()
        }
        permissions = {
            str(perm).strip().lower()
            for perm in (getattr(user, "permissions", []) or [])
            if str(perm).strip()
        }
        if "admin" in roles:
            return True
        if "*" in permissions:
            return True
        if "system.configure" in permissions:
            return True
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError, ImportError):
        return False
    return False


def is_prompt_persistence_authorized(user: User | AuthPrincipal | None) -> bool:
    """Apply the same write rule enforced by ``verify_prompts_user``."""

    return not prompts_require_admin() or is_prompts_admin_user(user)
