"""Live configuration for recurring workflow credentials."""
from __future__ import annotations

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve


def scheduled_virtual_keys_enabled() -> bool:
    """Require an explicit opt-in both when dispatching and when starting the run."""
    return is_truthy(resolve(("WORKFLOWS_MINT_VIRTUAL_KEYS",)).value)


def scheduled_virtual_key_ttl_minutes() -> int:
    """Resolve the worker's current virtual key lifetime."""
    return int(resolve(("WORKFLOWS_VIRTUAL_KEY_TTL_MIN",)).value or 15)


def workflows_default_auth_allowed_origins() -> str:
    """Return comma-separated origins allowlisted for default workflow webhook auth."""
    return (resolve(("WORKFLOWS_DEFAULT_AUTH_ALLOWED_ORIGINS",)).value or "").strip()


def workflows_rss_max_bytes() -> int:
    """Return maximum response bytes for workflow RSS fetches."""
    raw = (resolve(("WORKFLOWS_RSS_MAX_BYTES",)).value or "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return 5 * 1024 * 1024
