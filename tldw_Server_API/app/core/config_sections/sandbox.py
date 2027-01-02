"""Live Sandbox runtime switches shared by policy and execution."""

import math

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve


def lima_fake_execution() -> bool:
    """Use the explicit Lima scaffold switch for both admission and dispatch."""
    return is_truthy(resolve(("TLDW_SANDBOX_LIMA_FAKE_EXEC",)).value)


def firecracker_fake_execution() -> bool:
    return is_truthy(resolve(("TLDW_SANDBOX_FIRECRACKER_FAKE_EXEC",)).value)


def docker_endpoint_identity() -> tuple[str, str]:
    """Return the unmodified host and context for the backend identity digest."""
    return (
        resolve(("DOCKER_HOST",), blank_env=True).value or "",
        resolve(("DOCKER_CONTEXT",), blank_env=True).value or "",
    )


def _positive_int(env_name: str, default: int) -> int:
    raw = resolve((env_name,), default=str(default)).value
    try:
        value = int(raw or "")
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def sandbox_public_health_cache_ttl_sec() -> float:
    """Return positive finite TTL (seconds) for the public sandbox health probe cache."""
    raw = resolve(("SANDBOX_PUBLIC_HEALTH_CACHE_TTL_SEC",), default="0").value
    try:
        value = float(raw or "0")
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) and value > 0.0 else 0.0


def sandbox_archive_max_entries() -> int:
    """Return the positive per-request entry budget for uploaded workspace archives."""
    return _positive_int("SANDBOX_ARCHIVE_MAX_ENTRIES", 4096)


def sandbox_archive_max_metadata_bytes() -> int:
    """Return the positive per-request metadata byte budget for uploaded workspace archives."""
    return _positive_int("SANDBOX_ARCHIVE_MAX_METADATA_BYTES", 8 * 1024 * 1024)
