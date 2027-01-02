"""Live configuration for recurring workflow credentials and storage adapters."""
from __future__ import annotations

import math

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve


def _parse_positive_float(raw: str | None, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) and value > 0 else default


def _parse_positive_int(raw: str | None, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value >= 1 else default


def scheduled_virtual_keys_enabled() -> bool:
    """Require an explicit opt-in both when dispatching and when starting the run."""
    return is_truthy(resolve(("WORKFLOWS_MINT_VIRTUAL_KEYS",)).value)


def scheduled_virtual_key_ttl_minutes() -> int:
    """Resolve the worker's current virtual key lifetime."""
    return int(resolve(("WORKFLOWS_VIRTUAL_KEY_TTL_MIN",)).value or 15)


def s3_connect_timeout() -> float:
    """Resolve the Workflows S3 client connect timeout in seconds."""
    return _parse_positive_float(resolve(("WORKFLOWS_S3_CONNECT_TIMEOUT",)).value, 10.0)


def s3_read_timeout() -> float:
    """Resolve the Workflows S3 client read timeout in seconds."""
    return _parse_positive_float(resolve(("WORKFLOWS_S3_READ_TIMEOUT",)).value, 30.0)


def s3_max_attempts() -> int:
    """Resolve the Workflows S3 client max retry attempts."""
    return _parse_positive_int(resolve(("WORKFLOWS_S3_MAX_ATTEMPTS",)).value, 3)


def s3_max_download_bytes_raw() -> str | None:
    """Resolve the raw Workflows S3 max download size override, if configured."""
    return resolve(("WORKFLOWS_S3_MAX_DOWNLOAD_BYTES",)).value
