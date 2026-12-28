"""Per-trigger ACP submission limits."""

from .precedence import resolve


def webhook_max_per_minute() -> int:
    """Use the original 60-delivery window when configuration is missing or invalid."""
    raw = resolve(("ACP_WEBHOOK_MAX_PER_MINUTE",)).value
    try:
        limit = int(raw or "60")
    except ValueError:
        return 60
    return limit if limit > 0 else 60
