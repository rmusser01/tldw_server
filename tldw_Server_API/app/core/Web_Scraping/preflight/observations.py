"""Shared evidence rules for preflight scoring and recommendations."""

from __future__ import annotations

from typing import Any

# Robots supplies policy metadata and crawl delay, not a difficulty measurement.
DIFFICULTY_CHECKS = ("tls", "js", "behavioral", "captcha", "fingerprint", "integrity", "rate_limit", "waf")


def observed_checks(results: dict[str, Any]) -> dict[str, Any]:
    """Keep measured outcomes, including valid negatives, without mutating the report."""
    observed = {}
    for key in DIFFICULTY_CHECKS:
        item = results.get(key)
        if not isinstance(item, dict) or item.get("error_code"):
            continue
        status = item.get("status")
        if status == "success" or (key == "tls" and status in ("active", "inactive")):
            observed[key] = item
    return observed
