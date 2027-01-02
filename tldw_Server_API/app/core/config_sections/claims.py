"""Resolve the Claims section's falsification and verification settings."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypedDict

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve


class FVASettings(TypedDict):
    """Deployment defaults before explicit verification request overrides."""

    enabled: bool
    confidence_threshold: float
    contested_threshold: float
    max_concurrent_falsifications: int
    falsification_timeout_seconds: float
    max_budget_ratio_for_fva: float
    min_confidence_for_skip: float
    force_falsification_claim_types: list[str]


def load_fva_settings(settings: Mapping[str, object], section: Mapping[str, str]) -> FVASettings:
    """Resolve the environment, loaded settings and config file in descending priority."""
    def value(key: str, default: str, *, blank_env: bool = False) -> str:
        """Honor environment overrides, then loaded settings and the Claims section."""
        configured = settings.get(key)
        if configured is None:
            configured = section.get(key.lower(), default)
        resolved = resolve((key,), default=str(configured), blank_env=blank_env).value
        if resolved is None:
            return default
        return resolved if blank_env else (resolved or default)

    return {
        "enabled": is_truthy(value("FVA_ENABLED", "true")),
        "confidence_threshold": float(value("FVA_CONFIDENCE_THRESHOLD", "0.7")),
        "contested_threshold": float(value("FVA_CONTESTED_THRESHOLD", "0.4")),
        "max_concurrent_falsifications": max(1, int(value("FVA_MAX_CONCURRENT", "5"))),
        "falsification_timeout_seconds": float(value("FVA_TIMEOUT_SECONDS", "30.0")),
        "max_budget_ratio_for_fva": float(value("FVA_MAX_BUDGET_RATIO", "0.3")),
        "min_confidence_for_skip": float(value("FVA_MIN_CONFIDENCE_FOR_SKIP", "0.9")),
        "force_falsification_claim_types": [
            t.strip() for t in value("FVA_FORCE_CLAIM_TYPES", "", blank_env=True).split(",") if t.strip()
        ],
    }
