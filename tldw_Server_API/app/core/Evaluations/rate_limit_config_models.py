"""Dependency-free configuration leaves shared by evaluations writers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Literal

EvaluationLimitField = Literal[
    "evaluations_per_minute",
    "batch_evaluations_per_minute",
    "evaluations_per_day",
    "total_tokens_per_day",
    "burst_size",
]

_LIMIT_FIELDS = frozenset(
    {
        "evaluations_per_minute",
        "batch_evaluations_per_minute",
        "evaluations_per_day",
        "total_tokens_per_day",
        "burst_size",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationLimitChange:
    """One validated state-setting change, ordered by the containing effect."""

    field: EvaluationLimitField
    value: int = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.field) is not str or self.field not in _LIMIT_FIELDS:
            raise ValueError("Invalid evaluation limit field")
        if type(self.value) is not int or self.value < 0:
            raise ValueError("Invalid evaluation limit value")


class UserTier(Enum):
    """User subscription tiers (not profile quota override authority)."""

    FREE = "free"
    BASIC = "basic"
    PREMIUM = "premium"
    ENTERPRISE = "enterprise"
    CUSTOM = "custom"


@dataclass(frozen=True)
class RateLimitConfig:
    """Immutable complete configuration shared by workers and limiter caches."""

    tier: UserTier
    evaluations_per_minute: int
    batch_evaluations_per_minute: int
    evaluations_per_day: int
    total_tokens_per_day: int
    burst_size: int

    def __post_init__(self) -> None:
        if type(self.tier) is not UserTier or any(type(getattr(self, name)) is not int for name in _LIMIT_FIELDS):
            raise ValueError("Invalid evaluations configuration")

    @classmethod
    def for_tier(cls, tier: UserTier) -> RateLimitConfig:
        """Load existing operator configuration, retaining historical defaults."""
        # Lazy import keeps worker contracts free of config/bootstrap side effects.
        from loguru import logger

        from tldw_Server_API.app.core.Evaluations.config_manager import get_rate_limit_config

        configured = get_rate_limit_config(tier.value)
        if configured:
            return cls(
                tier=tier,
                evaluations_per_minute=configured.evaluations_per_minute,
                batch_evaluations_per_minute=configured.batch_evaluations_per_minute,
                evaluations_per_day=configured.evaluations_per_day,
                total_tokens_per_day=configured.total_tokens_per_day,
                burst_size=configured.burst_size,
            )
        defaults = {
            UserTier.FREE: (10, 2, 100, 100_000, 5),
            UserTier.BASIC: (30, 5, 1000, 1_000_000, 10),
            UserTier.PREMIUM: (100, 20, 10000, 10_000_000, 25),
            UserTier.ENTERPRISE: (500, 100, 100000, 100_000_000, 100),
            UserTier.CUSTOM: (10, 2, 100, 100_000, 5),
        }
        logger.warning("Using fallback evaluations tier configuration")
        return cls(tier, *defaults.get(tier, defaults[UserTier.FREE]))


@dataclass(frozen=True, slots=True)
class ReservedConfigWrite:
    """One durable reservation for an ordered tuple of limit changes."""

    user_id: str = field(repr=False)
    generation: int
    changes: tuple[EvaluationLimitChange, ...] = field(repr=False)

    def __post_init__(self) -> None:
        changes = tuple(self.changes)
        if (
            type(self.generation) is not int
            or self.generation < 1
            or any(type(change) is not EvaluationLimitChange for change in changes)
        ):
            raise ValueError("Invalid evaluations reservation")
        object.__setattr__(self, "changes", changes)


@dataclass(frozen=True, slots=True)
class AppliedConfigWrite:
    """Committed immutable result; stale reservations never produce this."""

    generation: int
    config: RateLimitConfig = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.config) is not RateLimitConfig or type(self.generation) is not int or self.generation < 0:
            raise ValueError("Invalid applied evaluations configuration")


@dataclass(frozen=True, slots=True)
class ConfigSnapshot:
    """Configuration and both counters observed in one SQLite read snapshot."""

    config: RateLimitConfig | None = field(repr=False)
    reserved_generation: int
    applied_generation: int
    expires_at: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if (
            self.config is not None
            and type(self.config) is not RateLimitConfig
            or type(self.reserved_generation) is not int
            or type(self.applied_generation) is not int
            or not 0 <= self.applied_generation <= self.reserved_generation
            or self.expires_at is not None
            and type(self.expires_at) is not str
        ):
            raise ValueError("Invalid evaluations configuration snapshot")


class ConfigStoreError(RuntimeError):
    """Sanitized configuration store failure; never a stale-cache fallback."""


class StaleConfigWriteError(ConfigStoreError):
    """A newer reservation or already-applied token fenced this writer."""


def config_expired(expires_at: str | None) -> bool:
    """Retain historical naive-UTC and malformed-expiry behavior."""
    if not expires_at:
        return False
    try:
        expiry = datetime.fromisoformat(expires_at)
    except (ValueError, TypeError):
        return False
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)
    return expiry < datetime.now(timezone.utc)
