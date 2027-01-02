"""Public evaluation tiers and conversion to SQLite snapshots."""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from loguru import logger

from tldw_Server_API.app.core.DB_Management.evaluation_rate_limit_config_repo import StoredRateLimitConfig
from tldw_Server_API.app.core.Evaluations.config_manager import get_rate_limit_config


class UserTier(Enum):
    """User subscription tiers."""

    FREE = "free"
    BASIC = "basic"
    PREMIUM = "premium"
    ENTERPRISE = "enterprise"
    CUSTOM = "custom"


@dataclass
class RateLimitConfig:
    """Rate limit configuration for a user tier."""

    tier: UserTier
    evaluations_per_minute: int
    batch_evaluations_per_minute: int
    evaluations_per_day: int
    total_tokens_per_day: int
    burst_size: int

    @classmethod
    def for_tier(cls, tier: UserTier) -> "RateLimitConfig":
        """Get configuration for a tier from external config."""
        # Try to get configuration from external config first
        tier_config = get_rate_limit_config(tier.value)

        if tier_config:
            return cls(
                tier=tier,
                evaluations_per_minute=tier_config.evaluations_per_minute,
                batch_evaluations_per_minute=tier_config.batch_evaluations_per_minute,
                evaluations_per_day=tier_config.evaluations_per_day,
                total_tokens_per_day=tier_config.total_tokens_per_day,
                burst_size=tier_config.burst_size,
            )

        # Fallback to hardcoded defaults if external config not available
        fallback_configs = {
            UserTier.FREE: cls(
                tier=UserTier.FREE,
                evaluations_per_minute=10,
                batch_evaluations_per_minute=2,
                evaluations_per_day=100,
                total_tokens_per_day=100_000,
                burst_size=5,
            ),
            UserTier.BASIC: cls(
                tier=UserTier.BASIC,
                evaluations_per_minute=30,
                batch_evaluations_per_minute=5,
                evaluations_per_day=1000,
                total_tokens_per_day=1_000_000,
                burst_size=10,
            ),
            UserTier.PREMIUM: cls(
                tier=UserTier.PREMIUM,
                evaluations_per_minute=100,
                batch_evaluations_per_minute=20,
                evaluations_per_day=10000,
                total_tokens_per_day=10_000_000,
                burst_size=25,
            ),
            UserTier.ENTERPRISE: cls(
                tier=UserTier.ENTERPRISE,
                evaluations_per_minute=500,
                batch_evaluations_per_minute=100,
                evaluations_per_day=100000,
                total_tokens_per_day=100_000_000,
                burst_size=100,
            ),
            UserTier.CUSTOM: cls(
                tier=UserTier.CUSTOM,
                evaluations_per_minute=10,
                batch_evaluations_per_minute=2,
                evaluations_per_day=100,
                total_tokens_per_day=100_000,
                burst_size=5,
            ),
        }

        logger.warning(f"Using fallback configuration for tier {tier.value}")
        return fallback_configs.get(tier, fallback_configs[UserTier.FREE])


def encode_config(config: RateLimitConfig, expires_at: datetime | None) -> StoredRateLimitConfig:
    return StoredRateLimitConfig(
        config.tier.value,
        config.evaluations_per_minute,
        config.batch_evaluations_per_minute,
        config.evaluations_per_day,
        config.total_tokens_per_day,
        config.burst_size,
        expires_at.isoformat(sep=" ") if expires_at else None,
    )


def decode_config(config: StoredRateLimitConfig) -> RateLimitConfig:
    return RateLimitConfig(
        UserTier(config.tier),
        config.evaluations_per_minute,
        config.batch_evaluations_per_minute,
        config.evaluations_per_day,
        config.total_tokens_per_day,
        config.burst_size,
    )
