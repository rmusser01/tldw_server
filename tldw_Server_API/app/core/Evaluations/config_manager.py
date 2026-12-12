"""
Configuration management for Evaluations module.

Provides dynamic configuration loading and reloading from YAML files,
environment-specific overrides, and runtime configuration updates.
"""

import asyncio
import copy
import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml
from loguru import logger

from tldw_Server_API.app.core.config import get_config_section
from tldw_Server_API.app.core.config_paths import resolve_module_yaml
from tldw_Server_API.app.core.config_utils import (
    apply_default_sources,
    merge_config_layers,
    section_to_nested_dict,
)

_EVAL_CONFIG_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
    yaml.YAMLError,
)


@dataclass
class RateLimitTierConfig:
    """Rate limit configuration for a user tier."""
    tier: str
    evaluations_per_minute: int
    batch_evaluations_per_minute: int
    evaluations_per_day: int
    total_tokens_per_day: int
    burst_size: int
    description: str = ""

    @classmethod
    def from_dict(cls, tier_name: str, data: dict[str, Any]) -> "RateLimitTierConfig":
        """Create config from dictionary data."""
        return cls(
            tier=tier_name,
            evaluations_per_minute=data.get("evaluations_per_minute", 10),
            batch_evaluations_per_minute=data.get("batch_evaluations_per_minute", 2),
            evaluations_per_day=data.get("evaluations_per_day", 100),
            total_tokens_per_day=data.get("total_tokens_per_day", 100000),
            burst_size=data.get("burst_size", 5),
            description=data.get("description", "")
        )


@dataclass
class CircuitBreakerConfig:
    """Circuit breaker configuration for a provider."""
    provider: str
    failure_threshold: int
    success_threshold: int
    timeout_seconds: float
    recovery_timeout_seconds: float
    expected_exceptions: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, provider_name: str, data: dict[str, Any]) -> "CircuitBreakerConfig":
        """Create config from dictionary data."""
        return cls(
            provider=provider_name,
            failure_threshold=data.get("failure_threshold", 5),
            success_threshold=data.get("success_threshold", 2),
            timeout_seconds=data.get("timeout_seconds", 30.0),
            recovery_timeout_seconds=data.get("recovery_timeout_seconds", 60.0),
            expected_exceptions=data.get("expected_exceptions", ["Exception"])
        )


def _validate_numbers(*values: int | float) -> None:
    """Reject malformed numeric limits while retaining the existing integer and float inputs."""
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise ValueError("Expected numeric limit settings")


class EvaluationsConfigManager:
    """
    Manages configuration for the Evaluations module.

    Supports dynamic loading, environment overrides, and hot reloading.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        environment: Optional[str] = None,
        enable_hot_reload: bool = False
    ):
        """
        Initialize configuration manager.

        Args:
            config_path: Path to YAML configuration file
            environment: Environment name for overrides (dev, test, prod)
            enable_hot_reload: Whether to watch for config file changes
        """
        if config_path is None:
            env_path = os.getenv("EVALUATIONS_CONFIG_PATH")
            config_path = Path(env_path).expanduser() if env_path else resolve_module_yaml("evaluations")
        if config_path is None:
            config_path = Path("evaluations_config.yaml")

        self.config_path = Path(config_path)
        self.environment = environment or os.getenv("ENVIRONMENT", "development")
        self.enable_hot_reload = enable_hot_reload

        # Configuration cache
        self._config: dict[str, Any] = {}
        self._config_sources: dict[str, Any] = {}
        self._config_hash: Optional[str] = None
        self._last_loaded: Optional[datetime] = None
        self._lock = threading.RLock()
        # Serialize writers while allowing readers to use the previous revision during parsing.
        self._load_lock = threading.RLock()

        # Parsed configurations
        self._rate_limit_tiers: dict[str, RateLimitTierConfig] = {}
        self._circuit_breaker_configs: dict[str, CircuitBreakerConfig] = {}

        # Hot reload task
        self._reload_task: Optional[asyncio.Task] = None
        self._pending_hot_reload: bool = False

        # Load initial configuration
        self.load_config()

        if enable_hot_reload:
            self._schedule_hot_reload()

    def _schedule_hot_reload(self) -> None:
        """Start hot reload watcher when an event loop is available."""
        if self._reload_task is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning("Evaluations hot reload enabled but no running event loop; deferring watcher startup")
            self._pending_hot_reload = True
            return
        self._reload_task = loop.create_task(self._start_hot_reload())
        self._pending_hot_reload = False

    def ensure_hot_reload_started(self) -> None:
        """Public helper to start hot reload once a loop is running."""
        if not self.enable_hot_reload or self._reload_task is not None:
            return
        if not self._pending_hot_reload:
            return
        self._schedule_hot_reload()

    def load_config(self) -> bool:
        """Load changed inputs without disturbing the last successful revision on failure."""
        return self._load_config(force=False)

    def _load_config(self, *, force: bool) -> bool:
        """Hash and parse the same input bytes, then publish all views under the reader lock."""
        try:
            with self._load_lock:
                content = self.config_path.read_bytes()
                section = get_config_section("Evaluations")
                raw_env = os.getenv("EVALUATIONS_CONFIG_OVERRIDES")
                digest = hashlib.md5(content, usedforsecurity=False)
                digest.update(json.dumps([self.environment, section, raw_env], sort_keys=True).encode())
                new_hash = digest.hexdigest()
                if not force and self._config_hash == new_hash:
                    return True

                candidate = yaml.safe_load(content)
                if not isinstance(candidate, dict) or not candidate:
                    raise ValueError("Expected a non-empty evaluations configuration mapping")

                environment = candidate.get("environments", {}).get(self.environment, {})
                self._deep_merge(candidate, environment)
                overrides = yaml.safe_load(raw_env) if raw_env else {}
                if not isinstance(overrides, dict):
                    raise ValueError("EVALUATIONS_CONFIG_OVERRIDES must be a mapping")
                merged, sources = merge_config_layers(
                    [
                        ("yaml", candidate),
                        ("config", section_to_nested_dict(section)),
                        ("env", overrides),
                    ]
                )
                sources = apply_default_sources(merged, sources)
                tiers = self._parse_rate_limit_configs(merged)
                breakers = self._parse_circuit_breaker_configs(merged)
                loaded_at = datetime.now(timezone.utc)

                with self._lock:
                    self._config = merged
                    self._config_sources = sources
                    self._rate_limit_tiers = tiers
                    self._circuit_breaker_configs = breakers
                    self._last_loaded = loaded_at
                    self._config_hash = new_hash

            logger.info("Loaded evaluations configuration for {}", self.environment)
            return True
        except _EVAL_CONFIG_NONCRITICAL_EXCEPTIONS as exc:
            # YAML exceptions can contain raw settings or credentials.
            logger.bind(error_type=type(exc).__name__).error("Failed to load evaluations configuration")
            return False

    def _deep_merge(self, base: dict[str, Any], override: dict[str, Any]):
        """Recursively merge override config into base config."""
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_merge(base[key], value)
            else:
                base[key] = value

    @staticmethod
    def _parse_rate_limit_configs(config: dict[str, Any]) -> dict[str, RateLimitTierConfig]:
        """Build a complete tier view using existing defaults for omitted settings."""
        tiers = {}
        for name, data in config.get("rate_limiting", {}).get("tiers", {}).items():
            tier = RateLimitTierConfig.from_dict(name, data)
            _validate_numbers(
                tier.evaluations_per_minute,
                tier.batch_evaluations_per_minute,
                tier.evaluations_per_day,
                tier.total_tokens_per_day,
                tier.burst_size,
            )
            tiers[name] = tier
            removed = [key for key in ("max_cost_per_day", "max_cost_per_month") if key in data]
            if removed:
                logger.warning(
                    f"Ignoring {', '.join(removed)} in rate limit tier '{name}': evaluation cost caps were "
                    "removed; cap LLM spend with limits.llm_cost_per_day_usd / limits.llm_cost_per_month_usd "
                    "and USAGE_QUOTAS_ENABLED=true (Docs/Operations/Usage_Quotas.md)"
                )
        return tiers

    @staticmethod
    def _parse_circuit_breaker_configs(config: dict[str, Any]) -> dict[str, CircuitBreakerConfig]:
        """Build all provider views before any of them become visible."""
        breakers = {}
        for name, data in config.get("circuit_breakers", {}).get("providers", {}).items():
            breaker = CircuitBreakerConfig.from_dict(name, data)
            _validate_numbers(
                breaker.failure_threshold,
                breaker.success_threshold,
                breaker.timeout_seconds,
                breaker.recovery_timeout_seconds,
            )
            if not isinstance(breaker.expected_exceptions, list) or not all(
                isinstance(item, str) for item in breaker.expected_exceptions
            ):
                raise ValueError("expected_exceptions must be a list of names")
            breakers[name] = breaker
        return breakers

    async def _start_hot_reload(self):
        """Start hot reload task to watch for configuration changes."""
        logger.info("Starting configuration hot reload")

        while True:
            try:
                await asyncio.sleep(5)  # Check every 5 seconds

                self.load_config()  # Only a published revision can satisfy the unchanged-input check.
            except _EVAL_CONFIG_NONCRITICAL_EXCEPTIONS as e:
                logger.error(f"Hot reload error: {e}")
                await asyncio.sleep(30)  # Wait longer on error

    def get_config(self, path: str, default: Any = None) -> Any:
        """
        Get configuration value by dot-separated path.

        Args:
            path: Configuration path (e.g., "rate_limiting.global.default_tier")
            default: Default value if path not found

        Returns:
            Configuration value or default
        """
        with self._lock:
            current = self._config

            for key in path.split('.'):
                if isinstance(current, dict) and key in current:
                    current = current[key]
                else:
                    return default

            return current

    def get_rate_limit_tier_config(self, tier: str) -> Optional[RateLimitTierConfig]:
        """
        Get rate limit configuration for a tier.

        Args:
            tier: Tier name

        Returns:
            Tier configuration or None if not found
        """
        with self._lock:
            return self._rate_limit_tiers.get(tier)

    def get_all_rate_limit_tiers(self) -> dict[str, RateLimitTierConfig]:
        """Get all rate limit tier configurations."""
        with self._lock:
            return self._rate_limit_tiers.copy()

    def get_circuit_breaker_config(self, provider: str) -> Optional[CircuitBreakerConfig]:
        """
        Get circuit breaker configuration for a provider.

        Args:
            provider: Provider name

        Returns:
            Circuit breaker configuration or default if not found
        """
        with self._lock:
            config = self._circuit_breaker_configs.get(provider)
            if config is None:
                # Return default configuration
                default_data = self._config.get("circuit_breakers", {}).get("providers", {}).get("default", {})
                if default_data:
                    config = CircuitBreakerConfig.from_dict(provider, default_data)

            return config

    def get_all_circuit_breaker_configs(self) -> dict[str, CircuitBreakerConfig]:
        """Get all circuit breaker configurations."""
        with self._lock:
            return self._circuit_breaker_configs.copy()

    def update_tier_config(
        self,
        tier: str,
        updates: dict[str, Any],
        persist: bool = False
    ) -> bool:
        """
        Update rate limit tier configuration at runtime.

        Args:
            tier: Tier name
            updates: Configuration updates
            persist: Whether to save changes to file

        Returns:
            True if update successful
        """
        try:
            with self._load_lock, self._lock:
                if tier not in self._rate_limit_tiers:
                    logger.error(f"Unknown tier: {tier}")
                    return False

                # Update in-memory configuration
                tier_data = self._config.get("rate_limiting", {}).get("tiers", {}).get(tier, {})
                tier_data.update(updates)

                # Update parsed configuration
                self._rate_limit_tiers[tier] = RateLimitTierConfig.from_dict(tier, tier_data)

                if persist:
                    return self._persist_config()

                logger.info(f"Updated tier '{tier}' configuration: {updates}")
                return True

        except _EVAL_CONFIG_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Failed to update tier configuration: {e}")
            return False

    def _persist_config(self) -> bool:
        """Persist current configuration to file."""
        try:
            with open(self.config_path, 'w') as f:
                yaml.dump(self._config, f, default_flow_style=False, indent=2)

            logger.info(f"Configuration persisted to {self.config_path}")
            return True

        except _EVAL_CONFIG_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Failed to persist configuration: {e}")
            return False

    def get_status(self) -> dict[str, Any]:
        """
        Get configuration manager status.

        Returns:
            Status information
        """
        with self._lock:
            return {
                "config_path": str(self.config_path),
                "environment": self.environment,
                "last_loaded": self._last_loaded.isoformat() if self._last_loaded else None,
                "hot_reload_enabled": self.enable_hot_reload,
                "config_hash": self._config_hash,
                "rate_limit_tiers": list(self._rate_limit_tiers.keys()),
                "circuit_breaker_providers": list(self._circuit_breaker_configs.keys()),
                "config_sections": list(self._config.keys()) if self._config else []
            }

    def get_config_snapshot(self) -> dict[str, Any]:
        """Return a snapshot of the effective config and source tags."""
        with self._lock:
            return {
                "config": copy.deepcopy(self._config),
                "sources": copy.deepcopy(self._config_sources),
                "config_path": str(self.config_path),
            }

    def reload(self) -> bool:
        """Force reload configuration from file."""
        return self._load_config(force=True)

    def validate_config(self) -> list[str]:
        """
        Validate current configuration.

        Returns:
            List of validation errors (empty if valid)
        """
        with self._lock:
            config = self._config
        errors = []

        try:
            # Validate rate limiting configuration
            if "rate_limiting" not in config:
                errors.append("Missing 'rate_limiting' section")
            else:
                rate_config = config["rate_limiting"]

                if "tiers" not in rate_config:
                    errors.append("Missing 'rate_limiting.tiers' section")
                else:
                    for tier_name, tier_data in rate_config["tiers"].items():
                        if not isinstance(tier_data, dict):
                            errors.append(f"Invalid tier configuration: {tier_name}")
                            continue

                        required_fields = [
                            "evaluations_per_minute", "evaluations_per_day",
                            "total_tokens_per_day"
                        ]

                        for field in required_fields:
                            if field not in tier_data:
                                errors.append(f"Missing field '{field}' in tier '{tier_name}'")
                            elif not isinstance(tier_data[field], (int, float)):
                                errors.append(f"Invalid type for '{field}' in tier '{tier_name}'")

            # Validate circuit breaker configuration
            if "circuit_breakers" in config:
                cb_config = config["circuit_breakers"]
                if "providers" in cb_config:
                    for provider_name, provider_data in cb_config["providers"].items():
                        if not isinstance(provider_data, dict):
                            errors.append(f"Invalid circuit breaker configuration: {provider_name}")
                            continue

                        required_fields = ["failure_threshold", "timeout_seconds"]
                        for field in required_fields:
                            if field not in provider_data:
                                errors.append(f"Missing field '{field}' in circuit breaker '{provider_name}'")

        except _EVAL_CONFIG_NONCRITICAL_EXCEPTIONS as e:
            errors.append(f"Configuration validation error: {e}")

        return errors


# Global configuration manager instance
config_manager = EvaluationsConfigManager(
    environment=os.getenv("ENVIRONMENT", "development"),
    enable_hot_reload=os.getenv("ENABLE_CONFIG_HOT_RELOAD", "false").lower() == "true"
)

try:
    config_manager.ensure_hot_reload_started()
except _EVAL_CONFIG_NONCRITICAL_EXCEPTIONS:
    # Best-effort: avoid import-time crashes if no loop is running yet
    pass


# Convenience functions
def get_rate_limit_config(tier: str) -> Optional[RateLimitTierConfig]:
    """Get rate limit configuration for a tier."""
    return config_manager.get_rate_limit_tier_config(tier)


def get_circuit_breaker_config(provider: str) -> Optional[CircuitBreakerConfig]:
    """Get circuit breaker configuration for a provider."""
    return config_manager.get_circuit_breaker_config(provider)


def get_config_snapshot() -> dict[str, Any]:
    """Get the current evaluations config and source tags."""
    return config_manager.get_config_snapshot()


def get_config(path: str, default: Any = None) -> Any:
    """Get configuration value by path."""
    return config_manager.get_config(path, default)


def reload_config() -> bool:
    """Reload configuration from file."""
    return config_manager.reload()


def validate_config() -> list[str]:
    """Validate current configuration."""
    return config_manager.validate_config()
