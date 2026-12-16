"""Provider names and API keys from env and config, read at call time (TASK-13950.13; TASK-13950.14 adds the default provider)."""

import os
from collections.abc import Callable
from typing import Any, Optional

from tldw_Server_API.app.core.config import load_and_log_configs
from tldw_Server_API.app.core.custom_openai_providers import (
    custom_openai_api_key_env_keys,
    custom_openai_provider_number,
    custom_openai_section_name,
    iter_custom_openai_provider_names,
)
from tldw_Server_API.app.core.testing import is_test_mode

_BASE_SUPPORTED_PROVIDER_NAMES_LIST: list[str] = [
    "bedrock",
    "anthropic",
    "cohere",
    "deepseek",
    "google",
    "groq",
    "qwen",
    "huggingface",
    "mistral",
    "openai",
    "openrouter",
    "novita",
    "poe",
    "together",
    "llama.cpp",
    "kobold",
    "ollama",
    "ooba",
    "tabbyapi",
    "vllm",
    "local-llm",
    "aphrodite",
    "moonshot",
    "zai",
    "mlx",
]

ALL_SUPPORTED_PROVIDER_NAMES_LIST: list[str] = [
    *_BASE_SUPPORTED_PROVIDER_NAMES_LIST,
    *iter_custom_openai_provider_names(),
]


def _provider_env_keys(provider: str) -> tuple[str, ...]:
    number = custom_openai_provider_number(provider)
    if number is not None:
        return custom_openai_api_key_env_keys(number)
    normalized = provider.upper().replace(".", "_").replace("-", "_").removesuffix("_API")
    return (f"{normalized}_API_KEY",)


# Index names only. Values must reflect rotation on every call.
PROVIDER_KEY_ENV_NAMES = {name: _provider_env_keys(name) for name in ALL_SUPPORTED_PROVIDER_NAMES_LIST}


def _configured_key(provider: str, config: dict[str, Any]) -> str:
    number = custom_openai_provider_number(provider)
    if number is not None:
        custom_section = config.get(custom_openai_section_name(number))
        if isinstance(custom_section, dict) and (key := custom_section.get("api_key")):
            return key

    section = config.get(f"{provider}_api")
    if isinstance(section, dict) and (key := section.get("api_key")):
        return key

    keys = config.get("api_keys")
    value = keys.get(provider) if isinstance(keys, dict) else None
    return value if value is not None else ""


def get_api_keys(*, provider: str | None = None) -> dict[str, Optional[str]]:
    """Read one canonical provider for dispatch, or enumerate all providers for inventory."""
    names = ALL_SUPPORTED_PROVIDER_NAMES_LIST if provider is None else (provider,)
    config = None if provider is not None else (load_and_log_configs() or {})
    keys: dict[str, Optional[str]] = {}
    for name in names:
        env_names = PROVIDER_KEY_ENV_NAMES.get(name)
        if env_names is None:
            continue
        for env_name in env_names:
            value = os.getenv(env_name)
            if value is not None:
                keys[name] = value
                break
        else:
            if config is None:
                config = load_and_log_configs() or {}
            keys[name] = _configured_key(name, config)
    return keys


def config_default_llm_provider(
    config_data: dict[str, Any] | None = None,
) -> str | None:
    """Return the configured default provider without applying fallbacks."""

    cfg = load_and_log_configs() if config_data is None else config_data
    if not isinstance(cfg, dict):
        return None
    for section in ("llm_api_settings", "API"):
        section_data = cfg.get(section)
        if not isinstance(section_data, dict):
            continue
        value = section_data.get("default_api")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def get_default_provider(
    *,
    config_resolver: Callable[[], str | None] = config_default_llm_provider,
    test_mode_resolver: Callable[[], bool] = is_test_mode,
    fallback_provider: str = "openai",
) -> str:
    """Resolve the server default provider using the ordinary chat precedence."""

    configured = config_resolver()
    if isinstance(configured, str) and configured.strip():
        return configured.strip()
    environment = os.getenv("DEFAULT_LLM_PROVIDER")
    if isinstance(environment, str) and environment.strip():
        return environment.strip()
    if test_mode_resolver():
        return "local-llm"
    return str(fallback_provider or "").strip()
