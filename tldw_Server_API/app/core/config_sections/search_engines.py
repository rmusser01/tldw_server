"""Search-engine configuration helpers routed through ``config_sections`` (TASK-16360)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .precedence import resolve
from .types import ConfigParserLike

DEEPSEEK_DEFAULT_SEARCH_API_URL = "https://api.deepseek.com/v1/tools/search"


@dataclass(frozen=True)
class DeepSeekSearchConfig:
    api_key: str
    api_url: str
    need_content: str


@dataclass(frozen=True)
class DeepSeekSearchEnvOverrides:
    deepseek_search_api_key: str | None
    search_engine_api_key_deepseek: str | None
    deepseek_search_api_url: str | None
    search_engine_api_url_deepseek: str | None
    deepseek_search_need_content: str | None
    deepseek_api_key: str | None


def load_deepseek_search_config(
    config_parser: ConfigParserLike,
    env: Mapping[str, str] | None = None,
) -> DeepSeekSearchConfig:
    """Load DeepSeek search settings from env overrides then ``[Search-Engines]``."""
    api_key = (
        resolve(
            ("DEEPSEEK_SEARCH_API_KEY", "SEARCH_ENGINE_API_KEY_DEEPSEEK"),
            (("Search-Engines", "search_engine_api_key_deepseek"),),
            config_parser=config_parser,
            env=env,
            default="",
            blank_config=True,
        ).value
        or ""
    )
    api_url = (
        resolve(
            ("DEEPSEEK_SEARCH_API_URL", "SEARCH_ENGINE_API_URL_DEEPSEEK"),
            (("Search-Engines", "search_engine_api_url_deepseek"),),
            config_parser=config_parser,
            env=env,
            default=DEEPSEEK_DEFAULT_SEARCH_API_URL,
            blank_config=False,
        ).value
        or DEEPSEEK_DEFAULT_SEARCH_API_URL
    )
    need_content = (
        resolve(
            ("DEEPSEEK_SEARCH_NEED_CONTENT",),
            (("Search-Engines", "search_engine_deepseek_need_content"),),
            config_parser=config_parser,
            env=env,
            default="False",
            blank_config=False,
        ).value
        or "False"
    )
    return DeepSeekSearchConfig(
        api_key=str(api_key).strip(),
        api_url=str(api_url).strip() or DEEPSEEK_DEFAULT_SEARCH_API_URL,
        need_content=str(need_content).strip() or "False",
    )


def get_deepseek_search_env_overrides(
    env: Mapping[str, str] | None = None,
) -> DeepSeekSearchEnvOverrides:
    """Read live DeepSeek search environment overrides through ``config_sections``."""
    return DeepSeekSearchEnvOverrides(
        deepseek_search_api_key=resolve(("DEEPSEEK_SEARCH_API_KEY",), env=env, blank_env=True).value,
        search_engine_api_key_deepseek=resolve(("SEARCH_ENGINE_API_KEY_DEEPSEEK",), env=env, blank_env=True).value,
        deepseek_search_api_url=resolve(("DEEPSEEK_SEARCH_API_URL",), env=env, blank_env=True).value,
        search_engine_api_url_deepseek=resolve(("SEARCH_ENGINE_API_URL_DEEPSEEK",), env=env, blank_env=True).value,
        deepseek_search_need_content=resolve(("DEEPSEEK_SEARCH_NEED_CONTENT",), env=env, blank_env=True).value,
        deepseek_api_key=resolve(("DEEPSEEK_API_KEY",), env=env, blank_env=True).value,
    )


__all__ = [
    "DEEPSEEK_DEFAULT_SEARCH_API_URL",
    "DeepSeekSearchConfig",
    "DeepSeekSearchEnvOverrides",
    "get_deepseek_search_env_overrides",
    "load_deepseek_search_config",
]
