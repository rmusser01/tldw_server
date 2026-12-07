from __future__ import annotations

import configparser
import os
from dataclasses import dataclass
from typing import Mapping

from .precedence import resolve
from .types import ConfigParserLike


@dataclass(frozen=True)
class ProvidersConfig:
    default_api: str
    default_provider: str


def load_providers_config(
    config_parser: ConfigParserLike,
    env: Mapping[str, str] | None = None,
) -> ProvidersConfig:
    env_map: Mapping[str, str] = env if env is not None else os.environ

    default_api = str(
        resolve(("DEFAULT_API",), env=env_map, blank_env=True).value
        or config_parser.get("API", "default_api", fallback="openai")
    ).strip() or "openai"

    default_provider = str(
        resolve(("DEFAULT_PROVIDER",), env=env_map, blank_env=True).value
        or config_parser.get("API", "default_provider", fallback=default_api)
    ).strip() or default_api

    return ProvidersConfig(default_api=default_api, default_provider=default_provider)


def local_provider_api_key(
    config: ConfigParserLike, option: str, *, env: Mapping[str, str] | None = None, fallback: str | None = None,
) -> str | None:
    """Read local credentials from environment aliases before the current or legacy INI section."""
    aliases = {"llama_api_key": "LLAMA_CPP_API_KEY", "tabby_api_key": "TABBYAPI_API_KEY"}
    names = (option.upper(), aliases[option]) if option in aliases else (option.upper(),)
    value = resolve(names, env=env).value
    if value is not None:
        return value
    for section in ("Local-API", "API"):
        if isinstance(config, configparser.RawConfigParser):
            value = config.get(section, option, raw=True, fallback=None)
        else:
            value = config.get(section, option, fallback=None)
        if value is not None:
            return value
    return fallback
