from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve
from .types import ConfigParserLike

_FALSE_VALUES = {"0", "false", "no", "n", "off"}


@dataclass(frozen=True)
class ServerConfig:
    disable_cors: bool
    cors_allow_credentials: bool


def _get_raw(
    config_parser: ConfigParserLike,
    env_map: Mapping[str, str],
    env_key: str,
    option: str,
    default: str,
) -> str:
    """Return an environment override, parser value, or default for a server option."""
    resolved = resolve((env_key,), (("Server", option),), config_parser=config_parser, env=env_map, default=default)
    return str(resolved.value).strip() or default


def _parse_bool(raw: object, default: bool) -> bool:
    """Parse a boolean value with project-standard truthy tokens."""
    text = str(raw).strip().lower()
    if not text:
        return default
    if is_truthy(text):
        return True
    if text in _FALSE_VALUES:
        return False
    return default


def load_server_config(
    config_parser: ConfigParserLike,
    env: Mapping[str, str] | None = None,
) -> ServerConfig:
    env_map: Mapping[str, str] = env if env is not None else os.environ

    return ServerConfig(
        disable_cors=_parse_bool(
            _get_raw(config_parser, env_map, "DISABLE_CORS", "disable_cors", "false"),
            False,
        ),
        cors_allow_credentials=_parse_bool(
            _get_raw(
                config_parser,
                env_map,
                "CORS_ALLOW_CREDENTIALS",
                "cors_allow_credentials",
                "false",
            ),
            False,
        ),
    )


def stream_queue_maxsize() -> int:
    value = resolve(("STREAM_QUEUE_MAXSIZE",), blank_env=True).value
    return max(1, int(value)) if value is not None else 256


def resource_governor_policy_store_env() -> str | None:
    return resolve(("RG_POLICY_STORE",), blank_env=True).value


def recovery_directory_env() -> str | None:
    """Keep an explicitly empty directory distinct from an unconfigured fence."""
    return resolve(("TLDW_RECOVERY_DIR",), blank_env=True).value


def env_file_path_override() -> str | None:
    """Return the raw explicit runtime .env path selected by TLDW_ENV_FILE."""
    value = resolve(("TLDW_ENV_FILE",)).value
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def env_file_exclusive_flag() -> bool:
    """Return whether TLDW_ENV_FILE_EXCLUSIVE restricts loading to TLDW_ENV_FILE."""
    value = resolve(("TLDW_ENV_FILE_EXCLUSIVE",)).value
    return isinstance(value, str) and value.strip().lower() in {"1", "true", "yes", "on"}
