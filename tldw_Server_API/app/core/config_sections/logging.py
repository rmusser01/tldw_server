from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from .precedence import resolve
from .types import ConfigParserLike

_SYSTEM_LOG_ENV_KEYS = {
    "system_log_file_path": ("SYSTEM_LOG_FILE_PATH", "LOG_SYSTEM_LOG_FILE_PATH"),
    "system_log_file_max_entries": ("SYSTEM_LOG_FILE_MAX_ENTRIES", "LOG_SYSTEM_LOG_FILE_MAX_ENTRIES"),
}
_LOGURU_LEVELS = frozenset({
    "TRACE",
    "DEBUG",
    "INFO",
    "SUCCESS",
    "WARNING",
    "ERROR",
    "CRITICAL",
})


def normalize_startup_log_level(value: str | None) -> str:
    """Return a valid Loguru startup level, defaulting to INFO."""
    normalized = (value or "INFO").strip().upper()
    return normalized if normalized in _LOGURU_LEVELS else "INFO"


def configured_log_level(parser: ConfigParserLike) -> str:
    """Use the shared logging precedence and validate the selected Loguru threshold."""
    return normalize_startup_log_level(load_logging_config(parser).log_level)


@dataclass(frozen=True)
class LoggingConfig:
    log_level: str
    log_file: str
    log_metrics_file: str
    backup_count: int
    system_log_file_path: str
    system_log_file_max_entries: int


def _env_keys_for(option: str) -> tuple[str, ...]:
    """Return canonical and legacy environment keys for a logging option."""
    if option in _SYSTEM_LOG_ENV_KEYS:
        return _SYSTEM_LOG_ENV_KEYS[option]

    env_key = option.upper()
    if env_key.startswith("LOG_"):
        return (env_key, f"LOG_{env_key}")
    return (f"LOG_{env_key}",)


def _get_raw(
    config_parser: ConfigParserLike,
    env_map: Mapping[str, str],
    option: str,
    default: str,
) -> str:
    """Return the first non-empty env override, parser value, or default."""
    env_keys = _env_keys_for(option)
    resolved = resolve(env_keys, (("Logging", option),), config_parser=config_parser, env=env_map, default=default)
    return str(resolved.value).strip() or default


def _parse_int(raw: object, default: int) -> int:
    """Parse an integer value, returning the default for malformed input."""
    text = str(raw).strip()
    if not text:
        return default
    try:
        return int(text)
    except (TypeError, ValueError):
        return default


def load_logging_config(
    config_parser: ConfigParserLike,
    env: Mapping[str, str] | None = None,
) -> LoggingConfig:
    env_map: Mapping[str, str] = env if env is not None else os.environ

    return LoggingConfig(
        log_level=_get_raw(config_parser, env_map, "log_level", "INFO"),
        log_file=_get_raw(config_parser, env_map, "log_file", "./Logs/tldw_app_logs.json"),
        log_metrics_file=_get_raw(config_parser, env_map, "log_metrics_file", "./Logs/tldw_metrics_logs.json"),
        backup_count=_parse_int(_get_raw(config_parser, env_map, "backup_count", "5"), 5),
        system_log_file_path=_get_raw(config_parser, env_map, "system_log_file_path", "Databases/system_logs.jsonl"),
        system_log_file_max_entries=_parse_int(
            _get_raw(config_parser, env_map, "system_log_file_max_entries", "5000"),
            5000,
        ),
    )
