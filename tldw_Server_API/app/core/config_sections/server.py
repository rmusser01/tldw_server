from __future__ import annotations

import math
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


def acp_mcp_dns_cache_max_entries() -> int:
    raw = (resolve(("ACP_MCP_DNS_CACHE_MAX_ENTRIES",)).value or "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 2048


def chatops_webhook_max_body_bytes() -> int:
    raw = (resolve(("CHATOPS_WEBHOOK_MAX_BODY_BYTES",)).value or "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return 1_048_576


def prompt_studio_import_max_bytes() -> int:
    raw = (resolve(("PROMPT_STUDIO_IMPORT_MAX_BYTES",)).value or "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return 10 * 1024 * 1024


def document_zip_extraction_limits() -> tuple[int, int, int, float]:
    """Return validated positive ``(max_members, max_member_bytes, max_total_bytes, max_ratio)``."""

    def _pos_int(key: str, default: int) -> int:
        raw = (resolve((key,)).value or "").strip()
        if raw:
            try:
                parsed = int(raw)
                if parsed > 0:
                    return parsed
            except ValueError:
                pass
        return default

    def _pos_finite_float(key: str, default: float) -> float:
        raw = (resolve((key,)).value or "").strip()
        if raw:
            try:
                parsed = float(raw)
                if math.isfinite(parsed) and parsed > 0.0:
                    return parsed
            except ValueError:
                pass
        return default

    return (
        _pos_int("DOCUMENT_ZIP_MAX_MEMBERS", 1000),
        _pos_int("DOCUMENT_ZIP_MAX_MEMBER_BYTES", 25 * 1024 * 1024),
        _pos_int("DOCUMENT_ZIP_MAX_TOTAL_BYTES", 100 * 1024 * 1024),
        _pos_finite_float("DOCUMENT_ZIP_MAX_COMPRESSION_RATIO", 100.0),
    )
