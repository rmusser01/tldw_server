from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from .precedence import resolve
from .types import ConfigParserLike

_TRUE_VALUES = {"1", "true", "yes", "y", "on"}
_FALSE_VALUES = {"0", "false", "no", "n", "off"}


@dataclass
class ExternalProviderConfig:
    """Settings for an OpenAI-compatible transcription provider."""

    base_url: str
    api_key: str | None = field(default=None, repr=False)
    model: str = "whisper-1"
    timeout: float = 300.0
    max_retries: int = 3
    verify_ssl: bool = True
    custom_headers: dict[str, str] | None = field(default=None, repr=False)
    response_format: str = "json"
    temperature: float = 0.0
    language: str | None = None
    prompt: str | None = field(default=None, repr=False)


def get_qwen2audio_max_new_tokens(explicit: int | None = None) -> int:
    """Resolve Qwen2Audio max_new_tokens from explicit arg, env var, or default."""
    if isinstance(explicit, int) and not isinstance(explicit, bool) and explicit > 0:
        return explicit
    raw_env = resolve(("QWEN2AUDIO_MAX_NEW_TOKENS",), default="1024").value
    if raw_env:
        try:
            parsed = int(str(raw_env).strip())
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return 1024


def load_external_stt_config(
    config_parser: ConfigParserLike,
    provider_name: str,
    env: Mapping[str, str] | None = None,
) -> ExternalProviderConfig | None:
    """Resolve a named provider per field, reporting invalid options without their values."""
    prefix = f"EXTERNAL_TRANSCRIPTION_{provider_name.upper()}_"
    section = f"external_providers.{provider_name}"

    def setting(key: str, default: str = "") -> str:
        value = resolve(
            (prefix + key.upper(),),
            ((section, key),),
            config_parser=config_parser,
            env=env,
            default=default,
        ).value
        return str(value).strip()

    base_url = setting("base_url")
    if not base_url:
        return None

    def number(key: str, default: str) -> float:
        try:
            value = float(setting(key, default))
        except ValueError:
            raise ValueError(f"Invalid external STT {key}") from None
        if not math.isfinite(value):
            raise ValueError(f"Invalid external STT {key}")
        return value

    timeout = number("timeout", "300")
    if timeout <= 0:
        raise ValueError("Invalid external STT timeout")
    temperature = number("temperature", "0")
    if not 0 <= temperature <= 2:
        raise ValueError("Invalid external STT temperature")
    try:
        max_retries = int(setting("max_retries", "3"))
    except ValueError:
        raise ValueError("Invalid external STT max_retries") from None
    if max_retries < 0:
        raise ValueError("Invalid external STT max_retries")
    verify = setting("verify_ssl", "true").lower()
    if verify not in _TRUE_VALUES and verify not in _FALSE_VALUES:
        raise ValueError("Invalid external STT verify_ssl")
    response_format = setting("response_format", "json")
    if response_format not in {"json", "text", "srt", "verbose_json", "vtt"}:
        raise ValueError("Invalid external STT response_format")

    return ExternalProviderConfig(
        base_url=base_url,
        api_key=setting("api_key") or None,
        model=setting("model", "whisper-1"),
        timeout=timeout,
        max_retries=max_retries,
        verify_ssl=verify in _TRUE_VALUES,
        response_format=response_format,
        temperature=temperature,
        language=setting("language") or None,
        prompt=setting("prompt") or None,
    )


@dataclass(frozen=True)
class STTConfig:
    ws_control_v2_enabled: bool
    paused_audio_queue_cap_seconds: float
    overflow_warning_interval_seconds: float
    transcript_diagnostics_enabled: bool
    delete_audio_after_success: bool
    audio_retention_hours: float
    redact_pii: bool
    allow_unredacted_partials: bool
    redact_categories: list[str]


def _get_raw(
    config_parser: ConfigParserLike,
    env_map: Mapping[str, str],
    env_keys: tuple[str, ...],
    options: tuple[str, ...],
    default: str,
) -> str:
    locations = [(section, option) for section in ("STT_Settings", "STT-Settings") for option in options]
    return str(resolve(env_keys, locations, config_parser=config_parser, env=env_map, default=default).value)


def _parse_bool(raw: object, default: bool) -> bool:
    text = str(raw).strip().lower()
    if not text:
        return default
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    return default


def _parse_nonnegative_float(raw: object, default: float) -> float:
    text = str(raw).strip()
    if not text:
        return default
    try:
        value = float(text)
    except (TypeError, ValueError):
        return default
    if value < 0.0:
        return default
    return value


def _parse_string_list(raw: object, default: list[str] | None = None) -> list[str]:
    default_items = list(default or [])
    if raw is None:
        return default_items

    items: list[str]
    if isinstance(raw, (list, tuple, set)):
        items = [str(item) for item in raw]
    else:
        text = str(raw).strip()
        if not text:
            return default_items
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except (TypeError, ValueError, json.JSONDecodeError):
                parsed = None
            if isinstance(parsed, list):
                items = [str(item) for item in parsed]
            else:
                items = [text]
        else:
            items = text.split(",")

    normalized: list[str] = []
    seen: set[str] = set()
    for item in items:
        value = str(item).strip().lower()
        if not value or value in seen:
            continue
        normalized.append(value)
        seen.add(value)
    return normalized


def load_stt_config(
    config_parser: ConfigParserLike,
    env: Mapping[str, str] | None = None,
) -> STTConfig:
    env_map: Mapping[str, str] = env if env is not None else os.environ

    ws_control_v2_enabled = _parse_bool(
        _get_raw(
            config_parser,
            env_map,
            ("STT_WS_CONTROL_V2_ENABLED",),
            ("ws_control_v2_enabled",),
            "false",
        ),
        False,
    )
    paused_audio_queue_cap_seconds = _parse_nonnegative_float(
        _get_raw(
            config_parser,
            env_map,
            ("STT_PAUSED_AUDIO_QUEUE_CAP_SECONDS",),
            ("paused_audio_queue_cap_seconds",),
            "2.0",
        ),
        2.0,
    )
    overflow_warning_interval_seconds = _parse_nonnegative_float(
        _get_raw(
            config_parser,
            env_map,
            ("STT_OVERFLOW_WARNING_INTERVAL_SECONDS",),
            ("overflow_warning_interval_seconds",),
            "5.0",
        ),
        5.0,
    )
    transcript_diagnostics_enabled = _parse_bool(
        _get_raw(
            config_parser,
            env_map,
            ("STT_TRANSCRIPT_DIAGNOSTICS_ENABLED",),
            ("transcript_diagnostics_enabled",),
            "false",
        ),
        False,
    )
    delete_audio_after_success = _parse_bool(
        _get_raw(
            config_parser,
            env_map,
            ("STT_DELETE_AUDIO_AFTER_SUCCESS", "STT_DELETE_AUDIO_AFTER"),
            ("delete_audio_after_success", "delete_audio_after"),
            "true",
        ),
        True,
    )
    audio_retention_hours = _parse_nonnegative_float(
        _get_raw(
            config_parser,
            env_map,
            ("STT_AUDIO_RETENTION_HOURS",),
            ("audio_retention_hours",),
            "0.0",
        ),
        0.0,
    )
    redact_pii = _parse_bool(
        _get_raw(
            config_parser,
            env_map,
            ("STT_REDACT_PII",),
            ("redact_pii",),
            "false",
        ),
        False,
    )
    allow_unredacted_partials = _parse_bool(
        _get_raw(
            config_parser,
            env_map,
            ("STT_ALLOW_UNREDACTED_PARTIALS",),
            ("allow_unredacted_partials",),
            "false",
        ),
        False,
    )
    redact_categories = _parse_string_list(
        _get_raw(
            config_parser,
            env_map,
            ("STT_REDACT_CATEGORIES",),
            ("redact_categories",),
            "",
        ),
        [],
    )

    return STTConfig(
        ws_control_v2_enabled=ws_control_v2_enabled,
        paused_audio_queue_cap_seconds=paused_audio_queue_cap_seconds,
        overflow_warning_interval_seconds=overflow_warning_interval_seconds,
        transcript_diagnostics_enabled=transcript_diagnostics_enabled,
        delete_audio_after_success=delete_audio_after_success,
        audio_retention_hours=audio_retention_hours,
        redact_pii=redact_pii,
        allow_unredacted_partials=allow_unredacted_partials,
        redact_categories=redact_categories,
    )
