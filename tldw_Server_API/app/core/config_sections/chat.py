from __future__ import annotations

import configparser
import os
from collections.abc import Mapping
from dataclasses import dataclass

from loguru import logger

from tldw_Server_API.app.core.Utils.coercion import parse_bool

from .precedence import resolve
from .types import ConfigParserLike

_TRUE_VALUES = {"1", "true", "yes", "y", "on"}
_FALSE_VALUES = {"0", "false", "no", "n", "off"}


@dataclass(frozen=True)
class ChatConfig:
    enable_provider_fallback: bool
    max_base64_image_size_mb: int
    max_text_length_per_message: int
    max_messages_per_request: int
    max_images_per_request: int
    chat_stream_channel_maxsize: int
    chat_stream_include_metadata: bool
    chat_save_default: bool
    allow_autoswitch_to_openai: bool
    rate_limit_per_minute: int
    rate_limit_per_conversation_per_minute: int
    rate_limit_tokens_per_minute: int
    run_first_rollout_mode: str
    run_first_provider_allowlist: list[str]
    run_first_presentation_variant: str


def _get_raw(
    config_parser: ConfigParserLike,
    env_map: Mapping[str, str],
    *,
    env_keys: tuple[str, ...] = (),
    option: str,
    fallback_option: str | None = None,
    default: str,
) -> str:
    locations = [("Chat-Module", name) for name in (option, fallback_option) if name is not None]
    resolved = resolve(env_keys, locations, config_parser=config_parser, env=env_map, default=default)
    text = str(resolved.value)
    return text.strip() if resolved.source == "config" else text


def _parse_bool(raw: object, default: bool) -> bool:
    text = str(raw).strip().lower()
    if not text:
        return default
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    return default


def parse_chat_integer(
    raw: object,
    default: int,
    *,
    minimum: int,
    maximum: int | None = None,
    setting: str | None = None,
) -> int:
    """Validate chat integers and optionally diagnose a named setting without revealing its input."""
    try:
        value = default if raw is None else int(str(raw).strip())
    except ValueError:
        if setting:
            logger.warning("Invalid integer for {}. Using the default.", setting)
        value = default
    if value < minimum:
        if setting:
            logger.warning("{} is below its minimum. Using the minimum.", setting)
        return minimum
    if maximum is not None and value > maximum:
        if setting:
            logger.warning("{} exceeds its maximum. Using the maximum.", setting)
        return maximum
    return value


def _parse_csv(raw: object) -> list[str]:
    text = str(raw).strip()
    if not text:
        return []
    return [item.strip() for item in text.split(",") if item.strip()]


def load_chat_config(
    config_parser: ConfigParserLike,
    env: Mapping[str, str] | None = None,
) -> ChatConfig:
    env_map: Mapping[str, str] = env if env is not None else os.environ

    enable_provider_fallback = _parse_bool(
        _get_raw(
            config_parser,
            env_map,
            option="enable_provider_fallback",
            default="false",
        ),
        False,
    )
    max_base64_image_size_mb = parse_chat_integer(
        _get_raw(
            config_parser,
            env_map,
            env_keys=("CHAT_IMAGE_MAX_MB",),
            option="max_base64_image_size_mb",
            default="3",
        ),
        3,
        minimum=1,
    )
    max_text_length_per_message = parse_chat_integer(
        _get_raw(
            config_parser,
            env_map,
            option="max_text_length_per_message",
            default="400000",
        ),
        400000,
        minimum=1,
    )
    max_messages_per_request = parse_chat_integer(
        _get_raw(
            config_parser,
            env_map,
            option="max_messages_per_request",
            default="1000",
        ),
        1000,
        minimum=1,
    )
    max_images_per_request = parse_chat_integer(
        _get_raw(
            config_parser,
            env_map,
            option="max_images_per_request",
            default="10",
        ),
        10,
        minimum=0,
    )
    chat_stream_channel_maxsize = parse_chat_integer(
        _get_raw(
            config_parser,
            env_map,
            env_keys=("CHAT_STREAM_CHANNEL_MAXSIZE",),
            option="chat_stream_channel_maxsize",
            default="100",
        ),
        100,
        minimum=1,
    )
    chat_stream_include_metadata = _parse_bool(
        _get_raw(
            config_parser,
            env_map,
            env_keys=("CHAT_STREAM_INCLUDE_METADATA",),
            option="chat_stream_include_metadata",
            default="true",
        ),
        True,
    )
    chat_save_default = _parse_bool(
        _get_raw(
            config_parser,
            env_map,
            env_keys=("CHAT_SAVE_DEFAULT", "DEFAULT_CHAT_SAVE"),
            option="chat_save_default",
            fallback_option="default_save_to_db",
            default="false",
        ),
        False,
    )
    allow_autoswitch_to_openai = _parse_bool(
        _get_raw(
            config_parser,
            env_map,
            env_keys=("ALLOW_AUTOSWITCH_TO_OPENAI",),
            option="allow_autoswitch_to_openai",
            default="false",
        ),
        False,
    )
    rate_limit_per_minute = parse_chat_integer(
        _get_raw(
            config_parser,
            env_map,
            option="rate_limit_per_minute",
            default="60",
        ),
        60,
        minimum=1,
    )
    rate_limit_per_conversation_per_minute = parse_chat_integer(
        _get_raw(
            config_parser,
            env_map,
            option="rate_limit_per_conversation_per_minute",
            default="20",
        ),
        20,
        minimum=1,
    )
    rate_limit_tokens_per_minute = parse_chat_integer(
        _get_raw(
            config_parser,
            env_map,
            option="rate_limit_tokens_per_minute",
            default="100000",
        ),
        100000,
        minimum=1,
    )
    run_first_rollout_mode = str(
        _get_raw(
            config_parser,
            env_map,
            env_keys=("CHAT_RUN_FIRST_ROLLOUT_MODE",),
            option="run_first_rollout_mode",
            default="default_on",
        )
    ).strip() or "default_on"
    run_first_provider_allowlist = _parse_csv(
        _get_raw(
            config_parser,
            env_map,
            env_keys=("CHAT_RUN_FIRST_PROVIDER_ALLOWLIST",),
            option="run_first_provider_allowlist",
            default="",
        )
    )
    run_first_presentation_variant = str(
        _get_raw(
            config_parser,
            env_map,
            env_keys=("CHAT_RUN_FIRST_PRESENTATION_VARIANT",),
            option="run_first_presentation_variant",
            default="chat_phase2b_v1",
        )
    ).strip() or "chat_phase2b_v1"

    return ChatConfig(
        enable_provider_fallback=enable_provider_fallback,
        max_base64_image_size_mb=max_base64_image_size_mb,
        max_text_length_per_message=max_text_length_per_message,
        max_messages_per_request=max_messages_per_request,
        max_images_per_request=max_images_per_request,
        chat_stream_channel_maxsize=chat_stream_channel_maxsize,
        chat_stream_include_metadata=chat_stream_include_metadata,
        chat_save_default=chat_save_default,
        allow_autoswitch_to_openai=allow_autoswitch_to_openai,
        rate_limit_per_minute=rate_limit_per_minute,
        rate_limit_per_conversation_per_minute=rate_limit_per_conversation_per_minute,
        rate_limit_tokens_per_minute=rate_limit_tokens_per_minute,
        run_first_rollout_mode=run_first_rollout_mode,
        run_first_provider_allowlist=run_first_provider_allowlist,
        run_first_presentation_variant=run_first_presentation_variant,
    )


DEFAULT_MAX_REQUEST_SIZE_CHARS = 1_000_000


def load_chat_queued_execution(
    config_parser: ConfigParserLike | None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Resolve queued chat, treating an explicitly blank override as disabled."""
    value = resolve(
        ("CHAT_QUEUED_EXECUTION",),
        (("Chat-Module", "queued_execution"),),
        config_parser=config_parser,
        env=env,
        blank_env=True,
    ).value
    return parse_bool(value, default=False)


def max_request_size_chars(
    config_parser: ConfigParserLike | None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Chat request size limit in characters, read at call time.

    ``CHAT_REQUEST_MAX_SIZE`` when set and an integer, else ``[Chat-Module] max_request_size_chars``
    (or legacy alias ``max_request_size_bytes``) when an integer, else the default; each clamped to at least 1.
    """
    try:
        return max(1, int(resolve(("CHAT_REQUEST_MAX_SIZE",), env=env, blank_env=True).value or ""))
    except (TypeError, ValueError):
        pass
    try:
        raw = resolve(
            (),
            (("Chat-Module", "max_request_size_chars"), ("Chat-Module", "max_request_size_bytes")),
            config_parser=config_parser,
            blank_config=True,
        ).value
        return max(1, int(raw or ""))
    except (TypeError, ValueError, configparser.Error):
        return DEFAULT_MAX_REQUEST_SIZE_CHARS


def chat_max_tool_calls_cap_env(env: Mapping[str, str] | None = None) -> str | None:
    """Return the live ``CHAT_MAX_TOOL_CALLS_CAP`` override text, blank kept, ``None`` when unset."""
    return resolve(("CHAT_MAX_TOOL_CALLS_CAP",), env=env, blank_env=True).value


def provider_fallback_enabled_env() -> str | None:
    """An explicitly empty override disables provider fallback."""
    return resolve(("CHAT_ENABLE_PROVIDER_FALLBACK",), blank_env=True).value


def visual_state_tool_enabled() -> bool:
    value = resolve(("TLDW_VISUAL_STATE_TOOL_ENABLED",)).value
    return (value or "").strip().lower() == "true"


def streaming_max_response_size_bytes(
    chat_config: Mapping[str, object],
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve streaming max response size in bytes.

    Precedence:
      1. ``STREAMING_MAX_RESPONSE_SIZE_BYTES`` env var
      2. ``STREAMING_MAX_RESPONSE_SIZE_MB`` env var (converted to bytes)
      3. ``[Chat-Module] streaming_max_response_size_bytes``
      4. ``[Chat-Module] streaming_max_response_size_mb`` (converted to bytes)
      5. Default 10 MiB
    """
    default_bytes = 10 * 1024 * 1024

    def _parse_pos_int(raw: object, fallback: int) -> int:
        try:
            parsed = int(str(raw).strip())
            return max(1, parsed)
        except (TypeError, ValueError):
            return fallback

    raw_bytes = resolve(("STREAMING_MAX_RESPONSE_SIZE_BYTES",), env=env).value
    if raw_bytes is not None and raw_bytes.strip() != "":
        return _parse_pos_int(raw_bytes, default_bytes)

    raw_env_mb = resolve(("STREAMING_MAX_RESPONSE_SIZE_MB",), env=env).value
    if raw_env_mb is not None and raw_env_mb.strip() != "":
        return _parse_pos_int(raw_env_mb, 10) * 1024 * 1024

    cfg_bytes = chat_config.get("streaming_max_response_size_bytes")
    if cfg_bytes is not None and str(cfg_bytes).strip() != "":
        return _parse_pos_int(cfg_bytes, default_bytes)

    cfg_mb = chat_config.get("streaming_max_response_size_mb")
    if cfg_mb is not None and str(cfg_mb).strip() != "":
        return _parse_pos_int(cfg_mb, 10) * 1024 * 1024

    return default_bytes
