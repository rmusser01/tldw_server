from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

from tldw_Server_API.app.core.Utils.coercion import parse_bool

from .precedence import resolve
from .types import ConfigParserLike


@dataclass(frozen=True)
class AudioConfig:
    default_tts_provider: str
    default_tts_voice: str
    local_tts_device: str


def load_audio_config(
    config_parser: ConfigParserLike,
    env: Mapping[str, str] | None = None,
) -> AudioConfig:
    env_map: Mapping[str, str] = env if env is not None else os.environ

    default_tts_provider = str(
        resolve(("TTS_DEFAULT_PROVIDER",), env=env_map, blank_env=True).value
        or config_parser.get("TTS-Settings", "default_tts_provider", fallback="openai")
    ).strip() or "openai"

    default_tts_voice = str(
        resolve(("TTS_DEFAULT_VOICE",), env=env_map, blank_env=True).value
        or config_parser.get("TTS-Settings", "default_tts_voice", fallback="shimmer")
    ).strip() or "shimmer"

    local_tts_device = str(
        resolve(("LOCAL_TTS_DEVICE",), env=env_map, blank_env=True).value
        or config_parser.get("TTS-Settings", "local_tts_device", fallback="cpu")
    ).strip() or "cpu"

    return AudioConfig(
        default_tts_provider=default_tts_provider,
        default_tts_voice=default_tts_voice,
        local_tts_device=local_tts_device,
    )


def audio_pack_asset_roots_env(env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Return explicit operator-approved audio pack asset roots from ``TLDW_AUDIO_PACK_ASSET_ROOTS``."""
    raw = resolve(("TLDW_AUDIO_PACK_ASSET_ROOTS",), env=env, blank_env=True).value or ""
    return tuple(entry for entry in raw.split(os.pathsep) if entry)


def speculative_voice_turn_config(
    env: Mapping[str, str] | None = None,
    *,
    default_rollout_percent: int = 0,
) -> tuple[bool, int]:
    """Return ``(server_enabled, rollout_percent)`` for speculative voice turn gating."""
    raw_enabled = resolve(("TLDW_VOICE_SPECULATIVE_TURN_ENABLED",), env=env, blank_env=True).value or "0"
    server_enabled = str(raw_enabled).strip().lower() in {"1", "true", "yes", "on"}
    raw_pct = resolve(("TLDW_VOICE_SPECULATIVE_ROLLOUT_PERCENT",), env=env, blank_env=True).value
    try:
        rollout_pct = int(raw_pct) if raw_pct is not None and str(raw_pct).strip() != "" else default_rollout_percent
    except (TypeError, ValueError):
        rollout_pct = default_rollout_percent
    return server_enabled, max(0, min(100, rollout_pct))


def voice_assistant_max_audio_bytes(default: int) -> int:
    raw = resolve(("VOICE_ASSISTANT_MAX_AUDIO_BYTES",)).value
    try:
        limit = int(raw) if raw is not None else default
    except ValueError:
        return default
    return limit if limit > 0 else default


def audio_studio_section_editor_enabled() -> bool:
    key = "TLDW_AUDIO_STUDIO_SECTION_EDITOR_ENABLED"
    return parse_bool(resolve((key,), blank_env=True).value, default=False, key=key)


def audiobook_artifact_quota_mb_env() -> str | None:
    return resolve(("AUDIOBOOK_ARTIFACT_QUOTA_MB",), blank_env=True).value


def audiobook_quota_recompute_env() -> str | None:
    return resolve(("AUDIOBOOK_QUOTA_RECOMPUTE",), blank_env=True).value
