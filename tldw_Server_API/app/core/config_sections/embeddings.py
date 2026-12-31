from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve
from .types import ConfigParserLike

_FALSE_VALUES = {"0", "false", "no", "n", "off"}


@dataclass(frozen=True)
class EmbeddingsConfig:
    embedding_provider: str
    embedding_model: str
    onnx_model_path: str
    model_dir: str
    embedding_api_url: str
    chunk_size: int
    overlap: int
    enable_contextual_chunking: bool
    contextual_llm_model: str
    sync_bridge_timeout_seconds: int
    sync_bridge_workers: int
    sync_bridge_max_inflight: int


def _env_keys_for(option: str) -> tuple[str, ...]:
    """Return canonical and legacy environment keys for an embeddings option."""
    env_key = option.upper()
    if env_key.startswith("EMBEDDING_"):
        return (env_key, f"EMBEDDING_{env_key}")
    return (f"EMBEDDING_{env_key}",)


def _get_raw(
    config_parser: ConfigParserLike,
    env_map: Mapping[str, str],
    option: str,
    default: str,
) -> str:
    """Return the first non-empty env override, parser value, or default."""
    env_keys = _env_keys_for(option)
    resolved = resolve(env_keys, (("Embeddings", option),), config_parser=config_parser, env=env_map, default=default)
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


def _get_int(
    config_parser: ConfigParserLike,
    env_map: Mapping[str, str],
    env_key: str,
    option: str,
    default: int,
) -> int:
    """Return an ``[Embeddings]`` integer whose env key is spelled ``EMBEDDINGS_*`` (not ``_env_keys_for``)."""
    resolved = resolve((env_key,), (("Embeddings", option),), config_parser=config_parser, env=env_map, default="")
    return _parse_int(resolved.value, default)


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


def load_embeddings_config(
    config_parser: ConfigParserLike,
    env: Mapping[str, str] | None = None,
) -> EmbeddingsConfig:
    env_map: Mapping[str, str] = env if env is not None else os.environ

    return EmbeddingsConfig(
        embedding_provider=_get_raw(config_parser, env_map, "embedding_provider", "huggingface"),
        embedding_model=_get_raw(config_parser, env_map, "embedding_model", "Qwen/Qwen3-Embedding-0.6B"),
        onnx_model_path=_get_raw(
            config_parser,
            env_map,
            "onnx_model_path",
            "./App_Function_Libraries/models/onnx_models/",
        ),
        model_dir=_get_raw(config_parser, env_map, "model_dir", "./App_Function_Libraries/models/embedding_models"),
        embedding_api_url=_get_raw(
            config_parser,
            env_map,
            "embedding_api_url",
            "http://localhost:8080/v1/embeddings",
        ),
        chunk_size=_parse_int(_get_raw(config_parser, env_map, "chunk_size", "400"), 400),
        overlap=_parse_int(_get_raw(config_parser, env_map, "overlap", "200"), 200),
        enable_contextual_chunking=_parse_bool(
            _get_raw(config_parser, env_map, "enable_contextual_chunking", "false"),
            False,
        ),
        contextual_llm_model=_get_raw(config_parser, env_map, "contextual_llm_model", "gpt-3.5-turbo"),
        # The synchronous-caller bridge, core/Embeddings/sync_loop_thread.py (TASK-13950.222).
        sync_bridge_timeout_seconds=_get_int(
            config_parser, env_map, "EMBEDDINGS_SYNC_BRIDGE_TIMEOUT_SECONDS", "sync_bridge_timeout_seconds", 300
        ),
        sync_bridge_workers=_get_int(config_parser, env_map, "EMBEDDINGS_SYNC_BRIDGE_WORKERS", "sync_bridge_workers", 4),
        sync_bridge_max_inflight=_get_int(
            config_parser, env_map, "EMBEDDINGS_SYNC_BRIDGE_MAX_INFLIGHT", "sync_bridge_max_inflight", 8
        ),
    )


def redis_reclaim_idle_ms() -> int:
    raw = resolve(("EMBEDDINGS_REDIS_RECLAIM_IDLE_MS",)).value
    return max(1, _parse_int(raw, 300_000))


_VECTOR_STORE_WRITE_DEFAULTS: dict[str, int] = {
    "RECORDS": 2048,
    "DIMENSIONS": 8192,
    "VALUES": 2_097_152,
    "TEXT_CHARS": 2_097_152,
}


def vector_store_write_limit(key: str, fallback: object = None) -> int:
    """Resolve a positive vector-store write ceiling from env or fallback settings."""
    default = _VECTOR_STORE_WRITE_DEFAULTS[key]
    if key == "RECORDS":
        raw = resolve(("VECTOR_STORE_MAX_RECORDS",)).value
    elif key == "DIMENSIONS":
        raw = resolve(("VECTOR_STORE_MAX_DIMENSIONS",)).value
    elif key == "VALUES":
        raw = resolve(("VECTOR_STORE_MAX_VALUES",)).value
    elif key == "TEXT_CHARS":
        raw = resolve(("VECTOR_STORE_MAX_TEXT_CHARS",)).value
    else:
        return default
    candidate = raw if raw is not None else fallback
    if candidate is None or isinstance(candidate, bool):
        return default
    parsed = _parse_int(candidate, default)
    return parsed if parsed > 0 else default
