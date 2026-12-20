from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

from tldw_Server_API.app.core.Utils.provider_identity import canonical_provider_name

from .precedence import Resolved, resolve
from .types import ConfigParserLike


@dataclass(frozen=True)
class RAGConfig:
    vector_store_type: str
    default_llm_provider: str
    default_llm_model: str


def load_rag_config(
    config_parser: ConfigParserLike,
    env: Mapping[str, str] | None = None,
) -> RAGConfig:
    env_map: Mapping[str, str] = env if env is not None else os.environ

    vector_store_type = str(
        resolve(("RAG_VECTOR_STORE_TYPE",), env=env_map, blank_env=True).value
        or config_parser.get("RAG", "vector_store_type", fallback="chromadb")
    ).strip() or "chromadb"

    default_llm_provider = str(resolve_default_llm_provider(config_parser, env_map).value or "").strip() or "openai"
    default_llm_model = str(resolve_default_llm_model(config_parser, env_map).value or "").strip() or "gpt-4o-mini"

    return RAGConfig(
        vector_store_type=vector_store_type,
        default_llm_provider=default_llm_provider,
        default_llm_model=default_llm_model,
    )


def default_fts_level(
    config_parser: ConfigParserLike | None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Default RAG FTS level, lower-cased and not validated: env (blank included), else ``[RAG] default_fts_level``."""
    env_value = resolve(("RAG_DEFAULT_FTS_LEVEL",), env=env, blank_env=True).value
    if env_value is not None:
        return str(env_value).lower()
    configured = resolve((), (("RAG", "default_fts_level"),), config_parser=config_parser, blank_config=True).value
    return str(configured if configured is not None else "media").lower()


@dataclass(frozen=True)
class ContextualDefaults:
    include_parent_document: bool = False
    parent_max_tokens: int = 1200
    include_sibling_chunks: bool = False
    sibling_window: int = 1


def contextual_defaults(
    config_parser: ConfigParserLike | None,
    env: Mapping[str, str] | None = None,
) -> ContextualDefaults:
    """Contextual-retrieval request defaults: env first, then ``[RAG]``, then the literals.

    A non-integer value raises ``ValueError``.
    """
    from tldw_Server_API.app.core.config import _int_env_or_cfg

    def _env(key: str) -> str | None:
        return resolve((key,), env=env, blank_env=True).value

    def _cfg(option: str) -> str | None:
        return resolve((), (("RAG", option),), config_parser=config_parser, blank_config=True).value

    def _flag(key: str, option: str) -> bool:
        env_value = _env(key)
        if env_value is not None:
            return env_value.lower() == "true"
        return str(_cfg(option) or "false").lower() == "true"

    return ContextualDefaults(
        include_parent_document=_flag("RAG_INCLUDE_PARENT_DOCUMENT", "include_parent_document"),
        parent_max_tokens=_int_env_or_cfg(_env("RAG_PARENT_MAX_TOKENS"), _cfg("parent_max_tokens"), 1200),
        include_sibling_chunks=_flag("RAG_INCLUDE_SIBLING_CHUNKS", "include_sibling_chunks"),
        sibling_window=_int_env_or_cfg(_env("RAG_SIBLING_WINDOW"), _cfg("sibling_window"), 1),
    )


def default_llm_provider_env(env: Mapping[str, str] | None = None) -> str | None:
    """The environment layer alone: the live ``RAG_DEFAULT_LLM_PROVIDER`` text, blank kept, ``None`` when unset."""
    return resolve(("RAG_DEFAULT_LLM_PROVIDER",), env=env, blank_env=True).value


def default_llm_model_env(env: Mapping[str, str] | None = None) -> str | None:
    """The environment layer alone: the live ``RAG_DEFAULT_LLM_MODEL`` text, blank kept, ``None`` when unset."""
    return resolve(("RAG_DEFAULT_LLM_MODEL",), env=env, blank_env=True).value


def _resolve_default_llm(
    from_env: str | None, key: str, option: str, config_parser: ConfigParserLike | None
) -> Resolved:
    if from_env and from_env.strip():
        return Resolved(from_env, "env", key)
    return resolve((), (("RAG", option),), config_parser=config_parser, blank_config=True)


def resolve_default_llm_provider(config_parser: ConfigParserLike | None, env: Mapping[str, str] | None = None) -> Resolved:
    """A non-blank env ``RAG_DEFAULT_LLM_PROVIDER``, then ``[RAG] default_llm_provider`` as stored (blank stays blank).

    A blank or whitespace-only env value falls through to config (a non-blank one is returned unstripped). Nothing is validated or defaulted here.
    """
    return _resolve_default_llm(default_llm_provider_env(env), "RAG_DEFAULT_LLM_PROVIDER", "default_llm_provider", config_parser)


def resolve_default_llm_model(config_parser: ConfigParserLike | None, env: Mapping[str, str] | None = None) -> Resolved:
    """A non-blank env ``RAG_DEFAULT_LLM_MODEL``, then ``[RAG] default_llm_model`` as stored (blank stays blank)."""
    return _resolve_default_llm(default_llm_model_env(env), "RAG_DEFAULT_LLM_MODEL", "default_llm_model", config_parser)


def resolve_grader_settings(
    parser: ConfigParserLike,
    env: Mapping[str, str],
    file_default_provider: str,
    default_provider: str,
) -> dict[str, str | None]:
    """Expose each grader's provider and model, preserving the model's provider across env overrides."""
    settings = {}
    for stage in ("grading", "groundedness", "utility"):
        provider_key, model_key = f"RAG_{stage.upper()}_PROVIDER", f"RAG_{stage.upper()}_MODEL"
        provider_option = (("RAG", f"{stage}_provider"),)
        provider = resolve((provider_key,), provider_option, config_parser=parser, env=env).value
        model = resolve((model_key,), (("RAG", f"{stage}_model"),), config_parser=parser, env=env)
        file_provider = resolve((), provider_option, config_parser=parser).value or file_default_provider
        changed_provider = canonical_provider_name(file_provider) != canonical_provider_name(provider or default_provider)
        settings[provider_key] = provider
        settings[model_key] = None if model.source == "config" and changed_provider else model.value
    return settings


def resolve_rag_llm_settings(
    parser: ConfigParserLike,
    env: Mapping[str, str],
    default_api: str,
) -> dict[str, str | None]:
    """Expose default and per-grader RAG LLM settings, preserving model/provider provenance across env overrides."""
    configured_rag_provider = parser.get("RAG", "default_llm_provider", fallback=None)
    resolved_rag_provider = resolve_default_llm_provider(parser, env=env)
    rag_default_llm_provider = resolved_rag_provider.value
    resolved_rag_model = resolve_default_llm_model(parser, env=env)
    rag_default_llm_model = resolved_rag_model.value
    file_default_provider = str(configured_rag_provider or "").strip() or default_api
    effective_default_provider = str(rag_default_llm_provider or "").strip() or default_api
    if (
        resolved_rag_provider.source == "env"
        and resolved_rag_model.source != "env"
        and canonical_provider_name(file_default_provider)
        != canonical_provider_name(rag_default_llm_provider or "")
    ):
        # Preserve model/provider provenance before environment merging loses it.
        # Generation resolves the selected provider's own configured model.
        rag_default_llm_model = None
    return {
        "RAG_DEFAULT_LLM_PROVIDER": rag_default_llm_provider,
        "RAG_DEFAULT_LLM_MODEL": rag_default_llm_model,
        **resolve_grader_settings(
            parser,
            env,
            file_default_provider,
            effective_default_provider,
        ),
    }


def claims_monitoring_system_user_id_env() -> str | None:
    return resolve(("CLAIMS_MONITORING_SYSTEM_USER_ID",), blank_env=True).value
