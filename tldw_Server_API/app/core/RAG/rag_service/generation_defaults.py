"""Resolve QA provider/model defaults without mixing models across providers."""

from typing import Any

from tldw_Server_API.app.core.LLM_Calls.adapter_utils import resolve_provider_model
from tldw_Server_API.app.core.LLM_Calls.provider_identity import canonical_provider_name
from tldw_Server_API.app.core.config_sections.rag import default_llm_model_env, default_llm_provider_env


def resolve_generation_defaults(
    config: dict[str, Any], provider: str | None = None, model: str | None = None
) -> tuple[str, str | None]:
    """Prefer explicit QA choices, otherwise inherit the configured Chat pair."""
    chat_settings = config.get("llm_api_settings") or config.get("API") or {}
    chat_provider = chat_settings.get("default_api") or config.get("default_api") or "openai"
    configured_rag_provider = str(config.get("RAG_DEFAULT_LLM_PROVIDER") or "").strip()
    configured_provider = canonical_provider_name(configured_rag_provider or chat_provider)
    rag_provider = (default_llm_provider_env() or "").strip() or configured_rag_provider
    default_provider = canonical_provider_name(rag_provider or chat_provider)
    # A provider-only environment override cannot inherit another provider's model.
    configured_model = config.get("RAG_DEFAULT_LLM_MODEL") if configured_provider == default_provider else ""
    rag_model = (default_llm_model_env() or "").strip() or str(configured_model or "").strip()
    selected_provider = canonical_provider_name((provider or "").strip() or default_provider)
    selected_model = (model or "").strip() or (
        rag_model if selected_provider == default_provider else None
    ) or resolve_provider_model(selected_provider, config)
    if not selected_model and selected_provider == "openai":
        selected_model = "gpt-4o-mini"
    return selected_provider, selected_model


def resolve_grading_config(
    prefix: str = "RAG_GRADING",
    provider: str | None = None,
    model: str | None = None,
    *,
    instance_provider: str | None = None,
    instance_model: str | None = None,
) -> tuple[str, str | None, float]:
    """Apply RAG, stage, constructor and per-call overrides without crossing provider boundaries."""
    from tldw_Server_API.app.core.config import load_and_log_configs

    try:
        config = load_and_log_configs() or {}
    except (ImportError, AttributeError, OSError, TypeError, ValueError):
        config = {}

    resolved_provider = canonical_provider_name(str(config.get("default_api") or "openai")) or "openai"
    models: dict[str, str] = {}
    for next_provider, next_model in (
        (config.get("RAG_DEFAULT_LLM_PROVIDER"), config.get("RAG_DEFAULT_LLM_MODEL")),
        (config.get(f"{prefix}_PROVIDER"), config.get(f"{prefix}_MODEL")),
        (instance_provider, instance_model),
        (provider, model),
    ):
        resolved_provider = canonical_provider_name(str(next_provider or "")) or resolved_provider
        if next_model and str(next_model).strip():
            models[resolved_provider] = str(next_model).strip()
    return resolved_provider, models.get(resolved_provider), 0.1
