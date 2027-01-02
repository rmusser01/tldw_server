"""Provider and model resolution helpers for embeddings requests."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.Embeddings.request_types import (
    EmbeddingPolicyError,
    ProviderModelIntent,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Utils.egress import ConfiguredEndpointScope

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OPENAI_EMBEDDING_MODELS = frozenset(
    {
        "text-embedding-3-small",
        "text-embedding-3-large",
        "text-embedding-ada-002",
    }
)
HUGGINGFACE_MODEL_PREFIXES = (
    "sentence-transformers/",
    "BAAI/",
    "thenlper/",
    "intfloat/",
    "hkunlp/",
    "Qwen/",
    "microsoft/",
    "google/",
    "facebook/",
    "bert-",
    "roberta-",
    "xlm-",
    "distilbert-",
    "all-MiniLM-",
    "all-mpnet-",
)

ProviderGuesser = Callable[[str, str | None], str | None]


def split_provider_model(model: str) -> tuple[str | None, str]:
    """Split provider-qualified model IDs like ``openai:text-embedding-3-small``."""
    if not isinstance(model, str):
        return None, str(model)
    if ":" in model:
        prefix, rest = model.split(":", 1)
        prefix = prefix.strip().lower()
        rest = rest.strip()
        if prefix and rest:
            return prefix, rest
    return None, model


def resolve_provider_model(
    model: object | None,
    provider_header: object | None,
    *,
    settings_config: Mapping[str, object] | None,
    require_model: bool,
    guess_provider: ProviderGuesser | None = None,
) -> ProviderModelIntent:
    """Resolve the effective provider and unqualified model for an embeddings request."""
    requested_model = model if isinstance(model, str) else None
    requested_provider = provider_header if isinstance(provider_header, str) else None

    model_was_defaulted = False
    if model is None or (isinstance(model, str) and not model.strip()):
        if require_model:
            raise EmbeddingPolicyError("model_required", "Model is required")
        model = _default_model(settings_config)
        model_was_defaulted = True

    prefix_provider, stripped_model = split_provider_model(model)
    explicit_provider = _normalize_provider(provider_header)
    if explicit_provider:
        if prefix_provider and prefix_provider != explicit_provider:
            raise EmbeddingPolicyError(
                "provider_model_mismatch",
                f"Model provider prefix '{prefix_provider}' does not match provider '{explicit_provider}'",
                provider=explicit_provider,
                model=stripped_model,
            )
        return ProviderModelIntent(
            provider=explicit_provider,
            model=stripped_model,
            requested_provider=requested_provider,
            requested_model=requested_model,
            provider_was_explicit=True,
            model_was_provider_qualified=prefix_provider is not None,
        )

    if prefix_provider:
        return ProviderModelIntent(
            provider=prefix_provider,
            model=stripped_model,
            requested_provider=requested_provider,
            requested_model=requested_model,
            provider_was_explicit=False,
            model_was_provider_qualified=True,
        )

    # A defaulted model belongs to the configured provider, whatever its name looks like.
    resolved_provider = _configured_provider(settings_config) if model_was_defaulted else None
    if resolved_provider is None:
        resolved_provider = _heuristic_provider(stripped_model)
    if resolved_provider is None and guess_provider is not None:
        guessed_provider = guess_provider(stripped_model, None)
        if guessed_provider:
            resolved_provider = str(guessed_provider).lower()
    if resolved_provider is None:
        resolved_provider = "openai"

    return ProviderModelIntent(
        provider=resolved_provider,
        model=stripped_model,
        requested_provider=requested_provider,
        requested_model=requested_model,
        provider_was_explicit=False,
        model_was_provider_qualified=False,
    )


def _configured_provider(settings_config: Mapping[str, object] | None) -> str | None:
    if isinstance(settings_config, Mapping):
        return _normalize_provider(settings_config.get("embedding_provider"))
    return None


def _default_model(settings_config: Mapping[str, object] | None) -> object:
    if isinstance(settings_config, Mapping):
        return (
            settings_config.get("embedding_model")
            or settings_config.get("default_model_id")
            or DEFAULT_EMBEDDING_MODEL
        )
    return DEFAULT_EMBEDDING_MODEL


def _normalize_provider(provider_header: object | None) -> str | None:
    if not isinstance(provider_header, str):
        return None
    provider = provider_header.strip().lower()
    return provider or None


def _heuristic_provider(model: str) -> str | None:
    if model in OPENAI_EMBEDDING_MODELS:
        return None
    if "/" in model or model.startswith(HUGGINGFACE_MODEL_PREFIXES):
        return "huggingface"
    return None


__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "HUGGINGFACE_MODEL_PREFIXES",
    "OPENAI_EMBEDDING_MODELS",
    "ProviderGuesser",
    "resolve_provider_model",
    "split_provider_model",
]


def _embedding_provider_from_config(
    user_app_config: dict[str, Any],
    model_id_override: str | None = None,
) -> str | None:
    """Return the provider for the exact embedding model selected by a call."""
    raw_config = user_app_config.get("embedding_config") or user_app_config.get("EMBEDDING_CONFIG") or {}
    selected = str(model_id_override or raw_config.get("default_model_id") or "").strip()
    model_spec = _embedding_model_spec_from_config(user_app_config, model_id_override)
    provider = (
        model_spec.get("provider")
        if isinstance(model_spec, dict)
        else getattr(model_spec, "provider", None)
    )
    if provider:
        return str(provider).strip().lower()
    if ":" in selected:
        return selected.split(":", 1)[0].strip().lower() or None
    return None


def _embedding_model_from_config(
    user_app_config: dict[str, Any],
    model_id_override: str | None = None,
) -> str | None:
    """Return the user-facing model name selected by an embedding call."""
    raw_config = user_app_config.get("embedding_config") or user_app_config.get("EMBEDDING_CONFIG") or {}
    selected = str(model_id_override or raw_config.get("default_model_id") or "").strip()
    return selected.split(":", 1)[-1] or None


def _embedding_model_spec_from_config(
    user_app_config: dict[str, Any],
    model_id_override: str | None = None,
) -> Any:
    """Return the exact embedding model configuration selected by a call."""
    raw_config = user_app_config.get("embedding_config") or user_app_config.get("EMBEDDING_CONFIG") or {}
    models = raw_config.get("models") or {}
    selected = str(model_id_override or raw_config.get("default_model_id") or "").strip()
    if not selected:
        return None

    model_spec = models.get(selected)
    if model_spec is None and ":" in selected:
        model_spec = models.get(selected.split(":", 1)[1])
    if model_spec is None:
        bare = selected.split(":", 1)[-1]
        guessed_providers = (["huggingface"] if "/" in bare else []) + [
            "openai",
            "local_api",
        ]
        for guessed_provider in guessed_providers:
            model_spec = models.get(f"{guessed_provider}:{bare}")
            if model_spec is not None:
                break
        if model_spec is None:
            matches = [
                spec for key, spec in models.items() if str(key).endswith(f":{bare}")
            ]
            if len(matches) == 1:
                model_spec = matches[0]

    return model_spec


def _runtime_local_embedding_call_kwargs(
    user_app_config: dict[str, Any],
    provider: str | None,
    model_id_override: str | None = None,
) -> dict[str, Any]:
    """Build the exact selected local embedding deployment boundary."""
    normalized = str(provider or "").strip().lower()
    if normalized not in {"local", "local_api"}:
        return {}
    call_kwargs: dict[str, Any] = {"api_key_override": None, "credentials_resolved": True}
    model_spec = _embedding_model_spec_from_config(user_app_config, model_id_override)
    endpoint = model_spec.get("api_url") if isinstance(model_spec, dict) else getattr(model_spec, "api_url", None)
    api_key = model_spec.get("api_key") if isinstance(model_spec, dict) else getattr(model_spec, "api_key", None)
    if normalized == "local_api" and (not isinstance(endpoint, str) or not endpoint.strip()):
        from tldw_Server_API.app.core.Embeddings.async_embeddings import EmbeddingEndpointError

        raise EmbeddingEndpointError(normalized)
    if isinstance(endpoint, str) and endpoint.strip():
        call_kwargs["base_url_override"] = endpoint.strip()
        call_kwargs["api_key_override"] = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
    return call_kwargs


def configured_local_embedding_scope(endpoint: str) -> ConfiguredEndpointScope | None:
    """Return the ADR-030 egress scope for the operator's own local embedding server, or None.

    Trust comes only from the server's settings, read on every call. ``endpoint`` can fail the exact comparison but
    never supplies the origin. None leaves the ordinary egress policy in force.
    """
    # Imported on use: this module's importers rely on it staying free of config and network dependencies.
    from tldw_Server_API.app.core.config import settings
    from tldw_Server_API.app.core.Utils.egress import ConfiguredEndpointScope

    deployment = settings.get("EMBEDDING_CONFIG") or {}
    configured = deployment.get("embedding_api_url")
    if _configured_provider(deployment) != "local_api" or not configured or endpoint != configured:
        return None
    try:
        return ConfiguredEndpointScope.from_url(configured)
    except ValueError:
        # The URL itself can carry a password.
        logger.warning("[Embeddings] embedding_api_url is not a plain HTTP(S) URL; the default outbound policy applies")
        return None


def embedding_call_target(
    user_app_config: dict[str, Any],
    model_id_override: str | None = None,
) -> tuple[str, str | None, str | None, str | None]:
    """Return ``(provider, qualified model, api_key, api_url)`` for the embedding model a per-user config selects.

    Only a configured model may run: an override with no spec raises ``ValueError``. ``local`` runs as local_api, and
    local_api takes the selected deployment's endpoint and key; every other provider gets no key or URL here.
    """
    if model_id_override and _embedding_model_spec_from_config(user_app_config, model_id_override) is None:
        # An override can come from user-writable collection metadata: only a configured model may run (as the engine
        # required before), so no request can name a model, repository or provider the server never configured.
        raise ValueError("The selected embedding model is not configured")
    configured = _embedding_provider_from_config(user_app_config, model_id_override) or ""
    provider = "local_api" if configured == "local" else configured
    model = _embedding_model_from_config(user_app_config, model_id_override)
    # Qualified, so a colon in the model name is not read as a provider prefix.
    qualified = f"{provider}:{model}" if provider and model else model
    if provider != "local_api":
        return provider, qualified, None, None
    # The unmapped provider: a ``local`` spec without an endpoint runs in process, where local_api would raise.
    local_kwargs = _runtime_local_embedding_call_kwargs(user_app_config, configured, model_id_override)
    return provider, qualified, local_kwargs.get("api_key_override"), local_kwargs.get("base_url_override")
