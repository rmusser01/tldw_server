"""
HyDE (Hypothetical Document Embeddings) utilities.

This module provides helpers to generate a hypothetical answer for a query
using a lightweight LLM and to compute its embedding for use in retrieval.
"""
import asyncio
import math
from collections.abc import Awaitable
from functools import partial
from numbers import Real
from typing import Any, Callable, Optional

from loguru import logger

from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal
from tldw_Server_API.app.core.Chat.bounded_daemon import (
    SYNC_ADAPTER_CALL_POOL,
    await_bounded_sync_call,
    await_owned_worker,
)
from tldw_Server_API.app.core.LLM_Calls.openai_credentials import (
    provider_credential_base_url as _credential_base_url,  # agentic_execution imports this name from here
)


def _hyde_instruction_prompt() -> str:
    """Build retrieval-oriented HyDE instructions without duplicating input."""
    return (
        "You are helping with retrieval. Write a concise, factual, neutral "
        "paragraph (2-5 sentences) that likely answers this question. Avoid hedging, "
        "cite plausible entities, metrics, and terminology."
    )


def _hyde_prompt(query: str) -> str:
    """Build the legacy prompt that includes the query inline."""
    return f"{_hyde_instruction_prompt()}\n\nQuestion: {query}\n"


def _heuristic_hypothetical_answer(query: str) -> str:
    """Return the deterministic fallback used by optional HyDE generation."""
    return f"Summary: An explanation of '{query}' including key facts, definitions, examples, and typical metrics."


def _hyde_response_text(response: Any) -> str:
    """Coerce supported provider response shapes into HyDE text."""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        value = response.get("text") or response.get("content")
        return value if isinstance(value, str) else ""
    return ""


async def _mark_runtime_used_for_hyde(
    response: Any,
    *,
    credential_runtime: Any,
    handle: Any,
) -> None:
    """Mark credentials only after the provider returns usable, non-error text."""
    text = _hyde_response_text(response).strip()
    if not text or text.startswith("Error:"):
        raise RuntimeError("HyDE provider request failed")
    await credential_runtime.mark_used(handle)


def _generate_with_llm(prompt: str, provider: Optional[str], model: Optional[str]) -> Optional[str]:
    """Call the existing LLM utility to generate text.

    Uses Summarization_General_Lib.analyze() if available. Returns None on failure.
    """
    try:
        # Lazy import to avoid startup overhead
        import tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib as sgl

        class _LLMClient:
            def __init__(self, provider: Optional[str], model: Optional[str]):
                self.provider = (provider or "openai").strip()
                self.model = (model or "gpt-4o-mini").strip()

            def generate(self, prompt_text: str) -> str:
                try:
                    resp = sgl.analyze(
                        api_name=self.provider,
                        input_data="",
                        custom_prompt_arg=prompt_text,
                        api_key=None,
                        system_message=None,
                        temp=None,
                        model_override=self.model,
                        llm_surface="rag.auxiliary",
                    )
                    # sgl.analyze returns string content
                    if isinstance(resp, str):
                        return resp
                    # If dict-like, try common fields
                    if isinstance(resp, dict):
                        return resp.get("text") or resp.get("content") or str(resp)
                    return str(resp)
                except LLMPolicyRefusal:
                    raise  # a refusal is not a reason to fall back to the heuristic answer
                except Exception:  # pragma: no cover - defensive
                    logger.warning("HyDE LLM generation failed")
                    return ""

        client = _LLMClient(provider, model)
        out = client.generate(prompt)
        return out.strip() if isinstance(out, str) else None
    except LLMPolicyRefusal:
        raise
    except Exception:
        logger.debug("HyDE LLM utility unavailable")
        return None


def generate_hypothetical_answer(query: str, provider: Optional[str] = None, model: Optional[str] = None) -> str:
    """Generate a concise hypothetical answer for the query.

    Falls back to a heuristic template if LLM is unavailable.
    """
    text = _generate_with_llm(_hyde_prompt(query), provider, model)
    if text and len(text.split()) >= 5:
        return text
    return _heuristic_hypothetical_answer(query)


async def generate_hypothetical_answer_async(
    query: str,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    *,
    credential_runtime: Any,
    stage_metadata: dict[str, Any] | None = None,
) -> str:
    """Generate HyDE text with request-scoped credentials and fail closed."""
    effective_provider = (provider or "openai").strip().lower()
    effective_model = model.strip() if isinstance(model, str) and model.strip() else None
    try:
        import tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib as sgl

        handle = await credential_runtime.resolve(effective_provider, model=effective_model)
        response = await _run_sync_embedding_call(
            partial(
                sgl.analyze,
                api_name=str(getattr(handle, "provider", effective_provider) or effective_provider),
                input_data=query,
                custom_prompt_arg=_hyde_instruction_prompt(),
                api_key=handle.api_key,
                system_message=None,
                temp=None,
                model_override=effective_model,
                app_config=handle.app_config,
                credentials_resolved=True,
                provider_credentials=handle,
                raise_on_error=True,
            ),
            on_success=partial(
                _mark_runtime_used_for_hyde,
                credential_runtime=credential_runtime,
                handle=handle,
            ),
        )
        text = _hyde_response_text(response)
        if len(text.split()) >= 5:
            return text.strip()
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - optional stage degrades to heuristic
        _record_embedding_degraded(stage_metadata, exc)
        logger.warning("Runtime HyDE generation failed")
    return _heuristic_hypothetical_answer(query)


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


async def _resolve_runtime_embedding_call(
    credential_runtime: Any,
    provider: str,
    model: str | None,
) -> tuple[Any, dict[str, Any]]:
    """Resolve one hosted embedding call into explicit, fail-closed overrides."""
    from tldw_Server_API.app.core.Embeddings.async_embeddings import EmbeddingCredentialError

    handle = await credential_runtime.resolve(provider, model=model)
    api_key = getattr(handle, "api_key", None)
    if not isinstance(api_key, str) or not api_key.strip():
        raise EmbeddingCredentialError(provider)
    if str(provider or "").strip().lower() == "openai":
        from tldw_Server_API.app.core.LLM_Calls.openai_credentials import (
            OPENAI_EMBEDDING_RUNTIME_BOUNDARY_FLAG,
        )
        from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
            PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
        )

        return handle, {
            PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY: handle,
            OPENAI_EMBEDDING_RUNTIME_BOUNDARY_FLAG: True,
        }
    return handle, {
        "api_key_override": api_key,
        "base_url_override": _credential_base_url(handle),
        "credentials_resolved": True,
    }


def _record_embedding_degraded(stage_metadata: dict[str, Any] | None, exc: BaseException) -> None:
    """Record only bounded optional-stage failure metadata."""
    if stage_metadata is None:
        return
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatConfigurationError
    from tldw_Server_API.app.core.Embeddings.async_embeddings import (
        EmbeddingCredentialError,
        EmbeddingEndpointError,
    )
    from tldw_Server_API.app.core.Embeddings.provider_runtime import _EmbeddingsRequestRefused
    from tldw_Server_API.app.core.LLM_Calls.provider_results import ADMIN_POLICY_CODES

    detail = getattr(exc, "detail", None)
    # A runtime refusal names its code in the detail; that code wins over the status mapping below.
    detail_code = str(detail.get("error_code") or "") if isinstance(detail, dict) else ""
    code = str(
        getattr(exc, "policy_code", "") or getattr(exc, "code", "") or getattr(exc, "error_code", "") or detail_code
    )
    code = {
        "missing_credentials": "missing_provider_credentials",
        "configuration": "provider_configuration_invalid",
        "authentication": "invalid_provider_credentials",
    }.get(code, code)
    status_code = getattr(exc, "status_code", None)
    if isinstance(exc, EmbeddingCredentialError):
        code = "missing_provider_credentials"
    elif isinstance(exc, (EmbeddingEndpointError, _EmbeddingsRequestRefused)):
        code = "provider_configuration_invalid"
    elif isinstance(exc, ChatConfigurationError):
        code = str(getattr(exc, "error_code", "") or "provider_configuration_invalid")
    elif not detail_code and (code == "authentication" or status_code in {401, 403}):
        code = "invalid_provider_credentials"
    if code not in {
        "invalid_provider_credentials",
        "missing_provider_credentials",
        "provider_configuration_invalid",
        "credential_store_unavailable",
        "credential_scope_revoked",
        *ADMIN_POLICY_CODES,
    }:
        code = "provider_unavailable"
    stage_metadata.update(
        embedding_coverage="degraded",
        failure_code=code,
    )


async def _run_sync_embedding_call(
    call: Callable[[], Any],
    *,
    on_success: Callable[[Any], Awaitable[None]] | None = None,
) -> Any:
    """Drain provider work and success bookkeeping before cancellation escapes."""
    result = await await_bounded_sync_call(
        call,
        pool=SYNC_ADAPTER_CALL_POOL,
        exhaustion_message="RAG embedding adapter capacity is exhausted",
        on_cancel_result=on_success,
    )
    if on_success is not None:
        await await_owned_worker(on_success(result))
    return result


async def _mark_runtime_used_for_embeddings(
    embeddings: Any,
    *,
    credential_runtime: Any,
    handle: Any,
) -> None:
    """Mark runtime credentials used only after a usable vector is returned."""
    if handle is None:
        return
    from tldw_Server_API.app.core.Embeddings.async_embeddings import EmbeddingProviderError

    try:
        vector = embeddings[0]
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        if not isinstance(vector, (list, tuple)) or not vector:
            raise ValueError
        if not all(
            not isinstance(value, bool)
            and isinstance(value, Real)
            and math.isfinite(float(value))
            for value in vector
        ):
            raise ValueError
    except (AttributeError, IndexError, OverflowError, TypeError, ValueError):
        raise EmbeddingProviderError(
            str(getattr(handle, "provider", "") or "unknown"),
            code="provider_failure",
        ) from None
    await credential_runtime.mark_used(handle)


async def _embed_texts_via_runtime(
    texts: list[str],
    user_app_config: dict[str, Any],
    *,
    credential_runtime: Any = None,
    model_id_override: str | None = None,
    hosted_providers: frozenset[str] = frozenset({"openai"}),
    metadata: dict[str, Any] | None = None,
) -> list[list[float]]:
    """Embed ``texts`` through the embeddings runtime, which applies admin policy to every call (TASK-13950.222).

    Under a credential runtime a provider in ``hosted_providers`` runs on the caller's handle (Hugging Face only when
    its model spec names an endpoint; otherwise it runs in process). ``local_api`` always takes the selected
    deployment's endpoint and key. A refusal propagates. Any other runtime HTTP error becomes the type the engine
    raised on that path before: a typed provider error on the explicit path (a runtime with openai or local_api),
    else ``RuntimeError``.
    """
    from fastapi import HTTPException

    from tldw_Server_API.app.core.Embeddings import provider_runtime as _rt
    from tldw_Server_API.app.core.Embeddings.async_embeddings import EmbeddingProviderError

    if model_id_override and _embedding_model_spec_from_config(user_app_config, model_id_override) is None:
        # An override can come from user-writable collection metadata: only a configured model may run (as the engine
        # required before), so no request can name a model, repository or provider the server never configured.
        raise ValueError("The selected embedding model is not configured")
    configured = _embedding_provider_from_config(user_app_config, model_id_override) or ""
    provider = "local_api" if configured == "local" else configured
    model = _embedding_model_from_config(user_app_config, model_id_override)
    api_key = api_url = handle = None
    if provider == "local_api":
        local_kwargs = _runtime_local_embedding_call_kwargs(user_app_config, configured, model_id_override)
        api_key, api_url = local_kwargs.get("api_key_override"), local_kwargs.get("base_url_override")
    elif credential_runtime is not None and provider in hosted_providers:
        spec = _embedding_model_spec_from_config(user_app_config, model_id_override)
        endpoint = spec.get("api_url") if isinstance(spec, dict) else getattr(spec, "api_url", None)
        if provider != "huggingface" or endpoint:
            handle, _ = await _resolve_runtime_embedding_call(credential_runtime, provider, model)
    explicit = credential_runtime is not None and provider in {"openai", "local_api"}
    mark = partial(_mark_runtime_used_for_embeddings, credential_runtime=credential_runtime, handle=handle)
    try:
        embeddings = await await_owned_worker(
            _rt.create_embeddings_batch_async(
                list(texts),
                provider,
                # Qualified, so a colon in the model name is not read as a provider prefix.
                f"{provider}:{model}" if provider and model else model,
                api_key=api_key,
                api_url=api_url,
                metadata=metadata,
                cache_scope_sensitive=explicit,
                credentials=handle,
            ),
            on_cancel_result=mark if handle is not None else None,
        )
    except HTTPException as exc:
        if _rt.is_embeddings_refusal(exc):
            raise
        if not explicit:
            raise RuntimeError("Embedding provider call failed") from None
        upstream_status = getattr(exc, "upstream_status_code", exc.status_code)
        code = "authentication" if upstream_status in {401, 403} else "provider_failure"
        raise EmbeddingProviderError(provider, code=code, status_code=upstream_status) from None
    if handle is not None:
        await await_owned_worker(mark(embeddings))
    return embeddings


async def embed_text(
    text: str,
    *,
    credential_runtime: Any = None,
    stage_metadata: dict[str, Any] | None = None,
) -> Optional[list]:
    """Create an embedding vector for text using the existing embeddings service.

    Returns a Python list (not numpy) for portability.
    """
    try:
        from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import get_embedding_config

        embeddings = await _embed_texts_via_runtime(
            [text],
            get_embedding_config(),
            credential_runtime=credential_runtime,
        )
        if embeddings and embeddings[0] is not None:
            vec = embeddings[0]
            if hasattr(vec, "tolist"):
                maybe_list = vec.tolist()
                if isinstance(maybe_list, list):
                    return maybe_list
                if isinstance(maybe_list, tuple):
                    return list(maybe_list)
                return None
            if isinstance(vec, (list, tuple)):
                return list(vec)
        return None
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _record_embedding_degraded(stage_metadata, exc)
        logger.warning("HyDE embedding failed")
        return None
