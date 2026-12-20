# Translation Endpoint
# Provides text translation using configured LLM providers
#
from __future__ import annotations

import threading
from contextvars import copy_context
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from loguru import logger

import tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib as _Summarization_General_Lib
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    User,
    get_request_user,
    require_expected_user_if_present,
)
from tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps import get_prompts_db_for_user
from tldw_Server_API.app.api.v1.schemas.translate_schemas import (
    TranslateRequest,
    TranslateResponse,
)
from tldw_Server_API.app.core import config as server_config
from tldw_Server_API.app.core import config_llm_providers
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
from tldw_Server_API.app.core.LLM_Calls import adapter_utils, bounded_daemon
from tldw_Server_API.app.core.LLM_Calls.provider_identity import canonical_provider_name
from tldw_Server_API.app.core.Prompt_Management.service_prompts import (
    render_service_prompt_part,
    resolve_service_prompt,
)
from tldw_Server_API.app.core.Usage.llm_call_context import scoped_provider_credentials

router = APIRouter(tags=["Translation"])


def _translation_config() -> dict[str, Any]:
    """Fail closed on load errors instead of sending text to a fallback provider."""
    config = server_config.load_and_log_configs()
    if config is None:
        raise RuntimeError("Translation configuration unavailable")
    return config


def _get_default_provider(config: dict[str, Any] | None = None) -> str:
    """Honor the server default before legacy key discovery on unconfigured installs."""
    if config is None:
        config = _translation_config()
    configured = canonical_provider_name(
        config_llm_providers.config_default_llm_provider(config) or config.get("default_api") or ""
    )
    # The assembled snapshot supplies "openai" even when the option is absent.
    # Consult its cached source only for that ambiguous value.
    if configured == "openai" and not server_config.load_comprehensive_config().has_option("API", "default_api"):
        configured = ""
    # Translation uses key discovery after the configured and environment defaults.
    provider = config_llm_providers.get_default_provider(
        config_resolver=lambda: configured,
        test_mode_resolver=lambda: False,
        fallback_provider="",
    )
    if provider:
        return canonical_provider_name(provider)
    for provider in ("openai", "anthropic", "openrouter", "groq", "deepseek"):
        api_key = adapter_utils.resolve_provider_api_key_from_config(provider, config)
        if isinstance(api_key, str) and api_key.strip():
            return provider
    return "openai"


def _public_model_name(model: str | None) -> str:
    """Do not disclose a local model path or endpoint as a model identifier."""
    name = (model or "").strip()
    if not name or name.startswith((".", "/", "~")) or "\\" in name or ":/" in name:
        return "unknown"
    return name


@router.post(
    "/translate",
    response_model=TranslateResponse,
    status_code=status.HTTP_200_OK,
    summary="Translate text to target language",
    dependencies=[Depends(require_expected_user_if_present)],
    responses={
        200: {"description": "Translation successful"},
        400: {"description": "Invalid request (text too long, etc.)"},
        500: {"description": "Translation failed (LLM error)"},
        503: {"description": "Translation service unavailable"},
    },
)
async def translate_text(
    request: TranslateRequest,
    current_user: User = Depends(get_request_user),
    db: PromptsDatabase = Depends(get_prompts_db_for_user),
) -> TranslateResponse:
    """
    Translate text to a target language using an LLM.

    ## Features

    - Supports translation to/from many languages
    - Uses the configured default API unless a provider is specified
    - Uses the selected provider's model unless a model is specified
    - Reports the adapter model in `model_used`, or `unknown` for private paths or missing identifiers
    - Preserves original formatting and tone
    - Auto-detects source language if not specified

    ## Supported Languages

    Any language supported by the underlying LLM model.
    Common options: English, Spanish, French, German, Chinese,
    Japanese, Korean, Portuguese, Russian, Arabic, and more.

    ## Rate Limits

    Subject to your LLM provider's rate limits and token quotas.
    Returns 503 when all shared synchronous adapter workers are busy.
    """
    logger.debug(
        "Translation request: {} chars to {}, user={}",
        len(request.text),
        request.target_language,
        getattr(current_user, "id", "?"),
    )

    context = copy_context()
    cancelled = threading.Event()
    try:
        # The bounded worker propagates cancellation instead of returning its discarded result.
        response: TranslateResponse = await bounded_daemon.await_bounded_sync_call(
            lambda: context.run(_translate_sync, request, db, cancelled),
            pool=bounded_daemon.SYNC_ADAPTER_CALL_POOL,
            exhaustion_message="Translation capacity is exhausted",
            cancel_event=cancelled,
        )
        return response
    except bounded_daemon.DaemonCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Translation service unavailable",
        ) from exc


def _translate_sync(
    request: TranslateRequest,
    db: PromptsDatabase,
    cancelled: threading.Event,
) -> TranslateResponse | None:
    """Keep prompt reads, configuration and analysis in the same admitted worker."""
    try:
        resolved = resolve_service_prompt(db, "media.text.translation")
    finally:
        close_connection = getattr(db, "close_connection", None)
        if callable(close_connection):
            close_connection()
    prompt = render_service_prompt_part(
        resolved.definition,
        "user_template",
        resolved.parts["user_template"],
        {"target_language": request.target_language, "text": request.text},
    )

    try:
        provider = canonical_provider_name(request.provider or "")
        model: str | None = (request.model or "").strip()
        options = {}
        if not provider or not model:
            config = None
            if not provider:
                config = _translation_config()
                provider = _get_default_provider(config)
            # Passing a server snapshot disables analyze's scoped credential lookup.
            # Keep an existing handle and its model settings together.
            credentials = scoped_provider_credentials(provider)
            if credentials is not None:
                options["provider_credentials"] = credentials
                config = credentials.app_config or {}
            else:
                if config is None:
                    config = _translation_config()
                options["app_config"] = config
            model = model or adapter_utils.resolve_provider_model(provider, config)

        if cancelled.is_set():
            return None
        result = _Summarization_General_Lib.analyze(
            api_name=provider,
            input_data=prompt,
            custom_prompt_arg=None,
            api_key=None,  # Uses configured key
            system_message=resolved.parts["system"],
            temp=0.3,  # Low temperature for consistent translation
            streaming=False,
            model_override=model,
            input_is_literal_text=True,
            **options,
        )

        # Check for error response
        if isinstance(result, str) and result.startswith("Error:"):
            logger.error("Translation failed")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Translation failed",
            )

        # Clean up the result (remove any leading/trailing whitespace)
        translated_text = result.strip() if isinstance(result, str) else str(result).strip()

        logger.debug(
            "Translation successful: {} chars -> {} chars",
            len(request.text),
            len(translated_text),
        )

        return TranslateResponse(
            translated_text=translated_text,
            detected_source_language=request.source_language,
            target_language=request.target_language,
            model_used=_public_model_name(model),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Unexpected translation error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Translation failed",
        ) from e


__all__ = ["router"]
