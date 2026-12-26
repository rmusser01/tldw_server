# Document Insights Endpoint
# Generate AI-powered insights from document content using LLM
#
from __future__ import annotations

import asyncio
import functools
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Path, Request, status
from loguru import logger

import tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps as _Prompts_DB_Deps
import tldw_Server_API.app.api.v1.utils.cache as _cache
import tldw_Server_API.app.core.Chat.chat_helpers as _chat_helpers
import tldw_Server_API.app.core.Chat.chat_service as _chat_service
import tldw_Server_API.app.core.config as _config
import tldw_Server_API.app.core.config_llm_providers as _config_llm_providers
import tldw_Server_API.app.core.LLM_Calls.provider_metadata as _provider_metadata
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user, rbac_rate_limit
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.schemas.document_insights import (
    DocumentInsightsResponse,
    GenerateInsightsRequest,
    InsightCategory,
    InsightItem,
)
from tldw_Server_API.app.api.v1.utils.cache import (
    cache_response,
)
from tldw_Server_API.app.core.Chat.Chat_Deps import ChatConfigurationError
from tldw_Server_API.app.core.DB_Management.media_db.api import (
    get_latest_transcription,
)
from tldw_Server_API.app.core.LLM_Calls.gateway import perform_chat_api_call
from tldw_Server_API.app.core.LLM_Calls.provider_results import (
    ADMIN_REFUSAL_STATUS,
    PROVIDER_STREAM_ERROR_MESSAGES,
    raise_if_content_filtered,
)
from tldw_Server_API.app.core.LLM_Calls.structured_output import (
    StructuredOutputOptions,
    parse_structured_output,
)
from tldw_Server_API.app.core.Prompt_Management.document_insights import prepare_document_insights_prompt
from tldw_Server_API.app.core.Usage.llm_call_context import capture_llm_call_state, run_with_llm_call_state

router = APIRouter(tags=["Document Workspace"])

# Default maximum content length for analysis
DEFAULT_MAX_CONTENT_LENGTH = 5000


def _get_db_scope(db: Any) -> str:
    """Return a stable scope identifier for the active MediaDatabase."""
    return getattr(db, "db_path_str", None) or str(getattr(db, "db_path", ""))


def _build_insights_cache_key(
    media_id: int,
    request: GenerateInsightsRequest,
    *,
    user_id: str,
    db_scope: str,
    max_content_length: int,
    prompt_fingerprint: str,
) -> str:
    """Build cache key for insights based on media, user scope, and request params."""
    categories_str = ",".join(sorted(c.value for c in request.categories)) if request.categories else "all"
    model_str = request.model or "default"
    scope_str = f"user:{user_id}:db:{db_scope}"
    return (
        f"cache:/api/v1/media/{media_id}/insights:{scope_str}:"
        f"{categories_str}:{model_str}:maxlen:{max_content_length}:prompt:{prompt_fingerprint}"
    )


def _resolve_model(provider: str, model: str | None, app_config: dict[str, Any]) -> str | None:
    """Resolve the model to use for the provider."""
    if model:
        return model
    key = f"{provider.replace('-', '_').replace('.', '_')}_api"
    return (app_config.get(key) or {}).get("model")


def _normalize_insights(raw_insights: list[Any]) -> list[InsightItem]:
    """Normalize raw LLM insights into InsightItem list."""
    normalized: list[InsightItem] = []
    valid_categories = {c.value for c in InsightCategory}

    for item in raw_insights:
        if not isinstance(item, dict):
            continue

        category_raw = str(item.get("category") or "").strip().lower()
        if category_raw not in valid_categories:
            continue

        title = str(item.get("title") or "").strip()
        content = str(item.get("content") or "").strip()

        if not title or not content:
            continue

        confidence = item.get("confidence")
        if confidence is not None:
            try:
                confidence = max(0.0, min(1.0, float(confidence)))
            except (TypeError, ValueError):
                confidence = None

        normalized.append(
            InsightItem(
                category=InsightCategory(category_raw),
                title=title,
                content=content,
                confidence=confidence,
            )
        )

    return normalized


@router.post(
    "/{media_id:int}/insights",
    status_code=status.HTTP_200_OK,
    summary="Generate Document Insights",
    response_model=DocumentInsightsResponse,
    dependencies=[Depends(rbac_rate_limit("media.insights"))],
    responses={
        200: {"description": "Insights generated successfully"},
        404: {"description": "Media item not found"},
        422: {"description": "No content available for analysis"},
        429: {"description": "Rate limit exceeded"},
        500: {"description": "Server error (LLM call failed or response parsing error)"},
        503: {"description": "LLM service unavailable"},
    },
)
async def generate_document_insights(
    http_request: Request,
    media_id: int = Path(..., description="The ID of the media item"),
    request: GenerateInsightsRequest | None = None,
    db: Any = Depends(get_media_db_for_user),
    current_user: User = Depends(get_request_user),
) -> DocumentInsightsResponse:
    """
    Generate AI-powered insights from a document using an LLM.

    This endpoint analyzes the document content and extracts structured insights
    including research gaps, questions, methods, findings, and more.

    ## Request Body (optional)

    - **categories**: Specific insight categories to generate (default: all)
    - **model**: LLM model to use (default: provider's default)
    - **max_content_length**: Maximum characters of document to analyze (default: 5000)
    - **force**: Bypass cache and force a fresh LLM call (default: false)

    ## Insight Categories

    - `research_gap`: What problem or gap the document addresses
    - `research_question`: The main research question
    - `motivation`: Why the research/content is important
    - `methods`: Methods or approaches used
    - `key_findings`: Main results or findings
    - `limitations`: Limitations or caveats
    - `future_work`: Suggested future work
    - `summary`: Brief 2-3 sentence summary

    ## Response

    Returns a list of insights with category, title, and content for each.
    """
    user_id = str(getattr(current_user, "id", "anonymous"))
    logger.debug(
        "Generating document insights for media_id={}, user_id={}",
        media_id,
        user_id,
    )

    # Use default request if none provided
    if request is None:
        request = GenerateInsightsRequest()

    max_content_length = request.max_content_length or DEFAULT_MAX_CONTENT_LENGTH
    db_scope = _get_db_scope(db)

    # Resolve before cache lookup so edits cannot reuse old-guidance results.
    try:
        prompts_db = await _Prompts_DB_Deps.get_prompts_db_for_user(http_request, current_user)

        system_prompt, prompt_fingerprint = await asyncio.to_thread(prepare_document_insights_prompt, prompts_db)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "Failed to resolve document insights guidance (media_id={}, user_id={}, prompt_id=media.document.insights)",
            media_id,
            user_id,
        )
        raise HTTPException(status_code=500, detail="Failed to load document insights guidance") from exc

    # Check cache first unless forced (cached responses don't count against rate limit)
    cache_key = _build_insights_cache_key(
        media_id,
        request,
        user_id=user_id,
        db_scope=db_scope,
        max_content_length=max_content_length,
        prompt_fingerprint=prompt_fingerprint,
    )
    if not request.force:
        cached = _cache.get_cached_response(cache_key)
        if cached is not None:
            _etag, payload = cached
            logger.debug("Returning cached insights for media_id={}", media_id)
            return DocumentInsightsResponse(
                media_id=payload["media_id"],
                insights=[InsightItem(**i) for i in payload["insights"]],
                model_used=payload["model_used"],
                cached=True,
            )

    # 1. Verify media item exists
    try:
        media = db.get_media_by_id(media_id, include_deleted=False, include_trash=False)
    except Exception as e:
        logger.error("Database error fetching media item")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while fetching media item",
        ) from e

    if not media:
        logger.warning(
            "Media not found for insights generation: {} (user: {})",
            media_id,
            getattr(current_user, "id", "?"),
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Media not found or is inactive/trashed",
        )

    # 2. Get document content
    content = str(media.get("content") or "").strip()
    if not content:
        content = (get_latest_transcription(db, media_id) or "").strip()

    if not content:
        logger.warning("No content available for media_id={}", media_id)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No content available for analysis. The document may not have been processed yet.",
        )

    # Truncate content if needed
    if len(content) > max_content_length:
        content = content[:max_content_length] + "\n\n[Content truncated for analysis...]"

    # 3. Build prompt
    category_instruction = ""
    if request.categories:
        category_list = ", ".join(c.value for c in request.categories)
        category_instruction = f"\n\nOnly generate insights for these categories: {category_list}"

    user_prompt = f"""Analyze this document and extract insights:

---
{content}
---
{category_instruction}"""

    # 4. Resolve provider and credentials
    provider = (_config_llm_providers.get_default_provider() or "openai").strip().lower()
    api_key, _debug = _chat_service.resolve_provider_api_key(provider, prefer_module_keys_in_tests=True)
    if _provider_metadata.provider_requires_api_key(provider) and not api_key:
        logger.error("No API key available for configured provider")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM provider configuration error",
        )

    # 5. Call LLM
    messages_payload = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    response_format = {"type": "json_object"}

    def _call_llm():
        app_config = _config.load_and_log_configs() or {}
        model_to_use = _resolve_model(provider, request.model, app_config)
        if model_to_use is None:
            raise ChatConfigurationError(provider=provider, message="Model is required for provider.")
        # The gateway runs the moderation hooks, quota and model validation (surface media.document_insights).
        response = perform_chat_api_call(
            api_provider=provider,
            messages=messages_payload,
            api_key=api_key,
            model=model_to_use,
            temperature=0.3,
            max_tokens=2000,
            response_format=response_format,
            app_config=app_config,
            llm_surface="media.document_insights",
        )
        raise_if_content_filtered(response)  # a refused answer is a 400, never parsed or cached as insights
        return response, model_to_use

    try:
        start = time.time()
        loop = asyncio.get_running_loop()
        # The worker thread does not inherit the request's context: carry its LLM user so policy and quota see them.
        raw_response, model_used = await loop.run_in_executor(
            None, functools.partial(run_with_llm_call_state, capture_llm_call_state(), _call_llm)
        )
        elapsed_ms = (time.time() - start) * 1000.0
        logger.info(
            "Document insights LLM call completed in {:.1f}ms (media_id={})",
            elapsed_ms,
            media_id,
        )
    except ChatConfigurationError as e:
        code = getattr(e, "error_code", None)
        if code in ADMIN_REFUSAL_STATUS:
            # The provider base class refused an admin-disabled provider or model, or an unreadable store (TASK-15581).
            raise HTTPException(
                status_code=ADMIN_REFUSAL_STATUS[code],
                detail={"error_code": code, "message": PROVIDER_STREAM_ERROR_MESSAGES[code]},
            ) from e
        logger.error("LLM configuration error for insights")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM provider configuration error",
        ) from e
    except HTTPException:
        raise  # an LLM quota refusal keeps its 402 (LLM usage accounting spec §4b)
    except Exception as e:
        logger.error("LLM call failed for document insights")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate insights. LLM service error.",
        ) from e

    # 6. Parse response
    try:
        content_text = _chat_helpers.extract_response_content(raw_response)
        if content_text is None and isinstance(raw_response, dict) and "choices" in raw_response:
            raise ValueError("LLM returned empty document insights content.")
        payload = parse_structured_output(
            content_text if content_text is not None else raw_response,
            options=StructuredOutputOptions(parse_mode="lenient", strip_think_tags=True),
        )

        raw_insights = payload.get("insights") if isinstance(payload, dict) else payload

        if not isinstance(raw_insights, list):
            logger.warning("LLM response did not include an insights list")
            raw_insights = []

        insights = _normalize_insights(raw_insights)

        logger.debug(
            "Generated {} insights for media_id={}",
            len(insights),
            media_id,
        )

        response = DocumentInsightsResponse(
            media_id=media_id,
            insights=insights,
            model_used=model_used or provider,
            cached=False,
        )

        # Cache the response for future requests
        cache_response(
            cache_key,
            response.model_dump(),
            media_id=media_id,
        )

        return response

    except Exception as e:
        logger.error("Failed to parse LLM response for document insights")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to parse insights from LLM response.",
        ) from e


__all__ = ["router"]
