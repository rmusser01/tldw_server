from __future__ import annotations

import contextlib
import inspect
from asyncio import to_thread
from collections.abc import Awaitable, Callable
from itertools import islice
from typing import Any, cast

from fastapi import APIRouter, Depends, HTTPException, Request
from loguru import logger

import tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps as _Prompts_DB_Deps
from tldw_Server_API.app.api.v1.API_Deps import usage_quota_deps
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.billing_deps import require_within_limit
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.media_route_deps import (
    media_create_dependencies,
)
from tldw_Server_API.app.api.v1.API_Deps.personalization_deps import (
    UsageEventLogger,
    get_usage_event_logger,
)
from tldw_Server_API.app.api.v1.schemas.media_request_models import WebScrapingRequest
from tldw_Server_API.app.core.Billing.enforcement import LimitCategory
from tldw_Server_API.app.core.DB_Management.media_db.api import get_media_by_url
from tldw_Server_API.app.core.Ingestion_Media_Processing.persistence import DUPLICATE_ANALYSIS_WARNING
from tldw_Server_API.app.core.Web_Scraping.summary_prompts import resolve_web_summary_overrides
from tldw_Server_API.app.services.enhanced_web_scraping_service import _input_lines
from tldw_Server_API.app.services.web_scraping_service import process_web_scraping_task

router = APIRouter()

WebScrapingTask = Callable[..., Awaitable[Any]]


def _resolve_process_web_scraping_task() -> WebScrapingTask:
    """Return the active web scraping task, honoring the media shim when patched."""
    # Compatibility shim: older integration tests monkeypatch
    # media.process_web_scraping_task at package scope.
    from tldw_Server_API.app.api.v1.endpoints import media as media_mod

    shim_task = getattr(media_mod, "process_web_scraping_task", None)
    if callable(shim_task) and (
        inspect.iscoroutinefunction(shim_task)
        or inspect.iscoroutinefunction(getattr(shim_task, "__call__", None))
    ):
        return cast(WebScrapingTask, shim_task)
    if shim_task is not None:
        logger.warning(
            "Ignoring non-async media.process_web_scraping_task shim: {}",
            shim_task,
        )
    return process_web_scraping_task


@router.post(
    "/process-web-scraping",
    dependencies=[
        *media_create_dependencies(),
        Depends(require_within_limit(LimitCategory.STORAGE_MB, 1)),
        Depends(require_within_limit(LimitCategory.API_CALLS_DAY, 1)),
    ],
)
async def process_web_scraping_endpoint(
    payload: WebScrapingRequest,
    request: Request,
    db: Any = Depends(get_media_db_for_user),
    current_user: User = Depends(get_request_user),
    usage_log: UsageEventLogger = Depends(get_usage_event_logger),
):
    """
    Ingest / scrape data from websites or sitemaps, optionally summarize,
    then either store ephemeral or persist in DB.

    This is the modular implementation of `/process-web-scraping`, mirroring
    the legacy behavior while routing through a local resolver seam so tests
    can patch deterministic task resolution.
    """
    try:
        if payload.summarize_checkbox:
            if (
                payload.skip_existing_analysis
                and payload.mode == "persist"
                and payload.scrape_method == "Individual URLs"
            ):
                candidates = list(
                    islice((u for line in _input_lines(payload.url_input) if (u := line.strip())), 2)
                )
                if len(candidates) == 1:
                    existing = await to_thread(get_media_by_url, db, candidates[0])
                    if existing is not None:
                        return {
                            "status": "Skipped",
                            "media_id": existing["id"],
                            "db_message": "Media already exists. Overwrite not enabled.",
                            "warnings": [DUPLICATE_ANALYSIS_WARNING],
                        }
            # Summaries may use a default provider. Admit analysis before any page is fetched.
            with usage_quota_deps.media_analysis_quota_before_save():
                await usage_quota_deps.enforce_llm_quota(current_user.id)

        # Usage logging is best-effort; never fail the request.
        with contextlib.suppress(Exception):
            usage_log.log_event(
                "webscrape.process",
                tags=[str(payload.scrape_method or "")],
                metadata={
                    "mode": payload.mode,
                    "max_pages": payload.max_pages,
                    "max_depth": payload.max_depth,
                },
            )

        task = _resolve_process_web_scraping_task()
        summary_prompt_overrides = await resolve_web_summary_overrides(
            lambda: _Prompts_DB_Deps.get_prompts_db_for_user(request, current_user),
            enabled=payload.summarize_checkbox,
            system_prompt=payload.system_prompt,
            custom_prompt=payload.custom_prompt,
        )

        result = await task(
            scrape_method=payload.scrape_method,
            url_input=payload.url_input,
            url_level=payload.url_level,
            max_pages=payload.max_pages,
            max_depth=payload.max_depth,
            summarize_checkbox=payload.summarize_checkbox,
            custom_prompt=payload.custom_prompt,
            api_name=payload.api_name,
            api_key=None,  # API key retrieved from server config
            keywords=payload.keywords or "",
            custom_titles=payload.custom_titles,
            system_prompt=payload.system_prompt,
            summary_prompt_overrides=summary_prompt_overrides,
            temperature=payload.temperature,
            custom_cookies=payload.custom_cookies,
            mode=payload.mode,
            **({"include_extracted_content": True} if payload.include_extracted_content else {}),
            user_id=current_user.id,
            user_agent=payload.user_agent,
            custom_headers=payload.custom_headers,
            crawl_strategy=payload.crawl_strategy,
            include_external=payload.include_external,
            score_threshold=payload.score_threshold,
            perform_chunking=payload.perform_chunking,
            chunking_mode=payload.chunking_mode,
            auto_chunking_goal=payload.auto_chunking_goal,
            auto_chunking_use_llm=payload.auto_chunking_use_llm,
        )
        return result
    except HTTPException:
        # Preserve downstream HTTP status codes (validation, upstream errors).
        raise
    except Exception:  # pragma: no cover - defensive path
        error_detail = "Web scraping failed due to an internal error."
        logger.exception("Web scraping endpoint error")
        with contextlib.suppress(Exception):
            logger.error(
                "Request details - scrape_method: {}, url_input: {}",
                payload.scrape_method,
                (payload.url_input[:100] if payload.url_input else "None"),
            )
        raise HTTPException(status_code=500, detail=error_detail) from None


__all__ = ["router"]
