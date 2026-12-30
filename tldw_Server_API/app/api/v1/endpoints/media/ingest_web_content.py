from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request
from loguru import logger

import tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps as _Prompts_DB_Deps
import tldw_Server_API.app.services.web_scraping_service as _web_scraping_service
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import TokenScopeGuard, User, get_request_user, require_expected_user
from tldw_Server_API.app.api.v1.API_Deps.backpressure import (
    guard_backpressure_and_quota,
)
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.media_route_deps import media_create_dependencies
from tldw_Server_API.app.api.v1.API_Deps.personalization_deps import (
    UsageEventLogger,
    get_usage_event_logger,
)
from tldw_Server_API.app.api.v1.API_Deps.usage_quota_deps import enforce_llm_quota
from tldw_Server_API.app.api.v1.schemas.media_request_models import (
    IngestWebContentRequest,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.chunking_options import (
    async_resolve_chunking_options_and_plan,
    attach_chunking_plan_to_result,
)
from tldw_Server_API.app.core.Web_Scraping.summary_prompts import resolve_web_summary_overrides

router = APIRouter()


@router.post(
    "/ingest-web-content",
    dependencies=[
        Depends(require_expected_user),
        *media_create_dependencies(),
        Depends(guard_backpressure_and_quota),
        Depends(
            TokenScopeGuard(
                "any",
                require_if_present=True,
                endpoint_id="media.ingest",
                count_as="call",
            )
        ),
    ],
)
async def ingest_web_content(
    request: IngestWebContentRequest,
    http_request: Request,
    background_tasks: BackgroundTasks,  # Parity with legacy signature
    token: str | None = Header(
        None, deprecated=True, description="Deprecated; authenticated principal is authoritative"
    ),
    db: Any = Depends(get_media_db_for_user),
    usage_log: UsageEventLogger = Depends(get_usage_event_logger),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """
    Ingest and process web content from various scraping strategies.

    Supports:
      - individual: each URL scraped independently
      - sitemap:   treat the first URL as a sitemap and scrape it
      - url_level: scrape pages up to a path depth from the base URL
      - recursive: crawl links up to max_depth / max_pages
    """

    # Basic validation: require at least one URL.
    if not request.urls:
        raise HTTPException(status_code=400, detail="At least one URL is required")
    # Analysis alone means LLM work: the crawl methods summarize with a default provider, and the others may
    # extract with an LLM even when no provider is named (TASK-13889).
    if request.perform_analysis:
        # Usage quotas (LLM usage accounting spec §4a), before any page is fetched.
        await enforce_llm_quota(current_user.id)

    # Shared usage logging, topic monitoring, and per-method scraping are
    # handled by the orchestration helper.
    raw_results: list[dict[str, Any]] = []
    try:
        summary_prompt_overrides = await resolve_web_summary_overrides(
            lambda: _Prompts_DB_Deps.get_prompts_db_for_user(http_request, current_user),
            enabled=request.perform_analysis,
            system_prompt=request.system_prompt,
            custom_prompt=request.custom_prompt,
        )
        helper_results = await _web_scraping_service.ingest_web_content_orchestrate(
            request=request,
            db=db,
            usage_log=usage_log,
            summary_prompt_overrides=summary_prompt_overrides,
        )
    except HTTPException:
        # Preserve explicit HTTP errors from downstream helpers (e.g., cookie
        # parsing / validation) so client-facing 4xx semantics are not
        # converted into generic 500s.
        raise
    except Exception as error:  # noqa: BLE001 - sanitize receipt failures but retain their terminal crawl fact
        logger.error("Web content ingestion failed")
        outcome = getattr(error, "crawl_outcome", None)
        raise HTTPException(
            status_code=500,
            detail=(
                {"message": "Failed to ingest web content", "crawl_outcome": outcome}
                if outcome is not None
                else "Failed to ingest web content"
            ),
        ) from None
    crawl_outcome = getattr(helper_results, "crawl_outcome", None)
    crawl_fields = {"crawl_outcome": crawl_outcome} if crawl_outcome is not None else {}
    service_status = getattr(helper_results, "service_status", None)
    if service_status is not None:
        crawl_fields["service_status"] = service_status
    if helper_results:
        raw_results.extend(helper_results)

    if request.credential_free and any(not item.get("extraction_successful") for item in raw_results):
        return {"status": "error", "message": "Article extraction failed", "results": raw_results}

    # Scrape method validation / logging.
    scrape_method = request.scrape_method
    logger.info("Selected scrape method: {}", scrape_method)

    if not raw_results:
        return {
            "status": "warning",
            "message": "No articles were successfully scraped for this request.",
            "results": [],
            **crawl_fields,
        }

    # Optional chunking for scraped articles.
    if request.perform_chunking:
        from tldw_Server_API.app.core.Chunking import improved_chunking_process

        logger.info("Performing chunking on each scraped article.")
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            chunk_options, chunking_plan = await async_resolve_chunking_options_and_plan(
                request,
                media_type="web",
                source_name=str(item.get("url") or ""),
                extracted_text=content if isinstance(content, str) else None,
            )
            attach_chunking_plan_to_result(item, chunking_plan)
            if isinstance(content, str) and content.strip():
                try:
                    chunks = await asyncio.to_thread(improved_chunking_process, content, chunk_options or {})
                except Exception as exc:  # noqa: BLE001 - best-effort chunking; preserve scraped results
                    logger.warning(
                        "Web-ingest chunking failed; returning unchunked item (error_type={})",
                        type(exc).__name__,
                    )
                    item["chunks"] = []
                    item["chunk_count"] = 0
                else:
                    item["chunks"] = chunks
                    item["chunk_count"] = len(chunks)
            else:
                item["chunks"] = []
                item["chunk_count"] = 0

    # Timestamp results when requested.
    if request.timestamp_option or request.credential_free:
        timestamp_str = datetime.now(timezone.utc).isoformat()
        for item in raw_results:
            item["ingested_at"] = timestamp_str

    return {
        "status": "success",
        "message": "Web content processed",
        "count": len(raw_results),
        "results": raw_results,
        **crawl_fields,
    }


__all__ = ["router"]
