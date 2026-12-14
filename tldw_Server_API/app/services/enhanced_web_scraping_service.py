# enhanced_web_scraping_service.py - Enhanced Web Scraping Service
"""
Enhanced web scraping service that integrates the production scraping pipeline
with the existing tldw_server API structure.
"""

import asyncio
import json
import re
import sqlite3
import sys
import time
import uuid
from collections.abc import Mapping
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.platform_admin import PLATFORM_ADMIN_PERMISSIONS, PLATFORM_ADMIN_ROLES
from tldw_Server_API.app.core.Chunking.chunker import Chunker
from tldw_Server_API.app.core.config import load_and_log_configs
from tldw_Server_API.app.core.Context_Integrity.prompt_loader import load_prompt
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_media_db_path
from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import _PG_ERRORS
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError as MediaDatabaseError
from tldw_Server_API.app.core.exceptions import (
    WEB_CRAWL_CANCELLED_BEFORE_SAVE,
    LLMPolicyRefusal,
    WebAnalysisRefusedBeforeSave,
    WebCrawlFailedBeforeSave,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.chunking_options import (
    async_resolve_chunking_options_and_plan,
    attach_chunking_plan_to_result,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.logging_safety import (
    exception_type_for_log,
    redact_url_for_log,
    url_hint_for_display,
)
from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import analyze
from tldw_Server_API.app.core.Metrics import get_metrics_registry
from tldw_Server_API.app.core.testing import is_truthy
from tldw_Server_API.app.core.Web_Scraping.content import ContentMetadataHandler
from tldw_Server_API.app.core.Web_Scraping.contracts.conversion import to_legacy_crawl
from tldw_Server_API.app.core.Web_Scraping.contracts.execution import CrawlReport, successful_article

# Import the enhanced scraper
from tldw_Server_API.app.core.Web_Scraping.enhanced_web_scraping import (
    EnhancedWebScraper,
    JobPriority,
    JobStatus,
    ScrapingJob,
    create_enhanced_scraper,
)
from tldw_Server_API.app.core.Web_Scraping.filters import is_content_page
from tldw_Server_API.app.core.Web_Scraping.jobs.projections import public_crawl_outcome, public_job
from tldw_Server_API.app.core.Web_Scraping.runtime.controls import PhysicalWork, owned_to_thread, physical_work
from tldw_Server_API.app.core.Web_Scraping.summary_execution import record_web_summary, run_web_summary

# Import existing components
from tldw_Server_API.app.services.ephemeral_store import ephemeral_storage

_WEB_SCRAPE_CONFIG_PARSE_EXCEPTIONS = (TypeError, ValueError)
_EXTRACTION_FAILURE_MESSAGES = {
    "source_access_denied": "Source access was blocked by the website or outbound access policy.",
    "empty_extraction": "No readable content was extracted from the source.",
    "extraction_timeout": "Source extraction timed out.",
    "extraction_failed": "Source extraction failed. Check the server logs for details.",
}


def _record_extraction_failure(
    errors: list[str],
    extraction_failures: list[dict[str, str]],
    code: str,
    url: object,
) -> None:
    """Record a failed source by category, naming it by host and path tail only.

    Users need to know which source failed; the full URL may carry tokens in
    its query, fragment or credentials, so only url_hint_for_display is shown.
    """
    failure = {"code": code}
    message = _EXTRACTION_FAILURE_MESSAGES[code]
    source = url_hint_for_display(url)
    if source:
        failure["source"] = source
        message = f"{source}: {message}"
    errors.append(message)
    extraction_failures.append(failure)


def _classify_extraction_failure(article: Mapping[str, Any]) -> str:
    """Return a safe category without exposing upstream text or URL credentials."""
    code = article.get("error_code")
    if isinstance(code, str) and code in _EXTRACTION_FAILURE_MESSAGES:
        return code
    if article.get("policy_reason"):
        return "source_access_denied"
    error = str(article.get("error") or "")[:512].lower()
    if (
        "blocked by outbound policy" in error
        or error.startswith("egress denied:")
        or re.search(r"article retrieval failed: http (?:401|403)\b", error)
        or re.search(r"curl fetch did not reach a terminal 2xx response \(status=(?:401|403)\)", error)
    ):
        return "source_access_denied"
    if error in {"no content extracted", "no readable content extracted", "empty extraction"}:
        return "empty_extraction"
    if error in {"timeout", "request timeout", "timed out", "request timed out", "deadline exceeded"}:
        return "extraction_timeout"
    return "extraction_failed"


_WEB_SCRAPE_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    ConnectionError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    json.JSONDecodeError,
)
_PERSISTENCE_ERRORS: tuple[type[BaseException], ...] = (
    *_WEB_SCRAPE_NONCRITICAL_EXCEPTIONS,
    BackendDatabaseError,
    MediaDatabaseError,
    sqlite3.Error,
    *_PG_ERRORS,
)
_PLATFORM_ADMIN_ROLES = PLATFORM_ADMIN_ROLES
_ADMIN_CLAIM_PERMISSIONS = PLATFORM_ADMIN_PERMISSIONS  # see core/AuthNZ/platform_admin.py


def _persistence_receipt(
    result: dict[str, Any],
    items: list[dict[str, Any]],
    errors: list[str],
    extraction_failures: list[dict[str, str]],
) -> dict[str, Any]:
    """Project the ordered storage decisions independently of the crawl outcome."""
    media_ids = [item["media_id"] for item in items if item["status"] == "stored"]
    duplicates = sum(item["status"] == "duplicate" for item in items)
    warnings = [
        "Article saved but chunking status could not be updated."
        for item in items
        if item.get("code") == "chunking_state_failed"
    ]
    if items and duplicates == len(items):
        status = "duplicate"
    elif not media_ids:
        status = "persist-error"
    elif len(media_ids) < len(items) or warnings:
        status = "persist-partial"
    else:
        status = "persist-ok"

    receipt = {
        "status": status,
        "article_results": items,
        "media_ids": media_ids,
        "total_articles": len(items),
        "stored_articles": len(media_ids),
        "skipped_articles": duplicates,
        "duplicate_articles": duplicates,
        "failed_articles": len(items) - duplicates - len(media_ids),
        "method": result.get("method"),
        "errors": (errors or None) if items else ["No articles were returned."],
        "extraction_failures": extraction_failures or None,
        "crawl_outcome": result.get("crawl_outcome"),
    }
    if status == "duplicate" and duplicates == 1 and "media_id" in items[0]:
        receipt["media_id"] = items[0]["media_id"]
    if warnings:
        receipt["warnings"] = warnings
    return receipt


def _web_chunking_form(
    *,
    perform_chunking: bool,
    chunking_mode: str | None,
    auto_chunking_goal: str,
    auto_chunking_use_llm: bool,
    api_name: str | None = None,
    api_provider: str | None = None,
    model_name: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        media_type="web",
        perform_chunking=perform_chunking,
        chunking_mode=chunking_mode,
        auto_chunking_goal=auto_chunking_goal,
        auto_chunking_use_llm=auto_chunking_use_llm,
        api_name=api_name,
        api_provider=api_provider,
        model_name=model_name,
        chunk_method=None,
        chunk_size=500,
        chunk_overlap=200,
        chunk_language=None,
        use_adaptive_chunking=False,
        use_multi_level_chunking=False,
        hierarchical_chunking=False,
        hierarchical_template=None,
    )


def _normalized_claim_values(values: Any) -> set[str]:
    if not isinstance(values, (list, tuple, set, frozenset)):
        return set()
    return {str(value).strip().lower() for value in values if str(value).strip()}


def is_platform_admin(user: Any) -> bool:
    """Apply canonical claim policy to a server-verified request principal."""
    if user is None:
        return False

    def claim(name: str, default: Any) -> Any:
        return user.get(name, default) if isinstance(user, Mapping) else getattr(user, name, default)

    role = str(claim("role", "")).strip().lower()
    roles = _normalized_claim_values(claim("roles", []))
    permissions = _normalized_claim_values(claim("permissions", []))
    return role in _PLATFORM_ADMIN_ROLES or bool(
        roles & _PLATFORM_ADMIN_ROLES or permissions & _ADMIN_CLAIM_PERMISSIONS
    )


def _observe_lifecycle_task(task: asyncio.Task) -> None:
    """Observe owned cleanup/startup failures even when a request has left."""
    if not task.cancelled():
        task.exception()


def _check_service_active() -> None:
    """Do not launch new postprocessing after cancellation has been requested."""
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError


def raise_for_empty_failed_crawl(report: CrawlReport) -> None:
    """Map typed empty failures without exposing acquisition diagnostics."""
    if report.outcome.state == "cancelled":
        error = asyncio.CancelledError()
        error.report = report
        raise error
    if report.outcome.state != "failed" or any(successful_article(item) for item in report.articles):
        return
    status = {
        "queue_overloaded": 503,
        "queue_stopping": 503,
        "transport_unavailable": 503,
        "policy_denied": 403,
        "deadline_exhausted": 504,
        "budget_exhausted": 429,
        "job_payload_too_large": 413,
    }.get(report.outcome.stop_reason, 500)
    raise WebCrawlFailedBeforeSave(
        status_code=status,
        detail={
            "message": "Web crawl failed",
            "crawl_outcome": public_crawl_outcome(report.outcome),
        },
    )


@asynccontextmanager
async def _draining_media_database(**kwargs: Any):
    """Keep the existing DB owner open until its actual thread work has exited."""
    manager = managed_media_database(**kwargs)
    db = manager.__enter__()
    owner = PhysicalWork()
    token = physical_work.set(owner)
    try:
        yield db
    finally:
        physical_work.reset(token)
        error = sys.exc_info()
        owner.finish()
        if owner.drained.done():
            manager.__exit__(*error)
        else:
            owner.drained.add_done_callback(lambda _done: manager.__exit__(*error))


def _content_with_crawl_metadata(article: dict[str, Any], body_text: str) -> tuple[str, Any, Any, Any]:
    """Retain nested/legacy traversal metadata precedence and normalization."""
    md = article.get("metadata") if isinstance(article.get("metadata"), dict) else {}
    depth = md.get("depth") if md.get("depth") is not None else md.get("crawl_depth")
    if depth is None:
        depth = article.get("crawl_depth")
    parent = md.get("parent_url") if md.get("parent_url") is not None else md.get("crawl_parent_url")
    if parent is None:
        parent = article.get("crawl_parent_url")
    score = md.get("score") if md.get("score") is not None else md.get("crawl_score")
    if score is None:
        score = article.get("crawl_score")
    try:
        if depth is not None:
            depth = int(depth)
    except _WEB_SCRAPE_NONCRITICAL_EXCEPTIONS:
        pass
    try:
        if score is not None:
            score = float(score)
    except _WEB_SCRAPE_NONCRITICAL_EXCEPTIONS:
        pass
    content = ContentMetadataHandler.format_content_with_metadata(
        url=article.get("url", ""),
        content=body_text,
        pipeline=article.get("method", "enhanced"),
        additional_metadata={
            "date": article.get("date", ""),
            "author": article.get("author", "Unknown"),
            "crawl_depth": depth,
            "crawl_parent_url": parent,
            "crawl_score": score,
        },
    )
    return content, depth, parent, score


class WebScrapingService:
    """Enhanced web scraping service with production features"""

    def __init__(self):
        self.scraper: Optional[EnhancedWebScraper] = None
        self._initialized = False
        self._active_jobs: dict[str, ScrapingJob] = {}
        self._lifecycle_lock = asyncio.Lock()
        self._initialization_task: asyncio.Task | None = None
        self._shutdown_task: asyncio.Task | None = None
        self._stopping = False

    def _finish_shutdown_if_drained(self) -> bool:
        """Only the owned queue (or legacy awaited stop) proves resource drain."""
        if self._shutdown_task is None or not self._shutdown_task.done():
            return False
        if self._shutdown_task.cancelled() or self._shutdown_task.exception() is not None:
            return False
        if self.scraper is not None:
            state = self.scraper.job_queue.get_status().get("state")
            if state is not None and state != "stopped":
                return False
        self.scraper = None
        self._shutdown_task = None
        self._stopping = False
        return True

    async def initialize(self):
        """Initialize the scraping service"""
        async with self._lifecycle_lock:
            if self._stopping and not self._finish_shutdown_if_drained():
                raise HTTPException(status_code=503, detail="Scraping service is draining")
            if self._initialized:
                return
            if self._initialization_task is None:
                self._initialization_task = asyncio.create_task(self._initialize_scraper())
                self._initialization_task.add_done_callback(_observe_lifecycle_task)
            await asyncio.shield(self._initialization_task)

    async def _initialize_scraper(self) -> None:
        """Own startup independently of the request waiting for it."""
        try:
            self.scraper = await create_enhanced_scraper()
            self._initialized = True
            logger.info("Web scraping service initialized with Playwright")
        except ImportError:
            logger.warning("Playwright not available. Service will use basic scraping only.")
            self.scraper = None  # Will use fallback methods
            self._initialized = True
        except Exception as e:
            logger.error("Failed to initialize enhanced scraper ({})", exception_type_for_log(e))
            raise
        finally:
            self._initialization_task = None

    async def shutdown(self):
        """Shutdown the scraping service"""
        async with self._lifecycle_lock:
            if self.scraper is None and self._initialization_task is None and not self._stopping:
                self._initialized = False
                return
            self._stopping = True
            cleanup = self._shutdown_task
            # Retry a finished unsuccessful attempt, never shadow live cleanup.
            if cleanup is None or (cleanup.done() and (cleanup.cancelled() or cleanup.exception() is not None)):
                self._shutdown_task = asyncio.create_task(self._shutdown_scraper())
                self._shutdown_task.add_done_callback(_observe_lifecycle_task)
            # Request cancellation must not cancel the resource owner's cleanup.
            await asyncio.shield(self._shutdown_task)
            if self._finish_shutdown_if_drained():
                logger.info("Web scraping service shutdown")

    async def _shutdown_scraper(self) -> None:
        """Own the entire entered transition, including already-owned startup."""
        if self._initialization_task is not None:
            await asyncio.shield(self._initialization_task)
        self._initialized = False
        if self.scraper is not None:
            await self.scraper.stop()

    def _consume_report(
        self, report: CrawlReport, task_id: str | None, user_id: int | None, *, profile: str = "enhanced_recursive"
    ) -> list[dict[str, Any]]:
        """Publish the finalized outcome before conversion or service side effects."""
        self.scraper._set_progress(
            task_id,
            crawl_outcome=public_crawl_outcome(report.outcome),
            owner_user_id=str(user_id) if user_id is not None else None,
            service_status="processing",
        )
        raise_for_empty_failed_crawl(report)
        _check_service_active()
        return (
            to_legacy_crawl(report, profile=profile)
            if report.outcome.state == "completed"
            else deepcopy(list(report.articles))
        )

    def _record_crawl_cancellation(
        self, task_id: str, user_id: int | None, error: asyncio.CancelledError, *, before_media_save: bool
    ) -> None:
        """Record crawl progress and whether this cancellation can safely release a planned source."""
        report = getattr(error, "report", None)
        confirmed = isinstance(report, CrawlReport) and report.outcome.state == "cancelled"
        setattr(error, WEB_CRAWL_CANCELLED_BEFORE_SAVE, confirmed and before_media_save)
        if self.scraper is None:
            return
        updates: dict[str, Any] = {
            "service_status": "cancelled",
            "owner_user_id": str(user_id) if user_id is not None else None,
        }
        if report is not None and "crawl_outcome" not in self.scraper._progress.get(task_id, {}):
            updates["crawl_outcome"] = public_crawl_outcome(report.outcome)
        self.scraper._set_progress(task_id, **updates)

    async def process_web_scraping_task(
        self,
        scrape_method: str,
        url_input: str,
        url_level: Optional[int] = None,
        max_pages: Optional[int] = None,
        max_depth: int = 3,
        summarize_checkbox: bool = False,
        custom_prompt: Optional[str] = None,
        api_name: Optional[str] = None,
        api_key: Optional[str] = None,
        keywords: str = "",
        custom_titles: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        custom_cookies: Optional[list[dict[str, Any]]] = None,
        mode: str = "persist",
        priority: str = "normal",
        user_id: Optional[int] = None,
        user_agent: Optional[str] = None,
        custom_headers: Optional[dict[str, str]] = None,
        # Crawl overrides from UI/clients
        crawl_strategy: Optional[str] = None,
        include_external: Optional[bool] = None,
        score_threshold: Optional[float] = None,
        perform_chunking: bool = True,
        chunking_mode: Optional[str] = None,
        auto_chunking_goal: str = "balanced",
        auto_chunking_use_llm: bool = False,
        summary_prompt_overrides: Mapping[str, str] | None = None,
        include_extracted_content: bool = False,
        recursive_summarization: bool = False,
    ) -> dict[str, Any]:
        """Scrape articles and return an ephemeral or persistent receipt.

        The service can finish processing a batch with failed candidates.
        Its storage status and ordered article results report those decisions
        separately from the original crawl outcome.
        """
        # Ensure service is initialized
        if self._stopping or not self._initialized:
            await self.initialize()

        task_id = f"scrape_{uuid.uuid4().hex[:8]}"
        media_save_started = False
        try:
            # Read crawl feature flags (env > config.txt); keep behavior unchanged if params provided
            cfg = load_and_log_configs() or {}
            wc = cfg.get("web_scraper", {}) if isinstance(cfg, dict) else {}

            def _as_bool(v: Any, d: bool) -> bool:
                try:
                    s = str(v).strip().lower()
                    if is_truthy(s):
                        return True
                    if s in {"0", "false", "no", "off", "n"}:
                        return False
                except _WEB_SCRAPE_CONFIG_PARSE_EXCEPTIONS:
                    pass
                return d

            def _as_int(v: Any, d: int) -> int:
                try:
                    return int(v)
                except _WEB_SCRAPE_CONFIG_PARSE_EXCEPTIONS:
                    return d

            def _as_float(v: Any, d: float) -> float:
                try:
                    return float(v)
                except _WEB_SCRAPE_CONFIG_PARSE_EXCEPTIONS:
                    return d

            crawl_strategy_cfg: str = str(wc.get("web_crawl_strategy", "default"))
            include_external_cfg: bool = _as_bool(wc.get("web_crawl_include_external", False), False)
            score_threshold_cfg: float = _as_float(wc.get("web_crawl_score_threshold", 0.0), 0.0)
            default_max_pages: int = _as_int(wc.get("web_crawl_max_pages", 100), 100)

            # Effective max-pages precedence:
            # - explicit request value wins
            # - otherwise use config default
            requested_max_pages: Optional[int] = None
            if max_pages is not None:
                requested_max_pages = _as_int(max_pages, default_max_pages)
            effective_max_pages: int = requested_max_pages if requested_max_pages is not None else default_max_pages
            max_pages_source = "request" if requested_max_pages is not None else "config_default"

            # Effective overrides with explicit source tracking for observability.
            requested_strategy = (crawl_strategy or "").strip()
            if requested_strategy:
                eff_strategy = requested_strategy
                strategy_source = "request"
            else:
                eff_strategy = crawl_strategy_cfg
                strategy_source = "config_default"

            if include_external is not None:
                eff_include_external = include_external
                include_external_source = "request"
            else:
                eff_include_external = include_external_cfg
                include_external_source = "config_default"

            if score_threshold is not None:
                eff_score_threshold = score_threshold
                score_threshold_source = "request"
            else:
                eff_score_threshold = score_threshold_cfg
                score_threshold_source = "config_default"

            # Map priority string to enum
            priority_map = {
                "low": JobPriority.LOW,
                "normal": JobPriority.NORMAL,
                "high": JobPriority.HIGH,
                "critical": JobPriority.CRITICAL,
            }
            job_priority = priority_map.get(priority.lower(), JobPriority.NORMAL)

            # Process based on scraping method
            if scrape_method == "Individual URLs":
                result = await self._scrape_individual_urls(
                    url_input,
                    custom_titles,
                    summarize_checkbox,
                    custom_prompt,
                    api_name,
                    api_key,
                    keywords,
                    system_prompt,
                    temperature,
                    custom_cookies,
                    job_priority,
                    user_agent,
                    custom_headers,
                    user_id=user_id,
                    summary_prompt_overrides=summary_prompt_overrides,
                    recursive_summarization=recursive_summarization,
                    task_id=task_id,
                )

            elif scrape_method == "Sitemap":
                result = await self._scrape_sitemap(
                    url_input,
                    effective_max_pages,
                    summarize_checkbox,
                    custom_prompt,
                    api_name,
                    api_key,
                    keywords,
                    system_prompt,
                    temperature,
                    job_priority,
                    custom_cookies,
                    user_agent,
                    custom_headers,
                    user_id=user_id,
                    task_id=task_id,
                    summary_prompt_overrides=summary_prompt_overrides,
                    recursive_summarization=recursive_summarization,
                )

            elif scrape_method == "URL Level":
                if url_level is None:
                    raise ValueError("url_level must be provided for URL Level scraping")
                result = await self._scrape_by_url_level(
                    url_input,
                    url_level,
                    effective_max_pages,
                    summarize_checkbox,
                    custom_prompt,
                    api_name,
                    api_key,
                    keywords,
                    system_prompt,
                    temperature,
                    job_priority,
                    custom_cookies,
                    user_agent,
                    custom_headers,
                    user_id=user_id,
                    include_external=eff_include_external,
                    score_threshold=eff_score_threshold,
                    crawl_strategy=eff_strategy,
                    task_id=task_id,
                    summary_prompt_overrides=summary_prompt_overrides,
                    recursive_summarization=recursive_summarization,
                )

            elif scrape_method == "Recursive Scraping":
                result = await self._scrape_recursive(
                    url_input,
                    effective_max_pages,
                    max_depth,
                    summarize_checkbox,
                    custom_prompt,
                    api_name,
                    api_key,
                    keywords,
                    system_prompt,
                    temperature,
                    custom_cookies,
                    job_priority,
                    user_agent,
                    custom_headers,
                    user_id=user_id,
                    include_external=eff_include_external,
                    score_threshold=eff_score_threshold,
                    crawl_strategy=eff_strategy,
                    task_id=task_id,
                    summary_prompt_overrides=summary_prompt_overrides,
                    recursive_summarization=recursive_summarization,
                )

            else:
                raise ValueError(f"Unknown scrape method: {scrape_method}")

            # Attach crawl configuration used (observable but non-breaking)
            if isinstance(result, dict):
                result.setdefault("crawl_config", {})
                result["crawl_config"].update(
                    {
                        "strategy": eff_strategy,
                        "strategy_source": strategy_source,
                        "include_external": eff_include_external,
                        "include_external_source": include_external_source,
                        "score_threshold": eff_score_threshold,
                        "score_threshold_source": score_threshold_source,
                        "default_max_pages": default_max_pages,
                        "requested_max_pages": requested_max_pages,
                        "effective_max_pages": effective_max_pages,
                        "max_pages_source": max_pages_source,
                        "enable_keyword_scorer": bool(wc.get("web_crawl_enable_keyword_scorer", False)),
                        "enable_domain_map": bool(wc.get("web_crawl_enable_domain_map", False)),
                    }
                )

            # Process results based on mode
            _check_service_active()
            if mode == "ephemeral":
                stored = await self._store_ephemeral(result, task_id, user_id)
                if include_extracted_content:
                    articles = []
                    errors: list[str] = []
                    failures: list[dict[str, str]] = []
                    for article in result.get("articles", []):
                        if not isinstance(article, dict):
                            continue
                        if article.get("extraction_successful") is False or article.get("error"):
                            _record_extraction_failure(
                                errors, failures, _classify_extraction_failure(article), article.get("url")
                            )
                        else:
                            articles.append({
                                key: article[key] for key in ("title", "url", "content") if key in article
                            })
                    stored["articles"] = articles
                    if failures:
                        stored["extraction_failures"] = failures
                        if articles:
                            stored["warnings"] = errors
                        else:
                            stored.update(status="error", errors=errors)
            else:
                media_save_started = True
                stored = await self._store_persistent(
                    result,
                    keywords,
                    user_id,
                    perform_chunking=perform_chunking,
                    chunking_mode=chunking_mode,
                    auto_chunking_goal=auto_chunking_goal,
                    auto_chunking_use_llm=auto_chunking_use_llm,
                    api_name=api_name,
                )
                if isinstance(stored, dict):
                    stored["task_id"] = task_id
            if self.scraper is not None:
                self.scraper._set_progress(task_id, service_status="completed")
            stored["service_status"] = "completed"
            return stored

        except asyncio.CancelledError as error:
            self._record_crawl_cancellation(
                task_id, user_id, error, before_media_save=mode == "persist" and not media_save_started
            )
            raise
        except HTTPException as error:
            if self.scraper is not None:
                self.scraper._set_progress(task_id, service_status="failed")
            if isinstance(error, LLMPolicyRefusal) and mode == "persist" and not media_save_started:
                raise WebAnalysisRefusedBeforeSave(error) from error
            raise
        except Exception as e:  # noqa: BLE001 - sanitize the public service boundary
            if self.scraper is not None:
                self.scraper._set_progress(task_id, service_status="failed")
            logger.error("Web scraping task failed ({})", exception_type_for_log(e))
            raise HTTPException(status_code=500, detail="Enhanced web scraping task failed") from e

    async def _scrape_individual_urls(
        self,
        url_input: str,
        custom_titles: Optional[str],
        summarize: bool,
        custom_prompt: Optional[str],
        api_name: Optional[str],
        api_key: Optional[str],
        keywords: str,
        system_prompt: Optional[str],
        temperature: float,
        custom_cookies: Optional[list[dict[str, Any]]],
        priority: JobPriority,
        user_agent: Optional[str],
        custom_headers: Optional[dict[str, str]],
        *,
        user_id: Optional[int] = None,
        summary_prompt_overrides: Mapping[str, str] | None = None,
        task_id: Optional[str] = None,
        recursive_summarization: bool = False,
    ) -> dict[str, Any]:
        """Scrape individual URLs with enhanced features"""
        # Parse URLs and titles
        urls = [url.strip() for url in url_input.split("\n") if url.strip()]
        titles = custom_titles.split("\n") if custom_titles else []

        # Check if scraper is available
        if self.scraper is None:
            logger.warning("Enhanced scraper not available, falling back to basic scraping")
            # Return empty results or raise to trigger fallback
            raise RuntimeError("Enhanced scraper not initialized - Playwright may not be available")

        logger.info(f"Starting to scrape {len(urls)} URLs with enhanced scraper")
        logger.debug("URLs to scrape: {}", [redact_url_for_log(url) for url in urls])

        # Scrape with enhanced scraper
        report = await self.scraper._batch_report(
            urls,
            method="trafilatura",  # Can be made configurable
            priority=priority,
            options={"custom_cookies": custom_cookies, "user_agent": user_agent, "custom_headers": custom_headers},
            user_id=str(user_id) if user_id is not None else None,
            allow_llm_extraction=summarize,
        )
        results = self._consume_report(report, task_id, user_id, profile="enhanced_batch")
        if summarize:
            for result in results:
                if successful_article(result):
                    _check_service_active()
                    summary = await self.scraper._summarize_content(
                        result["content"],
                        custom_prompt=custom_prompt,
                        api_name=api_name,
                        api_key=api_key,
                        system_prompt=system_prompt,
                        summary_prompt_overrides=summary_prompt_overrides,
                        recursive_summarization=recursive_summarization,
                        temperature=temperature,
                    )
                    record_web_summary(result, "summary", summary)

        logger.info(f"Scraping completed, got {len(results)} results")
        for i, result in enumerate(results):
            logger.debug(
                f"Result {i}: extraction_successful={result.get('extraction_successful')}, "
                f"has_content={bool(result.get('content'))}, "
                f"has_error={bool(result.get('error'))}"
            )

        # Apply custom titles if provided
        for i, result in enumerate(results):
            if i < len(titles) and titles[i]:
                result["title"] = titles[i]

        return {
            "method": "Individual URLs",
            "total_articles": len(results),
            "articles": results,
            "keywords": keywords,
            "crawl_outcome": public_crawl_outcome(report.outcome),
        }

    async def _scrape_sitemap(
        self,
        sitemap_url: str,
        max_pages: int,
        summarize: bool,
        custom_prompt: Optional[str],
        api_name: Optional[str],
        api_key: Optional[str],
        keywords: str,
        system_prompt: Optional[str],
        temperature: float,
        priority: JobPriority,
        custom_cookies: Optional[list[dict[str, Any]]],
        user_agent: Optional[str],
        custom_headers: Optional[dict[str, str]],
        *,
        user_id: Optional[int] = None,
        task_id: Optional[str] = None,
        summary_prompt_overrides: Mapping[str, str] | None = None,
        recursive_summarization: bool = False,
    ) -> dict[str, Any]:
        """Scrape from sitemap with filtering"""
        # Check if scraper is available
        if self.scraper is None:
            logger.warning("Enhanced scraper not available for sitemap scraping")
            raise RuntimeError("Enhanced scraper not initialized - Playwright may not be available")

        # Scrape sitemap with content page filter
        report = await self.scraper._crawl_report(
            sitemap_url,
            profile="enhanced_sitemap",
            url_filter=is_content_page,
            options={"max_urls": max_pages, "allow_llm_extraction": summarize},
            custom_cookies=custom_cookies,
            user_agent=user_agent,
            custom_headers=custom_headers,
            user_id=str(user_id) if user_id is not None else None,
            task_id=task_id,
        )
        results = self._consume_report(report, task_id, user_id)

        # Add summarization if requested
        if summarize:
            for result in results:
                if successful_article(result):
                    _check_service_active()
                    summary = await self._summarize_content(
                        result["content"],
                        custom_prompt,
                        api_name,
                        api_key,
                        system_prompt,
                        temperature,
                        summary_prompt_overrides=summary_prompt_overrides,
                        recursive_summarization=recursive_summarization,
                    )
                    record_web_summary(result, "summary", summary)

        return {
            "method": "Sitemap",
            "total_articles": len(results),
            "articles": results,
            "keywords": keywords,
            "sitemap_url": sitemap_url,
            "crawl_outcome": public_crawl_outcome(report.outcome),
        }

    async def _scrape_by_url_level(
        self,
        base_url: str,
        url_level: int,
        max_pages: int,
        summarize: bool,
        custom_prompt: Optional[str],
        api_name: Optional[str],
        api_key: Optional[str],
        keywords: str,
        system_prompt: Optional[str],
        temperature: float,
        priority: JobPriority,
        custom_cookies: Optional[list[dict[str, Any]]],
        user_agent: Optional[str],
        custom_headers: Optional[dict[str, str]],
        *,
        user_id: Optional[int] = None,
        include_external: Optional[bool] = None,
        score_threshold: Optional[float] = None,
        crawl_strategy: Optional[str] = None,
        task_id: Optional[str] = None,
        summary_prompt_overrides: Mapping[str, str] | None = None,
        recursive_summarization: bool = False,
    ) -> dict[str, Any]:
        """Scrape by URL level"""

        # Define URL level filter
        def url_level_filter(url: str) -> bool:
            from urllib.parse import urlparse

            path_parts = urlparse(url).path.strip("/").split("/")
            return len(path_parts) <= url_level and is_content_page(url)

        # Recursive scrape with level filter
        report = await self.scraper._crawl_report(
            base_url,
            profile="enhanced_recursive",
            options={
                "max_pages": max_pages,
                "max_depth": url_level,
                "include_external_override": include_external,
                "score_threshold_override": score_threshold,
                "crawl_strategy": crawl_strategy,
                "allow_llm_extraction": summarize,
            },
            url_filter=url_level_filter,
            custom_cookies=custom_cookies,
            user_agent=user_agent,
            custom_headers=custom_headers,
            user_id=str(user_id) if user_id is not None else None,
            task_id=task_id,
        )
        results = self._consume_report(report, task_id, user_id)

        # Add summarization if requested
        if summarize:
            for result in results:
                if successful_article(result):
                    _check_service_active()
                    summary = await self._summarize_content(
                        result["content"],
                        custom_prompt,
                        api_name,
                        api_key,
                        system_prompt,
                        temperature,
                        summary_prompt_overrides=summary_prompt_overrides,
                        recursive_summarization=recursive_summarization,
                    )
                    record_web_summary(result, "summary", summary)

        return {
            "method": "URL Level",
            "total_articles": len(results),
            "articles": results,
            "keywords": keywords,
            "url_level": url_level,
            "crawl_outcome": public_crawl_outcome(report.outcome),
        }

    async def _scrape_recursive(
        self,
        base_url: str,
        max_pages: int,
        max_depth: int,
        summarize: bool,
        custom_prompt: Optional[str],
        api_name: Optional[str],
        api_key: Optional[str],
        keywords: str,
        system_prompt: Optional[str],
        temperature: float,
        custom_cookies: Optional[list[dict[str, Any]]],
        priority: JobPriority,
        user_agent: Optional[str],
        custom_headers: Optional[dict[str, str]],
        *,
        user_id: Optional[int] = None,
        include_external: Optional[bool] = None,
        score_threshold: Optional[float] = None,
        crawl_strategy: Optional[str] = None,
        task_id: Optional[str] = None,
        summary_prompt_overrides: Mapping[str, str] | None = None,
        recursive_summarization: bool = False,
    ) -> dict[str, Any]:
        """Recursive scraping with progress tracking"""
        # Progress is an observation snapshot, not a resumable engine checkpoint.
        progress_file = Path(f"./scrape_progress_{uuid.uuid4().hex[:8]}.json")
        progress_key = task_id or "recursive_scrape"

        try:
            # Perform recursive scrape
            report = await self.scraper._crawl_report(
                base_url,
                profile="enhanced_recursive",
                options={
                    "max_pages": max_pages,
                    "max_depth": max_depth,
                    "include_external_override": include_external,
                    "score_threshold_override": score_threshold,
                    "crawl_strategy": crawl_strategy,
                    "allow_llm_extraction": summarize,
                },
                url_filter=is_content_page,
                custom_cookies=custom_cookies,
                user_agent=user_agent,
                custom_headers=custom_headers,
                user_id=str(user_id) if user_id is not None else None,
                task_id=task_id,
            )
            results = self._consume_report(report, progress_key, user_id)

            # Add summarization if requested
            if summarize:
                for result in results:
                    if successful_article(result):
                        _check_service_active()
                        summary = await self._summarize_content(
                            result["content"],
                            custom_prompt,
                            api_name,
                            api_key,
                            system_prompt,
                            temperature,
                            summary_prompt_overrides=summary_prompt_overrides,
                            recursive_summarization=recursive_summarization,
                        )
                        record_web_summary(result, "summary", summary)

            # Save final progress
            await self._save_progress_snapshot(progress_key, progress_file)

            return {
                "method": "Recursive Scraping",
                "total_articles": len(results),
                "articles": results,
                "keywords": keywords,
                "max_depth": max_depth,
                "progress_file": str(progress_file),
                "crawl_outcome": public_crawl_outcome(report.outcome),
            }

        except Exception:
            # A failed operation still retains its existing observation snapshot.
            await self._save_progress_snapshot(progress_key, progress_file)
            raise

    async def _save_progress_snapshot(self, task_id: str, path: Path) -> None:
        """A secondary observation failure cannot replace the primary crawl fact."""
        _check_service_active()
        try:
            await self.scraper.save_progress(task_id, path)
        except Exception as error:  # noqa: BLE001 - a secondary snapshot never replaces the primary outcome
            logger.warning("Web crawl progress snapshot failed ({})", exception_type_for_log(error))

    async def _summarize_content(
        self,
        content: str,
        custom_prompt: Optional[str],
        api_name: Optional[str],
        api_key: Optional[str],
        system_prompt: Optional[str],
        temperature: float,
        *,
        summary_prompt_overrides: Mapping[str, str] | None = None,
        recursive_summarization: bool = False,
    ) -> str:
        """Summarize content using LLM"""
        try:
            # Provide default prompts from Prompts/webscraping if not supplied
            overrides = summary_prompt_overrides or {}
            custom_prompt = (
                overrides["user"]
                if "user" in overrides
                else (
                    custom_prompt
                    or load_prompt("webscraping", "article_summary_user")
                    or "Summarize this article concisely."
                )
            )
            system_prompt = (
                overrides["system"]
                if "system" in overrides
                else (
                    system_prompt
                    or load_prompt("webscraping", "article_summary_system")
                    or "You are a professional summarizer."
                )
            )
            summary = await run_web_summary(
                analyze,
                input_data=content,
                recursive_summarization=recursive_summarization,
                custom_prompt_arg=custom_prompt,
                api_name=api_name or "openai",
                api_key=api_key,
                temp=temperature,
                system_message=system_prompt,
            )
            return summary
        except _WEB_SCRAPE_NONCRITICAL_EXCEPTIONS as e:
            logger.error("Summarization failed ({})", exception_type_for_log(e))
            return "Summary generation failed"

    async def _store_ephemeral(self, result: dict[str, Any], task_id: str, user_id: Optional[int]) -> dict[str, Any]:
        """Store results in ephemeral storage"""
        ephemeral_data = {
            "task_id": task_id,
            "user_id": user_id,
            "timestamp": datetime.now().isoformat(),
            "result": result,
            "crawl_outcome": result.get("crawl_outcome"),
        }

        ephemeral_id = ephemeral_storage.store_data(ephemeral_data)

        return {
            "status": "ephemeral-ok",
            "ephemeral_id": ephemeral_id,
            "task_id": task_id,
            "total_articles": result.get("total_articles", 0),
            "method": result.get("method"),
            "crawl_outcome": result.get("crawl_outcome"),
            "preview": {
                "articles": len(result.get("articles", [])),
                "first_article": (
                    result.get("articles", [{}])[0].get("title", "N/A") if result.get("articles") else None
                ),
            },
        }

    async def _store_persistent(
        self,
        result: dict[str, Any],
        keywords: str,
        user_id: Optional[int],
        *,
        perform_chunking: bool,
        chunking_mode: str | None,
        auto_chunking_goal: str,
        auto_chunking_use_llm: bool,
        api_name: str | None = None,
    ) -> dict[str, Any]:
        """Store results in database"""
        items: list[dict[str, Any]] = []
        errors: list[str] = []
        extraction_failures: list[dict[str, str]] = []

        logger.info(f"Storing {len(result.get('articles', []))} articles to database")

        # Get the database path and create instance
        # Default to user_id 1 if not provided (single-user mode)
        effective_user_id = user_id if user_id is not None else 1
        db_path = get_user_media_db_path(effective_user_id)
        async with _draining_media_database(
            client_id=str(effective_user_id),
            db_path=db_path,
            initialize=False,
        ) as db:
            # Metrics
            try:
                reg = get_metrics_registry()
                reg.set_gauge(
                    "webscraping.persist.last_batch_articles",
                    float(len(result.get("articles", []))),
                    {"method": str(result.get("method", "unknown"))},
                )
            except _WEB_SCRAPE_NONCRITICAL_EXCEPTIONS:
                reg = None
            chunking_form = _web_chunking_form(
                perform_chunking=perform_chunking,
                chunking_mode=chunking_mode,
                auto_chunking_goal=auto_chunking_goal,
                auto_chunking_use_llm=auto_chunking_use_llm,
                api_name=api_name,
            )
            _batch_t0 = time.perf_counter()
            for article in result.get("articles", []):
                _check_service_active()
                logger.debug(
                    f"Processing article: url={redact_url_for_log(article.get('url'))}, "
                    f"extraction_successful={article.get('extraction_successful')}"
                )
                if not article.get("extraction_successful") or article.get("error"):
                    if article.get("is_duplicate") is True or article.get("error_code") == "duplicate_content":
                        items.append({"status": "duplicate", "code": "duplicate_content"})
                        logger.info(
                            f"Skipping duplicate article: {redact_url_for_log(article.get('url', 'Unknown URL'))}"
                        )
                        continue
                    failure_code = _classify_extraction_failure(article)
                    logger.warning(f"Failed to extract: {redact_url_for_log(article.get('url', 'Unknown URL'))}")
                    _record_extraction_failure(errors, extraction_failures, failure_code, article.get("url"))
                    items.append({"status": "error", "code": failure_code})
                    continue

                content_text = article.get("content")
                body_text = (
                    ContentMetadataHandler.strip_metadata(content_text)
                    if isinstance(content_text, str)
                    else content_text
                )
                if not isinstance(body_text, str) or not body_text.strip():
                    logger.warning(f"No extracted content: {redact_url_for_log(article.get('url', 'Unknown URL'))}")
                    _record_extraction_failure(errors, extraction_failures, "empty_extraction", article.get("url"))
                    items.append({"status": "error", "code": "empty_extraction"})
                    continue

                try:
                    content_with_metadata, crawl_depth, crawl_parent, crawl_score = _content_with_crawl_metadata(
                        article,
                        body_text,
                    )
                    chunk_options = None
                    chunking_plan = None
                    if perform_chunking:
                        chunk_options, chunking_plan = await async_resolve_chunking_options_and_plan(
                            chunking_form,
                            media_type="web",
                            source_name=str(article.get("url") or ""),
                            extracted_text=content_with_metadata,
                        )
                        attach_chunking_plan_to_result(article, chunking_plan)

                    # Prepare segments

                    # Use summary if available
                    article.get("summary", "No summary available")

                    # Add to database using the instance method
                    # Build safe metadata
                    safe_meta = {
                        "title": article.get("title"),
                        "author": article.get("author"),
                        "url": article.get("url"),
                        "date": article.get("date"),
                        "source": "web",
                        # Persist traversal metadata in safe metadata payload
                        "crawl_depth": crawl_depth,
                        "crawl_parent_url": crawl_parent,
                        "crawl_score": crawl_score,
                    }
                    if chunking_plan:
                        safe_meta["chunking_plan"] = chunking_plan
                    safe_metadata_json = json.dumps(
                        {k: v for k, v in safe_meta.items() if v is not None}, ensure_ascii=False
                    )

                    # Build plaintext chunks for chunk-level FTS
                    if not perform_chunking:
                        chunks_for_sql = []
                    else:
                        try:
                            # Chunk in a worker thread to avoid blocking the event loop for long documents
                            options = chunk_options or {
                                "method": "sentences",
                                "max_size": 500,
                                "overlap": 200,
                            }
                            flat = await owned_to_thread(
                                lambda _cwm=content_with_metadata, _opts=options: (
                                    Chunker().chunk_text_hierarchical_flat(
                                        _cwm,
                                        method=_opts.get("method") or "sentences",
                                        max_size=_opts.get("max_size") or 500,
                                        overlap=_opts.get("overlap") or 200,
                                        language=_opts.get("language"),
                                    )
                                )
                            )
                            kind_map = {
                                "paragraph": "text",
                                "list_unordered": "list",
                                "list_ordered": "list",
                                "code_fence": "code",
                                "table_md": "table",
                                "header_line": "heading",
                                "header_atx": "heading",
                            }
                            chunks_for_sql = []
                            for it in flat:
                                md = it.get("metadata") or {}
                                ctype = kind_map.get(str(md.get("paragraph_kind") or "").lower(), "text")
                                small = {}
                                if md.get("ancestry_titles"):
                                    small["ancestry_titles"] = md.get("ancestry_titles")
                                if md.get("section_path"):
                                    small["section_path"] = md.get("section_path")
                                chunks_for_sql.append(
                                    {
                                        "text": it.get("text", ""),
                                        "start_char": md.get("start_offset"),
                                        "end_char": md.get("end_offset"),
                                        "chunk_type": ctype,
                                        "metadata": small,
                                    }
                                )
                        except _WEB_SCRAPE_NONCRITICAL_EXCEPTIONS as e:
                            logger.debug(
                                "webscraping.persist: chunking failed; storing without chunks ({})",
                                exception_type_for_log(e),
                            )
                            try:
                                if reg:
                                    reg.increment(
                                        "app_warning_events_total",
                                        1,
                                        {"component": "webscraping", "event": "chunking_failed"},
                                    )
                            except _WEB_SCRAPE_NONCRITICAL_EXCEPTIONS:
                                logger.debug("metrics increment failed for webscraping chunking_failed")
                            chunks_for_sql = []

                    # Run blocking DB write off the event loop and observe latency
                    _t0 = time.perf_counter()
                    _check_service_active()
                    media_id, media_uuid, message = await owned_to_thread(
                        db.add_media_with_keywords,
                        url=article.get("url", ""),
                        title=article.get("title", "Untitled"),
                        media_type="web_document",
                        content=content_with_metadata,  # The full content
                        keywords=keywords.split(",") if keywords else [],
                        prompt=None,  # Optional prompt parameter
                        analysis_content=article.get("summary", None),  # Store summary as analysis
                        safe_metadata=safe_metadata_json,
                        transcription_model="web-scraping-import",
                        author=article.get("author", None),
                        ingestion_date=None,  # Will use current time
                        overwrite=False,
                        owner_user_id=effective_user_id,
                        chunks=chunks_for_sql,
                    )
                    _dt = max(0.0, time.perf_counter() - _t0)
                    try:
                        if reg:
                            reg.observe(
                                "webscraping.persist.article_duration_seconds",
                                _dt,
                                {"method": str(result.get("method", "unknown"))},
                            )
                    except _WEB_SCRAPE_NONCRITICAL_EXCEPTIONS as me:
                        logger.debug("webscraping.persist: metric observe failed ({})", exception_type_for_log(me))

                    # The repository returns a positive integer or no identity.
                    # Reject unexpected values before projecting any backend output.
                    if isinstance(media_id, bool) or not isinstance(media_id, int) or media_id <= 0:
                        media_id = None
                    title = article.get("title", "Untitled")
                    if media_id and message in {
                        f"Media '{title}' already exists. Overwrite not enabled.",
                        f"Media '{title}' already exists (concurrent insert). Overwrite not enabled.",
                    }:
                        items.append({"status": "duplicate", "code": "duplicate_content", "media_id": media_id})
                        logger.info(
                            f"Skipping duplicate article: {redact_url_for_log(article.get('url', 'Unknown URL'))}"
                        )
                        continue

                    if media_id:
                        # The insert has already committed. A separate state update
                        # must never hide the ID or prompt a second insert.
                        item: dict[str, Any] = {"status": "stored", "media_id": media_id}
                        items.append(item)
                        if not perform_chunking:
                            _check_service_active()
                            try:
                                await owned_to_thread(
                                    db.update_media_reprocess_state,
                                    media_id,
                                    chunking_status="skipped",
                                    reset_vector_processing=False,
                                )
                            except _PERSISTENCE_ERRORS:
                                item["code"] = "chunking_state_failed"
                                logger.warning("Could not mark stored web article as unchunked")
                        logger.info("Stored article with media_id: {}, uuid: {}", media_id, media_uuid)
                    else:
                        logger.warning("Storage returned no media ID for article")
                        items.append({"status": "error", "code": "missing_media_id"})
                        errors.append("Storage failed for article")
                except _PERSISTENCE_ERRORS:
                    logger.error("Failed to store article")
                    items.append({"status": "error", "code": "storage_failed"})
                    errors.append("Storage failed for article")

                try:
                    if reg:
                        metric = (
                            "webscraping.persist.stored_total"
                            if items[-1]["status"] == "stored"
                            else "webscraping.persist.failed_total"
                        )
                        reg.increment(metric, 1, {"method": str(result.get("method", "unknown"))})
                except _WEB_SCRAPE_NONCRITICAL_EXCEPTIONS as me:
                    logger.debug("webscraping.persist: metric increment failed ({})", exception_type_for_log(me))

            try:
                if reg:
                    _batch_dt = max(0.0, time.perf_counter() - _batch_t0)
                    reg.observe(
                        "webscraping.persist.batch_duration_seconds",
                        _batch_dt,
                        {"method": str(result.get("method", "unknown"))},
                    )
            except _WEB_SCRAPE_NONCRITICAL_EXCEPTIONS as me:
                logger.debug("webscraping.persist: batch metric observe failed ({})", exception_type_for_log(me))

        return _persistence_receipt(result, items, errors, extraction_failures)

    def _is_admin_user(self, user: Any) -> bool:
        return is_platform_admin(user)

    def _can_access_job(self, job: ScrapingJob, user: Any) -> bool:
        if self._is_admin_user(user):
            return True
        user_id = getattr(user, "id", None)
        if user_id is None:
            return False
        return job.user_id is not None and str(job.user_id) == str(user_id)

    async def get_job_status(self, job_id: str, current_user: Any) -> dict[str, Any]:
        """Get status of a scraping job (scoped to the requesting user)."""
        if not self._initialized:
            raise HTTPException(status_code=503, detail="Service not initialized")
        if self.scraper is None:
            raise HTTPException(status_code=503, detail="Scraping service unavailable")
        if current_user is None:
            raise HTTPException(status_code=401, detail="Authentication required")

        job = self.scraper.job_queue.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if not self._can_access_job(job, current_user):
            raise HTTPException(status_code=403, detail="Not authorized to access this job")

        return public_job(job)

    async def cancel_job(self, job_id: str, current_user: Any) -> dict[str, Any]:
        """Cancel a scraping job (best-effort, scoped to the requesting user)."""
        if not self._initialized:
            raise HTTPException(status_code=503, detail="Service not initialized")
        if self.scraper is None:
            raise HTTPException(status_code=503, detail="Scraping service unavailable")
        if current_user is None:
            raise HTTPException(status_code=401, detail="Authentication required")

        job = self.scraper.job_queue.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if not self._can_access_job(job, current_user):
            raise HTTPException(status_code=403, detail="Not authorized to cancel this job")

        cancelled = await self.scraper.job_queue.cancel_job(job_id)
        if not cancelled:
            raise HTTPException(status_code=404, detail="Job not found")

        return {
            "job_id": job_id,
            "status": cancelled.status.name.lower(),
            "cancel_requested": cancelled.cancel_requested,
            "message": "Job cancellation requested" if cancelled.status != JobStatus.CANCELLED else "Job cancelled",
        }

    def get_service_status(self) -> dict[str, Any]:
        """Get service status and statistics"""
        if self._stopping:
            return {
                "status": "stopping",
                "initialized": False,
                "queue": self.scraper.job_queue.get_status() if self.scraper is not None else {},
            }
        if not self._initialized:
            return {"status": "not_initialized", "initialized": False}

        if self.scraper is None:
            return {
                "status": "unavailable",
                "initialized": True,
                "scraper_available": False,
                "queue": {
                    "active_jobs": 0,
                    "completed_jobs": 0,
                    "pending_by_priority": {priority.name: 0 for priority in JobPriority},
                },
                "active_jobs": 0,
                "rate_limiter": None,
            }

        queue_status = self.scraper.job_queue.get_status()

        return {
            "status": "operational",
            "initialized": True,
            "queue": queue_status,
            "active_jobs": queue_status.get("active_jobs", 0),
            "rate_limiter": {
                "max_rps": self.scraper.rate_limiter.max_rps,
                "max_rpm": self.scraper.rate_limiter.max_rpm,
                "max_rph": self.scraper.rate_limiter.max_rph,
            },
        }


# Global service instance
_web_scraping_service: Optional[WebScrapingService] = None


def get_web_scraping_service() -> WebScrapingService:
    """Get or create web scraping service instance"""
    global _web_scraping_service
    if _web_scraping_service is None:
        _web_scraping_service = WebScrapingService()
    return _web_scraping_service


# Integration with existing API
async def process_web_scraping_task(**kwargs) -> dict[str, Any]:
    """
    Process web scraping task - drop-in replacement for the placeholder function.

    This function maintains the same interface as the original but uses
    the enhanced scraping service.
    """
    service = get_web_scraping_service()
    return await service.process_web_scraping_task(**kwargs)


# Cleanup on shutdown
async def shutdown_web_scraping_service():
    """Shutdown the web scraping service"""
    global _web_scraping_service
    service = _web_scraping_service
    if service:
        await service.shutdown()
        if _web_scraping_service is service and not service._stopping:
            _web_scraping_service = None
