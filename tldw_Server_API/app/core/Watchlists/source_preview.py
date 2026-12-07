"""HTTP-free Watchlists source preview and diagnostic helpers."""

from __future__ import annotations

import asyncio
import html
import inspect
import json
import re
from typing import Any, cast

from loguru import logger

from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import (
    PreviewItem,
    PreviewResponse,
    SourcePreviewDiagnostics,
    SourceType,
)
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta
from tldw_Server_API.app.core.testing import is_test_mode as _is_test_mode
from tldw_Server_API.app.core.Watchlists import fetchers as _fetchers
from tldw_Server_API.app.core.Watchlists.fetchers import (
    fetch_rss_feed,
    fetch_site_items_with_rules,
    fetch_site_top_links,
    validate_selector_rules,
)
from tldw_Server_API.app.core.Watchlists.source_validation import (
    DEFAULT_MAX_SETTINGS_BYTES,
    SourceValidationError,
    forum_default_top_n,
    normalize_and_validate_source_url,
    validate_http_url,
)

_ORIG_FETCH_RSS_FEED = fetch_rss_feed
_ORIG_FETCH_SITE_ITEMS_WITH_RULES = fetch_site_items_with_rules
_ORIG_FETCH_SITE_TOP_LINKS = fetch_site_top_links

_SOURCE_DEDUPE_IDENTITY_KEYS = (
    "guid_xpath",
    "guid_selector",
    "id_xpath",
    "id_selector",
    "link_xpath",
    "link_selector",
    "url_xpath",
    "url_selector",
)

_PREVIEW_NONCRITICAL_EXCEPTIONS = (
    asyncio.TimeoutError,
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    re.error,
)

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?(?:</\1\s*>|$)", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[a-zA-Z/!?][^>]*>")
_WHITESPACE_RE = re.compile(r"\s+")


class SourcePreviewError(RuntimeError):
    """Domain error raised for invalid source preview configuration or execution."""


def strip_html_to_text(value: str | None, *, max_chars: int = 400) -> str:
    """Strip HTML tags, comments, script/style blocks, unescape entities, and cap length."""
    if value is None:
        return ""
    if max_chars <= 0:
        return ""
    raw = str(value)
    # Strip raw script/style/comments before unescaping so escaped </script> inside scripts cannot break pairing.
    pre_cleaned = _HTML_COMMENT_RE.sub(" ", _SCRIPT_STYLE_RE.sub(" ", raw))
    unescaped = html.unescape(pre_cleaned)
    # Strip entity-decoded script/style/comments and tag-like sequences while keeping math such as "2 < 3".
    post_cleaned = _HTML_COMMENT_RE.sub(" ", _SCRIPT_STYLE_RE.sub(" ", unescaped))
    stripped = _HTML_TAG_RE.sub(" ", post_cleaned)
    collapsed = _WHITESPACE_RE.sub(" ", stripped).strip()
    if len(collapsed) > max_chars:
        return collapsed[:max_chars].rstrip()
    return collapsed


def format_selector_diagnostic(issue: Any) -> str:
    """Format selector validation output into one concise preview diagnostic."""
    if not isinstance(issue, dict):
        return str(issue)
    key = str(issue.get("key") or "selector").strip() or "selector"
    label = str(issue.get("error") or issue.get("warning") or issue.get("detail") or "issue")
    detail = str(issue.get("detail") or "").strip()
    if detail and detail != label:
        label = f"{label}: {detail}"
    selector = str(issue.get("selector") or "").strip()
    count = issue.get("count")
    summary = f"{key}: {label}"
    if selector:
        summary = f"{summary} ({selector})"
    if isinstance(count, int):
        summary = f"{summary}; count={count}"
    return summary


def format_fetch_diagnostic_error(error: Any) -> str | None:
    """Format a fetch failure for user-visible source-test diagnostics."""
    if error is None:
        return None
    raw = str(error).strip() or error.__class__.__name__
    normalized = _WHITESPACE_RE.sub(" ", raw).strip()
    if not normalized:
        return None
    return normalized[:240]


def apply_fetch_diagnostic_events(
    diagnostics: SourcePreviewDiagnostics,
    events: list[dict[str, Any]],
) -> None:
    """Copy the first meaningful fetch status/error observation onto diagnostics."""
    selected_status: int | None = None
    selected_error: str | None = None
    for event in events:
        status = event.get("status")
        if isinstance(status, int):
            if selected_status is None:
                selected_status = status
            status_is_failure = status // 100 != 2 and status != 304
        else:
            status_is_failure = False
        formatted_error = format_fetch_diagnostic_error(event.get("error"))
        if selected_error is None and (formatted_error or status_is_failure):
            if isinstance(status, int):
                selected_status = status
            selected_error = formatted_error or f"HTTP {status}"
            break
    diagnostics.fetch_status = selected_status
    diagnostics.fetch_error = selected_error


def _first_present_rule_key(rules: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    """Return the first configured scrape-rule key from a preferred key list."""
    for key in keys:
        value = rules.get(key)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return key
    return None


def infer_source_dedupe_preview_key(rules: dict[str, Any]) -> str:
    """Infer which scrape-rule field will likely provide item identity."""
    identity_key = _first_present_rule_key(
        rules,
        _SOURCE_DEDUPE_IDENTITY_KEYS,
    )
    if identity_key:
        return identity_key
    alternates = rules.get("alternates")
    if isinstance(alternates, list):
        for alt in alternates:
            if not isinstance(alt, dict):
                continue
            identity_key = _first_present_rule_key(
                alt,
                _SOURCE_DEDUPE_IDENTITY_KEYS,
            )
            if identity_key:
                return f"alternates.{identity_key}"
    return "url"


def build_source_preview_diagnostics(
    *,
    fetch_mode: str,
    scrape_rules: dict[str, Any] | None = None,
    fetch_status: int | None = None,
    fetch_error: Any = None,
) -> SourcePreviewDiagnostics:
    """Build optional source-test diagnostics without changing preview item behavior."""
    diagnostics = SourcePreviewDiagnostics(fetch_mode=fetch_mode)
    diagnostics.fetch_status = fetch_status
    diagnostics.fetch_error = format_fetch_diagnostic_error(fetch_error)
    if not scrape_rules:
        return diagnostics

    validation = validate_selector_rules(scrape_rules)
    diagnostics.selector_errors = [format_selector_diagnostic(issue) for issue in (validation.get("errors") or [])]
    for issue in validation.get("warnings") or []:
        warning = issue.get("warning") if isinstance(issue, dict) else None
        formatted = format_selector_diagnostic(issue)
        if warning == "no_matches":
            diagnostics.no_match_warnings.append(formatted)
        elif warning == "non_unique_selector":
            diagnostics.non_unique_warnings.append(formatted)
        elif warning == "fragile_selector":
            diagnostics.fragile_selector_warnings.append(formatted)
        else:
            diagnostics.selector_warnings.append(formatted)
    diagnostics.dedupe_preview_key = infer_source_dedupe_preview_key(scrape_rules)
    return diagnostics


def _validate_preview_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    """Validate preview settings container, size, and scrape_rules.list_url scheme."""
    if settings is None:
        return {}
    if not isinstance(settings, dict):
        raise SourceValidationError("settings_must_be_object")
    try:
        encoded = json.dumps(settings, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise SourceValidationError("settings_not_json_serializable") from exc
    if len(encoded) > DEFAULT_MAX_SETTINGS_BYTES:
        raise SourceValidationError(f"settings_too_large: max {DEFAULT_MAX_SETTINGS_BYTES} bytes")
    scrape_rules = settings.get("scrape_rules")
    if scrape_rules is not None:
        if not isinstance(scrape_rules, dict):
            raise SourceValidationError("scrape_rules_must_be_object")
        list_url = scrape_rules.get("list_url")
        if list_url is not None and str(list_url).strip():
            validate_http_url(str(list_url), field_name="scrape_rules.list_url")
    return settings


def _resolve_fetch_rss_feed():
    return fetch_rss_feed if fetch_rss_feed is not _ORIG_FETCH_RSS_FEED else _fetchers.fetch_rss_feed


def _resolve_fetch_site_items_with_rules():
    if fetch_site_items_with_rules is not _ORIG_FETCH_SITE_ITEMS_WITH_RULES:
        return fetch_site_items_with_rules
    return _fetchers.fetch_site_items_with_rules


def _resolve_fetch_site_top_links():
    if fetch_site_top_links is not _ORIG_FETCH_SITE_TOP_LINKS:
        return fetch_site_top_links
    return _fetchers.fetch_site_top_links


def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if kwarg in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


async def build_source_preview(
    *,
    source_id: int,
    source_url: str,
    source_type: str,
    settings: dict[str, Any] | None,
    limit: int,
    tenant_id: str = "default",
    etag: str | None = None,
    last_modified: str | None = None,
    timeout_seconds: float | None = None,
    clamp_scrape_pages: bool = False,
) -> PreviewResponse:
    """Validate, fetch, and format a source preview response without FastAPI/HTTP dependencies."""
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise SourcePreviewError("invalid_timeout_seconds")

    normalized_url, _ = normalize_and_validate_source_url(source_url, source_type)
    safe_settings = _validate_preview_settings(settings)
    st = str(source_type or "").strip().lower()

    async def _run_bounded(coro: Any) -> Any:
        if timeout_seconds is not None:
            return await asyncio.wait_for(coro, timeout=timeout_seconds)
        return await coro

    def _timeout_message() -> str:
        if timeout_seconds is None:
            return "Preview timed out"
        return f"Preview timed out after {timeout_seconds:g}s"

    items: list[dict[str, Any]] = []
    feed_title: str | None = None
    test_mode = _is_test_mode()
    diagnostics: SourcePreviewDiagnostics | None = None

    if st == "rss":
        diagnostics = build_source_preview_diagnostics(fetch_mode="rss")
        rss_fn = _resolve_fetch_rss_feed()
        try:
            res = await _run_bounded(
                rss_fn(
                    normalized_url,
                    etag=etag,
                    last_modified=last_modified,
                    tenant_id=tenant_id,
                )
            )
            if isinstance(res, dict):
                status = res.get("status")
                if isinstance(status, int):
                    diagnostics.fetch_status = status
                    if status // 100 != 2 and status != 304:
                        diagnostics.fetch_error = (
                            format_fetch_diagnostic_error(res.get("error")) or f"HTTP {status}"
                        )
                raw_feed_title = res.get("feed_title")
                if isinstance(raw_feed_title, str) and raw_feed_title.strip():
                    feed_title = raw_feed_title.strip()
                diagnostics.suggested_feed_urls = list(res.get("feed_links") or [])
            items = res.get("items", []) if isinstance(res, dict) else []
        except TimeoutError as exc:
            if timeout_seconds is not None:
                logger.debug(f"watchlists.test_source: rss fetch timed out after {timeout_seconds}s")
                diagnostics.fetch_error = _timeout_message()
            else:
                logger.debug(f"watchlists.test_source: rss fetch failed: {exc}")
                diagnostics.fetch_error = format_fetch_diagnostic_error(exc)
            items = []
        except _PREVIEW_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"watchlists.test_source: rss fetch failed: {exc}")
            diagnostics.fetch_error = format_fetch_diagnostic_error(exc)
            items = []
    elif st in {"site", "forum"}:
        scrape_rules = (
            safe_settings.get("scrape_rules") if isinstance(safe_settings.get("scrape_rules"), dict) else None
        )
        if scrape_rules:
            diagnostics = build_source_preview_diagnostics(
                fetch_mode="scrape_rules",
                scrape_rules=scrape_rules,
            )
            effective_rules = dict(scrape_rules)
            if clamp_scrape_pages:
                effective_rules.pop("pagination", None)
            fetch_events: list[dict[str, Any]] = []
            rules_fn = _resolve_fetch_site_items_with_rules()
            try:
                items = await _run_bounded(
                    rules_fn(
                        base_url=str(effective_rules.get("list_url") or normalized_url),
                        rules=effective_rules,
                        tenant_id=tenant_id,
                        fetch_diagnostics=fetch_events.append,
                    )
                )
            except TimeoutError as exc:
                apply_fetch_diagnostic_events(diagnostics, fetch_events)
                if timeout_seconds is not None:
                    logger.debug(f"watchlists.test_source: scrape rules fetch timed out after {timeout_seconds}s")
                    diagnostics.fetch_error = diagnostics.fetch_error or _timeout_message()
                else:
                    logger.debug(f"watchlists.test_source: scrape rules fetch failed: {exc}")
                    diagnostics.fetch_error = diagnostics.fetch_error or format_fetch_diagnostic_error(exc)
                items = []
            except _PREVIEW_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"watchlists.test_source: scrape rules fetch failed: {exc}")
                apply_fetch_diagnostic_events(diagnostics, fetch_events)
                diagnostics.fetch_error = diagnostics.fetch_error or format_fetch_diagnostic_error(exc)
                items = []
            else:
                apply_fetch_diagnostic_events(diagnostics, fetch_events)
        elif test_mode:
            diagnostics = build_source_preview_diagnostics(fetch_mode="test_mode")
            items = [
                {
                    "title": "Test scraped item 1",
                    "url": f"{normalized_url.rstrip('/')}/test-item-1",
                    "summary": "Test summary from source preview.",
                }
            ]
        else:
            diagnostics = build_source_preview_diagnostics(fetch_mode="discovery")
            top_links_fn = _resolve_fetch_site_top_links()
            try:
                default_top_n = forum_default_top_n() if st == "forum" else 1
                top_n = int(safe_settings.get("top_n", default_top_n) or default_top_n)
                discover_method = str(safe_settings.get("discover_method", "auto")).lower()
                call_kwargs: dict[str, Any] = {"top_n": top_n, "method": discover_method}
                if _accepts_kwarg(top_links_fn, "tenant_id"):
                    call_kwargs["tenant_id"] = tenant_id
                urls = await _run_bounded(top_links_fn(normalized_url, **call_kwargs))
            except TimeoutError:
                if timeout_seconds is not None:
                    logger.debug(f"watchlists.test_source: site discovery timed out after {timeout_seconds}s")
                    diagnostics.fetch_error = _timeout_message()
                    urls = []
                else:
                    urls = [normalized_url]
            except _PREVIEW_NONCRITICAL_EXCEPTIONS:
                urls = [normalized_url]
            items = [{"url": url} for url in (urls or [])]

    if limit and limit > 0:
        items = items[:limit]

    preview_items: list[PreviewItem] = []
    for entry in items:
        preview_items.append(
            PreviewItem(
                source_id=int(source_id),
                source_type=cast(SourceType, st),
                url=entry.get("url"),
                title=entry.get("title"),
                summary=entry.get("summary"),
                published_at=entry.get("published") or entry.get("published_at"),
                decision="ingest",
                matched_action=None,
                matched_filter_key=None,
                matched_filter_id=None,
                matched_filter_type=None,
                flagged=False,
            )
        )

    total = len(preview_items)
    return PreviewResponse(
        feed_title=feed_title,
        items=preview_items,
        total=total,
        pagination=build_offset_pagination_meta(
            limit=limit,
            offset=0,
            total=total,
            count=total,
            has_more=False,
        ),
        ingestable=total,
        filtered=0,
        diagnostics=diagnostics,
    )
