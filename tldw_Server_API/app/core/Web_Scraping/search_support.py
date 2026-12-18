"""Shared config and guard helpers for live web search."""

from __future__ import annotations

import asyncio
import json
import re
from functools import lru_cache
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

from tldw_Server_API.app.core.Chat.Chat_Deps import ChatConfigurationError
from tldw_Server_API.app.core.config import load_and_log_configs
from tldw_Server_API.app.core.exceptions import (
    JSONDecodeError as CoreJSONDecodeError,
)
from tldw_Server_API.app.core.exceptions import (
    NetworkError,
    RetryExhaustedError,
)
from tldw_Server_API.app.core.Security.egress import ConfiguredEndpointScope
from tldw_Server_API.app.core.Utils.Utils import logging
from tldw_Server_API.app.core.Web_Scraping.outbound_policy import (
    WebOutboundPolicyDecision,
    decide_web_outbound_policy_sync,
)
from tldw_Server_API.app.core.Web_Scraping.ua_profiles import build_browser_headers, pick_ua_profile


class WebSearchValidationError(ValueError):
    """Safe caller-facing validation failure for web search parameters."""


_WEBSEARCH_NONCRITICAL_EXCEPTIONS = (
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
    UnicodeDecodeError,
    json.JSONDecodeError,
    CoreJSONDecodeError,
    ChatConfigurationError,
    NetworkError,
    RetryExhaustedError,
)


def extract_domain(url: str) -> str:
    """
    Extract domain name from URL

    Args:
        url (str): Full URL

    Returns:
        str: Domain name
    """
    try:
        from urllib.parse import urlparse
        parsed_uri = urlparse(url)
        domain = parsed_uri.netloc
        return domain.replace('www.', '')
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        logging.warning("Failed to extract domain from search result URL")
        return url


def _truncate_text(value: str | None, max_len: int = 600) -> str:
    if not value:
        return ""
    text = str(value).strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "..."


@lru_cache(maxsize=1)
def get_loaded_config() -> dict[str, Any]:
    """Lazy, cached config loader to avoid import-time I/O and duplicate logs."""
    return load_and_log_configs() or {}


def _provider_outbound_policy_decision(
    url: str,
    *,
    source: str,
    stage: str = "provider_request",
    configured_endpoint: ConfiguredEndpointScope | None = None,
) -> WebOutboundPolicyDecision:
    """Return the shared outbound-policy decision for a websearch provider URL."""
    try:
        if configured_endpoint is not None:
            return decide_web_outbound_policy_sync(
                url,
                respect_robots=False,
                source=source,
                stage=stage,
                configured_endpoint=configured_endpoint,
            )
        return decide_web_outbound_policy_sync(
            url,
            respect_robots=False,
            source=source,
            stage=stage,
        )
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS as exc:
        raise ValueError(f"Outbound policy evaluation failed: {exc}") from exc


def _enforce_provider_outbound_policy(
    url: str,
    *,
    source: str,
    stage: str = "provider_request",
    configured_endpoint: ConfiguredEndpointScope | None = None,
) -> None:
    decision = _provider_outbound_policy_decision(url, source=source, stage=stage, configured_endpoint=configured_endpoint)
    if not decision.allowed:
        raise ValueError(f"Blocked by outbound policy: {decision.reason}")


def _set_processing_error(output_dict: dict[str, Any], message: str) -> None:
    output_dict["processing_error"] = message
    logging.error("Web search result processing failed")


_WEBSEARCH_SENSITIVE_LOG_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "deepseek_api_key",
    "deepseek_search_api_key",
    "firecrawl_api_key",
    "google_search_api_key",
    "key",
    "serper_search_api_key",
    "tavily_search_api_key",
    "token",
    "x-api-key",
    "x-subscription-token",
}
_WEBSEARCH_SENSITIVE_PAIR_RE = re.compile(
    r"(?i)\b("
    + "|".join(re.escape(key) for key in sorted(_WEBSEARCH_SENSITIVE_LOG_KEYS, key=len, reverse=True))
    + r")\s*=\s*[^&\s]+"
)


def _redact_websearch_log_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: (
                "[REDACTED]"
                if str(key).strip().lower() in _WEBSEARCH_SENSITIVE_LOG_KEYS
                else _redact_websearch_log_value(inner_value)
            )
            for key, inner_value in value.items()
        }
    if isinstance(value, list):
        return [_redact_websearch_log_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_websearch_log_value(item) for item in value)
    if isinstance(value, str):
        return _redact_websearch_log_text(value)
    return value


def _redact_websearch_log_text(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        safe_pairs = [
            (
                key,
                "[REDACTED]"
                if key.strip().lower() in _WEBSEARCH_SENSITIVE_LOG_KEYS
                else redacted_value,
            )
            for key, raw_value in parse_qsl(parsed.query, keep_blank_values=True)
            for redacted_value in (_redact_websearch_log_text(raw_value),)
        ]
        safe_query = urlencode(safe_pairs, doseq=True, quote_via=quote)
        return urlunparse(parsed._replace(query=safe_query, fragment=""))
    return _WEBSEARCH_SENSITIVE_PAIR_RE.sub(lambda match: f"{match.group(1)}=[REDACTED]", value)


def _websearch_browser_headers(
    *, accept_lang: str = "en-US,en;q=0.5", referer: str = "https://www.google.com/", restrict_encodings_for_requests: bool = True
):
    """Build realistic browser headers for web search endpoints.

    Uses centralized UA profiles so providers do not hard-code User-Agent.
    """
    profile = pick_ua_profile("fixed")
    base = build_browser_headers(profile=profile, accept_lang=accept_lang)
    if restrict_encodings_for_requests:
        # requests doesn't decode br/zstd by default; restrict to gzip,deflate
        base["Accept-Encoding"] = "gzip, deflate"
    base.update({
        "Referer": referer,
        "Connection": "keep-alive",
    })
    return base


def _close_response(resp: Any) -> None:
    close = getattr(resp, "close", None)
    if callable(close):
        close()
