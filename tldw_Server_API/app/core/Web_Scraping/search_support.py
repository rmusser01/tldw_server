"""Shared config and guard helpers for live web search."""

from __future__ import annotations

import asyncio
import json
from functools import lru_cache
from typing import Any

from tldw_Server_API.app.core.Chat.Chat_Deps import ChatConfigurationError
from tldw_Server_API.app.core.config import load_and_log_configs
from tldw_Server_API.app.core.exceptions import NetworkError, RetryExhaustedError
from tldw_Server_API.app.core.Security.egress import ConfiguredEndpointScope
from tldw_Server_API.app.core.Utils.Utils import logging
from tldw_Server_API.app.core.Web_Scraping.outbound_policy import (
    WebOutboundPolicyDecision,
    decide_web_outbound_policy_sync,
)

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
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS as e:
        logging.warning(f"Failed to extract domain from URL {url}: {str(e)}")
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
    return load_and_log_configs()


def _provider_outbound_policy_decision(
    url: str,
    *,
    source: str,
    stage: str = "provider_request",
    configured_endpoint: ConfiguredEndpointScope | None = None,
) -> WebOutboundPolicyDecision:
    """Return the shared outbound-policy decision for a websearch provider URL."""
    try:
        return decide_web_outbound_policy_sync(
            url,
            respect_robots=False,
            source=source,
            stage=stage,
            **({"configured_endpoint": configured_endpoint} if configured_endpoint is not None else {}),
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
    logging.error(message)
