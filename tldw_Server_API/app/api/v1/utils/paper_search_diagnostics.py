"""Bounded diagnostics shared by legacy research and paper search routes."""

from typing import Literal

from fastapi import HTTPException
from loguru import logger

PROVIDER_TIMEOUT_DETAIL = "Upstream provider request timed out"
PROVIDER_ERROR_DETAIL = "Upstream provider request failed"
PROVIDER_UNEXPECTED_DETAIL = "Unexpected provider error"
PROVIDER_NOT_CONFIGURED_DETAIL = "Upstream provider not configured"


def log_paper_search(operation: str, page: int, size: int) -> None:
    """Record the route and pagination without recording any search terms."""
    logger.info("Paper search operation={} page={} size={}", operation, page, size)


def paper_search_error(
    operation: str,
    status: int,
    category: Literal["upstream", "timeout", "unexpected", "unconfigured"] = "upstream",
) -> HTTPException:
    """Keep adapter messages and exception context out of diagnostics and details."""
    details = {
        "upstream": PROVIDER_ERROR_DETAIL,
        "timeout": PROVIDER_TIMEOUT_DETAIL,
        "unexpected": PROVIDER_UNEXPECTED_DETAIL,
        "unconfigured": PROVIDER_NOT_CONFIGURED_DETAIL,
    }
    logger.error("Paper search operation={} status={} category={}", operation, status, category)
    return HTTPException(status_code=status, detail=details[category])


def adapter_search_error(operation: str, message: str, *, forward_http: bool = False) -> HTTPException:
    """Preserve the gateway status unless this route forwards adapter HTTP errors."""
    if "timed out" in message.lower():
        return paper_search_error(operation, 504, "timeout")
    if forward_http and "http error" in message.lower():
        for word in message.split():
            if len(word) == 3 and word.isdecimal() and 400 <= int(word) < 600:
                return paper_search_error(operation, int(word))
    return paper_search_error(operation, 502)
