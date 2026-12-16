"""Asynchronous admission for the synchronous central URL policy."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from tldw_Server_API.app.core.Security.egress import URLPolicyResult

from ..runtime.controls import owned_to_thread


async def evaluate_egress(
    evaluate: Callable[[str], URLPolicyResult],
    url: str,
) -> URLPolicyResult:
    """Include executor queue time in the central resolver's two-second budget."""
    try:
        # The resolver already limits outstanding DNS workers. Retain the
        # scraper's physical work ownership if this awaiter is cancelled.
        async with asyncio.timeout(2.0):
            return await owned_to_thread(evaluate, url)
    except TimeoutError:
        return URLPolicyResult(False, "Host could not be resolved", reason_code="dns_unresolved")
