"""Bound synchronous article analysis across web scraping entry points."""

import asyncio
import threading
from collections.abc import Callable, Generator
from typing import Any

from tldw_Server_API.app.core.LLM_Calls import bounded_daemon


async def run_web_summary(
    analyze: Callable[..., str | Generator[str, None, None]],
    *,
    recursive_summarization: bool = False,
    **options: Any,
) -> str:
    """Keep the provider slot until the synchronous call exits, including on cancellation."""
    # A fetch can request cancellation and return without another suspension.
    await asyncio.sleep(0)
    cancel_event = threading.Event() if recursive_summarization else None
    if recursive_summarization:
        options.update(recursive_summarization=True, cancel_event=cancel_event)

    def summarize() -> str:
        result = analyze(**options)
        if isinstance(result, str):
            return result
        # This boundary only stores complete text. Retire an unexpected stream
        # on the worker before releasing its provider slot.
        result.close()
        return "Error: Unexpected streaming response for article summary."

    try:
        result: str = await bounded_daemon.await_bounded_sync_call(
            summarize,
            pool=bounded_daemon.SYNC_ADAPTER_CALL_POOL,
            cancel_event=cancel_event,
            exhaustion_message="Web article summary capacity is exhausted.",
        )
        return result
    except bounded_daemon.DaemonCapacityError as error:
        return f"Error: {error}"


def mark_analysis_state(
    article: dict[str, Any],
    field_name: str,
    status: str,
    message: str,
) -> dict[str, Any]:
    """Expose a skipped or failed analysis while retaining the extracted article."""
    article[field_name] = None
    article["analysis_status"] = status
    article["analysis_error"] = message
    warnings = article.setdefault("warnings", [])
    if isinstance(warnings, list) and message not in warnings:
        warnings.append(message)
    return article


def record_web_summary(article: dict[str, Any], field_name: str, value: str | None) -> None:
    """Keep provider failures in per-article diagnostics and out of stored analysis."""
    if not isinstance(value, str) or not value.strip().lower().startswith("error:"):
        article[field_name] = value
        return
    detail = value.strip().split(":", 1)[1].strip() or "Analysis failed."
    normalized = detail.lower()
    status = "skipped" if "provider is required" in normalized or "no api specified" in normalized else "failed"
    mark_analysis_state(article, field_name, status, detail)
