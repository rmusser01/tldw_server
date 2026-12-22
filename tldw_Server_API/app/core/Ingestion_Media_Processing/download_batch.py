"""Request-owned download pools for process-only media routes."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from http.cookiejar import DefaultCookiePolicy
from pathlib import Path

from tldw_Server_API.app.core.exceptions import (
    DownloadError,
    EgressPolicyError,
    HTTPHopError,
    NetworkError,
    RetryExhaustedError,
)
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker

from . import download_utils
from .persistence import _document_like_concurrency_limit

_DOWNLOAD_ERRORS = (
    *download_utils._DOWNLOAD_UTILS_DOWNLOAD_EXCEPTIONS,
    DownloadError,
    EgressPolicyError,
    HTTPHopError,
    NetworkError,
    RetryExhaustedError,
)


async def download_urls(
    urls: Sequence[str],
    *,
    target_dir: Path,
    allowed_extensions: set[str],
    disallow_content_types: set[str] | None = None,
) -> list[Path | Exception]:
    """Download into a caller-owned directory and return one outcome per position."""
    if not urls:
        return []
    limit = min(len(urls), _document_like_concurrency_limit())
    pending = enumerate(urls)
    completed: dict[int, Path | Exception] = {}
    try:
        client = download_utils._create_async_client(timeout=60.0)
    except _DOWNLOAD_ERRORS as exc:
        # Client setup previously failed independently inside each download.
        return [exc] * len(urls)

    async def worker() -> None:
        # Each worker takes the next position before yielding to the event loop.
        for index, url in pending:
            try:
                completed[index] = await download_utils.download_url_async(
                    client=client,
                    url=url,
                    target_dir=target_dir,
                    allowed_extensions=allowed_extensions,
                    check_extension=True,
                    disallow_content_types=disallow_content_types,
                )
            except _DOWNLOAD_ERRORS as exc:
                completed[index] = exc

    try:
        # Retain pooled connections without sending cookies from an earlier input.
        client.cookies.jar.set_policy(DefaultCookiePolicy(allowed_domains=()))
        async with asyncio.TaskGroup() as group:
            workers = [group.create_task(worker()) for _ in range(limit)]
        if any(task.cancelled() for task in workers):
            raise asyncio.CancelledError
    finally:
        await await_owned_worker(client.aclose())
    return [completed[index] for index in range(len(urls))]
