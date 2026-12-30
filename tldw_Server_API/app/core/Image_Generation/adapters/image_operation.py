"""Shared deadline for one remote image generation, including result retrieval."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Image_Generation.exceptions import ImageGenerationError

_URL_QUERY_RE = re.compile(r"(\bhttps?://[^\s?#]+)\?[^\s\"'<>]*")


def _scrub_exc_urls(exc: BaseException) -> str:
    return _URL_QUERY_RE.sub(r"\1?<redacted>", str(exc))


class ImageOperation:
    """Share one provider timeout across the remote work in a generate() call.

    Submission, polls, sleeps and result downloads consume the same budget.
    Model Studio's automatic fallback inherits the time left by its sync attempt.
    Local format conversion happens after remote work completes.
    """

    def __init__(self, provider: str, timeout: float, max_bytes: int, clock: Callable[[], float]) -> None:
        self.provider = provider
        self.clock = clock
        self.deadline = clock() + float(timeout)
        self.max_bytes = max_bytes

    def remaining(self) -> float:
        """Reject expired work before dispatch and late responses on return."""
        seconds = self.deadline - self.clock()
        if seconds <= 0:
            raise ImageGenerationError(f"timed out waiting for {self.provider} image task result")
        return seconds

    def request_json(self, fetch: Callable[..., Any], failure: str, **kwargs: Any) -> Any:
        """Bound HTTP retries and reads as well as the per-request inactivity timeout."""
        # Deadline-aware HTTP requires a bounded response. Allow an inline
        # base64 image plus proportional headroom for JSON escaping and envelopes.
        base64_limit = 4 * ((self.max_bytes + 2) // 3)
        json_limit = base64_limit + max(64 * 1024, base64_limit // 16)
        timeout = self.remaining()
        try:
            data = fetch(timeout=timeout, deadline=self.deadline, max_response_bytes=json_limit, **kwargs)
        except Exception as exc:
            self.remaining()
            logger.warning("{} {}: {}: {}", self.provider, failure, type(exc).__name__, _scrub_exc_urls(exc))
            raise ImageGenerationError(f"{self.provider} {failure}") from exc
        self.remaining()
        return data

    def download(
        self, fetch: Callable[..., tuple[bytes, str]], url: str, **kwargs: Any
    ) -> tuple[bytes, str]:
        """Apply the remaining time and the original output limit to a result URL."""
        timeout = self.remaining()
        try:
            result = fetch(url, timeout=timeout, deadline=self.deadline, max_bytes=self.max_bytes, **kwargs)
        except ImageGenerationError:
            self.remaining()
            raise
        self.remaining()
        return result
