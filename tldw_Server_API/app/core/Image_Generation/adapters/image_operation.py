"""Shared deadline for one remote image generation, including result retrieval."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tldw_Server_API.app.core.Image_Generation.exceptions import ImageGenerationError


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
        # base64 image plus room for the provider's JSON envelope.
        json_limit = 4 * ((self.max_bytes + 2) // 3) + 64 * 1024
        timeout = self.remaining()
        try:
            data = fetch(timeout=timeout, deadline=self.deadline, max_response_bytes=json_limit, **kwargs)
        except Exception as exc:
            self.remaining()
            raise ImageGenerationError(f"{self.provider} {failure}") from exc
        self.remaining()
        return data

    def download(self, fetch: Callable[..., tuple[bytes, str]], url: str) -> tuple[bytes, str]:
        """Apply the remaining time and the original output limit to a result URL."""
        timeout = self.remaining()
        try:
            result = fetch(url, timeout=timeout, deadline=self.deadline, max_bytes=self.max_bytes)
        except ImageGenerationError:
            self.remaining()
            raise
        self.remaining()
        return result
