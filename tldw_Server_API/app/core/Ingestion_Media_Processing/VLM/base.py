from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class VLMDetection:
    """
    A single detection output by a VLM backend.

    Attributes:
        label: Semantic label (e.g., "table", "figure", "chart").
        score: Confidence score (0-1).
        bbox: Bounding box in pixel coordinates [x0, y0, x1, y1].
        metadata: Backend-specific metadata (e.g., page number, extra scores).
    """
    label: str
    score: float
    bbox: list[float]
    metadata: dict[str, Any]


@dataclass
class VLMResult:
    """Structured result containing detections and any optional text summaries."""
    detections: list[VLMDetection]
    # Optional textual outputs (e.g., captions) - empty for detectors-only backends
    texts: list[str] | None = None
    extra: dict[str, Any] | None = None


class VLMBackend(ABC):
    """
    Base interface for VLM backends used by ingestion.

    Backends should be lightweight to construct; heavy models should load lazily on first use.
    """

    name: str = "base"
    # Module probes for listing without importing the provider runtime.
    provider_modules: tuple[str, ...] = ()

    @classmethod
    def available(cls) -> bool:
        """Return True if the backend can run in the current environment."""
        return True

    def describe(self) -> dict[str, Any]:
        """Lightweight descriptor for endpoint health checks and listing."""
        return {"name": getattr(self, "name", self.__class__.__name__)}

    @abstractmethod
    def process_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> VLMResult:
        """
        Process image bytes and return detections/captions.

        Args:
            image_bytes: Encoded image bytes (e.g., PNG/JPEG)
            mime_type: Optional MIME type
            context: Optional context (e.g., page number)
        """
        raise NotImplementedError
