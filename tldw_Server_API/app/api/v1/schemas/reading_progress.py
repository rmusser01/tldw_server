# Reading Progress Schemas
# Schemas for document reading progress tracking
#
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Self

from pydantic import BaseModel, Field, model_validator


class ViewMode(str, Enum):
    """Document view modes."""

    single = "single"
    continuous = "continuous"
    thumbnails = "thumbnails"


class ReadingProgressUpdate(BaseModel):
    """Request body for updating reading progress."""

    current_page: int = Field(..., ge=1, description="Current page number (1-indexed)")
    total_pages: int = Field(..., ge=1, description="Total pages in the document")
    zoom_level: int = Field(default=100, ge=25, le=400, description="Zoom level percentage")
    view_mode: ViewMode = Field(default=ViewMode.single, description="View mode")
    cfi: str | None = Field(
        None, description="EPUB CFI (Canonical Fragment Identifier) for precise position"
    )
    percentage: float | None = Field(
        None, ge=0, le=100, description="Reading progress percentage for EPUB"
    )

    @model_validator(mode="after")
    def validate_page_range(self) -> Self:
        """Validate the page position before replacing the saved progress."""
        if self.current_page > self.total_pages:
            raise ValueError("current_page cannot exceed total_pages")
        return self


class ReadingProgressResponse(BaseModel):
    """Response containing reading progress for a document."""

    media_id: int = Field(..., description="ID of the media item")
    current_page: int = Field(..., ge=1, description="Current page number (1-indexed)")
    total_pages: int = Field(..., ge=1, description="Total pages in the document")
    zoom_level: int = Field(default=100, ge=25, le=400, description="Zoom level percentage")
    view_mode: ViewMode = Field(default=ViewMode.single, description="View mode")
    percent_complete: float = Field(..., ge=0, le=100, description="Reading progress percentage")
    cfi: str | None = Field(
        None, description="EPUB CFI for precise position restoration"
    )
    last_read_at: datetime = Field(..., description="When the document was last read")


class ReadingProgressNotFound(BaseModel):
    """Response when no reading progress exists for a document."""

    media_id: int = Field(..., description="ID of the media item")
    has_progress: bool = Field(default=False, description="Whether progress exists")


class BatchReadingProgressRequest(BaseModel):
    """Request body for batch reading progress lookup."""

    media_ids: list[int] = Field(
        ...,
        max_length=200,
        description="List of media IDs to retrieve reading progress for (max 200)",
    )


class BatchReadingProgressResponse(BaseModel):
    """Response mapping media_id to saved reading progress (omits items without progress)."""

    progress: dict[int, ReadingProgressResponse] = Field(
        default_factory=dict,
        description="Map of media_id to reading progress",
    )


__all__ = [
    "ViewMode",
    "ReadingProgressUpdate",
    "ReadingProgressResponse",
    "ReadingProgressNotFound",
    "BatchReadingProgressRequest",
    "BatchReadingProgressResponse",
]
