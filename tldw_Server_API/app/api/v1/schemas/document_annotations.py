# Document Annotations Schemas
# Schemas for document annotation CRUD operations
#
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Self

from pydantic import BaseModel, Field, model_validator


class AnnotationColor(str, Enum):
    """Available highlight colors for annotations."""

    yellow = "yellow"
    green = "green"
    blue = "blue"
    pink = "pink"


class AnnotationType(str, Enum):
    """Type of annotation."""

    highlight = "highlight"
    page_note = "page_note"


class AnnotationRect(BaseModel):
    """Normalized (0..1) PDF page rectangle for visual highlight overlays and native PDF export."""

    x: float = Field(..., ge=0.0, le=1.0, description="Left edge as fraction of page width")
    y: float = Field(..., ge=0.0, le=1.0, description="Top edge as fraction of page height")
    width: float = Field(..., gt=0.0, le=1.0, description="Width as fraction of page width")
    height: float = Field(..., gt=0.0, le=1.0, description="Height as fraction of page height")


class AnnotationCreate(BaseModel):
    """Request body for creating a new annotation."""

    location: str = Field(
        ..., description="Page number (for PDF) or EPUB CFI string"
    )
    text: str = Field(..., description="The selected/highlighted text (or note content for page_note)")
    color: AnnotationColor = Field(default=AnnotationColor.yellow, description="Highlight color")
    note: str | None = Field(None, description="Additional note attached to the annotation")
    annotation_type: AnnotationType = Field(
        default=AnnotationType.highlight, description="Type of annotation"
    )
    chapter_title: str | None = Field(
        None, description="Chapter title for EPUB annotations"
    )
    percentage: float | None = Field(
        None, ge=0, le=100, description="Reading percentage (0-100) for EPUB annotations"
    )
    rects: list[AnnotationRect] | None = Field(
        default=None,
        max_length=256,
        description="Optional normalized (0..1) PDF page rectangles for visual highlights",
    )
    quote_prefix: str | None = Field(
        default=None,
        max_length=256,
        description="Optional text preceding the highlighted quote for resilient anchoring",
    )
    quote_suffix: str | None = Field(
        default=None,
        max_length=256,
        description="Optional text following the highlighted quote for resilient anchoring",
    )


class AnnotationUpdate(BaseModel):
    """Request body for updating an existing annotation."""

    text: str | None = Field(None, description="Updated highlighted text")
    color: AnnotationColor | None = Field(None, description="Updated highlight color")
    note: str | None = Field(None, description="Updated note content")
    rects: list[AnnotationRect] | None = Field(
        default=None,
        max_length=256,
        description="Optional updated normalized PDF page rectangles",
    )
    quote_prefix: str | None = Field(default=None, max_length=256)
    quote_suffix: str | None = Field(default=None, max_length=256)


class AnnotationResponse(BaseModel):
    """A single annotation in response."""

    id: str = Field(..., description="Unique annotation ID")
    media_id: int = Field(..., description="ID of the media item")
    location: str = Field(..., description="Page number or EPUB CFI")
    text: str = Field(..., description="The highlighted/annotated text")
    color: AnnotationColor = Field(..., description="Highlight color")
    note: str | None = Field(None, description="Additional note")
    annotation_type: AnnotationType = Field(
        default=AnnotationType.highlight, description="Type of annotation"
    )
    chapter_title: str | None = Field(
        None, description="Chapter title for EPUB annotations"
    )
    percentage: float | None = Field(
        None, description="Reading percentage (0-100) for EPUB annotations"
    )
    rects: list[AnnotationRect] | None = Field(
        default=None, description="Optional normalized PDF highlight rectangles"
    )
    quote_prefix: str | None = Field(default=None, description="Optional text preceding the quote")
    quote_suffix: str | None = Field(default=None, description="Optional text following the quote")
    created_at: datetime = Field(..., description="When the annotation was created")
    updated_at: datetime = Field(..., description="When the annotation was last updated")


class CrossDocumentAnnotationResponse(AnnotationResponse):
    """An annotation with parent media metadata for cross-document listing."""

    media_title: str | None = Field(default=None, description="Title of the parent media item")
    media_type: str | None = Field(default=None, description="Type of the parent media item")


class CrossDocumentAnnotationListResponse(BaseModel):
    """Paginated cross-document list of annotations for the All Highlights bridge."""

    annotations: list[CrossDocumentAnnotationResponse] = Field(
        default_factory=list, description="Matching document annotations across media items"
    )
    total_count: int = Field(..., ge=0, description="Total number of matching annotations")
    limit: int = Field(..., ge=1, description="Page size")
    offset: int = Field(..., ge=0, description="Result offset")


class AnnotationListResponse(BaseModel):
    """Response containing all annotations for a document."""

    media_id: int = Field(..., description="ID of the media item")
    annotations: list[AnnotationResponse] = Field(
        default_factory=list, description="List of annotations"
    )
    total_count: int = Field(..., ge=0, description="Total number of annotations")


class AnnotationSyncRequest(BaseModel):
    """Request body for batch syncing annotations."""

    annotations: list[AnnotationCreate] = Field(
        ..., description="List of annotations to sync"
    )
    client_ids: list[Annotated[str, Field(min_length=1, max_length=128)]] | None = Field(
        None,
        description=(
            "Optional client-generated idempotency keys (1-128 chars each, unique per batch "
            "and sized for the Postgres unique index) that deduplicate retried/replayed "
            "annotation syncs and map each client ID to its persisted server ID in id_mapping."
        ),
    )


    @model_validator(mode="after")
    def validate_client_identities(self) -> Self:
        """A supplied creation identity must cover exactly one annotation."""
        if self.client_ids is not None:
            if len(self.client_ids) != len(self.annotations) or len(set(self.client_ids)) != len(self.client_ids):
                raise ValueError("client_ids must be unique and match the annotation count")
            if any(not value.strip() or len(value) > 128 for value in self.client_ids):
                raise ValueError("client_ids must be nonblank and at most 128 characters")
            try:
                for value in self.client_ids:
                    value.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError("client_ids must contain valid Unicode") from exc
        return self


class AnnotationSyncResponse(BaseModel):
    """Response from batch sync operation."""

    media_id: int = Field(..., description="ID of the media item")
    synced_count: int = Field(..., ge=0, description="Number of annotations synced")
    annotations: list[AnnotationResponse] = Field(
        default_factory=list, description="Synced annotations with server IDs"
    )
    id_mapping: dict | None = Field(
        None, description="Mapping from client_ids to server IDs if client_ids were provided"
    )


__all__ = [
    "AnnotationColor",
    "AnnotationRect",
    "AnnotationType",
    "AnnotationCreate",
    "AnnotationUpdate",
    "AnnotationResponse",
    "AnnotationListResponse",
    "CrossDocumentAnnotationResponse",
    "CrossDocumentAnnotationListResponse",
    "AnnotationSyncRequest",
    "AnnotationSyncResponse",
]
