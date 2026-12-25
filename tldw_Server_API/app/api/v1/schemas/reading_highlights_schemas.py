from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

AnchorStrategy = Literal["fuzzy_quote", "exact_offset"]
HighlightState = Literal["active", "stale"]


class HighlightCreateRequest(BaseModel):
    """Create a highlight anchored to a content item.

    Fuzzy anchors can relocate using the stored quote and context. Exact
    anchors require the original start and never relocate.
    """

    item_id: int | None = Field(None, description="When supplied, must match the reading item in the path.")
    quote: str = Field(..., min_length=1)
    start_offset: int | None = Field(None, ge=0)
    end_offset: int | None = Field(None, ge=0)
    color: str | None = Field(None, max_length=32)
    note: str | None = Field(None, max_length=2000)
    anchor_strategy: AnchorStrategy = "fuzzy_quote"

    @model_validator(mode="after")
    def validate_exact_offsets(self) -> HighlightCreateRequest:
        if self.anchor_strategy == "exact_offset":
            if self.start_offset is None:
                raise ValueError("exact_offset requires start_offset")
            if self.end_offset is not None and self.end_offset != self.start_offset + len(self.quote):
                raise ValueError("exact_offset span must have the same length as the quote")
        return self


class HighlightUpdateRequest(BaseModel):
    """Update mutable highlight properties."""

    color: str | None = Field(None, max_length=32)
    note: str | None = Field(None, max_length=2000)
    state: HighlightState | None = None


class Highlight(BaseModel):
    id: int
    item_id: int
    quote: str
    start_offset: int | None = None
    end_offset: int | None = None
    color: str | None = None
    note: str | None = None
    created_at: datetime

    # Anchoring
    anchor_strategy: AnchorStrategy
    content_hash_ref: str | None = None
    context_before: str | None = None
    context_after: str | None = None
    state: HighlightState = "active"


class ReadingListHighlight(Highlight):
    """A highlight with its article title for the collection-wide list."""

    item_title: str


class ReadingHighlightsPage(BaseModel):
    """One page and its filtered total from the same database snapshot."""

    items: list[ReadingListHighlight]
    total: int
    page: int
    size: int
