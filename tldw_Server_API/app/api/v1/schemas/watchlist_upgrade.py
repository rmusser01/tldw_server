"""Explicit owner decisions for historical Watchlist records."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GroupDecision(BaseModel):
    """Bind a fresh pair of current identities or dismiss the suggestion."""

    model_config = ConfigDict(extra="forbid")
    decision: Literal["bind", "discard"]
    source_uid: UUID
    group_uid: UUID | None = None
    watchlist_uid: UUID | None = None

    @model_validator(mode="after")
    def one_target(self) -> "GroupDecision":
        """A decision applies to one candidate only."""
        if (self.group_uid is None) == (self.watchlist_uid is None):
            raise ValueError("Select one group or watchlist")
        return self


class HistoryDecision(BaseModel):
    """Confirm the inventory size without changing any article's provenance."""

    model_config = ConfigDict(extra="forbid")
    decision: Literal["acknowledge_history"]
    count: int = Field(strict=True, gt=0)


class GroupCandidate(BaseModel):
    """Only currently owned endpoints can be bound."""

    source_uid: UUID
    group_uid: UUID
    source_url: str | None
    group_name: str | None


class WatchlistCandidate(BaseModel):
    """A legacy source membership pending confirmation by its owner."""

    source_uid: UUID
    watchlist_uid: UUID
    source_url: str | None
    watchlist_name: str | None


class HistoricalUpdate(BaseModel):
    """Read-only diagnostic projection, independent of the active reader."""

    uid: UUID
    created_at: str
    title: str | None
    url: str | None
    status: str
    reviewed: bool


class UpgradeInventory(BaseModel):
    """The totals refer to the entire owner, independent of pagination."""

    blocked: bool
    unresolved_groups: int
    unresolved_watchlists: int
    unresolved_items: int
    history_acknowledged: bool
    groups: list[GroupCandidate]
    watchlists: list[WatchlistCandidate]
    history: list[HistoricalUpdate]
