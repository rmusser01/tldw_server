from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from tldw_Server_API.app.api.v1.schemas.pagination import PagePaginationMeta
from tldw_Server_API.app.api.v1.schemas.smart_folders import FilingAttribution
from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import ReadResult


class Item(BaseModel):
    id: int
    uid: UUID | None = None
    is_read: bool = False
    read_at: str | None = None
    read_version: int = 0
    automatic_filings: list[FilingAttribution] = Field(default_factory=list)
    content_item_id: int | None = None
    media_id: int | None = None
    title: str
    url: str | None = None
    domain: str | None = None
    summary: str | None = None
    published_at: str | None = None
    status: str | None = "saved"
    favorite: bool = False
    tags: list[str] = []
    type: str | None = None


class ItemsListResponse(BaseModel):
    items: list[Item]
    total: int
    page: int
    size: int
    pagination: PagePaginationMeta


BulkAction = Literal[
    "read",
    "unread",
    "set_status",
    "set_favorite",
    "add_tags",
    "remove_tags",
    "replace_tags",
    "delete",
]


class ItemsBulkRequest(BaseModel):
    selection_id: UUID | None = None
    operation_id: UUID | None = None
    item_ids: list[int]
    item_uids: dict[int, UUID] = Field(default_factory=dict, description="Observed article UID by content_item_id")
    action: BulkAction
    status: str | None = None
    favorite: bool | None = None
    tags: list[str] | None = None
    hard: bool = False


class ItemsBulkResult(BaseModel):
    item_id: int
    success: bool
    error: str | None = None


class ItemsBulkResponse(BaseModel):
    read_result: ReadResult | None = None
    total: int
    succeeded: int
    failed: int
    results: list[ItemsBulkResult]
