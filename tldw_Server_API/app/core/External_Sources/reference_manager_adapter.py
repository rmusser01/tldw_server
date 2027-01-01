from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from tldw_Server_API.app.core.exceptions import ResponseTooLargeError as ResponseTooLargeError

from .reference_manager_types import (
    NormalizedReferenceCollection,
    NormalizedReferenceItem,
    ReferenceAttachmentCandidate,
)


@runtime_checkable
class ReferenceManagerAdapter(Protocol):
    async def list_collections(
        self,
        account: dict[str, Any],
        *,
        cursor: str | None = None,
        page_size: int = 100,
    ) -> tuple[list[NormalizedReferenceCollection], str | None]: ...

    async def list_collection_items(
        self,
        account: dict[str, Any],
        collection_key: str,
        *,
        collection_name: str | None = None,
        cursor: str | None = None,
        page_size: int = 100,
    ) -> tuple[list[NormalizedReferenceItem], str | None]: ...

    async def list_item_attachments(
        self,
        account: dict[str, Any],
        provider_item_key: str,
    ) -> list[ReferenceAttachmentCandidate]: ...

    async def resolve_attachment_download(
        self,
        account: dict[str, Any],
        attachment: ReferenceAttachmentCandidate,
        *,
        max_bytes: int | None = None,
    ) -> bytes:
        """Bound the response during download and raise ResponseTooLargeError if it exceeds max_bytes."""
        ...
