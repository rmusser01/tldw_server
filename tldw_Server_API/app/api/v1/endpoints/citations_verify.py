"""Grounded Citation Provenance & Revision Verification endpoint (X06 / ADR-138).

Verifies whether cited media, note, chat, or web sources are still ``verified``,
``drifted`` (revision/hash changed since citation), ``deleted``, ``locked``, or
``external`` — never silently redirecting a missing/locked citation to another item.
"""

from __future__ import annotations

import asyncio
import hashlib
from typing import Any, Literal

from fastapi import APIRouter, Depends
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

router = APIRouter(prefix="/rag/citations", tags=["rag-citations"])

CitationSourceType = Literal["media", "note", "chat", "web", "unknown"]
CitationVerificationStatus = Literal["verified", "drifted", "deleted", "locked", "external", "unverified"]


class CitationVerifyItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    citation_id: str | None = None
    source_type: CitationSourceType = "unknown"
    source_id: str | None = None
    chunk_id: str | None = None
    revision_id: str | None = None
    content_hash: str | None = None
    url: str | None = None


class CitationVerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    citations: list[CitationVerifyItem] = Field(default_factory=list, max_length=128)


class CitationVerifyResult(BaseModel):
    citation_id: str | None = None
    source_type: CitationSourceType
    source_id: str | None = None
    chunk_id: str | None = None
    status: CitationVerificationStatus
    cited_revision: str | None = None
    current_revision: str | None = None
    reason: str | None = None
    can_open: bool


def _sha256_text(text: str | None) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _verify_single(
    item: CitationVerifyItem,
    *,
    chat_db: CharactersRAGDB,
    media_db: Any | None,
    user_id: str,
) -> CitationVerifyResult:
    if item.source_type == "web":
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="web",
            source_id=item.source_id,
            chunk_id=item.chunk_id,
            status="external",
            cited_revision=item.revision_id,
            current_revision=None,
            reason="External web source cannot be revision-verified locally.",
            can_open=bool(item.url),
        )

    if not item.source_id:
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type=item.source_type,
            source_id=None,
            chunk_id=item.chunk_id,
            status="deleted",
            cited_revision=item.revision_id,
            current_revision=None,
            reason="Citation has no canonical source identifier.",
            can_open=False,
        )

    if item.source_type == "note":
        try:
            row = chat_db.get_note_by_id(item.source_id)
        except Exception:
            logger.exception("Citation verification note lookup failed for source_id={}", item.source_id)
            return CitationVerifyResult(
                citation_id=item.citation_id,
                source_type="note",
                source_id=item.source_id,
                chunk_id=item.chunk_id,
                status="unverified",
                cited_revision=item.revision_id,
                current_revision=None,
                reason="Note verification is temporarily unavailable.",
                can_open=False,
            )
        if not row or row.get("deleted"):
            return CitationVerifyResult(
                citation_id=item.citation_id,
                source_type="note",
                source_id=item.source_id,
                chunk_id=item.chunk_id,
                status="deleted",
                cited_revision=item.revision_id,
                current_revision=None,
                reason="Cited note was deleted or is no longer available.",
                can_open=False,
            )
        note_owner_user = row.get("owner_user_id") or row.get("user_id")
        if (
            row.get("locked")
            or row.get("access_restricted")
            or (note_owner_user is not None and str(note_owner_user) != user_id)
        ):
            return CitationVerifyResult(
                citation_id=item.citation_id,
                source_type="note",
                source_id=item.source_id,
                chunk_id=item.chunk_id,
                status="locked",
                cited_revision=item.revision_id,
                current_revision=None,
                reason="Access to cited note is restricted.",
                can_open=False,
            )
        cur_rev = str(row.get("version") or row.get("last_modified") or "")
        cur_hash = _sha256_text(row.get("content"))
        drifted = (
            (item.revision_id is not None and cur_rev and str(item.revision_id) != cur_rev)
            or (item.content_hash is not None and item.content_hash != cur_hash)
        )
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="note",
            source_id=item.source_id,
            chunk_id=item.chunk_id,
            status="drifted" if drifted else "verified",
            cited_revision=item.revision_id,
            current_revision=cur_rev or None,
            reason="Note has been updated since this citation was captured." if drifted else None,
            can_open=True,
        )

    if item.source_type == "chat":
        try:
            conv = chat_db.get_conversation_by_id(item.source_id)
        except Exception:
            logger.exception("Citation verification chat lookup failed for source_id={}", item.source_id)
            return CitationVerifyResult(
                citation_id=item.citation_id,
                source_type="chat",
                source_id=item.source_id,
                chunk_id=item.chunk_id,
                status="unverified",
                cited_revision=item.revision_id,
                current_revision=None,
                reason="Conversation verification is temporarily unavailable.",
                can_open=False,
            )
        if not conv or conv.get("deleted"):
            return CitationVerifyResult(
                citation_id=item.citation_id,
                source_type="chat",
                source_id=item.source_id,
                chunk_id=item.chunk_id,
                status="deleted",
                cited_revision=item.revision_id,
                current_revision=None,
                reason="Cited conversation was deleted or is no longer available.",
                can_open=False,
            )
        cur_rev = str(conv.get("version") or conv.get("last_modified") or "")
        drifted = bool(item.revision_id and cur_rev and str(item.revision_id) != cur_rev)
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="chat",
            source_id=item.source_id,
            chunk_id=item.chunk_id,
            status="drifted" if drifted else "verified",
            cited_revision=item.revision_id,
            current_revision=cur_rev or None,
            reason="Conversation changed since this citation was captured." if drifted else None,
            can_open=True,
        )

    if item.source_type == "media" and media_db is not None:
        media_row: dict[str, Any] | None = None
        try:
            media_id_int = int(item.source_id)
        except (TypeError, ValueError):
            return CitationVerifyResult(
                citation_id=item.citation_id,
                source_type="media",
                source_id=item.source_id,
                chunk_id=item.chunk_id,
                status="deleted",
                cited_revision=item.revision_id,
                current_revision=None,
                reason="Cited media identifier is not valid.",
                can_open=False,
            )
        try:
            media_row = media_db.get_media_by_id(media_id_int, include_deleted=True)
        except Exception:
            logger.exception("Citation verification media lookup failed for source_id={}", item.source_id)
            return CitationVerifyResult(
                citation_id=item.citation_id,
                source_type="media",
                source_id=item.source_id,
                chunk_id=item.chunk_id,
                status="unverified",
                cited_revision=item.revision_id,
                current_revision=None,
                reason="Media verification is temporarily unavailable.",
                can_open=False,
            )
        if not media_row or media_row.get("deleted") or media_row.get("is_trash"):
            return CitationVerifyResult(
                citation_id=item.citation_id,
                source_type="media",
                source_id=item.source_id,
                chunk_id=item.chunk_id,
                status="deleted",
                cited_revision=item.revision_id,
                current_revision=None,
                reason="Cited media item was deleted or moved to trash.",
                can_open=False,
            )
        owner_id = media_row.get("owner_user_id") or media_row.get("user_id")
        if owner_id is not None and str(owner_id) != user_id:
            return CitationVerifyResult(
                citation_id=item.citation_id,
                source_type="media",
                source_id=item.source_id,
                chunk_id=item.chunk_id,
                status="locked",
                cited_revision=item.revision_id,
                current_revision=None,
                reason="Access to cited media source is restricted.",
                can_open=False,
            )
        cur_rev = str(
            media_row.get("version")
            or media_row.get("content_hash")
            or media_row.get("last_modified")
            or ""
        )
        cur_hash = media_row.get("content_hash") or _sha256_text(media_row.get("content"))
        drifted = (
            (item.revision_id is not None and cur_rev and str(item.revision_id) != cur_rev)
            or (item.content_hash is not None and cur_hash and item.content_hash != cur_hash)
        )
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="media",
            source_id=item.source_id,
            chunk_id=item.chunk_id,
            status="drifted" if drifted else "verified",
            cited_revision=item.revision_id,
            current_revision=cur_rev or None,
            reason="Media source revision changed since this citation was captured." if drifted else None,
            can_open=True,
        )

    return CitationVerifyResult(
        citation_id=item.citation_id,
        source_type=item.source_type,
        source_id=item.source_id,
        chunk_id=item.chunk_id,
        status="deleted",
        cited_revision=item.revision_id,
        current_revision=None,
        reason="Source could not be verified.",
        can_open=False,
    )


@router.post("/verify")
async def verify_citations_endpoint(
    payload: CitationVerifyRequest,
    current_user: User = Depends(get_request_user),
    chat_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    media_db: Any = Depends(get_media_db_for_user),
) -> dict[str, Any]:
    """Verify exact source/revision accessibility for grounded citations without redirecting."""
    user_id = str(current_user.id)

    def _run() -> list[dict[str, Any]]:
        return [
            _verify_single(
                item,
                chat_db=chat_db,
                media_db=media_db,
                user_id=user_id,
            ).model_dump()
            for item in payload.citations
        ]

    results = await asyncio.to_thread(_run)
    return {"results": results}
