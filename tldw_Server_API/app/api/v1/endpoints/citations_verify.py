"""Grounded Citation Provenance & Revision Verification endpoint (X06 / ADR-138).

Verifies whether cited media, note, chat, or web sources are still ``verified``,
``drifted`` (revision/hash changed since citation), ``deleted``, ``locked``, or
``external`` — never silently redirecting a missing/locked citation to another item.
"""

from __future__ import annotations

import asyncio
import hashlib
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import APIRouter, Depends
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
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
    chunk_verified: bool | None = None


def _sha256_text(text: str | None) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _is_safe_web_url(url: str | None) -> bool:
    """Allow only absolute ``http``/``https`` URLs with a non-empty network location."""
    if not isinstance(url, str):
        return False
    cleaned = url.strip()
    if not cleaned:
        return False
    parsed = urlparse(cleaned)
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _fetch_media_row(media_db: Any, media_id: int) -> dict[str, Any] | None:
    """Query ``get_media_by_id`` including deleted and trashed rows when supported."""
    try:
        row: dict[str, Any] | None = media_db.get_media_by_id(media_id, include_deleted=True, include_trash=True)
    except TypeError:
        row = media_db.get_media_by_id(media_id, include_deleted=True)
    return row


def _lookup_media_chunk_text(media_db: Any, chunk_id: str) -> tuple[bool, str | None]:
    """Return ``(lookup_supported, chunk_text)`` using the DB_Management chunk reader."""
    if hasattr(media_db, "get_chunk_text"):
        return True, media_db.get_chunk_text(chunk_id)
    if hasattr(media_db, "execute_query"):
        from tldw_Server_API.app.core.DB_Management.media_db.legacy_document_artifacts import (
            get_chunk_text,
        )

        return True, get_chunk_text(media_db, chunk_id)
    return False, None


def _verify_note_citation(
    item: CitationVerifyItem,
    *,
    source_id: str,
    chat_db: CharactersRAGDB,
    user_id: str,
) -> CitationVerifyResult:
    try:
        row = chat_db.note_store.get_note_by_id(source_id)
    except Exception:  # noqa: BLE001 -- note storage faults must not abort other citations
        logger.exception("Citation verification note lookup failed for source_id={}", source_id)
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="note",
            source_id=source_id,
            chunk_id=item.chunk_id,
            status="unverified",
            cited_revision=item.revision_id,
            current_revision=None,
            reason="Note verification is temporarily unavailable.",
            can_open=False,
            chunk_verified=False if item.chunk_id else None,
        )
    if not row or row.get("deleted"):
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="note",
            source_id=source_id,
            chunk_id=item.chunk_id,
            status="deleted",
            cited_revision=item.revision_id,
            current_revision=None,
            reason="Cited note was deleted or is no longer available.",
            can_open=False,
            chunk_verified=False if item.chunk_id else None,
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
            source_id=source_id,
            chunk_id=item.chunk_id,
            status="locked",
            cited_revision=item.revision_id,
            current_revision=None,
            reason="Access to cited note is restricted.",
            can_open=False,
            chunk_verified=False if item.chunk_id else None,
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
        source_id=source_id,
        chunk_id=item.chunk_id,
        status="drifted" if drifted else "verified",
        cited_revision=item.revision_id,
        current_revision=cur_rev or None,
        reason="Note has been updated since this citation was captured." if drifted else None,
        can_open=True,
        chunk_verified=False if item.chunk_id else None,
    )


def _verify_chat_citation(
    item: CitationVerifyItem,
    *,
    source_id: str,
    chat_db: CharactersRAGDB,
    user_id: str,
) -> CitationVerifyResult:
    try:
        conv = chat_db.conversation_store.get_conversation_by_id(source_id)
    except Exception:  # noqa: BLE001 -- a conversation lookup failure leaves this citation unverified
        logger.exception("Citation verification chat lookup failed for source_id={}", source_id)
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="chat",
            source_id=source_id,
            chunk_id=item.chunk_id,
            status="unverified",
            cited_revision=item.revision_id,
            current_revision=None,
            reason="Conversation verification is temporarily unavailable.",
            can_open=False,
            chunk_verified=False if item.chunk_id else None,
        )
    if not conv or conv.get("deleted"):
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="chat",
            source_id=source_id,
            chunk_id=item.chunk_id,
            status="deleted",
            cited_revision=item.revision_id,
            current_revision=None,
            reason="Cited conversation was deleted or is no longer available.",
            can_open=False,
            chunk_verified=False if item.chunk_id else None,
        )
    conv_owner_user = conv.get("owner_user_id") or conv.get("user_id")
    if (
        conv.get("locked")
        or conv.get("access_restricted")
        or (conv_owner_user is not None and str(conv_owner_user) != user_id)
    ):
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="chat",
            source_id=source_id,
            chunk_id=item.chunk_id,
            status="locked",
            cited_revision=item.revision_id,
            current_revision=None,
            reason="Access to cited conversation is restricted.",
            can_open=False,
            chunk_verified=False if item.chunk_id else None,
        )
    chunk_verified: bool | None = None
    chunk_hash: str | None = None
    if item.chunk_id:
        try:
            msg = chat_db.message_store.get_message_by_id(item.chunk_id)
        except Exception:  # noqa: BLE001 -- a message lookup error cannot verify the cited chunk
            logger.exception("Citation verification chat message lookup failed for chunk_id={}", item.chunk_id)
            return CitationVerifyResult(
                citation_id=item.citation_id,
                source_type="chat",
                source_id=source_id,
                chunk_id=item.chunk_id,
                status="unverified",
                cited_revision=item.revision_id,
                current_revision=None,
                reason="Message verification is temporarily unavailable.",
                can_open=False,
                chunk_verified=False,
            )
        if not msg or msg.get("deleted") or str(msg.get("conversation_id") or "") != str(source_id):
            return CitationVerifyResult(
                citation_id=item.citation_id,
                source_type="chat",
                source_id=source_id,
                chunk_id=item.chunk_id,
                status="deleted",
                cited_revision=item.revision_id,
                current_revision=None,
                reason="Cited chat message was deleted or is no longer available.",
                can_open=False,
                chunk_verified=False,
            )
        chunk_verified = True
        chunk_hash = _sha256_text(msg.get("content"))
    cur_rev = str(conv.get("version") or conv.get("last_modified") or "")
    hash_drifted = False
    if item.content_hash is not None:
        if chunk_hash is not None:
            hash_drifted = item.content_hash != chunk_hash
        else:
            try:
                msgs = chat_db.message_store.get_messages_for_conversation(source_id, limit=500)
            except Exception:  # noqa: BLE001 -- conversation hashes fall back to the title when history is unavailable
                logger.exception("Citation verification history lookup failed for source_id={}", source_id)
                msgs = []
            combined_text = "\n".join(
                str(m.get("content") or "")
                for m in (msgs or [])
                if not m.get("deleted")
            ) or str(conv.get("title") or "")
            hash_drifted = item.content_hash != _sha256_text(combined_text)
    drifted = bool(item.revision_id and cur_rev and str(item.revision_id) != cur_rev) or hash_drifted
    return CitationVerifyResult(
        citation_id=item.citation_id,
        source_type="chat",
        source_id=source_id,
        chunk_id=item.chunk_id,
        status="drifted" if drifted else "verified",
        cited_revision=item.revision_id,
        current_revision=cur_rev or None,
        reason="Conversation changed since this citation was captured." if drifted else None,
        can_open=True,
        chunk_verified=chunk_verified,
    )


def _verify_media_citation(
    item: CitationVerifyItem,
    *,
    source_id: str,
    media_db: Any,
    user_id: str,
) -> CitationVerifyResult:
    try:
        media_id_int = int(source_id)
    except (TypeError, ValueError):
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="media",
            source_id=source_id,
            chunk_id=item.chunk_id,
            status="deleted",
            cited_revision=item.revision_id,
            current_revision=None,
            reason="Cited media identifier is not valid.",
            can_open=False,
            chunk_verified=False if item.chunk_id else None,
        )
    try:
        media_row = _fetch_media_row(media_db, media_id_int)
    except Exception:  # noqa: BLE001 -- media adapters may raise backend-specific exceptions
        logger.exception("Citation verification media lookup failed for source_id={}", source_id)
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="media",
            source_id=source_id,
            chunk_id=item.chunk_id,
            status="unverified",
            cited_revision=item.revision_id,
            current_revision=None,
            reason="Media verification is temporarily unavailable.",
            can_open=False,
            chunk_verified=False if item.chunk_id else None,
        )
    if not media_row or media_row.get("deleted") or media_row.get("is_trash"):
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="media",
            source_id=source_id,
            chunk_id=item.chunk_id,
            status="deleted",
            cited_revision=item.revision_id,
            current_revision=None,
            reason="Cited media item was deleted or moved to trash.",
            can_open=False,
            chunk_verified=False if item.chunk_id else None,
        )
    owner_id = media_row.get("owner_user_id") or media_row.get("user_id")
    if (
        media_row.get("locked")
        or media_row.get("access_restricted")
        or (owner_id is not None and str(owner_id) != user_id)
    ):
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="media",
            source_id=source_id,
            chunk_id=item.chunk_id,
            status="locked",
            cited_revision=item.revision_id,
            current_revision=None,
            reason="Access to cited media source is restricted.",
            can_open=False,
            chunk_verified=False if item.chunk_id else None,
        )
    chunk_verified: bool | None = None
    chunk_hash: str | None = None
    if item.chunk_id:
        try:
            supported, chunk_text = _lookup_media_chunk_text(media_db, item.chunk_id)
        except Exception:  # noqa: BLE001 -- a chunk lookup failure must not abort the verification batch
            logger.exception("Citation verification chunk lookup failed for chunk_id={}", item.chunk_id)
            return CitationVerifyResult(
                citation_id=item.citation_id,
                source_type="media",
                source_id=source_id,
                chunk_id=item.chunk_id,
                status="unverified",
                cited_revision=item.revision_id,
                current_revision=None,
                reason="Media chunk verification is temporarily unavailable.",
                can_open=False,
                chunk_verified=False,
            )
        if not supported:
            chunk_verified = False
        elif chunk_text is None:
            return CitationVerifyResult(
                citation_id=item.citation_id,
                source_type="media",
                source_id=source_id,
                chunk_id=item.chunk_id,
                status="deleted",
                cited_revision=item.revision_id,
                current_revision=None,
                reason="Cited media chunk was deleted or is no longer available.",
                can_open=False,
                chunk_verified=False,
            )
        else:
            chunk_verified = True
            chunk_hash = _sha256_text(chunk_text)

    cur_rev = str(
        media_row.get("version")
        or media_row.get("content_hash")
        or media_row.get("last_modified")
        or ""
    )
    cur_hash = chunk_hash or media_row.get("content_hash") or _sha256_text(media_row.get("content"))
    drifted = (
        (item.revision_id is not None and cur_rev and str(item.revision_id) != cur_rev)
        or (item.content_hash is not None and cur_hash and item.content_hash != cur_hash)
    )
    return CitationVerifyResult(
        citation_id=item.citation_id,
        source_type="media",
        source_id=source_id,
        chunk_id=item.chunk_id,
        status="drifted" if drifted else "verified",
        cited_revision=item.revision_id,
        current_revision=cur_rev or None,
        reason="Media source revision changed since this citation was captured." if drifted else None,
        can_open=True,
        chunk_verified=chunk_verified,
    )


def _verify_single(
    item: CitationVerifyItem,
    *,
    chat_db: CharactersRAGDB,
    media_db: Any | None,
    user_id: str,
) -> CitationVerifyResult:
    if item.source_type == "web":
        safe_url = _is_safe_web_url(item.url)
        return CitationVerifyResult(
            citation_id=item.citation_id,
            source_type="web",
            source_id=item.source_id,
            chunk_id=item.chunk_id,
            status="external",
            cited_revision=item.revision_id,
            current_revision=None,
            reason=(
                "External web source cannot be revision-verified locally."
                if safe_url
                else "External web citation lacks a valid http(s) URL."
            ),
            can_open=safe_url,
            chunk_verified=False if item.chunk_id else None,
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
            chunk_verified=False if item.chunk_id else None,
        )
    if item.source_type == "note":
        return _verify_note_citation(item, source_id=item.source_id, chat_db=chat_db, user_id=user_id)
    if item.source_type == "chat":
        return _verify_chat_citation(item, source_id=item.source_id, chat_db=chat_db, user_id=user_id)
    if item.source_type == "media" and media_db is not None:
        return _verify_media_citation(item, source_id=item.source_id, media_db=media_db, user_id=user_id)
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
        chunk_verified=False if item.chunk_id else None,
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
