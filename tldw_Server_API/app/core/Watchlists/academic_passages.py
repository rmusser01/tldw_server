"""Read transient Radar excerpts without invoking ingestion, models or Workspace writes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from ..DB_Management.media_db.runtime.session import MediaDbSession
from ..DB_Management.research_radar import _digest
from ..DB_Management.research_radar_handoff import HandoffStore
from ..DB_Management.research_radar_sources import read_current_text
from ..Ingestion_Media_Processing.radar_handoff import find_existing_media
from ..Research.discovery import passages
from ..Third_Party import firecrawl_research
from . import academic_handoff, academic_monitor

_MAX_TEXT = 500_000


@dataclass(frozen=True)
class _Document:
    """An immutable personal version and a bounded, unnormalized text prefix."""

    media_id: int
    version_number: int
    uuid: str
    text: str

    def locator(self, selection: tuple[str, str], start: int, end: int) -> dict[str, Any]:
        """Bind the quote to its observation, Media version, exact offsets and original text."""
        if not 0 <= start < end <= min(len(self.text), _MAX_TEXT) or end - start > passages.MAX_EXCERPT:
            raise KeyError("invalid_span")
        return {
            "media_id": self.media_id,
            "version_number": self.version_number,
            "start": start,
            "end": end,
            "digest": _digest(
                [selection, self.uuid, self.media_id, self.version_number, start, end, self.text[start:end]]
            ),
        }


async def _document(media_db: Any, record: dict[str, Any]) -> _Document | None:
    """Use the same owner, identifier and revision rules as handoff without acquiring a lease."""

    def read() -> _Document | None:
        match = find_existing_media(media_db, record, None, require_revision=True)
        if not match:
            return None
        uuid, text = read_current_text(media_db, *match, _MAX_TEXT + 1)
        return _Document(*match, uuid, text) if text.strip() else None

    def worker() -> _Document | None:
        with media_db.worker_connection_scope():
            return read()

    try:
        if isinstance(media_db, MediaDbSession) and media_db.can_offload_read():
            return await asyncio.to_thread(worker)
        return read()
    except PermissionError:
        return None


async def inspect(
    ledger: HandoffStore,
    media_db: Any,
    match_id: str,
    observation_id: str,
    *,
    source: str = "local",
    question: str = "",
    locator: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check evidence and grants on both sides of every retrieval or recheck."""
    selection = (match_id, observation_id)

    async def authorize() -> dict[str, Any]:
        if not academic_monitor.enabled() or (source == "firecrawl" and not firecrawl_research.inspection_enabled()):
            raise KeyError("inspection_disabled")
        if media_db.client_id != ledger.owner or not await asyncio.to_thread(
            academic_handoff._media_allowed, ledger.owner, read_only=True
        ):
            raise PermissionError("media_access_denied")
        return await asyncio.to_thread(ledger.observation, *selection, require_identity=True)

    record = (await authorize())["record"]
    if source == "firecrawl":
        result = await passages.external(record["aliases"], question)
        await authorize()
        return result

    doc = await _document(media_db, record)
    if not doc:
        if locator is not None:
            raise KeyError("passage_unavailable")
        return {"status": "unavailable", "items": []}

    if locator is not None:
        start, end = locator["start"], locator["end"]
        if doc.locator(selection, start, end) != locator:
            raise KeyError("passage_unavailable")
        spans, limited = [(start, end)], False
    else:
        spans, limited = await asyncio.to_thread(passages.local_spans, doc.text[:_MAX_TEXT], question)

    if await _document(media_db, record) != doc:
        raise KeyError("passage_changed")
    await authorize()
    items = [
        {"verified": True, "excerpt": doc.text[start:end], "rank": rank, "locator": doc.locator(selection, start, end)}
        for rank, (start, end) in enumerate(spans, 1)
    ]
    return {
        "status": "ok" if items else "no_match",
        "items": items,
        "verified_count": len(items),
        "truncated": limited or len(doc.text) > _MAX_TEXT,
    }
