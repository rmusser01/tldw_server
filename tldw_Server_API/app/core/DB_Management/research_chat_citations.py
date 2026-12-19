"""Passive Research Chat citations linked to an acknowledged workspace source set."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..Sync_Contracts.research_chat_citations import (
    check_payload as _check_payload,
)
from ..Sync_Contracts.research_chat_citations import (
    validate_citations as validate_citations,
)

if TYPE_CHECKING:
    from .ChaChaNotes_DB import CharactersRAGDB


def _translate(citations: dict, links: dict[int, tuple[str, str]], *, to_native: bool) -> dict:
    """Translate exact source and Media pairs. Leave source order and excerpt bytes intact."""
    _check_payload(citations, portable=to_native)
    reverse = {pair: key for key, pair in links.items()}
    sources = []
    for source in citations["sources"]:
        target: str | int
        row = dict(source)
        try:
            if to_native:
                target = reverse[row.pop("source_id"), row["mediaId"]]
            else:
                row["source_id"], target = links[row["mediaId"]]
        except KeyError:
            raise ValueError("Workspace citation source unavailable") from None
        for field in ("mediaId", "originalId", "snapshotMediaId"):
            if row.get(field) is not None:
                row[field] = target
        sources.append(row)
    result = {"origin": "knowledge_qa", "sources": sources}
    _check_payload(result, portable=not to_native)
    return result


_KEY = "workspace_rag_sources_v1"


def _links(db, conn, workspace_id: str) -> dict[int, tuple[str, str]]:
    """Use the locked native workspace revision already observed by the source owner."""
    from ..Collections.reading_bookmark_exchange import BookmarkConflict
    from . import research_source_exchange as sources

    owner = db.owner_user_id
    try:
        ws = sources._workspace(db, conn, workspace_id)
    except BookmarkConflict as exc:
        raise ValueError("Unavailable citation workspace") from exc
    rows = conn.execute(
        """SELECT s.media_id,s.selected,l.portable_id,l.media_uuid
           FROM workspace_sources s LEFT JOIN research_source_links l
           ON l.owner_id=? AND l.workspace_id=s.workspace_id AND l.native_source=s.id
           WHERE s.workspace_id=? ORDER BY s.position,s.added_at,s.id LIMIT ?""",
        (owner, ws["id"], sources.MAX_SOURCES + 1),
    ).fetchall()
    links = {r["media_id"]: (r["portable_id"], r["media_uuid"]) for r in rows}
    selected = [r["portable_id"] for r in rows if r["selected"]]
    explicit = bool(ws["source_selection_explicit"])
    if len(links) != len(rows) or (not explicit and len(selected) != len(rows)):
        raise ValueError("Ambiguous workspace citation sources")
    record = sources.validate_record(
        {
            "v": 1,
            "sources": [{"id": a, "media_id": m} for a, m in links.values()],
            "selection": selected if explicit else None,
        }
    )
    head = sources.fingerprint([ws["source_revision"], record])
    if not conn.execute(
        """SELECT 1 FROM research_source_heads
           WHERE owner_id=? AND portable_workspace=? AND head=?""",
        (owner, workspace_id, head),
    ).fetchone():
        raise ValueError("Workspace citation sources need synchronization")
    return links


def capture_citations(db: CharactersRAGDB, conn: Any, workspace_id: str, extra: dict) -> dict | None:
    """Consume only verified native workspace RAG references from the metadata copy."""
    if _KEY not in extra:
        return None
    wire = _translate(extra[_KEY], _links(db, conn, workspace_id), to_native=False)
    del extra[_KEY]
    return wire


def restore_citations(db: CharactersRAGDB, conn: Any, workspace_id: str, citations: dict | None, extra: dict) -> None:
    """Set native references only after all portable targets have been checked."""
    if citations is None:
        return
    if _KEY in extra:
        raise ValueError("Duplicate workspace citation metadata")
    extra[_KEY] = _translate(citations, _links(db, conn, workspace_id), to_native=True)
