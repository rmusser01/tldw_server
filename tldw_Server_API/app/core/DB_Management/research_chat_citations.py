"""Passive Research Chat citations linked to an acknowledged workspace source set."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import quote
from uuid import UUID

if TYPE_CHECKING:
    from .ChaChaNotes_DB import CharactersRAGDB

_REQUIRED = {"originalId", "mediaId", "type", "sourceType", "title", "excerpt"}
_OPTIONAL = {"url", "snapshotMediaId", "originalVersion", "pageNumber", "citationIndex"}
_KINDS = ("text", "pdf", "document", "website", "audio", "video")
_MAX_ENCODED = 262_144
_MAX_REFERENCES = 64
_MAX_INTEGER = 2**53 - 1
_UNSAFE_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def _positive(value: object) -> bool:
    return type(value) is int and 0 < value <= _MAX_INTEGER


def _uuid(value: object) -> bool:
    return isinstance(value, str) and len(value) == 36 and str(UUID(value)) == value


def _text(value: object, limit: int) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and not _UNSAFE_CONTROL.search(value)
        and bool(value.strip())
        and len(value.encode("utf-16-le")) <= limit * 2
    )


def _check_source(row: dict, *, portable: bool) -> None:
    required = _REQUIRED | {"source_id"} if portable else _REQUIRED
    if not isinstance(row, dict) or not required <= row.keys() <= required | _OPTIONAL:
        raise ValueError("Invalid workspace citation fields")
    media = row["mediaId"]
    valid_id = _uuid if portable else _positive
    if not valid_id(media) or (portable and not _uuid(row["source_id"])):
        raise ValueError("Invalid workspace citation identity")
    # A separate original or snapshot cannot be resolved through this association.
    for field in ("originalId", "snapshotMediaId"):
        ref = row.get(field)
        if ref is not None and (not valid_id(ref) or ref != media):
            raise ValueError("Unresolved workspace citation pointer")
    if (
        row["type"] not in _KINDS
        or not _text(row["title"], 512)
        or not _text(row["excerpt"], 100_000)
        or (row["sourceType"] is not None and not _text(row["sourceType"], 512))
        or any(
            row.get(k) is not None and not _positive(row[k]) for k in ("pageNumber", "citationIndex", "originalVersion")
        )
    ):
        raise ValueError("Invalid workspace citation snapshot")
    url = row.get("url")
    if url is not None and url != "":
        from pydantic import AnyHttpUrl

        if (
            not _text(url, 4096)
            or not url.lower().startswith(("https://", "http://"))
            or "\\" in url
            or any(c.isspace() for c in url)
        ):
            raise ValueError("Invalid workspace citation URL")
        try:
            parsed = AnyHttpUrl(url)
        except ValueError:
            raise ValueError("Invalid workspace citation URL") from None
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("Credentials cannot travel in workspace citation URLs")


def _check_payload(citations: dict, *, portable: bool) -> None:
    if (
        not isinstance(citations, dict)
        or citations.keys() != {"origin", "sources"}
        or citations["origin"] != "knowledge_qa"
        or not isinstance(citations["sources"], list)
        or not 1 <= len(citations["sources"]) <= _MAX_REFERENCES
    ):
        raise ValueError("Invalid workspace citation list")
    for row in citations["sources"]:
        _check_source(row, portable=portable)
    # Match the native workspace Chat reader's encodeURIComponent ceiling.
    text = json.dumps(citations, ensure_ascii=False, separators=(",", ":"))
    if len(text) > _MAX_ENCODED or len(quote(text, safe="~()*!.'-")) > _MAX_ENCODED:
        raise ValueError("Workspace citations exceed their size limit")


def validate_citations(message: dict) -> None:
    """Reject citations outside a settled assistant response."""
    if "citations" not in message:
        return
    sender = message.get("sender")
    if (
        message.get("deleted") is not False
        or not isinstance(sender, str)
        or sender.casefold() not in {"assistant", "ai", "bot"}
        or not isinstance(message.get("content"), str)
        or not message["content"].strip()
    ):
        raise ValueError("Only an assistant answer may carry citations")
    _check_payload(message["citations"], portable=True)


def _translate(citations: dict, links: dict[int, tuple[str, str]], *, to_native: bool) -> dict:
    """Translate exact source and Media pairs. Leave source order and excerpt bytes intact."""
    _check_payload(citations, portable=to_native)
    reverse = {pair: key for key, pair in links.items()}
    sources = []
    for source in citations["sources"]:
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
