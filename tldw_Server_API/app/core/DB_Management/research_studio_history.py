"""Owner-local passive Studio versions, separate from private native audit rows."""

from __future__ import annotations

import json
from typing import Any

from ..Collections.reading_bookmark_exchange import BookmarkConflict, BookmarkSelectionError
from ..Sync_Contracts.research_studio import (
    ARTIFACT_TYPES,
    MAX_BYTES,
    encoded,
    supports_history,
    translate,
    validate_history,
)
from ..Sync_Contracts.research_studio_files import FILE_TYPES
from . import owned_workspace_exchange as parents
from . import research_studio_exchange as studio
from . import research_studio_files as transfer
from . import research_studio_projection as projection
from .backends.base import BackendType
from .ChaChaNotes_DB import CharactersRAGDB, InputError


def _key(db: CharactersRAGDB, row: dict) -> tuple[str, str, str]:
    return db.owner_user_id, row["workspace_id"], row["id"]


def _local_sources(conn: Any, workspace: str) -> dict:
    """Local saves need source membership but never require an enrolled device."""
    rows = conn.execute("SELECT id,media_id FROM workspace_sources WHERE workspace_id=?", (workspace,))
    return {r["id"]: (r["media_id"],) for r in rows.fetchall()}


def _read(db: CharactersRAGDB, conn: Any, row: dict) -> tuple[list[dict], dict]:
    saved = conn.execute(
        """SELECT snapshots,source_media FROM research_studio_history
           WHERE owner_id=? AND workspace_id=? AND artifact_id=?""",
        _key(db, row),
    ).fetchone()
    if not saved:
        return [], {}
    items, media = json.loads(saved["snapshots"]), json.loads(saved["source_media"])
    if not isinstance(items, list) or not isinstance(media, dict):
        raise BookmarkConflict
    return items, media


def _bindings(history: list[dict], links: dict) -> dict:
    """Pin the Media ID even when a passive snapshot contains only a source ID."""
    try:
        return {source: links[source][0] for item in history for source in item["source_ids"]}
    except KeyError as exc:
        raise BookmarkConflict from exc


def _write(db: CharactersRAGDB, conn: Any, row: dict, history: list[dict], media: dict) -> None:
    conn.execute(
        """INSERT INTO research_studio_history(owner_id,workspace_id,artifact_id,snapshots,source_media)
           VALUES(?,?,?,?,?) ON CONFLICT(owner_id,workspace_id,artifact_id)
           DO UPDATE SET snapshots=excluded.snapshots,source_media=excluded.source_media""",
        (*_key(db, row), encoded(history).decode(), encoded(media).decode()),
    )


def capture_history(db: CharactersRAGDB, conn: Any, workspace_uid: str, row: dict) -> list[dict]:
    """Read prior snapshots only, translating their exact source pairs at exchange time."""
    if not _eligible(row):
        return []
    history, media = _read(db, conn, row)
    if not history:
        return []
    links = projection._sources(db, conn, workspace_uid) if media else {}
    if _bindings(history, links) != media:
        raise BookmarkConflict
    return [translate(item, links, to_wire=True) for item in history]


def install_history(db: CharactersRAGDB, conn: Any, workspace_uid: str, row: dict, history: list[dict]) -> None:
    """Install the chosen whole timeline in the same transaction as the validated sync record."""
    if not history:
        conn.execute(
            "DELETE FROM research_studio_history WHERE owner_id=? AND workspace_id=? AND artifact_id=?",
            _key(db, row),
        )
        return
    links = projection._sources(db, conn, workspace_uid) if any(item["source_ids"] for item in history) else {}
    prior = [translate(item, links, to_wire=False) for item in history]
    current, _ = _snapshot(db, conn, row)
    validate_history(current, prior)
    _write(db, conn, row, prior, _bindings(prior, links))


def _eligible(row: dict) -> bool:
    if not studio._visible(row) or row["redaction"].get("redacted") or row["redaction"].get("redacted_fields"):
        return False
    if row["artifact_type"] == "slides":
        # Native Slides snapshots and attached JSON decks own their own timeline.
        descriptor = row["version_metadata"].get("studioFile")
        return isinstance(descriptor, dict) and descriptor.get("mime_type") != "application/json"
    return row["artifact_type"] in (*ARTIFACT_TYPES, *FILE_TYPES)


def _snapshot(db: CharactersRAGDB, conn: Any, row: dict) -> tuple[dict, bytes | None]:
    descriptor = payload = None
    if row["artifact_type"] in FILE_TYPES:
        if "studioFile" in row["version_metadata"]:
            try:
                descriptor, _ = transfer.resolve(db, conn, row)
            except ValueError as exc:
                raise InputError("Cannot verify the attached Studio original.") from exc
        else:
            descriptor, payload = transfer.resolve(db, conn, row)
    item, _ = projection.snapshot(db, row, descriptor, lambda: _local_sources(conn, row["workspace_id"]))
    if not supports_history(item):
        raise BookmarkSelectionError
    return item, payload


def before_edit(db: CharactersRAGDB, conn: Any, existing: dict, updates: dict) -> dict | None:
    """Lock and strictly decode the prior draft, excluding legacy or unrelated workspace writes."""
    if existing["artifact_type"] not in (*ARTIFACT_TYPES, *FILE_TYPES):
        return None
    if existing["review_state"] != "draft" or updates.get("review_state", "draft") != "draft":
        return None
    if not updates.keys() & {
        "title",
        "content",
        "content_type",
        "preview_text",
        "summary",
        "version_metadata",
        "source_lineage",
        "export_refs",
    }:
        return None
    if db.backend_type == BackendType.POSTGRESQL:
        if (db.ctx.runtime_schema_version or 0) < 107 or db.client_id != db.owner_user_id:
            return None
    elif db.ctx.code_schema_version < 101:
        return None
    try:
        row = studio._native(db, conn, existing["workspace_id"], existing["id"])
        return row if _eligible(row) else None
    except (ValueError, TypeError, RecursionError):
        # The workspace store also accepts incomplete and legacy non-Studio outputs.
        return None


def retain_before_edit(db: CharactersRAGDB, conn: Any, previous: dict, updates: dict) -> None:
    """After a conditional edit succeeds, save its predecessor before the transaction commits."""
    try:
        old, payload = _snapshot(db, conn, previous)
        # _native and the artifact validator reject an oversized card before
        # we can distinguish it from an unsupported output. Check changed
        # passive fields first, excluding all unrelated native metadata.
        content = [updates.get(k, old[k]) for k in projection._TEXT_FIELDS]
        if updates.get("version_metadata"):
            client = projection._client(updates)
            data = projection._mapping(client.get("data", {}))
            content.extend((client.get("sourceCoverage"), data.get("sourceMediaIds")))
            if old["artifact_type"] in ("quiz", "flashcards"):
                content.append(data.get("questions" if old["artifact_type"] == "quiz" else "flashcards"))
        if len(encoded(content)) > MAX_BYTES:
            raise InputError("The complete Studio history is too large.")
        row = studio._native(db, conn, previous["workspace_id"], previous["id"])
        if not _eligible(row):
            return
        current, _ = _snapshot(db, conn, row)
    except InputError:
        raise
    except (ValueError, TypeError, RecursionError):
        # An unrepresentable or unfinished original cannot seed a passive timeline.
        return
    if old == current:
        return
    history, media = _read(db, conn, row)
    history.append(old)
    try:
        validate_history(current, history)
        if old["source_ids"]:
            for source, value in _bindings([old], _local_sources(conn, row["workspace_id"])).items():
                if media.setdefault(source, value) != value:
                    raise BookmarkConflict
    except ValueError as exc:
        raise InputError("The complete Studio history is too large or no longer valid.") from exc
    if payload is not None:
        # The first edit may precede enrollment. Preserve the verified native bytes
        # independently of any later changes to the specialist's original file.
        transfer.install(conn, *_key(db, row), old["file"], payload)
    _write(db, conn, row, history, media)


def _timeline(
    db: CharactersRAGDB, conn: Any, workspace: str, artifact: str, version: int
) -> tuple[dict, list[dict], dict]:
    try:
        row = studio._native(db, conn, workspace, artifact)
        if not _eligible(row):
            raise BookmarkSelectionError
    except (ValueError, TypeError, RecursionError) as exc:
        raise BookmarkSelectionError from exc
    if type(version) is not int or row["version"] != version or row["review_state"] != "draft":
        raise BookmarkConflict
    try:
        current, _ = _snapshot(db, conn, row)
        prior, media = _read(db, conn, row)
        validate_history(current, prior)
        links = _local_sources(conn, workspace) if media else {}
        if _bindings(prior, links) != media:
            raise BookmarkConflict
        return row, [*prior, current], links
    except BookmarkSelectionError:
        raise
    except (ValueError, TypeError, RecursionError) as exc:
        raise BookmarkConflict from exc


def versions(db: CharactersRAGDB, workspace: str, artifact: str, version: int) -> list[dict]:
    """Return passive native snapshots, oldest first, ending at the requested live draft."""
    with parents._transaction(db) as conn:
        return _timeline(db, conn, workspace, artifact, version)[1]


def restore_version(db: CharactersRAGDB, workspace: str, artifact: str, version: int, number: int) -> dict:
    """Save a one-based prior version on this exact draft, retaining intervening edits."""
    with parents._transaction(db) as conn:
        row, timeline, links = _timeline(db, conn, workspace, artifact, version)
        if type(number) is not int or not 1 <= number < len(timeline):
            raise BookmarkSelectionError
        selected = timeline[number - 1]
        if selected == timeline[-1]:
            return row
        if "file" in selected:
            transfer.resolve(db, conn, {**row, "version_metadata": {"studioFile": selected["file"]}})
        updates = projection.restore_native(db, selected, links, native_id=artifact, previous=row)
        return db.workspace_store.update_workspace_artifact(workspace, artifact, updates, expected_version=version)
