"""Exact SQLite MediaDB proofs for retiring detached hydration originals."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import TYPE_CHECKING

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_files_repository import MediaFilesRepository

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import MediaDbLike


UNQUALIFIED = "native_erasure_hydration_media_unqualified"
RETAINED = "native_erasure_hydration_media_retained"
IDENTITY_MISMATCH = "native_erasure_hydration_media_identity_mismatch"
_INCOMPLETE = "native_erasure_hydration_media_incomplete"

# These are the entities created by one unprocessed hydration registration.
# Extra mutations or derived events leave the import unresolved.
_ENTITIES = ("Media", "DocumentVersions", "MediaFiles")
_MAX_HISTORY = 6
_TRASH_FIELDS = {"is_trash", "trash_date", "last_modified", "version"}
_RELATIONS = (
    "media", "mediafiles", "documentversions", "mediakeywords", "transcripts", "mediachunks",
    "unvectorizedmediachunks", "visualdocuments", "documentstructureindex", "sync_log", "media_fts",
)


def hydration_media_catalog(conn: sqlite3.Connection) -> str:
    """Qualify and fingerprint the real tables used as absence evidence."""
    slots = ",".join("?" for _ in _RELATIONS)
    rows = conn.execute(
        "SELECT type,name,tbl_name,rootpage,sql FROM main.sqlite_master "  # nosec B608 -- relation names are bound
        f"WHERE type IN ('table','view','trigger') AND lower(tbl_name) IN ({slots}) ORDER BY type,name",
        _RELATIONS,
    ).fetchall()
    tables = {row["name"].lower(): row["sql"] for row in rows if row["type"] == "table"}
    if tables.keys() != set(_RELATIONS) or any(row["type"] == "view" for row in rows):
        raise ValueError(UNQUALIFIED)
    if any(not isinstance(tables[name], str) for name in _RELATIONS):
        raise ValueError(UNQUALIFIED)
    if "".join(tables["media_fts"].lower().split()) != "createvirtualtablemedia_ftsusingfts5(title,content)":
        raise ValueError(UNQUALIFIED)
    if any(not tables[name].lower().startswith("create table ") for name in _RELATIONS if name != "media_fts"):
        raise ValueError(UNQUALIFIED)
    return hashlib.sha256(execution_json([list(row) for row in rows]).encode("utf-8")).hexdigest()


def require_detached_hydration_media(
    conn: sqlite3.Connection, *, media_id: int, identities: tuple[str, str, str],
) -> None:
    """Require absence of the original item and any retained reference to its file."""
    if conn.execute("SELECT 1 FROM main.Media WHERE id=? OR uuid=?", (media_id, identities[0])).fetchone():
        raise ValueError(RETAINED)
    if conn.execute(
        "SELECT 1 FROM main.MediaFiles WHERE media_id=? OR uuid=?", (media_id, identities[2]),
    ).fetchone() or conn.execute(
        "SELECT 1 FROM main.DocumentVersions WHERE media_id=? OR uuid=?", (media_id, identities[1]),
    ).fetchone():
        raise ValueError(RETAINED)
    # Refuse an unclean cascade or unexpected processing output.
    if conn.execute(
        """SELECT 1 FROM main.media_fts WHERE rowid=:id
           UNION ALL SELECT 1 FROM main.MediaKeywords WHERE media_id=:id
           UNION ALL SELECT 1 FROM main.Transcripts WHERE media_id=:id
           UNION ALL SELECT 1 FROM main.MediaChunks WHERE media_id=:id
           UNION ALL SELECT 1 FROM main.UnvectorizedMediaChunks WHERE media_id=:id
           UNION ALL SELECT 1 FROM main.VisualDocuments WHERE media_id=:id
           UNION ALL SELECT 1 FROM main.DocumentStructureIndex WHERE media_id=:id
           LIMIT 1""",
        {"id": media_id},
    ).fetchone():
        raise ValueError(_INCOMPLETE)


def hydration_media_references(db: MediaDbLike, conn: sqlite3.Connection) -> set[str]:
    """Read all retained registrations under the SQLite writer slot."""
    return MediaFilesRepository(db).storage_references(
        conn, shared_owner=None, for_removal=True, strict_relative=True,
    )


def _hydration_history(
    conn: sqlite3.Connection, *, owner: str, media_id: int, identities: tuple[str, str, str],
) -> list[dict]:
    """Read the exact identities and check for additional Media-linked journal copies."""
    media_uuid = identities[0]
    rows = conn.execute(
        """SELECT change_id, entity, entity_uuid, operation, version, client_id, org_id, team_id, payload
           FROM main.sync_log
           WHERE entity_uuid IN (?, ?, ?)
              OR (entity='MediaKeywords' AND substr(entity_uuid,1,37)=?)
              OR CAST(json_extract(payload,'$.media_id') AS TEXT)=?
              OR json_extract(payload,'$.media_uuid')=?
           ORDER BY change_id LIMIT ?""",
        (*identities, media_uuid + "_", str(media_id), media_uuid, _MAX_HISTORY + 1),
    ).fetchall()
    if len(rows) > _MAX_HISTORY or any(
        row["client_id"] != owner or row["org_id"] is not None or row["team_id"] is not None for row in rows
    ):
        raise ValueError(UNQUALIFIED)
    return [dict(row) for row in rows]


def _creation_digest(rows: list[dict], identities: tuple[str, str, str]) -> str:
    expected = {(entity, uid) for entity, uid in zip(_ENTITIES, identities, strict=True)}
    created = set()
    keyword_links = set()
    for row in rows:
        key = row["entity"], row["entity_uuid"]
        if key in expected and row["operation"] == "create" and row["version"] == 1 and key not in created:
            created.add(key)
        elif (
            row["entity"] == "MediaKeywords" and row["operation"] == "link"
            and row["entity_uuid"].startswith(identities[0] + "_") and key not in keyword_links
        ):
            keyword_links.add(key)
        else:
            raise ValueError(UNQUALIFIED)
    if created != expected or len(keyword_links) > 2:
        raise ValueError(UNQUALIFIED)
    return hashlib.sha256(execution_json(rows).encode("utf-8")).hexdigest()


def capture_hydration_history(
    conn: sqlite3.Connection, *, owner: str, media_id: int, identities: tuple[str, str, str],
) -> str:
    """Record a digest of the committed initial registration history."""
    rows = _hydration_history(conn, owner=owner, media_id=media_id, identities=identities)
    return _creation_digest(rows, identities)


def hydration_history_for_retirement(
    conn: sqlite3.Connection, *, owner: str, media_id: int, identities: tuple[str, str, str],
    creation_digest: str, verify: bool,
) -> list[int]:
    """Allow the initial entries plus the unchanged item's ordinary trash transition."""
    rows = _hydration_history(conn, owner=owner, media_id=media_id, identities=identities)
    if not rows:
        return []
    if verify:
        raise ValueError(_INCOMPLETE)
    latest = rows[-1]
    if (latest["entity"], latest["entity_uuid"], latest["operation"], latest["version"]) != (
        "Media", identities[0], "update", 2,
    ) or _creation_digest(rows[:-1], identities) != creation_digest:
        raise ValueError(UNQUALIFIED)
    initial = next(row for row in rows[:-1] if row["entity"] == "Media")
    current, original = json.loads(latest["payload"]), json.loads(initial["payload"])
    if (
        not isinstance(current, dict) or not isinstance(original, dict) or current.get("id") != media_id
        or current.get("is_trash") != 1 or not current.get("trash_date")
        or any(current.get(key) != value for key, value in original.items() if key not in _TRASH_FIELDS)
    ):
        raise ValueError(UNQUALIFIED)
    return [row["change_id"] for row in rows]


def retire_hydration_history(conn: sqlite3.Connection, change_ids: list[int]) -> None:
    """Remove only the qualified journal entries while holding the writer slot."""
    for change_id in change_ids:
        if conn.execute("DELETE FROM main.sync_log WHERE change_id=?", (change_id,)).rowcount != 1:
            raise ValueError(_INCOMPLETE)
