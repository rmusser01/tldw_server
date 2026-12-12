"""Exact SQLite MediaDB proofs for erasing OpenWebUI hydration copies."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import quote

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
_MAX_HISTORY = 7
_TRASH_FIELDS = {"is_trash", "trash_date", "last_modified", "version"}
_CHAT_METADATA_FIELDS = ("source_chat_id", "source_message_id", "hydration_job_id")
_LIBRARY_METADATA_FIELDS = {"source", "source_file_id", "filename", "mime_type", "sha256"}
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


def hydration_media_is_retained(
    conn: sqlite3.Connection, *, media_id: int, identities: tuple[str, str, str],
) -> bool:
    """Recognize live or recoverable registrations and reject an incomplete cascade."""
    if conn.execute("SELECT 1 FROM main.Media WHERE id=? OR uuid=?", (media_id, identities[0])).fetchone():
        return True
    if conn.execute(
        "SELECT 1 FROM main.MediaFiles WHERE media_id=? OR uuid=?", (media_id, identities[2]),
    ).fetchone() or conn.execute(
        "SELECT 1 FROM main.DocumentVersions WHERE media_id=? OR uuid=?", (media_id, identities[1]),
    ).fetchone():
        return True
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
    return False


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
    return _history_digest(rows)


def _history_digest(rows: list[dict]) -> str:
    return hashlib.sha256(execution_json(rows).encode("utf-8")).hexdigest()


def capture_hydration_history(
    conn: sqlite3.Connection, *, owner: str, media_id: int, identities: tuple[str, str, str],
) -> str:
    """Record a digest of the committed initial registration history."""
    rows = _hydration_history(conn, owner=owner, media_id=media_id, identities=identities)
    return _creation_digest(rows, identities)


def hydration_history_for_retirement(
    conn: sqlite3.Connection, *, owner: str, media_id: int, identities: tuple[str, str, str],
    creation_digest: str, verify: bool, retained_metadata: RetainedHydrationMetadataProof | None = None,
) -> list[int]:
    """Allow the initial entries plus the unchanged item's ordinary trash transition."""
    rows = _hydration_history(conn, owner=owner, media_id=media_id, identities=identities)
    if not rows:
        return []
    if verify:
        raise ValueError(_INCOMPLETE)
    rows, update = _separate_metadata_update(rows)
    digest = _creation_digest(rows[:-1], identities)
    if update is None and digest != creation_digest:
        raise ValueError(UNQUALIFIED)
    if update is not None:
        if retained_metadata is None or digest != retained_metadata.history:
            raise ValueError(UNQUALIFIED)
        _require_sanitized_update(rows[:-1], update, identities[1])
    _require_hydration_trash(rows, media_id, identities[0])
    return sorted([row["change_id"] for row in rows] + ([update["change_id"]] if update is not None else []))


def _require_hydration_trash(rows: list[dict], media_id: int, media_uuid: str) -> dict:
    """Read the unchanged item's normal trash entry."""
    latest = rows[-1]
    if (latest["entity"], latest["entity_uuid"], latest["operation"], latest["version"]) != (
        "Media", media_uuid, "update", 2,
    ):
        raise ValueError(UNQUALIFIED)
    initial = next(row for row in rows[:-1] if row["entity"] == "Media")
    current, original = json.loads(latest["payload"]), json.loads(initial["payload"])
    if (
        not isinstance(current, dict) or not isinstance(original, dict) or current.get("id") != media_id
        or current.get("is_trash") != 1 or not current.get("trash_date")
        or any(current.get(key) != value for key, value in original.items() if key not in _TRASH_FIELDS)
    ):
        raise ValueError(UNQUALIFIED)
    return current


def retire_hydration_history(conn: sqlite3.Connection, change_ids: list[int]) -> None:
    """Remove only the qualified journal entries while holding the writer slot."""
    for change_id in change_ids:
        if conn.execute("DELETE FROM main.sync_log WHERE change_id=?", (change_id,)).rowcount != 1:
            raise ValueError(_INCOMPLETE)


@dataclass(frozen=True)
class RetainedHydrationMetadataProof:
    """Content-free history and chat identifiers for retained-media verification."""

    history: str
    provenance: tuple[str, ...]

    def to_metadata(self) -> dict:
        return {"history": self.history, "provenance": list(self.provenance)}

    @classmethod
    def from_metadata(cls, raw: dict) -> RetainedHydrationMetadataProof:
        if type(raw) is not dict or raw.keys() != {"history", "provenance"}:
            raise ValueError(UNQUALIFIED)
        history, provenance = raw["history"], raw["provenance"]
        if (
            type(provenance) is not list or not 1 <= len(provenance) <= len(_CHAT_METADATA_FIELDS)
            or any(type(value) is not str or re.fullmatch(r"[a-f0-9]{64}", value) is None
                   for value in (history, *provenance))
        ):
            raise ValueError(UNQUALIFIED)
        return cls(history, tuple(provenance))


@dataclass(frozen=True)
class _RetainedMetadata:
    """The verified local pre-image or post-image of one document version."""

    document_id: int
    change_id: int
    payload: str
    metadata: str
    before: str | None
    after: str
    provenance: tuple[str, ...]


def _provenance_digest(key: str, value: str) -> str:
    return hashlib.sha256(execution_json([key, value]).encode("utf-8")).hexdigest()


def verify_hydration_metadata_provenance(
    conn: sqlite3.Connection, provenance: set[str],
) -> None:
    """Verify no local metadata retains copied chat identifiers after settlement."""
    rows = conn.execute(
        """WITH copies(metadata) AS (
               SELECT safe_metadata FROM main.DocumentVersions
               UNION ALL
               SELECT CASE WHEN json_valid(payload) THEN json_extract(payload,'$.safe_metadata') END
               FROM main.sync_log
           )
           SELECT field.key, field.atom FROM copies, json_tree(CASE WHEN json_valid(metadata) THEN metadata END) field
           WHERE field.type='text' AND field.key IN (?,?,?)""",
        _CHAT_METADATA_FIELDS,
    )
    if any(_provenance_digest(row["key"], row["atom"]) in provenance for row in rows):
        raise ValueError(RETAINED)


def _require_unprocessed_hydration_media(conn: sqlite3.Connection, media_id: int) -> None:
    if conn.execute(
        """SELECT 1 FROM main.Transcripts WHERE media_id=:id
           UNION ALL SELECT 1 FROM main.MediaChunks WHERE media_id=:id
           UNION ALL SELECT 1 FROM main.UnvectorizedMediaChunks WHERE media_id=:id
           UNION ALL SELECT 1 FROM main.VisualDocuments WHERE media_id=:id
           UNION ALL SELECT 1 FROM main.DocumentStructureIndex WHERE media_id=:id
           LIMIT 1""",
        {"id": media_id},
    ).fetchone():
        raise ValueError(RETAINED)


def _separate_metadata_update(history: list[dict]) -> tuple[list[dict], dict | None]:
    """Separate the one supported metadata rewrite from original library history."""
    updates = [row for row in history if row["entity"] == "DocumentVersions" and row["operation"] == "update"]
    if len(updates) > 1:
        raise ValueError(RETAINED)
    update = updates[0] if updates else None
    return [row for row in history if row is not update], update


def _require_sanitized_update(creation: list[dict], update: dict, version_uuid: str) -> None:
    entry = next(row for row in creation if row["entity"] == "DocumentVersions")
    metadata = json.loads(entry["payload"])["safe_metadata"]
    if (
        update["entity_uuid"] != version_uuid or update["version"] != 2
        or update["change_id"] <= creation[-1]["change_id"]
        or json.loads(update["payload"]) != {"safe_metadata": metadata}
    ):
        raise ValueError(RETAINED)


def _retained_hydration_metadata(
    conn: sqlite3.Connection, *, owner: str, media_id: int, identities: tuple[str, str, str], storage_path: str,
) -> _RetainedMetadata:
    """Match the unchanged library item, original, and complete document history."""
    media_uuid, version_uuid, file_uuid = identities
    media = conn.execute(
        """SELECT * FROM main.Media WHERE id=? AND uuid=? AND owner_user_id=? AND client_id=?
           AND visibility='personal' AND org_id IS NULL AND team_id IS NULL
           AND deleted=0 AND system_operation_id IS NULL AND vector_embedding IS NULL
           AND ((is_trash=0 AND version=1) OR (is_trash=1 AND version=2))""",
        (media_id, media_uuid, int(owner), owner),
    ).fetchone()
    original = conn.execute(
        """SELECT * FROM main.MediaFiles WHERE media_id=? AND uuid=? AND file_type='original'
           AND client_id=? AND deleted=0 AND version=1 AND storage_path=?""",
        (media_id, file_uuid, owner, storage_path),
    ).fetchone()
    versions = conn.execute("SELECT * FROM main.DocumentVersions WHERE media_id=? LIMIT 2", (media_id,)).fetchall()
    if media is None or original is None or len(versions) != 1:
        raise ValueError(RETAINED)
    document = versions[0]
    version = document["version"]
    if (
        document["uuid"] != version_uuid or document["client_id"] != owner or document["deleted"] != 0
        or document["version_number"] != 1 or version not in (1, 2)
    ):
        raise ValueError(RETAINED)

    history = _hydration_history(conn, owner=owner, media_id=media_id, identities=identities)
    rows, update = _separate_metadata_update(history)
    if (update is None) != (version == 1):
        raise ValueError(RETAINED)
    creation = rows[:-1] if media["is_trash"] else rows
    before = _creation_digest(creation, identities)
    original_media = next(row for row in creation if row["entity"] == "Media")
    media_payload = (
        _require_hydration_trash(rows, media_id, media_uuid) if media["is_trash"]
        else json.loads(original_media["payload"])
    )
    create = next(row for row in creation if row["entity"] == "DocumentVersions")
    payload = json.loads(create["payload"])
    if (
        not isinstance(media_payload, dict) or any(media[key] != value for key, value in media_payload.items())
        or not isinstance(payload, dict) or payload.get("media_uuid") != media_uuid
        or any(document[key] != value for key, value in payload.items()
               if key not in {"media_uuid", "last_modified", "version"})
    ):
        raise ValueError(RETAINED)
    metadata = json.loads(document["safe_metadata"])
    expected = _LIBRARY_METADATA_FIELDS.union(_CHAT_METADATA_FIELDS) if version == 1 else _LIBRARY_METADATA_FIELDS
    if not isinstance(metadata, dict) or metadata.keys() != expected or metadata["source"] != "openwebui":
        raise ValueError(RETAINED)
    source_file_id = metadata["source_file_id"]
    if (
        not isinstance(source_file_id, str) or not source_file_id
        or media["url"] != f"openwebui://user/{owner}/file/{quote(source_file_id, safe='')}"
        or metadata["filename"] != original["original_filename"] or metadata["mime_type"] != original["mime_type"]
        or metadata["sha256"] != original["checksum"] or metadata["sha256"] != media["source_hash"]
    ):
        raise ValueError(RETAINED)
    _require_unprocessed_hydration_media(conn, media_id)
    provenance = ()
    if version == 1:
        values = [metadata[key] for key in _CHAT_METADATA_FIELDS]
        if not isinstance(metadata["hydration_job_id"], str) or not metadata["hydration_job_id"]:
            raise ValueError(RETAINED)
        if any(value is not None and not isinstance(value, str) for value in values):
            raise ValueError(RETAINED)
        provenance = tuple(_provenance_digest(key, value) for key, value in zip(_CHAT_METADATA_FIELDS, values, strict=True)
                           if value is not None)

    sanitized = execution_json({key: value for key, value in metadata.items() if key in _LIBRARY_METADATA_FIELDS})
    replacement = execution_json({**payload, "safe_metadata": sanitized})
    if update is not None:
        _require_sanitized_update(creation, update, version_uuid)
        if create["payload"] != replacement:
            raise ValueError(RETAINED)
    if version == 1 and document["last_modified"] != payload["last_modified"]:
        raise ValueError(RETAINED)
    sanitized_rows = [{**row, "payload": replacement} if row is create else row for row in creation]
    return _RetainedMetadata(
        document["id"], create["change_id"], replacement, sanitized,
        before if version == 1 else None, _history_digest(sanitized_rows), provenance,
    )


def prepare_retained_hydration_metadata(
    conn: sqlite3.Connection, *, owner: str, media_id: int, identities: tuple[str, str, str],
    storage_path: str, creation_digest: str,
) -> RetainedHydrationMetadataProof | None:
    """Bound the intended redaction to the original accepted creation history."""
    try:
        state = _retained_hydration_metadata(
            conn, owner=owner, media_id=media_id, identities=identities, storage_path=storage_path,
        )
    except (ValueError, TypeError, KeyError, IndexError, RecursionError):
        return None
    if state.before == creation_digest:
        return RetainedHydrationMetadataProof(state.after, state.provenance)
    return None


def settle_retained_hydration_metadata(
    db: MediaDbLike, conn: sqlite3.Connection, *, owner: str, media_id: int, identities: tuple[str, str, str],
    storage_path: str, creation_digest: str, proof: RetainedHydrationMetadataProof, verify: bool,
) -> None:
    """Rewrite the exact creation event and canonical metadata in one versioned transaction."""
    args = {"owner": owner, "media_id": media_id, "identities": identities, "storage_path": storage_path}
    state = _retained_hydration_metadata(conn, **args)
    if state.after != proof.history:
        raise ValueError(_INCOMPLETE)
    if state.before is None:
        return
    if verify or state.before != creation_digest or state.provenance != proof.provenance:
        raise ValueError(_INCOMPLETE)

    now = db._get_current_utc_timestamp_str()
    if conn.execute(
        """UPDATE main.DocumentVersions SET safe_metadata=?, version=2, last_modified=?
           WHERE id=? AND uuid=? AND version=1""",
        (state.metadata, now, state.document_id, identities[1]),
    ).rowcount != 1 or conn.execute(
        "UPDATE main.sync_log SET payload=? WHERE change_id=?",
        (state.payload, state.change_id),
    ).rowcount != 1:
        raise ValueError(_INCOMPLETE)
    db._log_sync_event(conn, "DocumentVersions", identities[1], "update", 2, {"safe_metadata": state.metadata},
                       timestamp=now)
    observed = _retained_hydration_metadata(conn, **args)
    if observed.before is not None or observed.after != proof.history:
        raise ValueError(_INCOMPLETE)
