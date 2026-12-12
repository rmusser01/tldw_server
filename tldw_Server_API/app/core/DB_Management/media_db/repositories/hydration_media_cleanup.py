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
from tldw_Server_API.app.core.DB_Management.media_db.runtime.structure_index_ops import (
    _parents_at_offsets,
    _structure_from_chunks,
)
from tldw_Server_API.app.core.DB_Management.media_db.section_paths import chunk_section_path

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
_MAX_EDITED_HISTORY = 256
_EMBEDDING_STATUS_WRITER = "embeddings_jobs_worker"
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


def hydration_media_has_library_alias(
    conn: sqlite3.Connection, *, owner: str, media_id: int, storage_path: str, file_size: int,
) -> bool:
    """Check for a distinct, live personal Media item that serves this exact original."""
    return conn.execute(
        """SELECT 1 FROM main.MediaFiles AS alias
           JOIN main.Media AS library ON library.id=alias.media_id
           WHERE alias.storage_path COLLATE BINARY=? AND alias.media_id<>?
             AND alias.file_type='original' AND alias.client_id=? AND alias.deleted=0
             AND (alias.file_size IS NULL OR alias.file_size=?)
             AND library.owner_user_id=? AND library.visibility='personal'
             AND library.deleted=0 AND library.is_trash=0
             AND library.org_id IS NULL AND library.team_id IS NULL AND library.system_operation_id IS NULL
             AND NOT EXISTS (
                 SELECT 1 FROM main.MediaFiles AS newer WHERE newer.media_id=alias.media_id
                 AND newer.file_type='original' AND newer.deleted=0 AND newer.id>alias.id
             )
           LIMIT 1""",
        (storage_path, media_id, owner, file_size, int(owner)),
    ).fetchone() is not None


def _hydration_history(
    conn: sqlite3.Connection, *, owner: str, media_id: int, identities: tuple[str, str, str],
    version_uuids: tuple[str, ...] = (), chunk_uuids: tuple[str, ...] = (),
    limit: int = _MAX_HISTORY, embedded: bool = False,
) -> list[dict]:
    """Read the exact identities and check for additional Media-linked journal copies."""
    media_uuid = identities[0]
    rows = conn.execute(
        """SELECT change_id, entity, entity_uuid, operation, version, client_id, org_id, team_id, payload
           FROM main.sync_log
           WHERE entity_uuid IN (?, ?, ?)
              OR (entity='DocumentVersions' AND entity_uuid IN (SELECT value FROM json_each(?)))
              OR (entity='UnvectorizedMediaChunks' AND entity_uuid IN (SELECT value FROM json_each(?)))
              OR (entity='MediaKeywords' AND substr(entity_uuid,1,37)=?)
              OR CAST(json_extract(payload,'$.media_id') AS TEXT)=?
              OR json_extract(payload,'$.media_uuid')=?
           ORDER BY change_id LIMIT ?""",
        (*identities, execution_json(version_uuids), execution_json(chunk_uuids),
         media_uuid + "_", str(media_id), media_uuid, limit + 1),
    ).fetchall()
    if len(rows) > limit or any(
        row["org_id"] is not None or row["team_id"] is not None or (
            row["client_id"] != owner and not (
                embedded and row["client_id"] == _EMBEDDING_STATUS_WRITER and row["entity"] == "Media"
                and row["entity_uuid"] == media_uuid and row["operation"] == "update"
            )
        )
        for row in rows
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
    rows = _qualified_hydration_retirement(rows, media_id, identities, creation_digest, retained_metadata)
    return [row["change_id"] for row in rows]


def _qualified_hydration_retirement(
    rows: list[dict], media_id: int, identities: tuple[str, str, str], creation_digest: str,
    retained_metadata: RetainedHydrationMetadataProof | None,
) -> list[dict]:
    if retained_metadata is not None and retained_metadata.before is not None:
        raise ValueError(RETAINED)
    rows, update = _separate_metadata_update(rows)
    digest = _creation_digest(rows[:-1], identities)
    if update is None and digest != creation_digest:
        raise ValueError(UNQUALIFIED)
    if update is not None:
        if retained_metadata is None or digest != retained_metadata.history:
            raise ValueError(UNQUALIFIED)
        _require_sanitized_update(rows[:-1], update, identities[1])
    _require_hydration_trash(rows, media_id, identities[0])
    if retained_metadata is not None and retained_metadata.detached and (
        retained_metadata.history != creation_digest
        or _detached_chat_provenance(rows, identities[1]) != retained_metadata.provenance
    ):
        raise ValueError(UNQUALIFIED)
    return rows if update is None else sorted([*rows, update], key=lambda event: event["change_id"])


def _detached_chat_provenance(rows: list[dict], version_uuid: str) -> tuple[str, ...]:
    version = next(row for row in rows if row["entity"] == "DocumentVersions" and row["entity_uuid"] == version_uuid)
    metadata = json.loads(json.loads(version["payload"])["safe_metadata"])
    if not isinstance(metadata, dict) or not isinstance(metadata.get("hydration_job_id"), str):
        raise ValueError(UNQUALIFIED)
    return tuple(sorted(
        _provenance_digest(key, metadata[key])
        for key in _CHAT_METADATA_FIELDS if isinstance(metadata.get(key), str)
    ))


def prepare_detached_hydration_metadata(
    conn: sqlite3.Connection, *, owner: str, media_id: int, identities: tuple[str, str, str], creation_digest: str,
) -> RetainedHydrationMetadataProof | None:
    """Capture exact provenance before retiring a detached file and its journal."""
    rows = _hydration_history(conn, owner=owner, media_id=media_id, identities=identities)
    if not rows:
        return None
    rows = _qualified_hydration_retirement(rows, media_id, identities, creation_digest, None)
    return RetainedHydrationMetadataProof(
        creation_digest, _detached_chat_provenance(rows, identities[1]), detached=True,
    )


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
    """Content-free history and chat identifiers for hydration media verification."""

    history: str
    provenance: tuple[str, ...]
    before: str | None = None
    through: int | None = None
    embedding: str | None = None
    detached: bool = False
    embedding_after: str | None = None

    def to_metadata(self) -> dict:
        encoded = {"history": self.history, "provenance": list(self.provenance)}
        if self.before is not None:
            encoded.update(before=self.before, through=self.through)
        if self.embedding is not None:
            encoded["embedding"] = self.embedding
        if self.detached:
            encoded["detached"] = True
        if self.embedding_after is not None:
            encoded["embedding_after"] = self.embedding_after
        return encoded

    @classmethod
    def from_metadata(cls, raw: dict) -> RetainedHydrationMetadataProof:
        if type(raw) is not dict or raw.keys() not in (
            {"history", "provenance"}, {"history", "provenance", "before", "through"},
            {"history", "provenance", "before", "through", "embedding"},
            {"history", "provenance", "before", "through", "embedding", "embedding_after"},
            {"history", "provenance", "detached"},
        ):
            raise ValueError(UNQUALIFIED)
        history, provenance = raw["history"], raw["provenance"]
        if (
            type(provenance) is not list or not 1 <= len(provenance) <= len(_CHAT_METADATA_FIELDS)
            or any(type(value) is not str or re.fullmatch(r"[a-f0-9]{64}", value) is None
                   for value in (history, *provenance))
        ):
            raise ValueError(UNQUALIFIED)
        before, through = raw.get("before"), raw.get("through")
        if "before" in raw and (
            type(before) is not str or re.fullmatch(r"[a-f0-9]{64}", before) is None
            or type(through) is not int or not 0 < through < 2**63
        ):
            raise ValueError(UNQUALIFIED)
        embedding = raw.get("embedding")
        if "embedding" in raw and (type(embedding) is not str or re.fullmatch(r"[a-f0-9]{64}", embedding) is None):
            raise ValueError(UNQUALIFIED)
        if "detached" in raw and raw["detached"] is not True:
            raise ValueError(UNQUALIFIED)
        embedding_after = raw.get("embedding_after")
        if "embedding_after" in raw and (
            type(embedding_after) is not str or re.fullmatch(r"[a-f0-9]{64}", embedding_after) is None
            or embedding_after == embedding
        ):
            raise ValueError(UNQUALIFIED)
        return cls(history, tuple(provenance), before, through, embedding, raw.get("detached", False), embedding_after)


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
               SELECT metadata FROM main.UnvectorizedMediaChunks
               UNION ALL
               SELECT extra_metadata FROM main.VisualDocuments
               UNION ALL
               SELECT payload FROM main.sync_log
               UNION ALL
               SELECT field.value FROM main.sync_log log,
                   json_each(CASE WHEN json_valid(log.payload) THEN log.payload END) field
               WHERE field.key IN ('safe_metadata','metadata','extra_metadata')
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


def hydration_media_has_ready_embeddings(conn: sqlite3.Connection, *, owner: str, media_id: int, uuid: str) -> bool:
    """Identify candidates for read-only verification of native vector publication."""
    return conn.execute(
        """SELECT 1 FROM main.Media WHERE id=? AND uuid=? AND owner_user_id=?
           AND client_id IN (?,?) AND deleted=0 AND visibility='personal' AND org_id IS NULL AND team_id IS NULL
           AND system_operation_id IS NULL AND vector_processing=1 AND chunking_status='completed'
           AND vector_embedding IS NULL""",
        (media_id, uuid, int(owner), owner, _EMBEDDING_STATUS_WRITER),
    ).fetchone() is not None


def prepare_retained_hydration_metadata(
    conn: sqlite3.Connection, *, owner: str, media_id: int, identities: tuple[str, str, str],
    storage_path: str, creation_digest: str, embedding: str | None = None,
) -> RetainedHydrationMetadataProof | None:
    """Bound the intended redaction to the original accepted creation history."""
    if embedding is None:
        try:
            state = _retained_hydration_metadata(
                conn, owner=owner, media_id=media_id, identities=identities, storage_path=storage_path,
            )
            if state.before == creation_digest:
                return RetainedHydrationMetadataProof(state.after, state.provenance)
        except (ValueError, TypeError, KeyError, IndexError, RecursionError):
            pass
    try:
        state = _edited_hydration_state(conn, owner, media_id, identities, storage_path, embedded=embedding is not None)
        provenance = _edited_hydration_origin(state, owner, identities, creation_digest)
        through = state.history[-1]["change_id"]
        cleaned = _sanitize_edited_hydration(state, owner, provenance, clean_chunks=embedding is None)
        return RetainedHydrationMetadataProof(
            cleaned.digest(through), provenance, state.digest(through), through, embedding,
        )
    except (ValueError, TypeError, KeyError, IndexError, RecursionError):
        return None


def settle_retained_hydration_metadata(
    db: MediaDbLike, conn: sqlite3.Connection, *, owner: str, media_id: int, identities: tuple[str, str, str],
    storage_path: str, creation_digest: str, proof: RetainedHydrationMetadataProof, verify: bool,
) -> None:
    """Rewrite the exact creation event and canonical metadata in one versioned transaction."""
    if proof.before is not None:
        _settle_edited_hydration_metadata(
            db, conn, owner, media_id, identities, storage_path, creation_digest, proof, verify=verify,
        )
        return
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


@dataclass(frozen=True)
class _EditedHydrationState:
    """The retained item and its bounded, owner-scoped document history."""

    media: dict
    original: dict
    documents: list[dict]
    chunks: list[dict]
    structure: list[dict]
    history: list[dict]

    def digest(self, through: int) -> str:
        # SQLite assigns the change IDs of the appended cleanup updates. Their
        # order and payloads are exact, independent of unrelated writes.
        rows = [
            {**row, "change_id": None} if row["change_id"] is None or row["change_id"] > through else row
            for row in self.history
        ]
        # The exact version-2 event also attests the writer's assigned timestamp.
        chunks = [
            {key: value for key, value in chunk.items() if key != "last_modified"}
            if chunk["version"] == 2 else chunk for chunk in self.chunks
        ]
        data = [self.media, self.original, self.documents, chunks, self.structure, rows]
        return hashlib.sha256(execution_json(data).encode("utf-8")).hexdigest()


def _require_edited_media_history(
    media: dict, original: dict, history: list[dict], *, embedded: bool,
) -> int:
    """Qualify ordinary edits, text reprocessing, and proved readiness events."""
    media_version = 0
    reprocessed_at = 0
    file_creations = 0
    vector_processing = 0
    chunk_creations: set[str] = set()
    allowed = {"Media", "MediaFiles", "MediaKeywords", "DocumentVersions", "UnvectorizedMediaChunks"}
    for event in history:
        entity, operation = event["entity"], event["operation"]
        if entity not in allowed or (
            entity == "MediaFiles" and (operation != "create" or event["entity_uuid"] != original["uuid"])
        ):
            raise ValueError(RETAINED)
        if entity == "MediaFiles":
            file_creations += 1
        if entity == "UnvectorizedMediaChunks":
            payload = json.loads(event["payload"], object_pairs_hook=_metadata_object)
            if operation == "update" and not embedded and event["version"] == 2 and isinstance(payload, dict):
                if payload.keys() == {"metadata", "media_uuid"} and payload["media_uuid"] == media["uuid"]:
                    continue
                raise ValueError(RETAINED)
            if (
                operation != "create" or event["version"] != 1 or not isinstance(payload, dict)
                or payload.get("media_uuid") != media["uuid"] or payload.get("media_id") != media["id"]
                or payload.get("uuid") != event["entity_uuid"] or event["entity_uuid"] in chunk_creations
                or payload.get("is_processed") != 0 or payload.get("deleted") != 0
                or payload.get("version") != 1 or payload.get("client_id") != event["client_id"]
            ):
                raise ValueError(RETAINED)
            chunk_creations.add(event["entity_uuid"])
        if entity != "Media":
            continue
        media_version += 1
        if (
            event["entity_uuid"] != media["uuid"] or event["version"] != media_version
            or operation != ("create" if media_version == 1 else "update")
        ):
            raise ValueError(RETAINED)
        payload = json.loads(event["payload"])
        if not isinstance(payload, dict):
            raise ValueError(RETAINED)
        if payload.keys() == {"last_modified", "chunking_status"} and payload["chunking_status"] == "completed":
            if event["client_id"] == _EMBEDDING_STATUS_WRITER:
                raise ValueError(RETAINED)
            reprocessed_at = event["change_id"]
            continue
        if embedded and payload.keys() in (
            {"last_modified", "vector_processing"}, {"last_modified", "vector_processing", "chunking_status"},
        ) and payload["vector_processing"] == 0 and payload.get("chunking_status", "completed") == "completed":
            if event["client_id"] == _EMBEDDING_STATUS_WRITER:
                raise ValueError(RETAINED)
            vector_processing = 0
            if "chunking_status" in payload:
                reprocessed_at = event["change_id"]
            continue
        vector_processing = payload.get("vector_processing")
        if (
            vector_processing not in ((0, 1) if embedded else (0,))
            or payload.get("chunking_status") not in {"pending", "completed"} or payload.get("system_operation_id") is not None
            or (event["client_id"] == _EMBEDDING_STATUS_WRITER
                and (vector_processing != 1 or payload["chunking_status"] != "completed"))
            or payload.get("client_id") != event["client_id"]
            or any(payload.get(key) != media[key] for key in (
                "uuid", "visibility", "owner_user_id", "source_hash", "url",
            ))
        ):
            raise ValueError(RETAINED)
    if media_version != media["version"] or vector_processing != media["vector_processing"] or file_creations != 1:
        raise ValueError(RETAINED)
    return reprocessed_at


def _require_current_chunks(
    conn: sqlite3.Connection, chunks: list[dict], history: list[dict], reprocessed_at: int,
) -> None:
    """Match the current batch and its exact metadata-only revision, when present."""
    updates = {}
    for event in history:
        if event["entity"] != "UnvectorizedMediaChunks":
            continue
        uuid = event["entity_uuid"]
        if event["operation"] == "update":
            if event["change_id"] <= reprocessed_at or uuid in updates:
                raise ValueError(RETAINED)
            updates[uuid] = event
        elif event["change_id"] >= reprocessed_at:
            raise ValueError(RETAINED)

    group = []
    previous = reprocessed_at
    for event in reversed(history):
        if event["change_id"] >= reprocessed_at:
            continue
        if event["entity"] != "UnvectorizedMediaChunks" or event["change_id"] != previous - 1:
            break
        group.append(json.loads(event["payload"], object_pairs_hook=_metadata_object))
        previous = event["change_id"]
    if len(chunks) != len(group):
        raise ValueError(RETAINED)
    for chunk, payload in zip(chunks, reversed(group), strict=True):
        expected_keys = chunk.keys() - {"id", "prev_version", "merge_parent_uuid"} | {"media_uuid"}
        if payload.keys() != expected_keys or chunk["prev_version"] is not None or chunk["merge_parent_uuid"] is not None:
            raise ValueError(RETAINED)
        if update := updates.pop(chunk["uuid"], None):
            timestamp = conn.execute(
                "SELECT timestamp FROM main.sync_log WHERE change_id=?", (update["change_id"],),
            ).fetchone()["timestamp"]
            update_payload = json.loads(update["payload"], object_pairs_hook=_metadata_object)
            if update_payload["metadata"] != payload["metadata"]:
                raise ValueError(RETAINED)
            payload.update(version=2, last_modified=timestamp)
        if any(chunk[key] != value for key, value in payload.items() if key != "media_uuid"):
            raise ValueError(RETAINED)
    if updates:
        raise ValueError(RETAINED)


def _require_chunk_structure(chunks: list[dict], structure: list[dict], owner: str) -> None:
    """Check the published projection against the same structure rules as the writer."""
    if not structure:
        return
    inputs = [{**chunk, "metadata": json.loads(chunk["metadata"]) if chunk["metadata"] else None} for chunk in chunks]
    if any(chunk["metadata"] is not None and not isinstance(chunk["metadata"], dict) for chunk in inputs):
        raise ValueError(RETAINED)
    sections, paragraphs = _structure_from_chunks(inputs, "chunk_text")
    if len(structure) != len(sections) + len(paragraphs):
        raise ValueError(RETAINED)
    section_ids = {}
    for expected, actual in zip(sections, structure[:len(sections)], strict=True):
        parts = expected["parts"]
        expected.update(kind="section", parent_id=section_ids.get(parts[:-1]), id=actual["id"])
        section_ids[parts] = actual["id"]
    ranked = sorted(sections, key=lambda row: (-row["level"], -row["start_char"], row["id"]))
    parents = _parents_at_offsets(ranked, (row["start_char"] for row in paragraphs))
    for expected in paragraphs:
        expected["parent_id"] = parents.get(expected["start_char"])
    fields = ("parent_id", "kind", "level", "title", "start_char", "end_char", "order_index", "path")
    for actual, expected in zip(structure, [*sections, *paragraphs], strict=True):
        if (
            actual["client_id"] != owner or actual["version"] != 1 or actual["deleted"] != 0
            or any(actual[key] != expected.get(key) for key in fields)
        ):
            raise ValueError(RETAINED)


def _require_document_history(media: dict, documents: list[dict], history: list[dict], owner: str) -> None:
    by_uuid: dict[str, list[dict]] = {item["uuid"]: [] for item in documents}
    for row in history:
        if row["entity"] == "DocumentVersions":
            if row["entity_uuid"] not in by_uuid:
                raise ValueError(RETAINED)
            by_uuid[row["entity_uuid"]].append(row)
    for document in documents:
        events = by_uuid[document["uuid"]]
        if (
            document["deleted"] != 0 or document["client_id"] != owner
            or not events or len(events) != document["version"]
        ):
            raise ValueError(RETAINED)
        for version, event in enumerate(events, 1):
            payload = json.loads(event["payload"])
            if (
                not isinstance(payload, dict) or event["version"] != version
                or event["operation"] != ("create" if version == 1 else "update")
            ):
                raise ValueError(RETAINED)
            if version == 1:
                if payload.get("media_uuid") != media["uuid"] or any(payload.get(key) != document[key] for key in (
                    "media_id", "uuid", "version_number", "client_id", "content", "prompt", "analysis_content",
                )):
                    raise ValueError(RETAINED)
            elif payload.keys() != {"safe_metadata"}:
                raise ValueError(RETAINED)
        if payload.get("safe_metadata") != document["safe_metadata"]:
            raise ValueError(RETAINED)


def _edited_hydration_state(
    conn: sqlite3.Connection, owner: str, media_id: int, identities: tuple[str, str, str], storage_path: str,
    *, embedded: bool = False,
) -> _EditedHydrationState:
    media_uuid, version_uuid, file_uuid = identities
    media = conn.execute(
        """SELECT * FROM main.Media WHERE id=? AND uuid=? AND owner_user_id=? AND client_id IN (?,?)
           AND deleted=0 AND visibility='personal' AND org_id IS NULL AND team_id IS NULL
           AND system_operation_id IS NULL AND vector_embedding IS NULL AND vector_processing=?
           AND chunking_status IN ('pending','completed')""",
        (media_id, media_uuid, int(owner), owner, _EMBEDDING_STATUS_WRITER if embedded else owner, int(embedded)),
    ).fetchone()
    files = conn.execute("SELECT * FROM main.MediaFiles WHERE media_id=? LIMIT 2", (media_id,)).fetchall()
    if media is None or len(files) != 1 or (embedded and media["chunking_status"] != "completed"):
        raise ValueError(RETAINED)
    original = files[0]
    if (
        original["uuid"] != file_uuid or original["storage_path"] != storage_path or original["client_id"] != owner
        or original["file_type"] != "original" or original["deleted"] != 0 or original["version"] != 1
        or conn.execute(
            """SELECT 1 FROM main.Transcripts WHERE media_id=:id
               UNION ALL SELECT 1 FROM main.MediaChunks WHERE media_id=:id
               UNION ALL SELECT 1 FROM main.VisualDocuments WHERE media_id=:id LIMIT 1""",
            {"id": media_id},
        ).fetchone()
    ):
        raise ValueError(RETAINED)
    documents = [dict(row) for row in conn.execute(
        """SELECT id,media_id,uuid,version_number,version,client_id,deleted,content,prompt,analysis_content,
                  safe_metadata,created_at,prev_version,merge_parent_uuid
           FROM main.DocumentVersions WHERE media_id=? ORDER BY version_number LIMIT ?""",
        (media_id, _MAX_EDITED_HISTORY + 1),
    )]
    versions = tuple(row["uuid"] for row in documents)
    if not 1 <= len(documents) <= _MAX_EDITED_HISTORY or version_uuid not in versions:
        raise ValueError(RETAINED)
    chunks = [dict(row) for row in conn.execute(
        "SELECT * FROM main.UnvectorizedMediaChunks WHERE media_id=? ORDER BY id LIMIT ?",
        (media_id, _MAX_EDITED_HISTORY + 1),
    )]
    if len(chunks) > _MAX_EDITED_HISTORY:
        raise ValueError(RETAINED)
    history = _hydration_history(
        conn, owner=owner, media_id=media_id, identities=identities, version_uuids=versions,
        chunk_uuids=tuple(row["uuid"] for row in chunks), limit=_MAX_EDITED_HISTORY, embedded=embedded,
    )
    media, original = dict(media), dict(original)
    reprocessed_at = _require_edited_media_history(media, original, history, embedded=embedded)
    _require_document_history(media, documents, history, owner)
    structure = [dict(row) for row in conn.execute(
        "SELECT * FROM main.DocumentStructureIndex WHERE media_id=? ORDER BY id LIMIT ?",
        (media_id, _MAX_EDITED_HISTORY + 1),
    )]
    if len(structure) > _MAX_EDITED_HISTORY:
        raise ValueError(RETAINED)
    _require_current_chunks(conn, chunks, history, reprocessed_at)
    _require_chunk_structure(chunks, structure, owner)
    return _EditedHydrationState(media, original, documents, chunks, structure, history)


def _edited_hydration_origin(
    state: _EditedHydrationState, owner: str, identities: tuple[str, str, str], creation_digest: str,
) -> tuple[str, ...]:
    """Read provenance only from the unchanged, receipt-bound creation prefix."""
    last_creation = next((event["change_id"] for event in state.history if event["entity"] == "MediaFiles"), None)
    if last_creation is None:
        raise ValueError(RETAINED)
    creation = [event for event in state.history if event["change_id"] <= last_creation]
    if _creation_digest(creation, identities) != creation_digest:
        raise ValueError(RETAINED)
    original = next(row for row in creation if row["entity"] == "DocumentVersions")
    metadata = json.loads(json.loads(original["payload"])["safe_metadata"])
    if (
        not isinstance(metadata, dict) or metadata.keys() != _LIBRARY_METADATA_FIELDS.union(_CHAT_METADATA_FIELDS)
        or metadata["source"] != "openwebui" or not isinstance(metadata["hydration_job_id"], str)
        or not metadata["hydration_job_id"] or not isinstance(metadata["source_file_id"], str)
        or not metadata["source_file_id"]
        or any(metadata[key] is not None and not isinstance(metadata[key], str) for key in _CHAT_METADATA_FIELDS)
    ):
        raise ValueError(RETAINED)
    url = f"openwebui://user/{owner}/file/{quote(metadata['source_file_id'], safe='')}"
    if (
        state.media["url"] != url or metadata["sha256"] != state.media["source_hash"]
        or metadata["sha256"] != state.original["checksum"]
        or metadata["filename"] != state.original["original_filename"] or metadata["mime_type"] != state.original["mime_type"]
    ):
        raise ValueError(RETAINED)
    return tuple(_provenance_digest(key, metadata[key]) for key in _CHAT_METADATA_FIELDS if metadata[key] is not None)


def _metadata_object(pairs: list[tuple]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError(RETAINED)
    return obj


def _without_chat_provenance(value: object, provenance: set[str]) -> object:
    if isinstance(value, dict):
        return {key: _without_chat_provenance(item, provenance) for key, item in value.items()
                if key not in _CHAT_METADATA_FIELDS or not isinstance(item, str)
                or _provenance_digest(key, item) not in provenance}
    if isinstance(value, list):
        return [_without_chat_provenance(item, provenance) for item in value]
    return value


def _strip_edited_metadata(raw: str | None, provenance: set[str]) -> str | None:
    if raw is None:
        return None
    metadata = json.loads(raw, object_pairs_hook=_metadata_object)
    if not isinstance(metadata, dict):
        raise ValueError(RETAINED)
    cleaned = _without_chat_provenance(metadata, provenance)
    return execution_json(cleaned) if cleaned != metadata else raw


def _sanitize_edited_hydration(
    state: _EditedHydrationState, owner: str, provenance: tuple[str, ...],
    *, clean_chunks: bool,
) -> _EditedHydrationState:
    """Plan exact metadata rewrites while preserving independently edited values."""
    keys = set(provenance)
    chunk_uuids = {chunk["uuid"] for chunk in state.chunks} if clean_chunks else set()
    history = []
    documents = []
    for event in state.history:
        field = None
        if event["entity"] == "DocumentVersions":
            field = "safe_metadata"
        elif (
            event["entity"] == "UnvectorizedMediaChunks" and event["operation"] == "create"
            and event["entity_uuid"] in chunk_uuids
        ):
            field = "metadata"
        if field is not None:
            fields = json.loads(event["payload"], object_pairs_hook=_metadata_object)
            before = fields.get(field)
            after = _strip_edited_metadata(before, keys)
            if after != before:
                event = {**event, "payload": execution_json({**fields, field: after})}
        history.append(event)
    for document in state.documents:
        cleaned = _strip_edited_metadata(document["safe_metadata"], keys)
        if cleaned != document["safe_metadata"]:
            document = {**document, "version": document["version"] + 1, "safe_metadata": cleaned}
            history.append({
                "change_id": None, "entity": "DocumentVersions", "entity_uuid": document["uuid"],
                "operation": "update", "version": document["version"], "client_id": owner, "org_id": None,
                "team_id": None, "payload": json.dumps({"safe_metadata": cleaned}, separators=(",", ":")),
            })
        documents.append(document)
    chunks = []
    for chunk in state.chunks:
        before = chunk["metadata"]
        cleaned = _strip_edited_metadata(before, keys) if clean_chunks else before
        if cleaned is not None and cleaned != before:
            if chunk["version"] != 1 or chunk_section_path(json.loads(cleaned)) != chunk_section_path(json.loads(before)):
                raise ValueError(RETAINED)
            chunk = {**chunk, "version": 2, "metadata": cleaned}
            history.append({
                "change_id": None, "entity": "UnvectorizedMediaChunks", "entity_uuid": chunk["uuid"],
                "operation": "update", "version": 2, "client_id": owner, "org_id": None, "team_id": None,
                "payload": json.dumps({"metadata": cleaned, "media_uuid": state.media["uuid"]}, separators=(",", ":")),
            })
        chunks.append(chunk)
    if len(history) > _MAX_EDITED_HISTORY:
        raise ValueError(RETAINED)
    _require_chunk_structure(chunks, state.structure, owner)
    return _EditedHydrationState(state.media, state.original, documents, chunks, state.structure, history)


def _settle_edited_hydration_metadata(
    db: MediaDbLike, conn: sqlite3.Connection, owner: str, media_id: int, identities: tuple[str, str, str],
    storage_path: str, creation_digest: str, proof: RetainedHydrationMetadataProof, *, verify: bool,
) -> None:
    if proof.through is None:
        raise ValueError(UNQUALIFIED)
    args = conn, owner, media_id, identities, storage_path
    state = _edited_hydration_state(*args, embedded=proof.embedding is not None)
    digest = state.digest(proof.through)
    if digest == proof.history:
        return
    if verify or digest != proof.before or _edited_hydration_origin(state, owner, identities, creation_digest) != proof.provenance:
        raise ValueError(_INCOMPLETE)
    cleaned = _sanitize_edited_hydration(state, owner, proof.provenance, clean_chunks=proof.embedding is None)
    if cleaned.digest(proof.through) != proof.history:
        raise ValueError(_INCOMPLETE)

    for previous, edited in zip(state.history, cleaned.history[:len(state.history)], strict=True):
        if previous["payload"] != edited["payload"] and conn.execute(
            "UPDATE main.sync_log SET payload=? WHERE change_id=? AND payload=?",
            (edited["payload"], previous["change_id"], previous["payload"]),
        ).rowcount != 1:
            raise ValueError(_INCOMPLETE)
    now = db._get_current_utc_timestamp_str()
    for previous, edited in zip(state.documents, cleaned.documents, strict=True):
        if previous["version"] == edited["version"]:
            continue
        if conn.execute(
            """UPDATE main.DocumentVersions SET safe_metadata=?, version=?, last_modified=?
               WHERE id=? AND uuid=? AND version=?""",
            (edited["safe_metadata"], edited["version"], now, edited["id"], edited["uuid"], previous["version"]),
        ).rowcount != 1:
            raise ValueError(_INCOMPLETE)
        db._log_sync_event(conn, "DocumentVersions", edited["uuid"], "update", edited["version"],
                           {"safe_metadata": edited["safe_metadata"]}, timestamp=now)
    for previous, edited in zip(state.chunks, cleaned.chunks, strict=True):
        if previous["version"] == edited["version"]:
            continue
        if conn.execute(
            """UPDATE main.UnvectorizedMediaChunks SET metadata=?, version=?, last_modified=?
               WHERE id=? AND uuid=? AND version=?""",
            (edited["metadata"], edited["version"], now, edited["id"], edited["uuid"], previous["version"]),
        ).rowcount != 1:
            raise ValueError(_INCOMPLETE)
        db._log_sync_event(
            conn, "UnvectorizedMediaChunks", edited["uuid"], "update", edited["version"],
            {"metadata": edited["metadata"], "media_uuid": state.media["uuid"]}, timestamp=now,
        )
    if _edited_hydration_state(*args, embedded=proof.embedding is not None).digest(proof.through) != proof.history:
        raise ValueError(_INCOMPLETE)
