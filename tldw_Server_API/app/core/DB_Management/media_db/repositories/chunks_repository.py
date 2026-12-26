from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError, InputError
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import MediaDbLike, media_read_transaction
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope
from tldw_Server_API.app.core.Utils.chunk_source_text import replace_unsafe_characters

_MAX_CHUNKS = 1024
_MAX_CHUNK_BYTES = 32 * 1024
_MAX_TOTAL_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class VectorChunk:
    """Stored chunk identity, exact text and nullable character offsets."""

    id: int
    text: str
    start: int | None
    end: int | None


@dataclass(frozen=True, slots=True)
class VectorSnapshot:
    """One owner's active Media revision and complete ordered embedding input."""

    media_id: int
    media_uuid: str
    # A rename during a paid run does not make its input a different one.
    revision: int = field(compare=False)
    input_revision: str
    chunks: tuple[VectorChunk, ...]


def _is_current_split(content: str | None, chunks: Sequence[tuple[str, int | None, int | None]]) -> bool | None:
    """Compare chunks with the text between their offsets. None means that the offsets cannot tell."""
    placed = sorted((start, end, text) for text, start, end in chunks if start is not None and end is not None)
    if content is None or not placed or any(start < 0 or end - start != len(text) for start, end, text in placed):
        # Without offsets, or with text that a chunker rewrote (XML, summaries), there is nothing to compare.
        return None
    if any(content[start:end] != text for start, end, text in placed):
        # The chunker replaces some characters one for one before it splits. That is no edit.
        replaced = replace_unsafe_characters(content)
        if any(text not in (content[start:end], replaced[start:end]) for start, end, text in placed):
            return False
    covered = 0
    for start, end, _ in placed:
        if content[covered:start].strip():
            return None
        covered = max(covered, end)
    return None if content[covered:].strip() else True


def chunks_are_outdated(
    fetch: Callable[[str, tuple[Any, ...]], Sequence[Mapping[str, Any]]],
    media_id: int,
    content: str | None,
    chunks: Sequence[tuple[str, int | None, int | None]],
    split_at: Any,
) -> bool:
    """Tell whether the text changed after it was split. ``chunking_status`` cannot: embedding overwrites it.

    Every edit, synced update and rollback records its text as a document version, and
    replacing chunks renews their ``last_modified``. A version alone proves no edit, because
    drafts and analyses are saved as versions too.

    This is inference, and it misses changed text that the offsets cannot show (none stored, a
    rewritten text, or an appended part) when the version history does not show it either: a draft
    that was the newest version at the time of the split and is made current later, or a Chatbook
    export and import, which starts a new history. Closing that needs a record of the split text.
    """
    current = _is_current_split(content, chunks)
    if current is not None:
        return not current
    # Deleted versions still say which text the chunks were made from.
    versions = "FROM DocumentVersions dv JOIN Media m ON m.id = dv.media_id WHERE m.id = ? "
    before = fetch(
        "SELECT dv.version_number AS number, CASE WHEN dv.content = m.content THEN 1 ELSE 0 END AS is_current "
        f"{versions}AND dv.created_at <= ? ORDER BY dv.created_at DESC, dv.version_number LIMIT 1",
        (media_id, split_at),
    )
    if before and before[0]["is_current"]:
        return False
    return bool(
        fetch(
            f"SELECT 1 AS found {versions}AND dv.version_number > ? AND dv.content = m.content LIMIT 1",
            (media_id, before[0]["number"] if before else 0),
        )
    )


class ChunksRepository:
    """Repository for MediaChunks persistence."""

    def __init__(self, session: MediaDbLike):
        self.session = session

    @classmethod
    def from_legacy_db(cls, db: MediaDbLike) -> ChunksRepository:
        return cls(session=db)

    @contextmanager
    def _vector_read(self, media_ids: Sequence[int]) -> Iterator[tuple[Any, int]]:
        """Hold one consistent read as the owner in scope, on either backend."""
        db = self.session
        scope = get_scope()
        owner = scope.user_id if scope else None
        if (
            any(isinstance(mid, bool) or not isinstance(mid, int) or mid <= 0 for mid in media_ids)
            or not isinstance(owner, int)
            or isinstance(owner, bool)
            or owner <= 0
            or str(owner) != db.client_id
        ):
            raise InputError("Expected a positive media ID and matching owner scope.")

        if db.backend_type.name == "POSTGRESQL":
            # A shared READ COMMITTED transaction could mix pages. Establish the
            # verified RLS scope on a dedicated checkout before taking a snapshot.
            backend = db.backend  # type: ignore[attr-defined]  # Native PostgreSQL sessions expose the scoped backend.
            with backend.transaction() as conn:
                backend.apply_and_verify_scope(conn, fallback_user_id=db.client_id)
                db._execute_with_connection(conn, "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                yield conn, owner
            return
        with media_read_transaction(db) as conn:
            yield conn, owner

    def read_vector_snapshot(self, media_id: int) -> VectorSnapshot:
        """Read all live chunks together, including those already indexed."""
        with self._vector_read([media_id]) as (conn, owner):
            return self._read_vector_input(conn, media_id, owner)

    def read_vector_markers(self, media_ids: Sequence[int]) -> tuple[tuple[Any, ...], ...]:
        """Tell whether vector input may have changed, without reading any text.

        New chunk rows take a higher ID, removed ones lower the count and every update raises a row
        version, including deletions. The parent's version covers edits, trash and chunking state.
        """
        markers: list[tuple[Any, ...]] = []
        with self._vector_read(media_ids) as (conn, owner):
            for start in range(0, len(media_ids), 500):
                page = media_ids[start : start + 500]
                rows = self.session._fetchall_with_connection(
                    conn,
                    "SELECT m.id AS id, m.uuid AS uuid, m.version AS version, COUNT(c.id) AS chunks, "  # nosec B608 - placeholders only; values bound
                    "MAX(c.id) AS newest, SUM(c.version) AS versions, MAX(c.last_modified) AS changed "
                    "FROM Media m JOIN UnvectorizedMediaChunks c ON c.media_id = m.id "
                    f"WHERE m.id IN ({','.join('?' * len(page))}) AND m.deleted = 0 AND m.is_trash = 0 "
                    "AND m.system_operation_id IS NULL AND COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id) = ? "
                    "GROUP BY m.id, m.uuid, m.version ORDER BY m.id",
                    (*page, str(owner)),
                )
                names = ("id", "uuid", "version", "chunks", "newest", "versions", "changed")
                markers.extend(tuple(row[name] for name in names) for row in rows)
        return tuple(markers)

    def _read_vector_input(self, conn: Any, media_id: int, owner: int) -> VectorSnapshot:
        """Bound each projection in SQL; never materialize an oversized text in Python."""
        db = self.session
        size = "octet_length({})" if db.backend_type.name == "POSTGRESQL" else "length(CAST({} AS BLOB))"
        # Only the fixed backend byte-length expression varies; all values are bound.
        parent = db._fetchone_with_connection(
            conn,
            "SELECT uuid, version, content_hash, chunking_status, "  # nosec B608 - fixed size expression; values bound
            f"CASE WHEN {size.format('content')} <= ? THEN content END AS bounded_content "
            "FROM Media WHERE id = ? AND deleted = 0 AND is_trash = 0 "
            "AND system_operation_id IS NULL AND COALESCE(CAST(owner_user_id AS TEXT), client_id) = ?",
            (_MAX_TOTAL_BYTES, media_id, str(owner)),
        )
        if not parent or not parent["uuid"] or parent["version"] <= 0:
            raise InputError("Active owned media unavailable.")
        if parent["chunking_status"] == "pending":
            # The text changed after it was split, so the stored chunks still hold the old text.
            raise InputError("Vector snapshot requires current chunks.")
        media_uuid, revision = parent["uuid"], parent["version"]
        # Vectors hold chunk text only. Media.version also counts title and status edits.
        digest = hashlib.sha256(
            json.dumps(["media-vector-v1", owner, media_id, media_uuid, parent["content_hash"]]).encode()
        )
        query = (
            "SELECT id, uuid, chunk_index, start_char, end_char, last_modified, "  # nosec B608
            f"CASE WHEN {size.format('chunk_text')} <= ? THEN chunk_text END AS bounded_text "
            "FROM UnvectorizedMediaChunks WHERE media_id = ? AND deleted = 0 "
            "ORDER BY chunk_index, id LIMIT ? OFFSET ?"
        )
        chunks: list[VectorChunk] = []
        stored_at: list[Any] = []
        remaining = _MAX_TOTAL_BYTES
        while True:
            # Allow a sentinel row at either ceiling, but not another page of text.
            page_size = min(128, _MAX_CHUNKS + 1 - len(chunks), max(1, remaining // _MAX_CHUNK_BYTES))
            rows = db._fetchall_with_connection(
                conn,
                query,
                (min(_MAX_CHUNK_BYTES, remaining), media_id, page_size, len(chunks)),
            )
            for row in rows:
                text = row["bounded_text"]
                if text is None and len(chunks) < _MAX_CHUNKS and remaining >= _MAX_CHUNK_BYTES:
                    raise InputError("Vector snapshot exceeds the UTF-8 byte limit of one chunk.")
                if len(chunks) == _MAX_CHUNKS or text is None:
                    raise InputError("Vector snapshot exceeds chunk count or UTF-8 byte limit.")
                if not text.strip():
                    raise InputError("Vector snapshot contains an empty chunk.")
                byte_count = len(text.encode("utf-8"))
                if byte_count > min(_MAX_CHUNK_BYTES, remaining):
                    raise InputError("Vector snapshot exceeds UTF-8 byte limit.")
                remaining -= byte_count
                chunk = VectorChunk(row["id"], text, row["start_char"], row["end_char"])
                chunks.append(chunk)
                stored_at.append(row["last_modified"])
                mapping = [row["chunk_index"], chunk.id, row["uuid"], chunk.start, chunk.end, chunk.text]
                digest.update(json.dumps(mapping, ensure_ascii=False).encode("utf-8"))
            if len(rows) < page_size:
                break
        if not chunks:
            raise InputError("Vector snapshot requires stored chunks.")
        if chunks_are_outdated(
            lambda sql, params: db._fetchall_with_connection(conn, sql, params), media_id, parent["bounded_content"],
            [(chunk.text, chunk.start, chunk.end) for chunk in chunks], min(stored_at),
        ):
            raise InputError("Vector snapshot requires current chunks.")
        return VectorSnapshot(media_id, media_uuid, revision, digest.hexdigest(), tuple(chunks))

    def add(
        self,
        media_id: int,
        chunk_text: str,
        start_index: int,
        end_index: int,
        chunk_id: str,
    ) -> dict[str, Any] | None:
        if not chunk_text:
            raise InputError("Chunk text cannot be empty.")  # noqa: TRY003

        db = self.session
        logger.debug(
            "Adding chunk for media_id {}, chunk_id {} using client {}",
            media_id,
            chunk_id,
            db.client_id,
        )

        client_id = db.client_id
        current_time = db._get_current_utc_timestamp_str()
        new_uuid = db._generate_uuid()
        new_sync_version = 1

        try:
            with db.transaction() as conn:
                media_info = db._fetchone_with_connection(
                    conn,
                    "SELECT uuid FROM Media WHERE id = ? AND deleted = 0 "
                    "AND system_operation_id IS NULL",
                    (media_id,),
                )
                if not media_info:
                    raise InputError(f"Cannot add chunk: Parent Media ID {media_id} not found or deleted.")  # noqa: TRY003, TRY301
                media_uuid = media_info["uuid"]

                insert_data = {
                    "media_id": media_id,
                    "chunk_text": chunk_text,
                    "start_index": start_index,
                    "end_index": end_index,
                    "chunk_id": chunk_id,
                    "uuid": new_uuid,
                    "last_modified": current_time,
                    "version": new_sync_version,
                    "client_id": client_id,
                    "deleted": 0,
                    "media_uuid": media_uuid,
                }

                sql = """
                    INSERT INTO MediaChunks
                    (media_id, chunk_text, start_index, end_index, chunk_id, uuid, last_modified, version, client_id, deleted)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """
                if db.backend_type.name == "POSTGRESQL":
                    sql += " RETURNING id"
                params = (
                    insert_data["media_id"],
                    insert_data["chunk_text"],
                    insert_data["start_index"],
                    insert_data["end_index"],
                    insert_data["chunk_id"],
                    insert_data["uuid"],
                    insert_data["last_modified"],
                    insert_data["version"],
                    insert_data["client_id"],
                    insert_data["deleted"],
                )
                cursor_insert = db._execute_with_connection(conn, sql, params)
                if db.backend_type.name == "POSTGRESQL":
                    inserted_row = cursor_insert.fetchone()
                    chunk_pk_id = inserted_row["id"] if inserted_row else None
                else:
                    chunk_pk_id = cursor_insert.lastrowid

                if not chunk_pk_id:
                    raise DatabaseError("Failed to get last row ID for new media chunk.")  # noqa: TRY003, TRY301

                db._log_sync_event(conn, "MediaChunks", new_uuid, "create", new_sync_version, insert_data)
                logger.info(
                    "Successfully added chunk ID {} (UUID: {}) for media {}.",
                    chunk_pk_id,
                    new_uuid,
                    media_id,
                )
                return {"id": chunk_pk_id, "uuid": new_uuid}
        except sqlite3.IntegrityError as exc:
            logger.error("Integrity error adding chunk for media {}: {}", media_id, exc, exc_info=True)
            raise DatabaseError(f"Failed to add chunk due to constraint violation: {exc}") from exc  # noqa: TRY003
        except (InputError, DatabaseError) as exc:
            logger.error("Error adding chunk for media {}: {}", media_id, exc, exc_info=True)
            raise
        except Exception as exc:
            logger.error("Unexpected error adding chunk for media {}: {}", media_id, exc, exc_info=True)
            raise DatabaseError(f"An unexpected error occurred while adding media chunk: {exc}") from exc  # noqa: TRY003

    def batch_insert(self, media_id: int, chunks: list[dict[str, Any]]) -> int:
        if not chunks:
            logger.warning("batch_insert_chunks called with empty list for media {}.", media_id)
            return 0

        db = self.session
        logger.info(
            "Batch inserting {} chunks for media_id {} using client {}.",
            len(chunks),
            media_id,
            db.client_id,
        )

        client_id = db.client_id
        current_time = db._get_current_utc_timestamp_str()

        try:
            with db.transaction() as conn:
                parent_exists = db._fetchone_with_connection(
                    conn,
                    "SELECT 1 FROM Media WHERE id = ? AND deleted = 0 "
                    "AND system_operation_id IS NULL",
                    (media_id,),
                )
                if not parent_exists:
                    raise InputError(f"Cannot batch insert chunks: Parent Media ID {media_id} not found or deleted.")  # noqa: TRY003, TRY301

                base_index_row = db._fetchone_with_connection(
                    conn,
                    "SELECT COUNT(*) AS chunk_count FROM MediaChunks WHERE media_id = ?",
                    (media_id,),
                )
                base_index = int((base_index_row or {}).get("chunk_count", 0))

                params_list: list[tuple[Any, ...]] = []
                sync_log_data: list[tuple[str, int, dict[str, Any]]] = []
                running_index = 0

                for chunk_dict in chunks:
                    chunk_text = chunk_dict.get("text", chunk_dict.get("chunk_text"))
                    metadata = chunk_dict.get("metadata") or {}
                    start_index = metadata.get("start_index")
                    end_index = metadata.get("end_index")
                    if chunk_text is None or start_index is None or end_index is None:
                        logger.warning(
                            "Skipping chunk for media {} due to missing text/start/end metadata.",
                            media_id,
                        )
                        continue

                    provided_chunk_id = chunk_dict.get("chunk_id") or metadata.get("chunk_id")
                    if provided_chunk_id:
                        chunk_id = str(provided_chunk_id)
                    else:
                        running_index += 1
                        chunk_id = f"{media_id}_chunk_{base_index + running_index}"

                    new_uuid = db._generate_uuid()
                    new_sync_version = 1

                    params_list.append(
                        (
                            media_id,
                            chunk_text,
                            start_index,
                            end_index,
                            chunk_id,
                            new_uuid,
                            current_time,
                            new_sync_version,
                            client_id,
                            0,
                        )
                    )
                    sync_log_data.append(
                        (
                            new_uuid,
                            new_sync_version,
                            {
                                "media_id": media_id,
                                "chunk_text": chunk_text,
                                "start_index": start_index,
                                "end_index": end_index,
                                "chunk_id": chunk_id,
                                "uuid": new_uuid,
                                "last_modified": current_time,
                                "version": new_sync_version,
                                "client_id": client_id,
                                "deleted": 0,
                            },
                        )
                    )

                if not params_list:
                    logger.warning("No valid chunks prepared for batch insert media {}.", media_id)
                    return 0

                db._executemany_with_connection(
                    conn,
                    """
                    INSERT INTO MediaChunks
                    (media_id, chunk_text, start_index, end_index, chunk_id, uuid, last_modified, version, client_id, deleted)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    params_list,
                )
                for chunk_uuid_log, version_log, payload_log in sync_log_data:
                    db._log_sync_event(conn, "MediaChunks", chunk_uuid_log, "create", version_log, payload_log)
                inserted_count = len(params_list)
            logger.info("Successfully batch inserted {} chunks for media {}.", inserted_count, media_id)
        except sqlite3.IntegrityError as exc:
            logger.error(
                "Integrity error batch inserting chunks for media {}: {}",
                media_id,
                exc,
                exc_info=True,
            )
            raise DatabaseError(f"Failed to batch insert chunks due to constraint violation: {exc}") from exc  # noqa: TRY003
        except (InputError, DatabaseError, KeyError) as exc:
            logger.error("Error batch inserting chunks for media {}: {}", media_id, exc, exc_info=True)
            raise
        except Exception as exc:
            logger.error(
                "Unexpected error batch inserting chunks for media {}: {}",
                media_id,
                exc,
                exc_info=True,
            )
            raise DatabaseError(f"An unexpected error occurred during batch chunk insertion: {exc}") from exc  # noqa: TRY003
        else:
            return inserted_count
