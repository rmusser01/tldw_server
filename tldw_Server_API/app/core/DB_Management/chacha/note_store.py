"""Persistence operations for notes, keywords, and Notes Studio sidecars."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.backends.base import NoteIdentityUniqueConstraintError
from tldw_Server_API.app.core.DB_Management.backends.fts_translator import (
    MAX_FTS_QUERY_LENGTH,
    note_search_phrases,
    postgres_note_search_tsquery,
    sqlite_note_search_match,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    _CHACHA_NONCRITICAL_EXCEPTIONS,
    _SUPPORTED_NOTE_STUDIO_HANDWRITING_MODES,
    _SUPPORTED_NOTE_STUDIO_TEMPLATE_TYPES,
    BackendConnectionWrapper,
    BackendType,
    CharactersRAGDBError,
    ConflictError,
    InputError,
    NoteAlreadyExistsError,
    logger,
)
from tldw_Server_API.app.core.Notes.wikilinks import parse_wikilinks
from tldw_Server_API.app.core.Notes_Graph.semantic_content import (
    rebind_semantic_chunk,
    semantic_content_fingerprint,
)
from tldw_Server_API.app.core.Sync_Contracts.models import validate_notes_note_upsert_payload
from tldw_Server_API.app.core.Utils.keyword_identity import dedupe_keywords, normalize_keyword_identity
from tldw_Server_API.app.core.Utils.sync_wire.notes_moodboard_studio_contract import (
    SYNC_ENVELOPE_MAX_BYTES,
    NotesMoodboardStudioContractError,
    StudioDiagramManifestV1,
    StudioSectionsV1,
    canonical_json_bytes,
    diagram_render_hash,
    notes_studio_document_object_hash,
    parse_notes_studio_document_tombstone_v1,
    parse_notes_studio_document_v1,
    studio_result_hash,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext

# Whitelists for note list ordering; values are interpolated into ORDER BY.
_NOTE_LIST_SORT_COLUMNS = frozenset({"last_modified", "created_at", "title"})
_NOTE_LIST_SORT_DIRECTIONS = {"asc": "ASC", "desc": "DESC"}
# A search with no sort (or "relevance") orders by bm25 / ts_rank.
NOTE_SEARCH_RELEVANCE_SORT = "relevance"
# Batch size for the note-graph IN (...) queries (R2: was CharactersRAGDB._SQLITE_PARAM_LIMIT).
_SQLITE_PARAM_LIMIT = 900  # stay well under 999

# Search snippets (NL-07): private-use markers wrap each matched term. Note text
# that holds the same characters is stripped of them before it is marked
# (PostgreSQL) or after its excerpt is aligned with an unmarked copy (SQLite), so
# note text never forges a highlight.
_SNIPPET_OPEN = "\ue000"
_SNIPPET_CLOSE = "\ue001"
_SNIPPET_MARKERS = _SNIPPET_OPEN + _SNIPPET_CLOSE
_SNIPPET_ELLIPSIS = "…"
_SNIPPET_TOKENS = 24
# The longest excerpt returned, in characters (ellipses included).
NOTE_SEARCH_SNIPPET_MAX_CHARS = 240
# ts_headline parses the whole document; read at most this much of a note body.
_SNIPPET_SOURCE_MAX_CHARS = 20_000
# The search endpoint pages at most 100 notes.
_SNIPPET_MAX_NOTES = 100
_SNIPPET_MARKER_RE = re.compile(f"({_SNIPPET_OPEN}|{_SNIPPET_CLOSE})")


def note_search_substring_filter(term: str, alias: str, like: str) -> tuple[str, list[str]]:
    """Return SQL and params matching every phrase of ``term`` as a substring of a note's title or body.

    Searches use it when the index matches no note for the text (``NoteStore.note_text_indexed``):
    a half-typed word longer than its stem ('runni' for 'running', indexed as 'run'), or a
    PostgreSQL query of stopwords alone. ``like`` is ``LIKE`` (SQLite) or ``ILIKE`` (PostgreSQL).
    """
    # ponytail: substrings only when the index matches nothing at all; a companion unstemmed index if that falls short.
    clauses: list[str] = []
    params: list[str] = []
    for words in note_search_phrases(term)[0]:
        pattern = "%" + " ".join(words).replace("_", "\\_") + "%"
        clauses.append(f"({alias}.title {like} ? ESCAPE '\\' OR {alias}.content {like} ? ESCAPE '\\')")
        params += [pattern, pattern]
    return " AND ".join(clauses) or "1 = 0", params


def note_search_snippet_segments(marked: str | None) -> list[dict[str, Any]] | None:
    """Split a marked FTS excerpt into ``{"text", "match"}`` segments.

    ``marked`` wraps each matched term in the private snippet markers. Runs of
    whitespace (newlines included) collapse to one space, and the text is cut
    at ``NOTE_SEARCH_SNIPPET_MAX_CHARS`` with a trailing ellipsis. Returns None
    when nothing in the excerpt matched (a title-only hit), so callers show the
    note's first line instead.
    """
    if not marked:
        return None
    segments: list[dict[str, Any]] = []
    budget = NOTE_SEARCH_SNIPPET_MAX_CHARS
    in_match = False
    flattened = re.sub(r"\s+", " ", str(marked)).strip()
    for part in _SNIPPET_MARKER_RE.split(flattened):
        if part in (_SNIPPET_OPEN, _SNIPPET_CLOSE):
            in_match = part == _SNIPPET_OPEN
            continue
        if not part:
            continue
        if len(part) > budget:
            part = part[: max(budget - len(_SNIPPET_ELLIPSIS), 0)].rstrip() + _SNIPPET_ELLIPSIS
        budget -= len(part)
        if segments and segments[-1]["match"] == in_match:
            segments[-1]["text"] += part
        else:
            segments.append({"text": part, "match": in_match})
        if budget <= 0:
            break
    if not any(segment["match"] for segment in segments):
        return None
    return segments


def _keep_inserted_snippet_markers(marked: str | None, plain: str | None) -> str | None:
    """Return ``marked`` with the note's own marker characters removed (SQLite).

    ``marked`` is the FTS excerpt ``plain`` with the highlight markers
    inserted. Walking both, a character that ``plain`` also has at that point
    is note text (kept, unless it is a marker character); any other character
    is an inserted marker. Returns None when the two do not line up.
    """
    if marked is None or plain is None:
        return None
    kept: list[str] = []
    position = 0
    for char in marked:
        if position < len(plain) and char == plain[position]:
            position += 1
            if char not in _SNIPPET_MARKERS:
                kept.append(char)
        elif char in _SNIPPET_MARKERS:
            kept.append(char)
        else:
            return None
    return "".join(kept) if position == len(plain) else None


class NoteAdoptionRequired(ConflictError):
    """An enrolled peer tried to claim a product row without its original receipt."""


class CapturedNoteSourceChanged(ConflictError):
    """The physical parent or a committed first-successor receipt no longer matches."""


class SyncNoteSourceChanged(ConflictError):
    """A local edit displaced the expected Sync parent or its committed successor."""


class NoteStore:
    """Focused persistence seam for note CRUD operations."""

    def __init__(self, ctx: ChaChaContext) -> None:
        self._ctx = ctx

    def _deleted_value(self, deleted: bool) -> bool | int:
        """Return the backend-native value for a soft-delete flag."""
        return deleted if self._ctx.backend_type == BackendType.POSTGRESQL else int(deleted)

    @staticmethod
    def _normalized_text_hash(value: object) -> str:
        normalized = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
        return f"sha256:{hashlib.sha256(normalized.encode('utf-8')).hexdigest()}"

    @staticmethod
    def _timestamps_equal(actual: object, expected: str) -> bool:
        if str(actual) == expected:
            return True
        try:
            actual_time = datetime.fromisoformat(str(actual).replace("Z", "+00:00"))
            expected_time = datetime.fromisoformat(expected.replace("Z", "+00:00"))
        except ValueError:
            return False
        if actual_time.tzinfo is None:
            actual_time = actual_time.replace(tzinfo=timezone.utc)
        if expected_time.tzinfo is None:
            expected_time = expected_time.replace(tzinfo=timezone.utc)
        return actual_time.astimezone(timezone.utc) == expected_time.astimezone(timezone.utc)

    @staticmethod
    def _semantic_now() -> datetime:
        return datetime.now(timezone.utc)

    def _mark_note_semantic_dirty(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        *,
        dataset_id: str | None,
        note_id: str,
        title: str,
        content: str,
        content_version: int,
    ) -> None:
        if dataset_id is None:
            dataset_id = self._ctx.db.note_semantic_store.resolve_enabled_dataset_for_local_mutation(
                tx=conn
            )
        self._ctx.db.note_semantic_store.mark_note_dirty(
            tx=conn,
            dataset_id=dataset_id,
            note_id=note_id,
            content_version=content_version,
            content_fingerprint=semantic_content_fingerprint(title, content, content_version),
            now=self._semantic_now(),
        )

    def _mark_note_semantic_changed(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        *,
        dataset_id: str | None,
        note_id: str,
        title: str,
        content: str,
        content_version: int,
    ) -> None:
        """Move the semantic record to a new note version, re-embedding only changed text.

        A version-only change (a tag or folder relink, a metadata edit) leaves an indexed
        record's vectors valid, so they are re-bound to the new version (W5-4). Anything
        else (new text, or a record that is not indexed) is marked dirty, as before. The
        record has to follow every version: semantic results only admit a note whose
        version equals its record's (W5-5).
        """
        if dataset_id is None:
            dataset_id = self._ctx.db.note_semantic_store.resolve_enabled_dataset_for_local_mutation(
                tx=conn
            )
        if dataset_id is None:
            return
        if self._advance_note_semantic_version(
            conn,
            dataset_id=dataset_id,
            note_id=note_id,
            title=title,
            content=content,
            content_version=content_version,
        ):
            return
        self._mark_note_semantic_dirty(
            conn,
            dataset_id=dataset_id,
            note_id=note_id,
            title=title,
            content=content,
            content_version=content_version,
        )

    def _advance_note_semantic_version(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        *,
        dataset_id: str,
        note_id: str,
        title: str,
        content: str,
        content_version: int,
    ) -> bool:
        """Re-bind indexed records whose text is unchanged; return whether the write target's was.

        Local writes target the staging generation during a rebuild, else the active one.
        The active generation is the one searched until promotion, so during a rebuild its
        indexed record is re-bound too, under the same check and in the same transaction;
        otherwise a relink would hide the note from results until the rebuild is promoted.
        """
        generation_ids = self._ctx.db.note_semantic_store.local_mutation_generation_ids(
            dataset_id=dataset_id, tx=conn
        )
        advanced = [
            self._advance_note_semantic_generation(
                conn,
                dataset_id=dataset_id,
                generation_id=generation_id,
                note_id=note_id,
                title=title,
                content=content,
                content_version=content_version,
            )
            for generation_id in generation_ids
        ]
        return bool(advanced) and advanced[0]

    def _advance_note_semantic_generation(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        *,
        dataset_id: str,
        generation_id: str,
        note_id: str,
        title: str,
        content: str,
        content_version: int,
    ) -> bool:
        """Re-bind one generation's indexed record whose text is unchanged; return whether it did."""
        store = self._ctx.db.note_semantic_store
        manifest = store.load_indexed_note_manifest(
            dataset_id=dataset_id, note_id=note_id, tx=conn, generation_id=generation_id
        )
        if manifest is None:
            return False
        record, chunks = manifest
        if not chunks or record.content_version >= content_version:
            return False
        rebound: list[tuple[str, str]] = []
        for chunk in chunks:
            chunk_fingerprint = rebind_semantic_chunk(
                chunk,
                content_fingerprint=record.content_fingerprint,
                title=title,
                content=content,
                content_version=content_version,
            )
            if chunk_fingerprint is None:
                return False
            rebound.append((chunk.chunk_id, chunk_fingerprint))
        return store.advance_indexed_note(
            dataset_id=dataset_id,
            generation_id=record.generation_id,
            note_id=note_id,
            from_version=record.content_version,
            content_version=content_version,
            content_fingerprint=semantic_content_fingerprint(title, content, content_version),
            chunk_fingerprints=rebound,
            now=self._semantic_now(),
            tx=conn,
        ) is not None

    def _mark_note_semantic_tombstone(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        *,
        dataset_id: str | None,
        note_id: str,
        title: str,
        content: str,
        content_version: int,
        hard_delete: bool = False,
    ) -> None:
        if dataset_id is None:
            dataset_id = self._ctx.db.note_semantic_store.resolve_enabled_dataset_for_local_mutation(
                tx=conn
            )
        self._ctx.db.note_semantic_store.mark_note_tombstoned(
            tx=conn,
            dataset_id=dataset_id,
            note_id=note_id,
            content_version=content_version,
            content_fingerprint=semantic_content_fingerprint(title, content, content_version),
            hard_delete=hard_delete,
            now=self._semantic_now(),
        )

    # ------------------------------------------------------------------
    # Note creation
    # ------------------------------------------------------------------

    def add_note(
        self,
        title: str,
        content: str,
        note_id: str | None = None,
        conversation_id: str | None = None,
        message_id: str | None = None,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
        semantic_dataset_id: str | None = None,
    ) -> str | None:
        if not title or not title.strip():
            raise InputError("Note title cannot be empty.")  # noqa: TRY003
        if content is None:  # Allow empty string for content
            raise InputError("Note content cannot be None.")  # noqa: TRY003

        final_note_id = note_id or self._ctx.new_uuid()
        projection = parse_wikilinks(content, source_note_id=final_note_id)
        now = self._ctx.utc_now_iso()
        client_id_to_use = self._ctx.client_id  # Notes use the instance's client_id directly
        normalized_conversation_id = self._ctx.normalize_nullable_text(conversation_id)
        normalized_message_id = self._ctx.normalize_nullable_text(message_id)

        query = """
            INSERT INTO notes (id, title, content, last_modified, client_id, version, deleted, created_at, conversation_id, message_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            query += " ON CONFLICT (id) DO NOTHING"
            params = (
                final_note_id, title.strip(), content, now, client_id_to_use, 1, False, now,
                normalized_conversation_id, normalized_message_id
            )
        else:
            params = (
                final_note_id, title.strip(), content, now, client_id_to_use, 1, 0, now,
                normalized_conversation_id, normalized_message_id
            )

        try:
            def _execute(transaction_conn: sqlite3.Connection | BackendConnectionWrapper) -> str:
                if transaction_conn.execute(
                    "SELECT 1 FROM notes_purged_identities WHERE owner_user_id=? AND note_id=?",
                    (client_id_to_use, final_note_id),
                ).fetchone():
                    raise ConflictError("note_purged", entity="notes", entity_id=final_note_id)
                self._ctx.require_owner_row(transaction_conn, "messages", normalized_message_id, self._ctx.client_id)
                self._ctx.require_owner_row(transaction_conn, "conversations", normalized_conversation_id, self._ctx.client_id)
                try:
                    inserted = transaction_conn.execute(query, params)
                except sqlite3.IntegrityError as e:
                    msg = str(e).lower()
                    if "foreign key constraint failed" in msg:
                        raise ConflictError(
                            "Conversation or message not found.", entity="notes", entity_id=final_note_id
                        ) from e  # noqa: TRY003
                    if (
                        "unique constraint failed: notes.id" in msg
                        or "unique constraint failed: notes.client_id, notes.id" in msg
                    ):
                        raise ConflictError(
                            f"Note with ID '{final_note_id}' already exists.", entity="notes", entity_id=final_note_id
                        ) from e  # noqa: TRY003
                    raise
                except NoteIdentityUniqueConstraintError as e:
                    raise NoteAlreadyExistsError(
                        "Note already exists.", entity="notes", entity_id=final_note_id
                    ) from e
                except BackendDatabaseError as e:
                    if "foreign key" in str(e).lower():
                        raise ConflictError(
                            "Conversation or message not found.", entity="notes", entity_id=final_note_id
                        ) from e  # noqa: TRY003
                    raise
                # Only the explicitly named note identifier conflict is ignored
                # by PostgreSQL. Other unique failures (including projections)
                # must remain database errors rather than a misleading 409.
                if self._ctx.backend_type == BackendType.POSTGRESQL and inserted.rowcount == 0:
                    raise ConflictError(
                        f"Note with ID '{final_note_id}' already exists.", entity="notes", entity_id=final_note_id
                    )  # noqa: TRY003
                self._ctx.db.note_graph_projection_store.replace_projection(
                    note_id=final_note_id,
                    source_version=1,
                    projection=projection,
                    conn=transaction_conn,
                )
                # [[Title]] links elsewhere may now resolve to this note.
                self._ctx.db.note_graph_projection_store.refresh_title_referrers(
                    (title.strip(),),
                    conn=transaction_conn,
                )
                self._mark_note_semantic_dirty(
                    transaction_conn,
                    dataset_id=semantic_dataset_id,
                    note_id=final_note_id,
                    title=title.strip(),
                    content=content,
                    content_version=1,
                )
                logger.info("note_created")
                return final_note_id

            if conn is None:
                with self._ctx.transaction() as transaction_conn:
                    return _execute(transaction_conn)
            return _execute(conn)
        except sqlite3.IntegrityError as e:
            raise CharactersRAGDBError(f"Database integrity error adding note: {e}") from e  # noqa: TRY003
        except BackendDatabaseError as e:
            raise CharactersRAGDBError(f"Backend error adding note: {e}") from e  # noqa: TRY003
        except CharactersRAGDBError:
            logger.error("note_create_failed")
            raise

    def _first_link_source_marker(self, dataset_id: str, note_id: str) -> str:
        identity = json.dumps([dataset_id, self._ctx.client_id, note_id], separators=(",", ":")).encode()
        return "first-link-source-v1:" + hashlib.sha256(identity).hexdigest()

    def _locked_source_row(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        note_id: str,
    ) -> dict[str, Any] | None:
        """Read exactly the row the core Sync projection can write while holding its writer lock."""
        if note_id != note_id.strip() or not note_id:
            return None
        query = (
            "SELECT id, client_id, version, deleted, title, content, conversation_id, message_id, "
            "created_at, last_modified FROM notes WHERE id=? AND client_id=?"
        )
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        row = conn.execute(query, (note_id, self._ctx.client_id)).fetchone()
        return dict(row) if row is not None else None

    @staticmethod
    def _matches_captured_source(
        row: Mapping[str, Any], version: int, deleted: bool, payload: Mapping[str, object]
    ) -> bool:
        return (
            row["version"] == version
            and bool(row["deleted"]) == deleted
            and {key: row[key] for key in ("title", "content", "conversation_id", "message_id")} == payload
        )

    def require_restore_source(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        *,
        note_id: str,
        version: int,
        payload: Mapping[str, object],
        replay_timestamp: str | None = None,
    ) -> bool:
        """Lock the exact Trash source, or recognize this restore's committed postimage."""
        row = self._locked_source_row(conn, note_id)
        if row is not None:
            if self._matches_captured_source(row, version, True, payload):
                return True
            if (
                replay_timestamp
                and self._matches_captured_source(row, version + 1, False, payload)
                and self._timestamps_equal(row["last_modified"], replay_timestamp)
            ):
                return False
        raise CapturedNoteSourceChanged("Restore source changed", entity="notes", entity_id=note_id)

    def verify_first_link_source(
        self,
        *,
        dataset_id: str,
        note_id: str,
        version: int,
        deleted: bool,
        payload: Mapping[str, object],
        claim: bool,
    ) -> bool:
        """Bind a verified first-link source to this physical row; checkpoint and repair may only verify it."""
        marker = self._first_link_source_marker(dataset_id, note_id)
        params = (note_id, self._ctx.client_id)
        with self._ctx.transaction() as conn:
            row = self._locked_source_row(conn, note_id)
            if row is None or not self._matches_captured_source(row, version, deleted, payload):
                return False
            existing = conn.execute(
                "SELECT receipt FROM notes_sync_first_create_receipts WHERE note_id=? AND owner_user_id=?", params
            ).fetchone()
            if existing is not None:
                return bool(existing["receipt"] == marker)
            if not claim:
                return False
            conn.execute(
                "INSERT INTO notes_sync_first_create_receipts(note_id,owner_user_id,receipt) VALUES(?,?,?)",
                (*params, marker),
            )
            return True

    @staticmethod
    def _successor_receipt(successor_identity: tuple[object, ...], row: Mapping[str, object]) -> str:
        """Bind a journal identity to the exact physical Note it projected."""
        # Timestamps distinguish native rewrites with otherwise identical postimages.
        fields = dict(row)
        for key in ("created_at", "last_modified"):
            stamp = fields[key]
            if isinstance(stamp, datetime):
                fields[key] = (stamp.astimezone(timezone.utc) if stamp.tzinfo else stamp).isoformat()
        data = json.dumps([successor_identity, fields], sort_keys=True, separators=(",", ":")).encode()
        return "captured-successor-v1:" + hashlib.sha256(data).hexdigest()

    @staticmethod
    def _successor_identity_digest(successor_identity: tuple[object, ...]) -> str:
        """Bind a journal identity independently of subsequent product mutations."""
        data = json.dumps(list(successor_identity), sort_keys=True, separators=(",", ":")).encode()
        return "captured-successor-id-v1:" + hashlib.sha256(data).hexdigest()

    def _normalize_sync_payload(self, payload: Mapping[str, object]) -> dict[str, object]:
        conversation_id = payload.get("conversation_id")
        message_id = payload.get("message_id")
        return {
            "title": payload.get("title"),
            "content": payload.get("content"),
            "conversation_id": self._ctx.normalize_nullable_text(
                conversation_id if isinstance(conversation_id, str) else None
            ),
            "message_id": self._ctx.normalize_nullable_text(
                message_id if isinstance(message_id, str) else None
            ),
        }

    @contextmanager
    def guard_sync_note_successor(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        *,
        dataset_id: str,
        note_id: str,
        parent_version: int,
        active_parent_payload: Mapping[str, object] | None,
        successor_identity: tuple[object, ...],
        parent_deleted: bool = False,
        tombstone_parent_payload: Mapping[str, object] | None = None,
        allow_product_overwrite: bool = False,
        allow_satisfied_tombstone_restore: bool = False,
    ) -> Iterator[bool]:
        """Check the product base and commit one rolling receipt with the edit.

        The Sync dataset fence orders successors. The product row lock also
        protects against local writers that do not participate in that fence.
        """
        before = self._locked_source_row(conn, note_id)
        key = "sync-note-head:" + hashlib.sha256(json.dumps([dataset_id, note_id]).encode()).hexdigest()
        params = (self._ctx.client_id, key)
        prior = conn.execute(
            "SELECT request_fingerprint, response_json FROM notes_provenance_receipts WHERE owner_user_id=? AND request_key=?",
            params,
        ).fetchone()
        identity_json = json.dumps(
            {"sync_successor_id": self._successor_identity_digest(successor_identity)},
            sort_keys=True,
            separators=(",", ":"),
        )
        if prior is not None and before is not None:
            if prior["request_fingerprint"] == self._successor_receipt(successor_identity, before):
                yield False
                return
            if prior["response_json"] == identity_json and before["version"] > parent_version:
                # This Sync successor already committed to the product DB before a
                # newer local edit advanced the row; complete the checkpoint without
                # reverting the intervening edit.
                yield False
                return
        if allow_product_overwrite or allow_satisfied_tombstone_restore or before is None:
            if conn.execute(
                "SELECT 1 FROM notes_purged_identities WHERE owner_user_id=? AND note_id=?",
                (self._ctx.client_id, note_id),
            ).fetchone():
                raise SyncNoteSourceChanged("Sync Note identity was permanently purged", entity="notes")
        if allow_product_overwrite:
            pass
        elif allow_satisfied_tombstone_restore:
            if before is not None and not bool(before["deleted"]):
                raise SyncNoteSourceChanged("Sync Note parent has changed", entity="notes")
        else:
            if before is None:
                raise SyncNoteSourceChanged("Sync Note parent is missing", entity="notes")
            if active_parent_payload is not None:
                normalized = self._normalize_sync_payload(active_parent_payload)
                # A local move to Trash advances only the product version. Sync still
                # owns the live head until a purge publishes its tombstone or a peer edits it.
                if not (
                    self._matches_captured_source(before, parent_version, False, normalized)
                    or self._matches_captured_source(before, parent_version + 1, True, normalized)
                ):
                    raise SyncNoteSourceChanged("Sync Note parent has changed", entity="notes")
            elif parent_deleted:
                if before["version"] != parent_version or not bool(before["deleted"]):
                    raise SyncNoteSourceChanged("Sync Note parent has changed", entity="notes")
                if tombstone_parent_payload is not None and not self._matches_captured_source(
                    before, parent_version, True, self._normalize_sync_payload(tombstone_parent_payload)
                ):
                    raise SyncNoteSourceChanged("Sync Note parent has changed", entity="notes")
            elif before["version"] != parent_version:
                raise SyncNoteSourceChanged("Sync Note parent has changed", entity="notes")
        yield True
        after = self._locked_source_row(conn, note_id)
        if after is None:
            raise SyncNoteSourceChanged("Sync Note successor is missing", entity="notes")
        conn.execute(
            """INSERT INTO notes_provenance_receipts(owner_user_id, request_key, request_fingerprint, response_json)
               VALUES (?, ?, ?, ?) ON CONFLICT(owner_user_id, request_key) DO UPDATE SET
               request_fingerprint=excluded.request_fingerprint,
               response_json=excluded.response_json""",
            (*params, self._successor_receipt(successor_identity, after), identity_json),
        )

    @contextmanager
    def guard_captured_note_successor(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        *,
        note_id: str,
        parent_version: int,
        parent_deleted: bool,
        parent_payload: Mapping[str, object],
        first_link_dataset_id: str | None,
        successor_identity: tuple[object, ...],
    ) -> Iterator[bool]:
        """Lock the verified physical parent; commit one successor and its exact postimage together."""
        params = (note_id, self._ctx.client_id)
        marker = (
            self._first_link_source_marker(first_link_dataset_id, note_id)
            if first_link_dataset_id is not None
            else None
        )

        def changed() -> CapturedNoteSourceChanged:
            return CapturedNoteSourceChanged("Captured Note source changed", entity="notes")

        before = self._locked_source_row(conn, note_id)
        if before is None:
            raise changed()
        existing = conn.execute(
            "SELECT receipt FROM notes_sync_first_create_receipts WHERE note_id=? AND owner_user_id=?", params
        ).fetchone()
        prior = existing["receipt"] if existing is not None else None
        if prior != marker:
            if prior != self._successor_receipt(successor_identity, before):
                raise changed()
            yield False
            return
        if not self._matches_captured_source(before, parent_version, parent_deleted, parent_payload):
            raise changed()
        yield True
        after = self._locked_source_row(conn, note_id)
        if after is None:
            raise changed()
        committed = self._successor_receipt(successor_identity, after)
        if marker is None:
            conn.execute(
                "INSERT INTO notes_sync_first_create_receipts(note_id,owner_user_id,receipt) VALUES(?,?,?)",
                (*params, committed),
            )
        else:
            updated = conn.execute(
                "UPDATE notes_sync_first_create_receipts SET receipt=? WHERE note_id=? AND owner_user_id=? AND receipt=?",
                (committed, *params, marker),
            )
            if updated.rowcount != 1:
                raise changed()
            # Retain the verified original owner while the existing mutable receipt
            # becomes the hash of this first successor's exact physical postimage.
            conn.execute(
                "INSERT INTO notes_purge_first_link_roots(note_id,owner_user_id,root_receipt) VALUES(?,?,?) "
                "ON CONFLICT(note_id) DO NOTHING", (*params, marker),
            )

    def upsert_note_from_sync(
        self,
        *,
        note_id: str,
        title: str,
        content: str,
        conversation_id: str | None,
        message_id: str | None,
        sync_client_id: str,
        object_revision: int,
        object_hash: str,
        first_create_receipt: str | None = None,
        expected_product_version: int | None = None,
        projection_timestamp: str | None = None,
        create_envelope_id: str | None = None,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
        semantic_dataset_id: str | None = None,
    ) -> bool:
        """Create or update a note projection from an accepted Sync v2 envelope."""

        if create_envelope_id is not None and (not semantic_dataset_id or not object_hash or expected_product_version != 0):
            raise InputError("A create projection requires its dataset, payload hash and absent product precondition.")
        normalized_note_id = str(note_id).strip()
        exact_title = title if isinstance(title, str) else ""
        if not normalized_note_id:
            raise InputError("note_id cannot be empty.")  # noqa: TRY003
        if not exact_title.strip():
            raise InputError("Note title cannot be empty.")  # noqa: TRY003
        if content is None:
            raise InputError("Note content cannot be None.")  # noqa: TRY003
        if object_revision < 1:
            raise InputError("object_revision must be greater than zero.")  # noqa: TRY003

        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        if owner_params and sync_client_id != self._ctx.client_id:
            raise ConflictError("Sync projection owner mismatch", entity="notes", entity_id=normalized_note_id)  # noqa: TRY003
        now = projection_timestamp or self._ctx.utc_now_iso()
        projection = parse_wikilinks(content, source_note_id=normalized_note_id)
        normalized_conversation_id = self._ctx.normalize_nullable_text(conversation_id)
        normalized_message_id = self._ctx.normalize_nullable_text(message_id)
        query = """
            INSERT INTO notes (
                id, title, content, last_modified, client_id, version, deleted,
                created_at, conversation_id, message_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                content = excluded.content,
                last_modified = excluded.last_modified,
                client_id = excluded.client_id,
                version = excluded.version,
                deleted = excluded.deleted,
                conversation_id = excluded.conversation_id,
                message_id = excluded.message_id
        """
        if owner_params:
            query += " WHERE notes.client_id = ?"
        insert_if_absent_query = """
            INSERT INTO notes (
                id, title, content, last_modified, client_id, version, deleted,
                created_at, conversation_id, message_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO NOTHING
        """
        params = (
            normalized_note_id,
            exact_title,
            content,
            now,
            sync_client_id,
            object_revision,
            self._deleted_value(False),
            now,
            normalized_conversation_id,
            normalized_message_id,
        )

        try:
            def _execute(transaction_conn: sqlite3.Connection | BackendConnectionWrapper) -> bool:
                if create_envelope_id is not None and not self._ctx.db.note_provenance_store.claim_sync_note_create(
                    dataset_id=semantic_dataset_id, envelope_id=create_envelope_id,
                    note_id=normalized_note_id, payload_hash=object_hash, conn=transaction_conn,
                ):
                    return False
                self._ctx.require_owner_row(transaction_conn, "messages", normalized_message_id, self._ctx.client_id)
                self._ctx.require_owner_row(transaction_conn, "conversations", normalized_conversation_id, self._ctx.client_id)
                previous = transaction_conn.execute(
                    f"SELECT title, content, deleted, version FROM notes WHERE id = ?{owner_clause}",  # nosec B608
                    (normalized_note_id,) + owner_params,
                ).fetchone()
                if first_create_receipt is not None:
                    cursor = transaction_conn.execute(insert_if_absent_query, params)
                    if cursor.rowcount == 0:
                        witness = transaction_conn.execute(
                            """SELECT r.receipt, n.version, n.deleted, n.title, n.content,
                                      n.conversation_id, n.message_id
                               FROM notes_sync_first_create_receipts r JOIN notes n ON n.id = r.note_id
                               WHERE r.owner_user_id = ? AND r.note_id = ?""",
                            (self._ctx.client_id, normalized_note_id),
                        ).fetchone()
                        if (
                            witness is not None and witness["receipt"] == first_create_receipt
                            and witness["version"] == object_revision and not witness["deleted"]
                            and witness["title"] == exact_title and witness["content"] == content
                            and witness["conversation_id"] == normalized_conversation_id
                            and witness["message_id"] == normalized_message_id
                        ):
                            return False
                        # An insert-only API command cannot adopt another writer's Note.
                        # Peers without a matching receipt still need first-link review.
                        if create_envelope_id is not None:
                            raise NoteAlreadyExistsError(
                                "Note already exists.", entity="notes", entity_id=normalized_note_id
                            )
                        raise NoteAdoptionRequired("An existing Note requires first-link review", entity="notes")
                    transaction_conn.execute(
                        """INSERT INTO notes_sync_first_create_receipts(note_id, owner_user_id, receipt)
                           VALUES (?, ?, ?)""",
                        (normalized_note_id, self._ctx.client_id, first_create_receipt),
                    )
                elif expected_product_version is None:
                    cursor = transaction_conn.execute(query, params + owner_params)
                    if cursor.rowcount == 0:
                        raise ConflictError("Note not found for Sync projection", entity="notes", entity_id=normalized_note_id)  # noqa: TRY003
                elif expected_product_version == 0:
                    try:
                        cursor = transaction_conn.execute(insert_if_absent_query, params)
                    except NoteIdentityUniqueConstraintError as exc:
                        raise NoteAlreadyExistsError(
                            "Note already exists.", entity="notes", entity_id=normalized_note_id
                        ) from exc
                    if cursor.rowcount == 0:
                        if create_envelope_id is not None:
                            raise NoteAlreadyExistsError("Note already exists.", entity="notes", entity_id=normalized_note_id)
                        if self._matches_ingestion_postcondition(
                            transaction_conn,
                            note_id=normalized_note_id,
                            title=exact_title,
                            content=content,
                            conversation_id=normalized_conversation_id,
                            message_id=normalized_message_id,
                            sync_client_id=sync_client_id,
                            object_revision=object_revision,
                            projection_timestamp=now,
                            include_created_at=True,
                        ):
                            self._ctx.db.note_graph_projection_store.replace_projection(
                                note_id=normalized_note_id,
                                source_version=object_revision,
                                projection=projection,
                                conn=transaction_conn,
                            )
                            self._advance_studio_lifecycle(
                                transaction_conn,
                                note_id=normalized_note_id,
                                deleted=False,
                            )
                            return False
                        raise ConflictError(
                            "Note projection changed after ingestion planning",
                            entity="notes",
                            entity_id=normalized_note_id,
                        )
                else:
                    cursor = transaction_conn.execute(
                        "UPDATE notes SET title = ?, content = ?, last_modified = ?, "
                        "client_id = ?, version = ?, deleted = ?, conversation_id = ?, "
                        f"message_id = ? WHERE id = ? AND version = ? AND deleted = ?{owner_clause}",  # nosec B608
                        (
                            exact_title,
                            content,
                            now,
                            sync_client_id,
                            object_revision,
                            self._deleted_value(False),
                            normalized_conversation_id,
                            normalized_message_id,
                            normalized_note_id,
                            expected_product_version,
                            self._deleted_value(False),
                        ) + owner_params,
                    )
                    if cursor.rowcount == 0:
                        if self._matches_ingestion_postcondition(
                            transaction_conn,
                            note_id=normalized_note_id,
                            title=exact_title,
                            content=content,
                            conversation_id=normalized_conversation_id,
                            message_id=normalized_message_id,
                            sync_client_id=sync_client_id,
                            object_revision=object_revision,
                            projection_timestamp=now,
                            include_created_at=False,
                        ):
                            self._ctx.db.note_graph_projection_store.replace_projection(
                                note_id=normalized_note_id,
                                source_version=object_revision,
                                projection=projection,
                                conn=transaction_conn,
                            )
                            self._advance_studio_lifecycle(
                                transaction_conn,
                                note_id=normalized_note_id,
                                deleted=False,
                            )
                            return False
                        raise ConflictError(
                            "Note projection changed after ingestion planning",
                            entity="notes",
                            entity_id=normalized_note_id,
                        )
                self._ctx.db.note_graph_projection_store.replace_projection(
                    note_id=normalized_note_id,
                    source_version=object_revision,
                    projection=projection,
                    conn=transaction_conn,
                )
                # A synced create, rename or undelete changes which [[Title]] links resolve here.
                self._ctx.db.note_graph_projection_store.refresh_title_referrers(
                    (previous["title"] if previous is not None else None, exact_title),
                    conn=transaction_conn,
                )
                self._advance_studio_lifecycle(
                    transaction_conn,
                    note_id=normalized_note_id,
                    deleted=False,
                )
                if previous is None or bool(previous["deleted"]) or (
                    previous["title"] != exact_title or previous["content"] != content
                ):
                    self._mark_note_semantic_dirty(
                        transaction_conn,
                        dataset_id=semantic_dataset_id,
                        note_id=normalized_note_id,
                        title=exact_title,
                        content=content,
                        content_version=object_revision,
                    )
                elif previous["version"] != object_revision:
                    # Search admits only the current note version, even when its text is unchanged.
                    self._mark_note_semantic_changed(
                        transaction_conn,
                        dataset_id=semantic_dataset_id,
                        note_id=normalized_note_id,
                        title=exact_title,
                        content=content,
                        content_version=object_revision,
                    )
                if previous is not None and (
                    previous["title"] != exact_title or previous["content"] != content
                ):
                    self._ctx.db.note_graph_suggestion_store.invalidate_for_note_change(
                        note_id=normalized_note_id,
                        conn=transaction_conn,
                    )
                logger.info("notes_sync_upserted")
                return True

            if conn is None:
                with self._ctx.transaction() as transaction_conn:
                    return _execute(transaction_conn)
            return _execute(conn)
        except sqlite3.IntegrityError as e:
            msg = str(e).lower()
            if "foreign key constraint failed" in msg:
                raise ConflictError("Conversation or message not found.", entity="notes", entity_id=normalized_note_id) from e  # noqa: TRY003
            raise CharactersRAGDBError(f"Database integrity error upserting synced note: {e}") from e  # noqa: TRY003
        except BackendDatabaseError as e:
            msg = str(e).lower()
            if "foreign key" in msg:
                raise ConflictError("Conversation or message not found.", entity="notes", entity_id=normalized_note_id) from e  # noqa: TRY003
            raise CharactersRAGDBError(f"Backend error upserting synced note: {e}") from e  # noqa: TRY003
        except CharactersRAGDBError:
            logger.error("notes_sync_upsert_failed")
            raise

    def _matches_ingestion_postcondition(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        *,
        note_id: str,
        title: str,
        content: str,
        conversation_id: str | None,
        message_id: str | None,
        sync_client_id: str,
        object_revision: int,
        projection_timestamp: str,
        include_created_at: bool,
    ) -> bool:
        row = conn.execute(
            "SELECT id, title, content, last_modified, client_id, version, deleted, "
            "created_at, conversation_id, message_id FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()
        if row is None:
            return False
        matches = (
            str(row["id"]) == note_id
            and row["title"] == title
            and row["content"] == content
            and str(row["client_id"]) == sync_client_id
            and int(row["version"]) == object_revision
            and not bool(row["deleted"])
            and row["conversation_id"] == conversation_id
            and row["message_id"] == message_id
            and self._timestamps_equal(row["last_modified"], projection_timestamp)
        )
        if include_created_at:
            matches = matches and self._timestamps_equal(
                row["created_at"],
                projection_timestamp,
            )
        return matches

    def tombstone_note_from_sync(
        self,
        *,
        note_id: str,
        sync_client_id: str,
        object_revision: int,
        object_hash: str,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
        semantic_dataset_id: str | None = None,
    ) -> bool:
        """Soft-delete a note projection from an accepted Sync v2 tombstone."""

        del object_hash
        normalized_note_id = str(note_id).strip()
        if not normalized_note_id:
            raise InputError("note_id cannot be empty.")  # noqa: TRY003
        if object_revision < 1:
            raise InputError("object_revision must be greater than zero.")  # noqa: TRY003

        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        if owner_params and sync_client_id != self._ctx.client_id:
            raise ConflictError("Sync projection owner mismatch", entity="notes", entity_id=normalized_note_id)  # noqa: TRY003
        now = self._ctx.utc_now_iso()
        query = """
            UPDATE notes
               SET deleted = ?,
                   last_modified = ?,
                   version = ?,
                   client_id = ?
             WHERE id = ?
        """
        query += owner_clause
        params = (
            self._deleted_value(True),
            now,
            object_revision,
            sync_client_id,
            normalized_note_id,
        ) + owner_params

        try:
            def _execute(transaction_conn: sqlite3.Connection | BackendConnectionWrapper) -> bool:
                note = transaction_conn.execute(
                    "SELECT title, content FROM notes WHERE id = ?",
                    (normalized_note_id,),
                ).fetchone()
                cursor = transaction_conn.execute(query, params)
                if cursor.rowcount == 0:
                    raise ConflictError(  # noqa: TRY003
                        "Note not found for Sync v2 tombstone.",
                        entity="notes",
                        entity_id=normalized_note_id,
                    )
                self._tombstone_provenance(normalized_note_id, transaction_conn)
                self._invalidate_note_clipper_sidecars(normalized_note_id, conn=transaction_conn, deleted=True)
                self._ctx.db.note_graph_projection_store.mark_lifecycle(
                    note_id=normalized_note_id,
                    source_version=object_revision,
                    conn=transaction_conn,
                )
                self._advance_studio_lifecycle(
                    transaction_conn,
                    note_id=normalized_note_id,
                    deleted=True,
                )
                self._mark_note_semantic_tombstone(
                    transaction_conn,
                    dataset_id=semantic_dataset_id,
                    note_id=normalized_note_id,
                    title=str(note["title"]),
                    content=str(note["content"]),
                    content_version=object_revision,
                )
                logger.info("notes_sync_trashed")
                return True

            if conn is None:
                with self._ctx.transaction() as transaction_conn:
                    return _execute(transaction_conn)
            return _execute(conn)
        except ConflictError:
            raise
        except CharactersRAGDBError:
            logger.error("notes_sync_trash_failed")
            raise

    def tombstone_unsynced_note_from_sync(
        self,
        *,
        note_id: str,
        sync_client_id: str,
        object_revision: int,
        object_hash: str,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
    ) -> str:
        """Make a note the Sync dataset holds no state for absent, and report what that took.

        A device can tombstone a note this server never received through Sync.
        The end state it asks for is "gone", so there is nothing to conflict
        with: either no row carries the id, or the row is a copy kept outside
        Sync, which the delete now reaches too, with everything an ordinary Sync
        delete does to it (provenance, clipper sidecars, graph and Studio state).

        Only a note owned by ``sync_client_id`` is looked at. The lookup is by
        id, and on PostgreSQL one database holds every owner's notes; with no
        Sync state to tie the id to this owner, the note's owner is the only
        thing that does.

        Args:
            note_id: The note id the tombstone names.
            sync_client_id: The projection's client id: the owner whose notes are
                searched, and the id stamped on a deleted row.
            object_revision: The tombstone's revision, stored as the row version.
            object_hash: The tombstone's payload hash.
            conn: The caller's transaction, if any.

        Returns:
            ``"absent"`` when this owner has no note with the id and nothing
            changed, or ``"deleted"`` when the note is now (or already was)
            soft-deleted.
        """

        normalized_note_id = str(note_id).strip()
        if not normalized_note_id:
            raise InputError("note_id cannot be empty.")  # noqa: TRY003
        if object_revision < 1:
            raise InputError("object_revision must be greater than zero.")  # noqa: TRY003

        owner = str(sync_client_id)
        lock_suffix = " FOR UPDATE" if self._ctx.backend_type == BackendType.POSTGRESQL else ""

        def _execute(transaction_conn: sqlite3.Connection | BackendConnectionWrapper) -> str:
            row = transaction_conn.execute(
                "SELECT deleted FROM notes WHERE id = ? AND client_id = ?" + lock_suffix,  # nosec B608
                (normalized_note_id, owner),
            ).fetchone()
            if row is None:
                return "absent"
            if bool(row["deleted"]):
                return "deleted"
            self.tombstone_note_from_sync(
                note_id=normalized_note_id,
                sync_client_id=owner,
                object_revision=object_revision,
                object_hash=object_hash,
                conn=transaction_conn,
            )
            return "deleted"

        if conn is None:
            with self._ctx.transaction() as transaction_conn:
                return _execute(transaction_conn)
        return _execute(conn)

    # ------------------------------------------------------------------
    # Note retrieval
    # ------------------------------------------------------------------

    def get_source_note_projection(
        self,
        note_id: str,
        *,
        max_chars: int,
        owner_user_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return one bounded formatted active note plus one overflow sentinel."""
        if not isinstance(note_id, str) or not note_id.strip():
            raise InputError("note_id cannot be empty.")  # noqa: TRY003
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 0:
            raise InputError("max_chars must be a non-negative integer.")  # noqa: TRY003
        if owner_user_id is not None and (not isinstance(owner_user_id, str) or not owner_user_id.strip()):
            raise InputError("owner_user_id must be a non-empty string.")  # noqa: TRY003

        projected_chars = max_chars + 1
        is_postgres = self._ctx.backend_type == BackendType.POSTGRESQL
        if is_postgres and owner_user_id is None:
            raise InputError("owner_user_id is required for PostgreSQL source projections.")  # noqa: TRY003
        deleted_value = False if is_postgres else 0
        owner_clause = " AND n.client_id = ?" if is_postgres and owner_user_id else ""
        invalid_expression = (
            "FALSE"
            if is_postgres
            else "(INSTR(COALESCE(n.title, ''), CHAR(0)) > 0 "
            "OR INSTR(COALESCE(n.content, ''), CHAR(0)) > 0)"
        )
        query = f"""
            SELECT
                n.id,
                SUBSTR(
                    CASE
                        WHEN n.title IS NOT NULL AND n.title != '' THEN
                            '# ' || n.title ||
                            CASE
                                WHEN n.content IS NOT NULL AND n.content != '' THEN ? || n.content
                                ELSE ''
                            END
                        ELSE COALESCE(n.content, '')
                    END,
                    1,
                    ?
                ) AS source_text,
                {invalid_expression} AS source_invalid
            FROM notes n
            WHERE n.id = ? AND n.deleted = ?
              {owner_clause}
            LIMIT 1
        """  # nosec B608 - the interpolated clause is fixed by backend type.
        params: list[Any] = ["\n\n", projected_chars, note_id, deleted_value]
        if owner_clause and owner_user_id is not None:
            params.append(owner_user_id.strip())
        failure_type = "UnknownDatabaseError"
        try:
            cursor = self._ctx.execute_query(
                query,
                tuple(params),
                log_params=False,
                log_errors=False,
            )
            row = cursor.fetchone()
            if row is None:
                return None
            if isinstance(row, dict):
                record = dict(row)
            else:
                columns = [column[0] for column in cursor.description] if cursor.description else []
                record = {columns[index]: row[index] for index in range(len(columns))}
            invalid = record.get("source_invalid")
            if not isinstance(invalid, (bool, int)) or invalid not in (0, 1):
                raise CharactersRAGDBError("Invalid source-note validation marker.")
            record["source_invalid"] = bool(invalid)
            return record
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            failure_type = type(exc).__name__

        logger.error(
            "Database error fetching bounded source note ({})",
            failure_type,
        )
        raise CharactersRAGDBError("Source-note projection failed.")

    def _require_deletion_authority(self) -> None:
        from tldw_Server_API.app.core.DB_Management.notes_deletion_home import require_existing_product_owner

        require_existing_product_owner(self._ctx.db)

    def get_note_by_id(
        self,
        note_id: str,
        include_deleted: bool = False,
        include_studio_summary: bool = False,
    ) -> dict[str, Any] | None:
        self._require_deletion_authority()
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id, "")
        query = f"SELECT * FROM notes WHERE id = ?{owner_clause}"  # nosec B608
        params: list[Any] = [note_id, *owner_params]
        if not include_deleted:
            query += " AND deleted = ?"
            params.append(False if self._ctx.backend_type == BackendType.POSTGRESQL else 0)
        cursor = self._ctx.execute_query(query, tuple(params), read_only=True)
        row = cursor.fetchone()
        note = dict(row) if row else None
        if note and include_studio_summary:
            studio_document = self._ctx.db.get_note_studio_document(note_id)
            if studio_document:
                note["studio"] = self._build_note_studio_summary(studio_document)
        return note

    def get_notes_by_ids(
        self,
        note_ids: list[str],
        include_deleted: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch many notes in one batched query, preserving request order.

        Mirrors ``get_note_by_id`` row shape and owner/deleted filtering.
        Missing IDs are skipped. An empty id list returns ``[]`` without
        querying.
        """
        if not note_ids:
            return []
        notes_by_id: dict[str, dict[str, Any]] = {}
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id, "")
        deleted_value = False if self._ctx.backend_type == BackendType.POSTGRESQL else 0
        for chunk_start in range(0, len(note_ids), 500):
            chunk = [str(nid) for nid in note_ids[chunk_start:chunk_start + 500]]
            placeholders = ",".join("?" * len(chunk))
            query = f"SELECT * FROM notes WHERE id IN ({placeholders}){owner_clause}"  # nosec B608 - placeholders only; values bound
            params: list[Any] = [*chunk, *owner_params]
            if not include_deleted:
                query += " AND deleted = ?"
                params.append(deleted_value)
            cursor = self._ctx.execute_query(query, tuple(params), read_only=True)
            for row in cursor.fetchall():
                note = dict(row)
                notes_by_id[str(note.get("id"))] = note
        return [notes_by_id[str(nid)] for nid in note_ids if str(nid) in notes_by_id]

    @staticmethod
    def _serialize_note_studio_json_field(value: dict[str, Any] | None, field_name: str, *, required: bool) -> str | None:
        if value is None:
            if required:
                raise InputError(f"{field_name} cannot be None.")  # noqa: TRY003
            return None
        if not isinstance(value, dict):
            raise InputError(f"{field_name} must be a JSON object.")  # noqa: TRY003
        try:
            return json.dumps(value)
        except TypeError as exc:
            raise InputError(f"{field_name} must be JSON serializable.") from exc  # noqa: TRY003

    @staticmethod
    def _build_note_studio_summary(document: dict[str, Any]) -> dict[str, Any]:
        return {
            "note_id": document["note_id"],
            "template_type": document["template_type"],
            "handwriting_mode": document["handwriting_mode"],
            "source_note_id": document.get("source_note_id"),
            "excerpt_hash": document.get("excerpt_hash"),
            "companion_content_hash": document.get("companion_content_hash"),
            "render_version": document.get("render_version", 1),
        }

    def _fetch_note_studio_document_row(
        self,
        note_id: str,
        *,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
        for_update: bool = False,
    ) -> dict[str, Any] | None:
        params: tuple[Any, ...] = (note_id,)
        query = "SELECT * FROM note_studio_documents WHERE note_id = ?"
        if self._ctx.db.supports_notes_moodboard_studio_v61():
            owner = str(self._ctx.client_id)
            dataset = self._ctx.db.resolve_studio_compatibility_dataset_id(
                owner_user_id=owner,
                conn=conn,
            )
            query += " AND owner_user_id=? AND dataset_id=?"
            params = (note_id, owner, dataset)
        if for_update and self._ctx.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        if conn is None:
            cursor = self._ctx.execute_query(query, params)
        else:
            cursor = conn.execute(query, params)
        row = cursor.fetchone()
        return self._ctx.deserialize_row_fields(
            row,
            ["payload_json", "diagram_manifest_json", "accepted_provenance_json"],
        ) if row else None

    def get_note_studio_document(self, note_id: str) -> dict[str, Any] | None:
        return self._fetch_note_studio_document_row(note_id)

    def lock_note_studio_document(
        self,
        note_id: str,
        *,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        expected_note_version: int | None,
        expected_content_hash: str | None,
    ) -> dict[str, Any]:
        """Lock the companion, then its sidecar, for publication against a live note."""
        query = "SELECT content, version, deleted FROM notes WHERE id=?"
        owner_params: tuple[str, ...]
        if self._ctx.db.supports_notes_moodboard_studio_v61():
            owner_clause, owner_params = " AND client_id=?", (str(self._ctx.client_id),)
        else:
            owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        query += owner_clause
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        note = conn.execute(query, (note_id, *owner_params)).fetchone()
        if (
            note is None
            or note["deleted"]
            or (expected_note_version is not None and int(note["version"]) != expected_note_version)
            or (
                expected_content_hash is not None
                and self._normalized_text_hash(note["content"]) != expected_content_hash
            )
        ):
            raise ConflictError("Studio companion changed concurrently.", entity="notes", entity_id=note_id)
        document = self._fetch_note_studio_document_row(note_id, conn=conn, for_update=True)
        if document is None or document.get("deleted"):
            raise ConflictError("Studio document is no longer live.", entity="note_studio_documents", entity_id=note_id)
        if document.get("source_diagnostic_code") is not None:
            raise ConflictError(
                "Studio legacy data needs repair before generation.",
                entity="note_studio_documents",
                entity_id=note_id,
            )
        return document

    @staticmethod
    def _notes_note_head(note: dict[str, Any]) -> tuple[int, str]:
        """Return the canonical revision and payload hash for a note row.

        Args:
            note: Deserialized authoritative note row.

        Returns:
            A ``(revision, sha256 payload hash)`` tuple for Studio lineage.
        """
        payload = validate_notes_note_upsert_payload(
            {
                "title": note.get("title"),
                "content": note.get("content"),
                "conversation_id": note.get("conversation_id"),
                "message_id": note.get("message_id"),
            }
        )
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8")
        payload_hash = f"sha256:{hashlib.sha256(encoded).hexdigest()}"
        return max(1, int(note.get("version") or 1)), payload_hash

    @staticmethod
    def _normalize_studio_compatibility_payload(
        payload_json: dict[str, Any],
        *,
        note: dict[str, Any] | None,
        source_note_id: str | None,
        template_type: str,
        handwriting_mode: str,
        render_version: int,
    ) -> dict[str, Any]:
        """Remove verified legacy aliases from a Studio payload.

        Args:
            payload_json: Submitted Studio payload.
            note: Optional authoritative companion note.
            source_note_id: Authoritative source-note reference.
            template_type: Authoritative template selection.
            handwriting_mode: Authoritative handwriting selection.
            render_version: Authoritative renderer version.

        Returns:
            A copy containing only canonical Studio payload fields.

        Raises:
            InputError: If a legacy alias is malformed or conflicts with the
                authoritative outer document state.
        """
        payload = dict(payload_json)
        meta = payload.pop("meta", None)
        if meta is not None:
            if not isinstance(meta, dict) or set(meta) - {"title", "source_note_id"}:
                raise InputError("Studio payload meta is not a supported compatibility alias.")  # noqa: TRY003
            expected_meta = {
                "source_note_id": source_note_id,
            }
            if "source_note_id" in meta and meta["source_note_id"] != expected_meta[
                "source_note_id"
            ]:
                raise InputError("Studio payload meta conflicts with authoritative outer state.")  # noqa: TRY003
            if "title" in meta and (
                not isinstance(meta["title"], str)
                or (
                    note is not None
                    and meta["title"] != str(note.get("title") or "")
                )
            ):
                raise InputError("Studio payload meta conflicts with authoritative outer state.")  # noqa: TRY003
        layout = payload.pop("layout", None)
        if layout is not None:
            if not isinstance(layout, dict) or set(layout) - {
                "template_type",
                "handwriting_mode",
                "render_version",
            }:
                raise InputError("Studio payload layout is not a supported compatibility alias.")  # noqa: TRY003
            expected_layout = {
                "template_type": template_type,
                "handwriting_mode": handwriting_mode,
                "render_version": render_version,
            }
            if any(layout[key] != expected_layout[key] for key in layout):
                raise InputError("Studio payload layout conflicts with authoritative outer state.")  # noqa: TRY003
        return payload

    @staticmethod
    def _normalize_studio_manifest(
        manifest_value: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Canonicalize a diagram manifest and rebuild its derived render hash.

        Args:
            manifest_value: Submitted diagram manifest, or ``None``.

        Returns:
            A canonical manifest copy without cache or legacy alias fields, or
            ``None`` when no manifest was supplied.

        Raises:
            InputError: If a legacy alias conflicts with its canonical field.
        """
        if manifest_value is None:
            return None
        manifest = dict(manifest_value)
        manifest.pop("cached_svg", None)
        if "canonical_source" in manifest:
            if manifest["canonical_source"] != manifest.get("source_graph"):
                raise InputError("Studio diagram canonical_source alias conflicts with source_graph.")  # noqa: TRY003
            manifest.pop("canonical_source")
        if "generation_status" in manifest:
            if manifest["generation_status"] != manifest.get("status"):
                raise InputError("Studio diagram generation_status alias conflicts with status.")  # noqa: TRY003
            manifest.pop("generation_status")
        if {
            "diagram_type",
            "source_graph",
            "diagram",
        }.issubset(manifest):
            parts: list[str] = []
            for source in manifest.get("source_graph") or []:
                if not isinstance(source, dict):
                    continue
                title = str(source.get("title") or "").strip()
                content = str(source.get("content") or "").strip()
                if title:
                    parts.append(title)
                if content:
                    parts.append(content)
            context = "\n".join(parts) or "Notes Studio diagram"
            manifest["render_hash"] = diagram_render_hash(
                diagram_type=str(manifest["diagram_type"]),
                context=context,
                diagram=str(manifest["diagram"]),
            )
        return manifest

    @staticmethod
    def _studio_document_mapping(document: dict[str, Any]) -> dict[str, Any]:
        """Map a stored Studio row to the canonical contract payload."""
        return {
            "note_id": document["note_id"],
            "source_note_id": document.get("source_note_id"),
            "payload_json": document["payload_json"],
            "template_type": document["template_type"],
            "handwriting_mode": document["handwriting_mode"],
            "excerpt_snapshot": document.get("excerpt_snapshot"),
            "excerpt_hash": document.get("excerpt_hash"),
            "diagram_manifest_json": document.get("diagram_manifest_json"),
            "companion_content_hash": document["companion_content_hash"],
            "render_version": document["render_version"],
            "note_revision": document["note_revision"],
            "note_hash": document["note_hash"],
            "accepted_provenance": document["accepted_provenance_json"],
        }

    @staticmethod
    def _studio_retry_fingerprint(document: dict[str, Any]) -> str:
        """Hash submitted accepted semantics without derived binding or acceptance facts."""
        provenance = document.get("accepted_provenance_json")
        if not isinstance(provenance, dict):
            provenance = document.get("accepted_provenance")
        if not isinstance(provenance, dict):
            provenance = {}
        semantic = {
            key: document.get(key)
            for key in (
                "note_id",
                "source_note_id",
                "payload_json",
                "template_type",
                "handwriting_mode",
                "excerpt_snapshot",
                "excerpt_hash",
                "diagram_manifest_json",
                "render_version",
            )
        }
        semantic["accepted_provenance"] = {
            key: provenance.get(key)
            for key in (
                "kind",
                "attestation",
                "provider",
                "model",
            )
        }
        return hashlib.sha256(canonical_json_bytes(semantic)).hexdigest()

    def _normalized_studio_retry_input(
        self,
        *,
        note_id: str,
        payload_json: dict[str, Any],
        template_type: str,
        handwriting_mode: str,
        source_note_id: str | None,
        excerpt_snapshot: str | None,
        diagram_manifest_json: dict[str, Any] | None,
        companion_content_hash: str | None,
        render_version: int,
        provenance_kind: str,
        provenance_provider: str | None,
        provenance_model: str | None,
    ) -> dict[str, Any]:
        """Normalize retry input without consulting mutable Notes heads."""

        normalized_source_id = (
            None if source_note_id is None else str(source_note_id).strip()
        )
        normalized_excerpt = (
            None
            if excerpt_snapshot is None
            else str(excerpt_snapshot).replace("\r\n", "\n").replace("\r", "\n")
        )
        if normalized_source_id is None and normalized_excerpt is not None:
            raise InputError("Studio excerpt requires a source note.")  # noqa: TRY003
        normalized_payload = self._normalize_studio_compatibility_payload(
            payload_json,
            note=None,
            source_note_id=normalized_source_id,
            template_type=template_type,
            handwriting_mode=handwriting_mode,
            render_version=render_version,
        )
        normalized_manifest = self._normalize_studio_manifest(diagram_manifest_json)
        try:
            parsed_sections = StudioSectionsV1.model_validate(
                normalized_payload, strict=True
            ).model_dump(mode="json")
            parsed_manifest = (
                None
                if normalized_manifest is None
                else StudioDiagramManifestV1.model_validate(
                    normalized_manifest, strict=True
                ).model_dump(mode="json")
            )
        except ValueError as exc:
            raise InputError("Studio retry input is not canonical v1 state.") from exc  # noqa: TRY003
        return {
            "note_id": note_id,
            "source_note_id": normalized_source_id,
            "payload_json": parsed_sections,
            "template_type": template_type,
            "handwriting_mode": handwriting_mode,
            "excerpt_snapshot": normalized_excerpt,
            "excerpt_hash": (
                None
                if normalized_excerpt is None
                else self._normalized_text_hash(normalized_excerpt)
            ),
            "diagram_manifest_json": parsed_manifest,
            "companion_content_hash": (
                None
                if companion_content_hash is None
                else str(companion_content_hash).strip()
            ),
            "render_version": render_version,
            "accepted_provenance": {
                "kind": provenance_kind,
                "attestation": "server",
                "provider": provenance_provider,
                "model": provenance_model,
            },
        }

    def _prove_stored_studio_retry_state(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        document: dict[str, Any],
    ) -> None:
        """Fail closed unless an existing retry target is complete canonical state."""

        note_id = str(document.get("note_id") or "")

        def _reject() -> None:
            raise ConflictError(
                f"Note Studio stored state for note ID '{note_id}' is not canonical.",
                entity="note_studio_documents",
                entity_id=note_id,
            )

        if (
            document.get("source_diagnostic_code") is not None
            or document.get("source_diagnostic_hash") is not None
        ):
            _reject()
        try:
            parsed = parse_notes_studio_document_tombstone_v1(
                self._studio_document_mapping(document)
            )
            revision = int(document["canonical_revision"])
            version = int(document["version"])
            deleted = bool(document["deleted"])
            if revision < 1 or version != revision:
                _reject()
            expected_hash = notes_studio_document_object_hash(
                parsed,
                revision=revision,
                deleted=deleted,
            )
            if document.get("canonical_hash") != expected_hash:
                _reject()
            parsed_payload = parsed.model_dump(mode="json")
            result_state = dict(parsed_payload)
            provenance = result_state.pop("accepted_provenance")
            if provenance["result_hash"] != studio_result_hash(result_state):
                _reject()
            if self._studio_envelope_size(
                parsed_payload,
                revision=revision,
                deleted=deleted,
                object_hash=expected_hash,
            ) > SYNC_ENVELOPE_MAX_BYTES:
                _reject()

            owner = str(self._ctx.client_id)
            parent_row = conn.execute(
                "SELECT * FROM notes WHERE id=? AND client_id=?",
                (note_id, owner),
            ).fetchone()
            if parent_row is None or bool(parent_row["deleted"]) != deleted:
                _reject()
            parent = dict(parent_row)
            parent_revision, parent_hash = self._notes_note_head(parent)
            if parsed.note_revision > parent_revision:
                _reject()
            if parsed.note_revision == parent_revision and (
                parsed.note_hash != parent_hash
                or parsed.companion_content_hash
                != self._normalized_text_hash(parent.get("content"))
            ):
                _reject()

            if parsed.source_note_id is not None:
                source_row = conn.execute(
                    "SELECT * FROM notes WHERE id=? AND client_id=?",
                    (parsed.source_note_id, owner),
                ).fetchone()
                if source_row is None:
                    _reject()
                source = dict(source_row)
                source_revision, source_hash = self._notes_note_head(source)
                accepted_source_revision = parsed.accepted_provenance.source_revision
                if (
                    accepted_source_revision is None
                    or accepted_source_revision > source_revision
                ):
                    _reject()
                if accepted_source_revision == source_revision:
                    if parsed.accepted_provenance.source_hash != source_hash:
                        _reject()
                    if parsed.excerpt_snapshot is not None:
                        source_content = str(source.get("content") or "").replace(
                            "\r\n", "\n"
                        ).replace("\r", "\n")
                        if parsed.excerpt_snapshot not in source_content:
                            _reject()
        except ConflictError:
            raise
        except (KeyError, TypeError, ValueError, NotesMoodboardStudioContractError):
            _reject()

    @staticmethod
    def _studio_envelope_size(
        payload: dict[str, Any],
        *,
        revision: int,
        deleted: bool,
        object_hash: str,
    ) -> int:
        """Return the serialized canonical Sync envelope size in bytes.

        Args:
            payload: Canonical Studio document payload.
            revision: Canonical object revision.
            deleted: Whether the envelope represents a tombstone.
            object_hash: Canonical object payload hash.

        Returns:
            UTF-8 byte length of the canonical Sync envelope.
        """
        operation = "tombstone" if deleted else "upsert"
        return len(
            canonical_json_bytes(
                {
                    "domain": "notes.studio_document",
                    "schema_version": 1,
                    "operation": operation,
                    "object_id": payload["note_id"],
                    "parent_id": payload["note_id"],
                    "object_revision": revision,
                    "payload_hash": object_hash,
                    "payload": payload,
                }
            )
        )

    def _advance_studio_lifecycle(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        *,
        note_id: str,
        deleted: bool,
    ) -> None:
        """Advance only Studio lifecycle lineage while retaining accepted content state."""
        if not self._ctx.db.supports_notes_moodboard_studio_v61():
            return
        document = self._fetch_note_studio_document_row(note_id, conn=conn)
        if document is None or bool(document["deleted"]) == deleted:
            return
        revision = int(document["canonical_revision"]) + 1
        version = int(document["version"]) + 1
        mapping = self._studio_document_mapping(document)
        try:
            parsed = parse_notes_studio_document_tombstone_v1(mapping)
            canonical_hash = notes_studio_document_object_hash(
                parsed,
                revision=revision,
                deleted=deleted,
            )
            if self._studio_envelope_size(
                parsed.model_dump(mode="json"),
                revision=revision,
                deleted=deleted,
                object_hash=canonical_hash,
            ) > SYNC_ENVELOPE_MAX_BYTES:
                raise InputError(
                    f"Studio canonical Sync envelope exceeds {SYNC_ENVELOPE_MAX_BYTES} bytes."
                )  # noqa: TRY003
        except NotesMoodboardStudioContractError as exc:
            if document.get("source_diagnostic_code") is None:
                raise ConflictError(
                    "Studio lifecycle state is not canonical.",
                    entity="note_studio_documents",
                    entity_id=note_id,
                ) from exc  # noqa: TRY003
            canonical_hash = self._ctx.note_task_v60_hash(
                {
                    "domain": "notes.studio_document.blocked",
                    "note_id": note_id,
                    "revision": revision,
                    "deleted": deleted,
                    "diagnostic": document.get("source_diagnostic_hash"),
                }
            )
        now = self._ctx.utc_now_iso()
        owner = str(self._ctx.client_id)
        dataset = str(document["dataset_id"])
        cursor = conn.execute(
            "UPDATE note_studio_documents SET deleted=?,version=?,canonical_revision=?,"
            "canonical_hash=?,last_modified=? WHERE owner_user_id=? AND dataset_id=? "
            "AND note_id=? AND version=?",
            (
                self._deleted_value(deleted),
                version,
                revision,
                canonical_hash,
                now,
                owner,
                dataset,
                note_id,
                document["version"],
            ),
        )
        if cursor.rowcount != 1:
            raise ConflictError(
                "Studio lifecycle changed concurrently.",
                entity="note_studio_documents",
                entity_id=note_id,
            )  # noqa: TRY003

    def _write_note_studio_document(
        self,
        *,
        note_id: str,
        payload_json: dict[str, Any],
        template_type: str,
        handwriting_mode: str,
        source_note_id: str | None,
        excerpt_snapshot: str | None,
        excerpt_hash: str | None,
        diagram_manifest_json: dict[str, Any] | None,
        companion_content_hash: str | None,
        render_version: int,
        provenance_kind: str = "manual",
        provenance_provider: str | None = None,
        provenance_model: str | None = None,
        conn: sqlite3.Connection | BackendConnectionWrapper | None,
        upsert: bool,
        ensure: bool = False,
    ) -> dict[str, Any]:
        normalized_note_id = str(note_id).strip()
        if not normalized_note_id:
            raise InputError("note_id cannot be empty.")  # noqa: TRY003
        if template_type not in _SUPPORTED_NOTE_STUDIO_TEMPLATE_TYPES:
            raise InputError(
                f"template_type must be one of {sorted(_SUPPORTED_NOTE_STUDIO_TEMPLATE_TYPES)}."
            )  # noqa: TRY003
        if handwriting_mode not in _SUPPORTED_NOTE_STUDIO_HANDWRITING_MODES:
            raise InputError(
                f"handwriting_mode must be one of {sorted(_SUPPORTED_NOTE_STUDIO_HANDWRITING_MODES)}."
            )  # noqa: TRY003
        if not isinstance(render_version, int) or render_version != 1:
            raise InputError("render_version must be exactly 1.")  # noqa: TRY003

        payload_json_str = self._serialize_note_studio_json_field(payload_json, "payload_json", required=True)
        diagram_manifest_json_str = self._serialize_note_studio_json_field(
            diagram_manifest_json,
            "diagram_manifest_json",
            required=False,
        )
        now = self._ctx.utc_now_iso()

        if not self._ctx.db.supports_notes_moodboard_studio_v61() and upsert:
            query = (
                "INSERT INTO note_studio_documents ("
                "note_id, payload_json, template_type, handwriting_mode, source_note_id, "
                "excerpt_snapshot, excerpt_hash, diagram_manifest_json, companion_content_hash, "
                "render_version, created_at, last_modified"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(note_id) DO UPDATE SET "
                "payload_json = excluded.payload_json, "
                "template_type = excluded.template_type, "
                "handwriting_mode = excluded.handwriting_mode, "
                "source_note_id = excluded.source_note_id, "
                "excerpt_snapshot = excluded.excerpt_snapshot, "
                "excerpt_hash = excluded.excerpt_hash, "
                "diagram_manifest_json = excluded.diagram_manifest_json, "
                "companion_content_hash = excluded.companion_content_hash, "
                "render_version = excluded.render_version, "
                "last_modified = excluded.last_modified"
            )
        elif not self._ctx.db.supports_notes_moodboard_studio_v61():
            query = (
                "INSERT INTO note_studio_documents ("
                "note_id, payload_json, template_type, handwriting_mode, source_note_id, "
                "excerpt_snapshot, excerpt_hash, diagram_manifest_json, companion_content_hash, "
                "render_version, created_at, last_modified"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            )

        if not self._ctx.db.supports_notes_moodboard_studio_v61():
            params = (
                normalized_note_id,
                payload_json_str,
                template_type,
                handwriting_mode,
                source_note_id,
                excerpt_snapshot,
                excerpt_hash,
                diagram_manifest_json_str,
                companion_content_hash,
                render_version,
                now,
                now,
            )
        else:
            owner = str(self._ctx.client_id)
            input_retry_fingerprint = (
                self._studio_retry_fingerprint(
                    self._normalized_studio_retry_input(
                        note_id=normalized_note_id,
                        payload_json=payload_json,
                        template_type=template_type,
                        handwriting_mode=handwriting_mode,
                        source_note_id=source_note_id,
                        excerpt_snapshot=excerpt_snapshot,
                        diagram_manifest_json=diagram_manifest_json,
                        companion_content_hash=companion_content_hash,
                        render_version=render_version,
                        provenance_kind=provenance_kind,
                        provenance_provider=provenance_provider,
                        provenance_model=provenance_model,
                    )
                )
                if ensure
                else None
            )

            def _scoped_values(inner_conn: sqlite3.Connection | BackendConnectionWrapper) -> tuple[Any, ...]:
                dataset = self._ctx.db.resolve_studio_compatibility_dataset_id(
                    owner_user_id=owner,
                    conn=inner_conn,
                )
                note_row = inner_conn.execute(
                    "SELECT * FROM notes WHERE id=? AND client_id=?",
                    (normalized_note_id, owner),
                ).fetchone()
                if note_row is None:
                    raise ConflictError(
                        "Note not found.", entity="notes", entity_id=normalized_note_id
                    )  # noqa: TRY003
                note = dict(note_row)
                previous = inner_conn.execute(
                    "SELECT * FROM note_studio_documents "
                    "WHERE owner_user_id=? AND dataset_id=? AND note_id=?",
                    (owner, dataset, normalized_note_id),
                ).fetchone()
                if bool(note.get("deleted")):
                    raise ConflictError(
                        "Studio parent note not found or not live.",
                        entity="notes",
                        entity_id=normalized_note_id,
                    )
                note_revision, note_hash = self._notes_note_head(note)
                normalized_source_id = (
                    None if source_note_id is None else str(source_note_id).strip()
                )
                source_revision = source_hash = None
                normalized_excerpt = (
                    None
                    if excerpt_snapshot is None
                    else str(excerpt_snapshot).replace("\r\n", "\n").replace("\r", "\n")
                )
                if normalized_source_id is not None:
                    source_row = inner_conn.execute(
                        "SELECT * FROM notes WHERE id=? AND client_id=?",
                        (normalized_source_id, owner),
                    ).fetchone()
                    if source_row is None or bool(source_row["deleted"]):
                        raise ConflictError(
                            "Source note not found or not live.",
                            entity="notes",
                            entity_id=normalized_source_id,
                        )  # noqa: TRY003
                    source = dict(source_row)
                    source_revision, source_hash = self._notes_note_head(source)
                    if normalized_excerpt is not None:
                        normalized_source_content = str(source.get("content") or "").replace(
                            "\r\n", "\n"
                        ).replace("\r", "\n")
                        if normalized_excerpt not in normalized_source_content:
                            raise InputError(
                                "Studio excerpt must be present in the live source note."
                            )  # noqa: TRY003
                elif normalized_excerpt is not None:
                    raise InputError("Studio excerpt requires a source note.")  # noqa: TRY003

                normalized_payload = self._normalize_studio_compatibility_payload(
                    payload_json,
                    note=note,
                    source_note_id=normalized_source_id,
                    template_type=template_type,
                    handwriting_mode=handwriting_mode,
                    render_version=render_version,
                )
                normalized_manifest = self._normalize_studio_manifest(diagram_manifest_json)
                normalized_excerpt_hash = (
                    None
                    if normalized_excerpt is None
                    else self._normalized_text_hash(normalized_excerpt)
                )
                normalized_companion_hash = self._normalized_text_hash(note.get("content"))
                candidate: dict[str, Any] = {
                    "note_id": normalized_note_id,
                    "source_note_id": normalized_source_id,
                    "payload_json": normalized_payload,
                    "template_type": template_type,
                    "handwriting_mode": handwriting_mode,
                    "excerpt_snapshot": normalized_excerpt,
                    "excerpt_hash": normalized_excerpt_hash,
                    "diagram_manifest_json": normalized_manifest,
                    "companion_content_hash": normalized_companion_hash,
                    "render_version": render_version,
                    "note_revision": note_revision,
                    "note_hash": note_hash,
                }
                result_hash = studio_result_hash(candidate)
                candidate["accepted_provenance"] = {
                    "kind": provenance_kind,
                    "attestation": "server",
                    "provider": provenance_provider,
                    "model": provenance_model,
                    "accepted_at": now,
                    "source_revision": source_revision,
                    "source_hash": source_hash,
                    "result_hash": result_hash,
                }
                try:
                    parsed = parse_notes_studio_document_v1(
                        candidate,
                        bound_attestation="server",
                        bound_accepted_at=now,
                    )
                except NotesMoodboardStudioContractError as exc:
                    raise InputError("Studio document is not canonical v1 state.") from exc  # noqa: TRY003
                version = 1 if previous is None else int(previous["version"]) + 1
                revision = 1 if previous is None else int(previous["canonical_revision"]) + 1
                deleted = bool(note.get("deleted"))
                canonical_hash = notes_studio_document_object_hash(
                    parsed,
                    revision=revision,
                    deleted=deleted,
                )
                parsed_payload = parsed.model_dump(mode="json")
                if self._studio_envelope_size(
                    parsed_payload,
                    revision=revision,
                    deleted=deleted,
                    object_hash=canonical_hash,
                ) > SYNC_ENVELOPE_MAX_BYTES:
                    raise InputError(
                        f"Studio canonical Sync envelope exceeds {SYNC_ENVELOPE_MAX_BYTES} bytes."
                    )  # noqa: TRY003
                return (
                    owner, dataset, normalized_note_id,
                    self._ctx.canonical_json_text_v61(parsed_payload["payload_json"]),
                    template_type, handwriting_mode, normalized_source_id,
                    parsed_payload["excerpt_snapshot"], parsed_payload["excerpt_hash"],
                    (
                        None
                        if parsed_payload["diagram_manifest_json"] is None
                        else self._ctx.canonical_json_text_v61(parsed_payload["diagram_manifest_json"])
                    ),
                    parsed_payload["companion_content_hash"], render_version,
                    note_revision, note_hash,
                    self._ctx.canonical_json_text_v61(parsed_payload["accepted_provenance"]),
                    now, now,
                    self._deleted_value(deleted), version, revision,
                    canonical_hash, None, None,
                )

            query = (
                "INSERT INTO note_studio_documents("
                "owner_user_id,dataset_id,note_id,payload_json,template_type,handwriting_mode,"
                "source_note_id,excerpt_snapshot,excerpt_hash,diagram_manifest_json,"
                "companion_content_hash,render_version,note_revision,note_hash,"
                "accepted_provenance_json,created_at,last_modified,deleted,version,"
                "canonical_revision,canonical_hash,source_diagnostic_code,source_diagnostic_hash"
                ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
            )
            conflict_target = (
                "(note_id)"
                if self._ctx.backend_type == BackendType.POSTGRESQL
                else "(owner_user_id,dataset_id,note_id)"
            )
            if upsert:
                query += (
                    f" ON CONFLICT{conflict_target} DO UPDATE SET "  # nosec B608 - fixed backend catalog target.
                    "payload_json=excluded.payload_json,template_type=excluded.template_type,"
                    "handwriting_mode=excluded.handwriting_mode,source_note_id=excluded.source_note_id,"
                    "excerpt_snapshot=excluded.excerpt_snapshot,excerpt_hash=excluded.excerpt_hash,"
                    "diagram_manifest_json=excluded.diagram_manifest_json,"
                    "companion_content_hash=excluded.companion_content_hash,render_version=excluded.render_version,"
                    "note_revision=excluded.note_revision,note_hash=excluded.note_hash,"
                    "accepted_provenance_json=excluded.accepted_provenance_json,"
                    "last_modified=excluded.last_modified,deleted=excluded.deleted,version=excluded.version,"
                    "canonical_revision=excluded.canonical_revision,canonical_hash=excluded.canonical_hash,"
                    "source_diagnostic_code=excluded.source_diagnostic_code,"
                    "source_diagnostic_hash=excluded.source_diagnostic_hash"
                )
            elif ensure:
                query += f" ON CONFLICT{conflict_target} DO NOTHING"  # nosec B608 - fixed backend catalog target.

        if not self._ctx.db.supports_notes_moodboard_studio_v61():
            candidate_retry_fingerprint = self._studio_retry_fingerprint(
                {
                    "note_id": normalized_note_id,
                    "payload_json": payload_json,
                    "template_type": template_type,
                    "handwriting_mode": handwriting_mode,
                    "source_note_id": source_note_id,
                    "excerpt_snapshot": excerpt_snapshot,
                    "excerpt_hash": excerpt_hash,
                    "diagram_manifest_json": diagram_manifest_json,
                    "companion_content_hash": companion_content_hash,
                    "render_version": render_version,
                }
            )
            if ensure:
                query += " ON CONFLICT(note_id) DO NOTHING"

        def _execute(inner_conn: sqlite3.Connection | BackendConnectionWrapper) -> dict[str, Any]:
            if ensure and self._ctx.db.supports_notes_moodboard_studio_v61():
                existing = self._fetch_note_studio_document_row(
                    normalized_note_id, conn=inner_conn
                )
                if existing is not None:
                    self._prove_stored_studio_retry_state(inner_conn, existing)
                    if (
                        self._studio_retry_fingerprint(existing)
                        != input_retry_fingerprint
                    ):
                        raise ConflictError(
                            f"Note Studio document for note ID '{normalized_note_id}' conflicts with the captured retry.",
                            entity="note_studio_documents",
                            entity_id=normalized_note_id,
                        )
                    return existing
            write_params = (
                params
                if not self._ctx.db.supports_notes_moodboard_studio_v61()
                else _scoped_values(inner_conn)
            )
            prepared_query, prepared_params = self._ctx.prepare_statement(query, write_params)
            cursor = inner_conn.execute(prepared_query, prepared_params or ())
            document = self._fetch_note_studio_document_row(normalized_note_id, conn=inner_conn)
            if not document:
                raise CharactersRAGDBError(f"Failed to read note studio document for note ID '{normalized_note_id}'.")
            if ensure and cursor.rowcount == 0:
                if self._ctx.db.supports_notes_moodboard_studio_v61():
                    self._prove_stored_studio_retry_state(inner_conn, document)
                    expected_retry_fingerprint = input_retry_fingerprint
                else:
                    expected_retry_fingerprint = candidate_retry_fingerprint
                if self._studio_retry_fingerprint(document) != expected_retry_fingerprint:
                    raise ConflictError(
                        f"Note Studio document for note ID '{normalized_note_id}' conflicts with the captured retry.",
                        entity="note_studio_documents",
                        entity_id=normalized_note_id,
                    )
            return document

        try:
            if conn is None:
                with self._ctx.transaction() as transaction_conn:
                    return _execute(transaction_conn)
            return _execute(conn)
        except sqlite3.IntegrityError as e:
            msg = str(e).lower()
            if "foreign key" in msg:
                raise ConflictError("Note not found.", entity="notes", entity_id=normalized_note_id) from e  # noqa: TRY003
            if "unique constraint" in msg:
                raise ConflictError(  # noqa: TRY003
                    f"Note studio document for note ID '{normalized_note_id}' already exists.",
                    entity="note_studio_documents",
                    entity_id=normalized_note_id,
                ) from e
            raise CharactersRAGDBError(f"Database integrity error writing note studio document: {e}") from e  # noqa: TRY003
        except BackendDatabaseError as e:
            msg = str(e).lower()
            if "foreign key" in msg:
                raise ConflictError("Note not found.", entity="notes", entity_id=normalized_note_id) from e  # noqa: TRY003
            if "duplicate key" in msg or "unique constraint" in msg:
                raise ConflictError(  # noqa: TRY003
                    f"Note studio document for note ID '{normalized_note_id}' already exists.",
                    entity="note_studio_documents",
                    entity_id=normalized_note_id,
                ) from e
            raise CharactersRAGDBError(f"Backend error writing note studio document: {e}") from e  # noqa: TRY003

    def create_note_studio_document(
        self,
        *,
        note_id: str,
        payload_json: dict[str, Any],
        template_type: str,
        handwriting_mode: str,
        source_note_id: str | None = None,
        excerpt_snapshot: str | None = None,
        excerpt_hash: str | None = None,
        diagram_manifest_json: dict[str, Any] | None = None,
        companion_content_hash: str | None = None,
        render_version: int,
        provenance_kind: str = "manual",
        provenance_provider: str | None = None,
        provenance_model: str | None = None,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
    ) -> dict[str, Any]:
        return self._write_note_studio_document(
            note_id=note_id,
            payload_json=payload_json,
            template_type=template_type,
            handwriting_mode=handwriting_mode,
            source_note_id=source_note_id,
            excerpt_snapshot=excerpt_snapshot,
            excerpt_hash=excerpt_hash,
            diagram_manifest_json=diagram_manifest_json,
            companion_content_hash=companion_content_hash,
            render_version=render_version,
            provenance_kind=provenance_kind,
            provenance_provider=provenance_provider,
            provenance_model=provenance_model,
            conn=conn,
            upsert=False,
        )

    def ensure_note_studio_document(
        self,
        *,
        note_id: str,
        payload_json: dict[str, Any],
        template_type: str,
        handwriting_mode: str,
        source_note_id: str | None = None,
        excerpt_snapshot: str | None = None,
        excerpt_hash: str | None = None,
        diagram_manifest_json: dict[str, Any] | None = None,
        companion_content_hash: str | None = None,
        render_version: int,
        provenance_kind: str = "manual",
        provenance_provider: str | None = None,
        provenance_model: str | None = None,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
    ) -> dict[str, Any]:
        """Create one sidecar or converge an identical concurrent retry."""
        return self._write_note_studio_document(
            note_id=note_id,
            payload_json=payload_json,
            template_type=template_type,
            handwriting_mode=handwriting_mode,
            source_note_id=source_note_id,
            excerpt_snapshot=excerpt_snapshot,
            excerpt_hash=excerpt_hash,
            diagram_manifest_json=diagram_manifest_json,
            companion_content_hash=companion_content_hash,
            render_version=render_version,
            provenance_kind=provenance_kind,
            provenance_provider=provenance_provider,
            provenance_model=provenance_model,
            conn=conn,
            upsert=False,
            ensure=True,
        )

    def upsert_note_studio_document(
        self,
        *,
        note_id: str,
        payload_json: dict[str, Any],
        template_type: str,
        handwriting_mode: str,
        source_note_id: str | None = None,
        excerpt_snapshot: str | None = None,
        excerpt_hash: str | None = None,
        diagram_manifest_json: dict[str, Any] | None = None,
        companion_content_hash: str | None = None,
        render_version: int,
        provenance_kind: str = "manual",
        provenance_provider: str | None = None,
        provenance_model: str | None = None,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
    ) -> dict[str, Any]:
        return self._write_note_studio_document(
            note_id=note_id,
            payload_json=payload_json,
            template_type=template_type,
            handwriting_mode=handwriting_mode,
            source_note_id=source_note_id,
            excerpt_snapshot=excerpt_snapshot,
            excerpt_hash=excerpt_hash,
            diagram_manifest_json=diagram_manifest_json,
            companion_content_hash=companion_content_hash,
            render_version=render_version,
            provenance_kind=provenance_kind,
            provenance_provider=provenance_provider,
            provenance_model=provenance_model,
            conn=conn,
            upsert=True,
        )

    def update_note_studio_diagram_manifest(
        self,
        *,
        note_id: str,
        diagram_manifest_json: dict[str, Any] | None,
        expected_companion_content_hash: str | None,
        expected_render_version: int | None = None,
        expected_note_version: int | None = None,
        expected_sidecar: dict[str, Any] | None = None,
        expected_last_modified: Any | None = None,
        provenance_kind: str = "manual",
        provenance_provider: str | None = None,
        provenance_model: str | None = None,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
    ) -> dict[str, Any]:
        """Atomically replace a Studio diagram when the expected state still matches."""
        normalized_note_id = str(note_id).strip()
        if not normalized_note_id:
            raise InputError("note_id cannot be empty.")  # noqa: TRY003

        diagram_manifest_json_str = self._serialize_note_studio_json_field(
            diagram_manifest_json,
            "diagram_manifest_json",
            required=False,
        )
        now = self._ctx.utc_now_iso()

        def _execute(inner_conn: sqlite3.Connection | BackendConnectionWrapper) -> dict[str, Any]:
            current_document = self.lock_note_studio_document(
                normalized_note_id,
                conn=inner_conn,
                expected_note_version=expected_note_version,
                expected_content_hash=expected_companion_content_hash if expected_note_version is not None else None,
            )
            # Versionless historical rows use the exact prior payload and diagram as well.
            if (
                current_document.get("companion_content_hash") != expected_companion_content_hash
                or (
                    expected_render_version is not None
                    and current_document["render_version"] != expected_render_version
                )
                or (
                    expected_last_modified is not None
                    and not self._timestamps_equal(current_document["last_modified"], str(expected_last_modified))
                )
                or (
                    expected_sidecar is not None
                    and any(
                        current_document.get(field) != expected_sidecar.get(field)
                        for field in ("version", "payload_json", "diagram_manifest_json")
                    )
                )
            ):
                raise ConflictError(
                    "Studio document changed concurrently.",
                    entity="note_studio_documents",
                    entity_id=normalized_note_id,
                )
            if self._ctx.db.supports_notes_moodboard_studio_v61():
                return self._write_note_studio_document(
                    note_id=normalized_note_id,
                    payload_json=current_document["payload_json"],
                    template_type=current_document["template_type"],
                    handwriting_mode=current_document["handwriting_mode"],
                    source_note_id=current_document.get("source_note_id"),
                    excerpt_snapshot=current_document.get("excerpt_snapshot"),
                    excerpt_hash=current_document.get("excerpt_hash"),
                    diagram_manifest_json=diagram_manifest_json,
                    companion_content_hash=current_document.get("companion_content_hash"),
                    render_version=int(current_document["render_version"]),
                    provenance_kind=provenance_kind,
                    provenance_provider=provenance_provider,
                    provenance_model=provenance_model,
                    conn=inner_conn,
                    upsert=True,
                )

            cursor = inner_conn.execute(
                "UPDATE note_studio_documents SET diagram_manifest_json=?, last_modified=? WHERE note_id=?",
                (diagram_manifest_json_str, now, normalized_note_id),
            )
            if cursor.rowcount != 1:
                raise ConflictError(
                    "Studio diagram was not updated.",
                    entity="note_studio_documents",
                    entity_id=normalized_note_id,
                )  # noqa: TRY003
            updated_document = self._fetch_note_studio_document_row(normalized_note_id, conn=inner_conn)
            if not updated_document:
                raise CharactersRAGDBError(
                    f"Failed to read note studio document for note ID '{normalized_note_id}'."
                )  # noqa: TRY003
            return updated_document

        try:
            if conn is None:
                with self._ctx.transaction() as transaction_conn:
                    return _execute(transaction_conn)
            return _execute(conn)
        except sqlite3.Error as e:
            raise CharactersRAGDBError(f"SQLite error updating note studio diagram manifest: {e}") from e  # noqa: TRY003
        except BackendDatabaseError as e:
            raise CharactersRAGDBError(f"Backend error updating note studio diagram manifest: {e}") from e  # noqa: TRY003

    def _note_list_order_clause(
        self, sort_by: str, sort_order: str, alias: str = "", *, pinned_first: bool = False
    ) -> str:
        """Build a whitelisted ORDER BY clause for note listings.

        ``id`` breaks ties so that LIMIT/OFFSET pages never overlap or skip
        notes that share a timestamp or title. ``alias`` qualifies the columns
        when the notes table is joined (search queries join ``notes_fts``).
        ``pinned_first`` puts pinned notes ahead of the rest, each group in the
        requested order, as the WebUI's local pins did; pin recency plays no
        part. ``(pinned_at IS NULL)`` is false for a pinned note on both
        backends, so it sorts first without ``NULLS LAST``. The whole list is
        ordered before paging, so page 2 continues after the pinned block (NL-10).
        """
        column = str(sort_by or "").strip().lower()
        direction = _NOTE_LIST_SORT_DIRECTIONS.get(str(sort_order or "").strip().lower())
        if column not in _NOTE_LIST_SORT_COLUMNS or direction is None:
            raise InputError(  # noqa: TRY003
                f"Unsupported note sort: sort_by={sort_by!r}, sort_order={sort_order!r}"
            )
        prefix = f"{alias}." if alias else ""
        if column == "title":
            primary = self._ctx.case_insensitive_order_expression(f"{prefix}title", direction)
        else:
            primary = f"{prefix}{column} {direction}"
        pins = f"{self._unpinned_sort_key(alias)}, " if pinned_first else ""
        return f"ORDER BY {pins}{primary}, {prefix}id ASC"

    @staticmethod
    def _unpinned_sort_key(alias: str = "") -> str:
        """The pinned-first sort key: false (first) for a pinned note, true for the rest (NL-10)."""
        prefix = f"{alias}." if alias else ""
        return f"({prefix}pinned_at IS NULL)"

    def _note_search_order(
        self,
        sort_by: str | None,
        sort_order: str | None,
        alias: str,
        relevance_clause: str,
        *,
        pinned_first: bool = False,
    ) -> tuple[str, str]:
        """Return ``(extra_select, order_clause)`` for a note search (NL-07).

        No sort, or ``relevance``, keeps ``relevance_clause`` and ignores
        ``pinned_first``: best match stays best match (NL-10). Any other sort is
        whitelisted by ``_note_list_order_clause``. On PostgreSQL the select
        list also gets the ``LOWER(title)`` key of a title sort and the
        ``(pinned_at IS NULL)`` key of ``pinned_first``, because ``SELECT
        DISTINCT`` (tag searches) only orders by expressions it selects.
        """
        if sort_by is None or str(sort_by).strip().lower() == NOTE_SEARCH_RELEVANCE_SORT:
            return "", relevance_clause
        order_clause = self._note_list_order_clause(
            sort_by, sort_order or "desc", alias, pinned_first=pinned_first
        )
        extra_select = ""
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            if str(sort_by).strip().lower() == "title":
                extra_select += f", LOWER({alias}.title) AS note_title_sort_key"
            if pinned_first:
                extra_select += f", {self._unpinned_sort_key(alias)} AS note_unpinned_sort_key"
        return extra_select, order_clause

    def _text_match_filter(self, text_query: str | None) -> tuple[str, list[Any]]:
        """A case-insensitive title-or-content substring filter, or nothing for blank text.

        LIKE wildcards in the text match literally.
        """
        term = str(text_query or "").strip()
        if not term:
            return "", []
        # SQLite LIKE ignores ASCII case; PostgreSQL needs ILIKE.
        operator = "ILIKE" if self._ctx.backend_type == BackendType.POSTGRESQL else "LIKE"
        pattern = f"%{self._escape_like(term)}%"
        return f" AND (title {operator} ? ESCAPE '\\' OR content {operator} ? ESCAPE '\\')", [pattern, pattern]

    def list_notes(
        self,
        limit: int = 100,
        offset: int = 0,
        include_deleted: bool = False,
        only_deleted: bool = False,
        sort_by: str = "last_modified",
        sort_order: str = "desc",
        text_query: str | None = None,
        pinned_first: bool = False,
    ) -> list[dict[str, Any]]:
        """List notes, most recently modified first by default.

        By default this returns only active notes (``deleted = 0``).
        Set ``only_deleted=True`` to list trash items, or ``include_deleted=True``
        to list both active and deleted notes.

        ``sort_by`` is one of ``last_modified``, ``created_at`` or ``title``
        (case-insensitive) and ``sort_order`` is ``asc`` or ``desc``. The whole
        result set is ordered before ``limit``/``offset`` apply.

        ``text_query`` keeps notes whose title or content contains it, ignoring case.

        ``pinned_first`` lists pinned notes first, then the rest, each group in
        the requested order (NL-10).

        Raises:
            InputError: If ``sort_by`` or ``sort_order`` is not supported.
        """
        self._require_deletion_authority()
        order_clause = self._note_list_order_clause(sort_by, sort_order, pinned_first=pinned_first)
        where_clause = " WHERE 1 = 1"
        params: list[Any] = []
        if only_deleted:
            where_clause += " AND deleted = ?"
            params.append(True if self._ctx.backend_type == BackendType.POSTGRESQL else 1)
        elif not include_deleted:
            where_clause += " AND deleted = ?"
            params.append(False if self._ctx.backend_type == BackendType.POSTGRESQL else 0)
        text_clause, text_params = self._text_match_filter(text_query)
        where_clause += text_clause
        params.extend(text_params)

        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        where_clause += owner_clause
        params.extend(owner_params)
        query = (
            f"SELECT * FROM notes{where_clause} "  # nosec B608
            f"{order_clause} "
            "LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])
        cursor = self._ctx.execute_query(query, tuple(params), read_only=True)
        return [dict(row) for row in cursor.fetchall()]

    def list_semantic_note_versions(self, *, limit: int) -> tuple[tuple[str, int], ...]:
        """List active Note identities for a bounded semantic snapshot."""

        if type(limit) is not int or not 1 <= limit <= 100_001:
            raise ValueError("notes_semantic_note_limit_invalid")
        deleted = False if self._ctx.backend_type == BackendType.POSTGRESQL else 0
        rows = self._ctx.execute_query(
            "SELECT id,version FROM notes WHERE deleted=? ORDER BY id LIMIT ?",
            (deleted, limit),
        ).fetchall()
        return tuple((str(row["id"]), int(row["version"])) for row in rows)

    def get_semantic_note_version(
        self,
        *,
        note_id: str,
        content_version: int,
    ) -> dict[str, Any] | None:
        """Read one exact active Note version for fenced semantic processing."""

        self._require_deletion_authority()
        deleted = False if self._ctx.backend_type == BackendType.POSTGRESQL else 0
        row = self._ctx.execute_query(
            "SELECT id,title,content,version FROM notes "
            "WHERE id=? AND version=? AND deleted=?",
            (note_id, content_version, deleted),
        ).fetchone()
        return dict(row) if row is not None else None

    def first_link_inventory_rows(self, *, offset: int, limit: int) -> list[dict[str, Any]]:
        """Page this principal's active and trashed row witnesses without reading bodies."""
        if not 0 <= offset <= 2**63 - 1 or not 1 <= limit <= 101:
            raise ValueError("invalid Notes inventory page")
        query = "SELECT id, deleted, version FROM notes"
        params: tuple[Any, ...] = ()
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            query += " WHERE client_id = ?"
            params = (self._ctx.client_id,)
        rows = self._ctx.execute_query(
            query + " ORDER BY id LIMIT ? OFFSET ?", (*params, limit, offset), read_only=True
        ).fetchall()
        return [dict(row) for row in rows]

    def list_note_ids_page(
        self,
        *,
        after_note_id: str | None,
        limit: int,
    ) -> tuple[str, ...]:
        """List owned note IDs, including trash, in stable keyset order."""

        if not 1 <= limit <= 200:
            raise ValueError("note page limit must be 1..200")
        query = "SELECT id FROM notes WHERE id > ?"
        params: list[Any] = [after_note_id or ""]
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            query += " AND client_id = ?"
            params.append(self._ctx.client_id)
        query += " ORDER BY id LIMIT ?"
        params.append(limit)
        rows = self._ctx.execute_query(query, tuple(params)).fetchall()
        return tuple(str(row["id"]) for row in rows)

    def owns_note_id(self, note_id: str) -> bool:
        """Return whether this database owner has the note, including trash."""

        query = "SELECT 1 FROM notes WHERE id = ?"
        params: list[Any] = [note_id]
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            query += " AND client_id = ?"
            params.append(self._ctx.client_id)
        return self._ctx.execute_query(query, tuple(params)).fetchone() is not None

    def list_deleted_notes(
        self,
        limit: int = 100,
        offset: int = 0,
        sort_by: str = "last_modified",
        sort_order: str = "desc",
        text_query: str | None = None,
    ) -> list[dict[str, Any]]:
        """List only soft-deleted notes (trash), ordered like ``list_notes``.

        ``text_query`` keeps notes whose title or content contains it, ignoring case.
        """
        return self.list_notes(
            limit=limit,
            offset=offset,
            only_deleted=True,
            sort_by=sort_by,
            sort_order=sort_order,
            text_query=text_query,
        )

    def get_notes_batch(self, note_ids: list[str], include_deleted: bool = True) -> list[dict[str, Any]]:
        """Return note rows for the given IDs. Batches in groups of 900."""
        self._require_deletion_authority()
        if not note_ids:
            return []
        results: list[dict[str, Any]] = []
        for batch in self._ctx.chunk_list(note_ids, _SQLITE_PARAM_LIMIT):
            ph = ",".join(["?"] * len(batch))
            params: list[Any] = list(batch)
            deleted_clause = ""
            if not include_deleted:
                deleted_clause = " AND deleted = ?"
                params.append(self._deleted_value(False))
            owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
            params.extend(owner_params)
            query = (
                f"SELECT id, title, content, created_at, last_modified, deleted, conversation_id, message_id "  # nosec B608
                f"FROM notes WHERE id IN ({ph}){deleted_clause}{owner_clause}"
            )
            cur = self._ctx.execute_query(query, tuple(params))
            for row in cur.fetchall():
                r = dict(row) if hasattr(row, "keys") else {
                    "id": row[0], "title": row[1], "content": row[2],
                    "created_at": row[3], "last_modified": row[4],
                    "deleted": row[5], "conversation_id": row[6],
                    "message_id": row[7],
                }
                results.append(r)
        return results

    def get_all_note_ids_for_graph(self, include_deleted: bool = True, limit: int = 500) -> list[str]:
        """Return note IDs ordered by last_modified DESC, id ASC. For seedless graph."""
        params: list[Any] = [limit]
        deleted_clause = " WHERE 1 = 1"
        if not include_deleted:
            deleted_clause += " AND deleted = ?"
            params.insert(0, self._deleted_value(False))
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id, "")
        query = f"SELECT id FROM notes{deleted_clause}{owner_clause} ORDER BY last_modified DESC, id ASC LIMIT ?"  # nosec B608
        params[-1:-1] = owner_params
        cur = self._ctx.execute_query(query, tuple(params))
        return [row["id"] for row in cur.fetchall()]

    @staticmethod
    def _normalize_graph_tag_filter(tag: str) -> str:
        text = str(tag or "").strip()
        if text.lower().startswith("tag:"):
            return text[4:].strip()
        return text

    @staticmethod
    def _parse_graph_source_filter(source: str) -> tuple[str, str | None]:
        text = str(source or "").strip()
        if text.lower().startswith("source:"):
            text = text[len("source:"):]
        if ":" in text:
            src, external_ref = text.split(":", 1)
            return src.strip(), external_ref.strip() or None
        return text.strip(), None

    def get_note_ids_by_tag_for_graph(
        self,
        tag: str,
        include_deleted: bool = True,
        limit: int = 500,
    ) -> list[str]:
        """Return graph seed note IDs for a tag, ordered by last_modified DESC, id ASC."""
        normalized_tag = self._normalize_graph_tag_filter(tag)
        if not normalized_tag or limit <= 0:
            return []

        keyword_table = self._ctx.map_table("keywords")
        # Match by keyword identity, as the notes tag filter does: LOWER() misses
        # non-ASCII case on SQLite and ß/SS on Postgres.
        keyword_ids = self._active_keyword_ids_by_identity([normalized_tag], keyword_table).get(
            normalize_keyword_identity(normalized_tag), []
        )
        if not keyword_ids:
            return []
        id_placeholders = ", ".join(["?"] * len(keyword_ids))
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id, "n")
        related_clause, related_params = self._ctx.owner_filter(self._ctx.client_id, "k")
        if include_deleted:
            query = (
                "SELECT DISTINCT n.id, n.last_modified "
                "FROM notes n "
                "JOIN note_keywords nk ON nk.note_id = n.id "
                f"JOIN {keyword_table} k ON k.id = nk.keyword_id "  # nosec B608
                f"WHERE nk.keyword_id IN ({id_placeholders}) AND k.deleted = ? "
                f"{owner_clause}{related_clause} ORDER BY n.last_modified DESC, n.id ASC LIMIT ?"
            )
            params: list[Any] = [*keyword_ids, self._deleted_value(False), limit]
        else:
            query = (
                "SELECT DISTINCT n.id, n.last_modified "
                "FROM notes n "
                "JOIN note_keywords nk ON nk.note_id = n.id "
                f"JOIN {keyword_table} k ON k.id = nk.keyword_id "  # nosec B608
                f"WHERE nk.keyword_id IN ({id_placeholders}) AND k.deleted = ? AND n.deleted = ? "
                f"{owner_clause}{related_clause} ORDER BY n.last_modified DESC, n.id ASC LIMIT ?"
            )
            params = [
                *keyword_ids,
                self._deleted_value(False),
                self._deleted_value(False),
                limit,
            ]
        params[-1:-1] = owner_params + related_params
        cur = self._ctx.execute_query(query, tuple(params))
        return [row["id"] for row in cur.fetchall()]

    def get_note_ids_by_source_for_graph(
        self,
        source: str,
        include_deleted: bool = True,
        limit: int = 500,
    ) -> list[str]:
        """Return graph seed note IDs for a source, ordered by last_modified DESC, id ASC."""
        src, external_ref = self._parse_graph_source_filter(source)
        if not src or limit <= 0:
            return []

        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id, "n")
        related_clause, related_params = self._ctx.owner_filter(self._ctx.client_id, "c")
        if external_ref is not None and not include_deleted:
            query = (
                "SELECT DISTINCT n.id, n.last_modified "
                "FROM notes n "
                "JOIN conversations c ON c.id = n.conversation_id "
                "WHERE c.source = ? AND c.external_ref = ? AND n.deleted = ? "
                f"{owner_clause}{related_clause} ORDER BY n.last_modified DESC, n.id ASC LIMIT ?"  # nosec B608 - fixed owner SQL fragments; values stay bound.
            )
            params: list[Any] = [src, external_ref, self._deleted_value(False), limit]
        elif external_ref is not None:
            query = (
                "SELECT DISTINCT n.id, n.last_modified "
                "FROM notes n "
                "JOIN conversations c ON c.id = n.conversation_id "
                "WHERE c.source = ? AND c.external_ref = ? "
                f"{owner_clause}{related_clause} ORDER BY n.last_modified DESC, n.id ASC LIMIT ?"  # nosec B608 - fixed owner SQL fragments; values stay bound.
            )
            params = [src, external_ref, limit]
        elif not include_deleted:
            query = (
                "SELECT DISTINCT n.id, n.last_modified "
                "FROM notes n "
                "JOIN conversations c ON c.id = n.conversation_id "
                "WHERE c.source = ? AND n.deleted = ? "
                f"{owner_clause}{related_clause} ORDER BY n.last_modified DESC, n.id ASC LIMIT ?"  # nosec B608 - fixed owner SQL fragments; values stay bound.
            )
            params = [src, self._deleted_value(False), limit]
        else:
            query = (
                "SELECT DISTINCT n.id, n.last_modified "
                "FROM notes n "
                "JOIN conversations c ON c.id = n.conversation_id "
                "WHERE c.source = ? "
                f"{owner_clause}{related_clause} ORDER BY n.last_modified DESC, n.id ASC LIMIT ?"  # nosec B608 - fixed owner SQL fragments; values stay bound.
            )
            params = [src, limit]
        params[-1:-1] = owner_params + related_params
        cur = self._ctx.execute_query(query, tuple(params))
        return [row["id"] for row in cur.fetchall()]

    def get_note_tag_edges(self, note_ids: list[str]) -> list[dict[str, Any]]:
        """Return (note_id, keyword_id, keyword) for notes with active keywords."""
        if not note_ids:
            return []
        keyword_table = self._ctx.map_table("keywords")
        owner_clause, owner_params = self._ctx.keyword_link_filter("note_keywords", "nk", owner_client_id=self._ctx.client_id)
        results: list[dict[str, Any]] = []
        for batch in self._ctx.chunk_list(note_ids, _SQLITE_PARAM_LIMIT):
            ph = ",".join(["?"] * len(batch))
            query = (
                f"SELECT nk.note_id, k.id AS keyword_id, k.keyword "  # nosec B608
                f"FROM note_keywords nk "
                f"JOIN {keyword_table} k ON k.id = nk.keyword_id "
                f"WHERE nk.note_id IN ({ph}) AND k.deleted = ?{owner_clause} "
                f"ORDER BY nk.note_id ASC, k.id ASC"
            )
            cur = self._ctx.execute_query(query, (*batch, self._deleted_value(False), *owner_params))
            for row in cur.fetchall():
                r = dict(row) if hasattr(row, "keys") else {
                    "note_id": row[0], "keyword_id": row[1], "keyword": row[2],
                }
                results.append(r)
        return results

    # ------------------------------------------------------------------
    # Note counting
    # ------------------------------------------------------------------

    def count_notes(
        self, include_deleted: bool = False, only_deleted: bool = False, text_query: str | None = None
    ) -> int:
        """Count notes by deletion scope, optionally only those matching ``text_query``.

        Defaults to active-note count only.
        """
        where_clause = " WHERE 1 = 1"
        params: list[Any] = []
        if only_deleted:
            where_clause += " AND deleted = ?"
            params.append(True if self._ctx.backend_type == BackendType.POSTGRESQL else 1)
        elif not include_deleted:
            where_clause += " AND deleted = ?"
            params.append(False if self._ctx.backend_type == BackendType.POSTGRESQL else 0)
        text_clause, text_params = self._text_match_filter(text_query)
        where_clause += text_clause
        params.extend(text_params)

        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        where_clause += owner_clause
        params.extend(owner_params)
        query = f"SELECT COUNT(*) AS cnt FROM notes{where_clause}"  # nosec B608
        try:
            cursor = self._ctx.execute_query(query, tuple(params) if params else None, read_only=True)
            row = cursor.fetchone()
            return int(row["cnt"]) if row else 0
        except CharactersRAGDBError as exc:
            logger.error(f"Error counting notes: {exc}")
            raise

    def count_deleted_notes(self, text_query: str | None = None) -> int:
        """Return count of soft-deleted notes, optionally only those matching ``text_query``."""
        return self.count_notes(only_deleted=True, text_query=text_query)

    def count_user_notes(self, include_deleted: bool = True) -> int:
        """Count total notes for seedless query gate."""
        return self.count_notes(include_deleted=include_deleted)

    def count_notes_per_tag(self) -> dict[int, int]:
        """Return {keyword_id: note_count} for popularity cutoff."""
        keyword_table = self._ctx.map_table("keywords")
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id, "n")
        keyword_clause, keyword_params = self._ctx.owner_filter(self._ctx.client_id, "k")
        query = (
            "SELECT nk.keyword_id, COUNT(DISTINCT nk.note_id) AS cnt "
            "FROM note_keywords nk "
            "JOIN notes n ON n.id = nk.note_id AND n.deleted = ? "
            f"JOIN {keyword_table} k ON k.id = nk.keyword_id AND k.deleted = ? "  # nosec B608
            f"WHERE 1 = 1{owner_clause}{keyword_clause} GROUP BY nk.keyword_id"
        )
        cur = self._ctx.execute_query(query, (self._deleted_value(False), self._deleted_value(False)) + owner_params + keyword_params)
        return {row["keyword_id"]: row["cnt"] for row in cur.fetchall()}

    def get_note_source_info(self, note_ids: list[str]) -> list[dict[str, Any]]:
        """Return source info for notes that have a conversation with source set."""
        if not note_ids:
            return []
        results: list[dict[str, Any]] = []
        for batch in self._ctx.chunk_list(note_ids, _SQLITE_PARAM_LIMIT):
            ph = ",".join(["?"] * len(batch))
            owner_clause = ""
            owner_params: list[object] = []
            if self._ctx.backend_type == BackendType.POSTGRESQL:
                owner_clause = "AND n.client_id = ? AND c.client_id = ? "
                owner_params.extend((self._ctx.client_id, self._ctx.client_id))
            query = (
                f"SELECT n.id AS note_id, c.id AS conversation_id, c.source, c.external_ref "  # nosec B608
                f"FROM notes n "
                f"JOIN conversations c ON c.id = n.conversation_id "
                f"WHERE n.id IN ({ph}) AND n.deleted = ? AND c.deleted = ? "
                f"{owner_clause}"  # nosec B608
                f"AND c.source IS NOT NULL "
                f"ORDER BY n.id ASC, c.source ASC, c.external_ref ASC"
            )
            params: list[object] = [
                *batch,
                self._deleted_value(False),
                self._deleted_value(False),
                *owner_params,
            ]
            cur = self._ctx.execute_query(query, tuple(params))
            for row in cur.fetchall():
                r = dict(row) if hasattr(row, "keys") else {
                    "note_id": row[0], "conversation_id": row[1],
                    "source": row[2], "external_ref": row[3],
                }
                results.append(r)
        return results

    # ------------------------------------------------------------------
    # Note mutation
    # ------------------------------------------------------------------

    def update_note(
        self,
        note_id: str,
        update_data: dict[str, Any],
        expected_version: int,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
        semantic_dataset_id: str | None = None,
    ) -> bool | None:
        if not update_data:
            raise InputError("No data provided for note update.")  # noqa: TRY003

        current_note = self.get_note_by_id(note_id, include_deleted=True)
        if current_note is None and self._ctx.backend_type == BackendType.POSTGRESQL:
            raise ConflictError("Note not found", entity="notes", entity_id=note_id)  # noqa: TRY003
        current_content = current_note.get("content", "") if current_note else ""
        next_content = update_data.get("content", current_content)
        projection = parse_wikilinks(str(next_content or ""), source_note_id=note_id)
        title_changed = (
            current_note is not None
            and "title" in update_data
            and isinstance(update_data["title"], str)
            and update_data["title"].strip() != current_note.get("title")
        )
        content_changed = current_note is not None and (
            ("content" in update_data and update_data["content"] != current_note.get("content"))
            or title_changed
        )

        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        now = self._ctx.utc_now_iso()
        fields_to_update_sql = []
        params_for_set_clause: list[str | int | None] = []

        allowed_to_update = ['title', 'content', 'conversation_id', 'message_id']
        for key, value in update_data.items():
            if key in allowed_to_update:
                if key == 'title' and isinstance(value, str):
                    fields_to_update_sql.append(f"{key} = ?")
                    params_for_set_clause.append(value.strip())
                elif key in ('conversation_id', 'message_id'):
                    fields_to_update_sql.append(f"{key} = ?")
                    params_for_set_clause.append(self._ctx.normalize_nullable_text(value))
                else:
                    fields_to_update_sql.append(f"{key} = ?")
                    params_for_set_clause.append(value)
            elif key not in ['id', 'created_at', 'last_modified', 'version', 'client_id', 'deleted']:
                logger.warning("note_update_field_skipped")

        if not fields_to_update_sql:
            logger.info("note_update_empty")
            return True

        next_version_val = expected_version + 1
        fields_to_update_sql.extend(["last_modified = ?", "version = ?", "client_id = ?"])

        all_set_values = params_for_set_clause[:]
        all_set_values.extend([now, next_version_val, self._ctx.client_id])

        where_values = [note_id, expected_version]
        final_params_for_execute = tuple(all_set_values + where_values) + owner_params

        query = f"UPDATE notes SET {', '.join(fields_to_update_sql)} WHERE id = ? AND version = ? AND deleted = 0{owner_clause}"  # nosec B608

        try:
            def _execute(transaction_conn: sqlite3.Connection | BackendConnectionWrapper) -> bool:
                for field, table in (("message_id", "messages"), ("conversation_id", "conversations")):
                    if field in update_data:
                        self._ctx.require_owner_row(transaction_conn, table, self._ctx.normalize_nullable_text(update_data[field]), self._ctx.client_id)
                current_db_version = self._ctx.current_db_version(transaction_conn, "notes", "id", note_id, owner_client_id=self._ctx.client_id)

                if current_db_version != expected_version:
                    raise ConflictError(  # noqa: TRY003, TRY301
                        f"Note ID {note_id} update failed: version mismatch (db has {current_db_version}, client expected {expected_version}).",
                        entity="notes", entity_id=note_id
                    )

                cursor = transaction_conn.execute(query, final_params_for_execute)

                if cursor.rowcount == 0:
                    check_again_cursor = transaction_conn.execute(f"SELECT version, deleted FROM notes WHERE id = ?{owner_clause}", (note_id,) + owner_params)  # nosec B608 - fixed owner SQL fragments; values stay bound.
                    final_state = check_again_cursor.fetchone()
                    if not final_state:
                        msg = f"Note ID {note_id} disappeared."
                    elif final_state['deleted']:
                        msg = f"Note ID {note_id} was soft-deleted concurrently."
                    elif final_state['version'] != expected_version:
                        msg = f"Note ID {note_id} version changed to {final_state['version']} concurrently."
                    else:
                        msg = f"Update for note ID {note_id} (expected v{expected_version}) affected 0 rows."
                    raise ConflictError(msg, entity="notes", entity_id=note_id)  # noqa: TRY301

                self._ctx.db.note_graph_projection_store.replace_projection(
                    note_id=note_id,
                    source_version=next_version_val,
                    projection=projection,
                    conn=transaction_conn,
                )
                if title_changed and current_note is not None:
                    # Links are by title: the old title stops resolving here and the new one starts.
                    self._ctx.db.note_graph_projection_store.refresh_title_referrers(
                        (current_note.get("title"), update_data["title"]),
                        conn=transaction_conn,
                    )
                if content_changed:
                    self._ctx.db.note_graph_suggestion_store.invalidate_for_note_change(
                        note_id=note_id,
                        conn=transaction_conn,
                    )
                persisted = transaction_conn.execute(
                    "SELECT title, content FROM notes WHERE id = ?",
                    (note_id,),
                ).fetchone()
                # A metadata-only update still moves the version, so the record follows it.
                self._mark_note_semantic_changed(
                    transaction_conn,
                    dataset_id=semantic_dataset_id,
                    note_id=note_id,
                    title=str(persisted["title"]),
                    content=str(persisted["content"]),
                    content_version=next_version_val,
                )
                logger.info("note_updated")
                return True

            if conn is None:
                with self._ctx.transaction() as transaction_conn:
                    return _execute(transaction_conn)
            return _execute(conn)
        # No specific UNIQUE constraint on notes.title or notes.content in the schema, so sqlite3.IntegrityError less likely for these fields.
        except ConflictError:
            raise
        except sqlite3.IntegrityError as e:
            msg = str(e).lower()
            if "foreign key constraint failed" in msg:
                raise ConflictError("Conversation or message not found.", entity="notes", entity_id=note_id) from e  # noqa: TRY003
            raise CharactersRAGDBError(f"Database integrity error updating note: {e}") from e  # noqa: TRY003
        except BackendDatabaseError as e:
            msg = str(e).lower()
            if "foreign key" in msg:
                raise ConflictError("Conversation or message not found.", entity="notes", entity_id=note_id) from e  # noqa: TRY003
            raise CharactersRAGDBError(f"Backend error updating note: {e}") from e  # noqa: TRY003
        except CharactersRAGDBError:  # Catches sqlite3.Error
            logger.error("note_update_failed")
            raise

    def bump_note_version(
        self,
        note_id: str,
        expected_version: int,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
        semantic_dataset_id: str | None = None,
    ) -> int:
        """Advance a note's version for a change kept outside the note row, such as its tags or folders.

        Optimistic locking compares this version, so a relink that left it alone let two
        clients at the same version both succeed (#3157). Returns the new version and raises
        ``ConflictError`` when the note is no longer at ``expected_version``.
        """
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        next_version = expected_version + 1
        query = (
            "UPDATE notes SET last_modified = ?, version = ?, client_id = ? "
            f"WHERE id = ? AND version = ? AND deleted = 0{owner_clause}"  # nosec B608 - fixed owner SQL fragment; values stay bound.
        )
        params = (
            self._ctx.utc_now_iso(),
            next_version,
            self._ctx.client_id,
            note_id,
            expected_version,
        ) + owner_params

        def _execute(transaction_conn: sqlite3.Connection | BackendConnectionWrapper) -> int:
            if transaction_conn.execute(query, params).rowcount == 0:
                current = self.get_note_by_id(note_id, include_deleted=True)
                current_version = current.get("version") if current else None
                raise ConflictError(
                    f"Note ID {note_id} update failed: version mismatch (db has {current_version}, client expected {expected_version}).",
                    entity="notes",
                    entity_id=note_id,
                )
            note = transaction_conn.execute("SELECT title, content FROM notes WHERE id = ?", (note_id,)).fetchone()
            self._follow_note_version(
                transaction_conn,
                note_id=note_id,
                title=note["title"],
                content=note["content"],
                version=next_version,
                semantic_dataset_id=semantic_dataset_id,
            )
            return next_version

        if conn is not None:
            return _execute(conn)
        with self._ctx.transaction() as transaction_conn:
            return _execute(transaction_conn)

    def advance_note_version(
        self,
        note_id: str,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
        semantic_dataset_id: str | None = None,
    ) -> int | None:
        """Advance a live note's version by one from whatever it is now, for a change kept outside the row.

        For writers that take no expected-version, such as the single-tag link and unlink
        routes (W5-6). The increment happens in the UPDATE, so an edit that lands at the
        same time is ordered by the row lock rather than failing a compare against an
        earlier read. Returns the new version, or ``None`` when no live note has the id.
        """
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        query = (
            "UPDATE notes SET last_modified = ?, version = version + 1, client_id = ? "
            f"WHERE id = ? AND deleted = 0{owner_clause}"  # nosec B608 - fixed owner SQL fragment; values stay bound.
        )
        params = (self._ctx.utc_now_iso(), self._ctx.client_id, note_id) + owner_params

        def _execute(transaction_conn: sqlite3.Connection | BackendConnectionWrapper) -> int | None:
            if transaction_conn.execute(query, params).rowcount == 0:
                return None
            note = transaction_conn.execute(
                "SELECT version, title, content FROM notes WHERE id = ?", (note_id,)
            ).fetchone()
            version = int(note["version"])
            self._follow_note_version(
                transaction_conn,
                note_id=note_id,
                title=note["title"],
                content=note["content"],
                version=version,
                semantic_dataset_id=semantic_dataset_id,
            )
            return version

        if conn is not None:
            return _execute(conn)
        with self._ctx.transaction() as transaction_conn:
            return _execute(transaction_conn)

    def _follow_note_version(
        self,
        transaction_conn: sqlite3.Connection | BackendConnectionWrapper,
        *,
        note_id: str,
        title: Any,
        content: Any,
        version: int,
        semantic_dataset_id: str | None,
    ) -> None:
        """Move graph and semantic state to a version change that left the text alone."""
        # Graph and semantic state are only current while they match the note's version.
        self._ctx.db.note_graph_projection_store.replace_projection(
            note_id=note_id,
            source_version=version,
            projection=parse_wikilinks(str(content or ""), source_note_id=note_id),
            conn=transaction_conn,
        )
        self._mark_note_semantic_changed(
            transaction_conn,
            dataset_id=semantic_dataset_id,
            note_id=note_id,
            title=str(title),
            content=str(content),
            content_version=version,
        )

    # ------------------------------------------------------------------
    # Server-side pins (NL-10, decision 29)
    # ------------------------------------------------------------------
    # ``pinned_at`` is not part of the Sync object. These writes leave ``version``
    # and ``last_modified`` alone, so open editors keep their expected-version, and
    # the ``sync_log`` triggers (title, content, last_modified, version, deleted)
    # stay quiet. They publish nothing to Sync v2; that pin domain lands with #3182.
    # Any matched UPDATE still fires the notes FTS trigger (SQLite) or the
    # tsvector trigger (PostgreSQL) and reindexes the row, so pin and unpin only
    # write a row whose pin actually changes.

    def _active_note_exists(self, conn: Any, note_id: str) -> bool:
        """Whether ``note_id`` is an active (not trashed) note of this owner."""
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        row = conn.execute(
            f"SELECT 1 FROM notes WHERE id = ? AND deleted = ?{owner_clause}",  # nosec B608
            (note_id, self._deleted_value(False)) + owner_params,
        ).fetchone()
        return row is not None

    def _pin_active_note(self, conn: Any, note_id: str, pinned_at: str) -> str:
        """Pin one active owned note unless it is pinned already.

        Returns ``"pinned"``, ``"already_pinned"`` or ``"skipped"`` (missing,
        trashed or another owner's note).
        """
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        cursor = conn.execute(
            f"UPDATE notes SET pinned_at = ? WHERE id = ? AND deleted = ?{owner_clause} AND pinned_at IS NULL",  # nosec B608
            (pinned_at, note_id, self._deleted_value(False)) + owner_params,
        )
        if cursor.rowcount:
            return "pinned"
        return "already_pinned" if self._active_note_exists(conn, note_id) else "skipped"

    def _unpin_active_note(self, conn: Any, note_id: str) -> bool:
        """Unpin one active owned note if it is pinned; return whether the note was found."""
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        cursor = conn.execute(
            f"UPDATE notes SET pinned_at = NULL WHERE id = ? AND deleted = ?{owner_clause} AND pinned_at IS NOT NULL",  # nosec B608
            (note_id, self._deleted_value(False)) + owner_params,
        )
        return bool(cursor.rowcount) or self._active_note_exists(conn, note_id)

    def set_note_pinned(self, note_id: str, pinned: bool) -> dict[str, Any]:
        """Pin or unpin an active note without touching its Sync object.

        Both directions are idempotent and write the row only when its pin
        changes: pinning keeps an existing ``pinned_at`` and unpinning an
        unpinned note writes nothing. No expected-version is
        needed, because ``version`` and ``last_modified`` never change.

        Returns:
            ``{"id", "pinned_at", "version"}`` as stored; ``pinned_at`` is None when unpinned.

        Raises:
            ConflictError: The note is missing, trashed or another owner's ("not found").
        """
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        with self._ctx.transaction() as conn:
            if pinned:
                found = self._pin_active_note(conn, note_id, self._ctx.utc_now_iso()) != "skipped"
            else:
                found = self._unpin_active_note(conn, note_id)
            if not found:
                raise ConflictError("Note not found", entity="notes", entity_id=note_id)
            row = conn.execute(
                f"SELECT id, pinned_at, version FROM notes WHERE id = ?{owner_clause}",  # nosec B608
                (note_id,) + owner_params,
            ).fetchone()
        return {"id": row["id"], "pinned_at": row["pinned_at"], "version": int(row["version"])}

    def import_note_pins(self, note_ids_newest_first: list[str]) -> dict[str, list[str]]:
        """Pin a device's local pins once, keeping their order (NL-10).

        The first id gets the newest ``pinned_at`` and each later one a
        millisecond less, so ``pinned_at`` keeps the device's pin order.
        Pinned-first lists do not use it (they keep the requested sort inside
        the pinned group); it keeps pin recency true for anything that wants
        it later, such as Wave 11's chat pins. Notes that are pinned already
        keep their ``pinned_at``; nothing is unpinned. Missing, trashed or
        another owner's notes are skipped. Repeated ids count once.

        Returns:
            ``{"pinned", "already_pinned", "skipped"}``, each a list of note ids in input order.
        """
        result: dict[str, list[str]] = {"pinned": [], "already_pinned": [], "skipped": []}
        note_ids = list(dict.fromkeys(str(note_id) for note_id in note_ids_newest_first))
        if not note_ids:
            return result
        newest = datetime.fromisoformat(self._ctx.utc_now_iso().replace("Z", "+00:00"))
        with self._ctx.transaction() as conn:
            for index, note_id in enumerate(note_ids):
                stamp = (newest - timedelta(milliseconds=index)).isoformat(timespec="milliseconds")
                outcome = self._pin_active_note(conn, note_id, stamp.replace("+00:00", "Z"))
                result[outcome].append(note_id)
        return result

    # ------------------------------------------------------------------
    # Note deletion and restoration
    # ------------------------------------------------------------------

    def _tombstone_provenance(self, note_id: str, conn: Any) -> None:
        """Retain independent evidence when any shared note deletion path runs."""
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            if int(self._ctx.runtime_schema_version or 0) < 81:
                return
        elif self._ctx.code_schema_version < 77:
            return
        store = self._ctx.db.note_provenance_store
        record = store.get(note_id, include_deleted=True, conn=conn)
        if record is not None and not record["deleted"]:
            store.tombstone(note_id, expected_version=record["version"], conn=conn)

    def soft_delete_note(
        self,
        note_id: str,
        expected_version: int,
        semantic_dataset_id: str | None = None,
    ) -> bool | None:
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        now = self._ctx.utc_now_iso()
        next_version_val = expected_version + 1

        query = f"UPDATE notes SET deleted = 1, last_modified = ?, version = ?, client_id = ? WHERE id = ? AND version = ? AND deleted = 0{owner_clause}"  # nosec B608
        params = (now, next_version_val, self._ctx.client_id, note_id, expected_version) + owner_params

        try:
            with self._ctx.transaction() as conn:
                try:
                    current_db_version = self._ctx.current_db_version(conn, "notes", "id", note_id, owner_client_id=self._ctx.client_id)
                except ConflictError:
                    check_status_cursor = conn.execute(f"SELECT deleted, version FROM notes WHERE id = ?{owner_clause}", (note_id,) + owner_params)  # nosec B608 - fixed owner SQL fragments; values stay bound.
                    record_status = check_status_cursor.fetchone()
                    if record_status and record_status['deleted']:
                        logger.info("note_already_trashed")
                        return True
                    raise

                if current_db_version != expected_version:
                    raise ConflictError(  # noqa: TRY003, TRY301
                        f"Soft delete for Note ID {note_id} failed: version mismatch (db has {current_db_version}, client expected {expected_version}).",
                        entity="notes", entity_id=note_id
                    )

                note = conn.execute(
                    "SELECT title, content FROM notes WHERE id = ?",
                    (note_id,),
                ).fetchone()

                cursor = conn.execute(query, params)

                if cursor.rowcount == 0:
                    check_again_cursor = conn.execute(f"SELECT version, deleted FROM notes WHERE id = ?{owner_clause}", (note_id,) + owner_params)  # nosec B608 - fixed owner SQL fragments; values stay bound.
                    final_state = check_again_cursor.fetchone()
                    if not final_state:
                        msg = f"Note ID {note_id} disappeared."
                    elif final_state['deleted']:
                        logger.info("note_trashed_concurrently")
                        return True
                    elif final_state['version'] != expected_version:
                        msg = f"Note ID {note_id} version changed to {final_state['version']} concurrently."
                    else:
                        msg = f"Soft delete for note ID {note_id} (expected v{expected_version}) affected 0 rows."
                    raise ConflictError(msg, entity="notes", entity_id=note_id)  # noqa: TRY301

                self._tombstone_provenance(note_id, conn)
                self._invalidate_note_clipper_sidecars(note_id, conn=conn, deleted=True)
                self._ctx.db.note_graph_projection_store.mark_lifecycle(
                    note_id=note_id,
                    source_version=next_version_val,
                    conn=conn,
                )
                self._advance_studio_lifecycle(conn, note_id=note_id, deleted=True)
                self._mark_note_semantic_tombstone(
                    conn,
                    dataset_id=semantic_dataset_id,
                    note_id=note_id,
                    title=str(note["title"]),
                    content=str(note["content"]),
                    content_version=next_version_val,
                )
                self._ctx.db.note_graph_suggestion_store.invalidate_for_note_change(
                    note_id=note_id,
                    conn=conn,
                )
                logger.info("note_trashed")
                return True
        except ConflictError:
            raise
        except CharactersRAGDBError:
            logger.error("note_trash_failed")
            raise

    def _delete_note_row(self, conn: Any, note_id: str, version: int) -> None:
        """Roll back dependent cleanup if the locked note could not be removed."""
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        cursor = conn.execute(
            f"DELETE FROM notes WHERE id = ? AND version = ?{owner_clause}",  # nosec B608 - fixed owner filter
            (note_id, version) + owner_params,
        )
        if cursor.rowcount != 1:
            raise ConflictError("Version mismatch deleting note", entity="notes", identifier=note_id)  # noqa: TRY003

    def delete_note(
        self,
        note_id: str,
        expected_version: int | None = None,
        hard_delete: bool = False,
        semantic_dataset_id: str | None = None,
    ) -> bool:
        """Delete a note and its dependent state at the same locked version."""
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        now = self._ctx.utc_now_iso()
        try:
            with self._ctx.transaction() as conn:
                lock_clause = " FOR UPDATE" if self._ctx.backend_type == BackendType.POSTGRESQL else ""
                row = conn.execute(f"SELECT id, version, deleted, title, content FROM notes WHERE id = ?{owner_clause}{lock_clause}", (note_id,) + owner_params).fetchone()  # nosec B608 - fixed owner/lock SQL fragments; values stay bound.
                if not row:
                    return False
                self._ctx.require_owner_row(conn, "notes", note_id, self._ctx.client_id, include_deleted=True)
                cur_ver = int(row["version"])
                deleted = bool(row["deleted"])
                if deleted and not hard_delete:
                    return True
                if expected_version is not None and cur_ver != expected_version:
                    raise ConflictError("Version mismatch deleting note", entity="notes", identifier=note_id)  # noqa: TRY003, TRY301
                if hard_delete:
                    projection_store = self._ctx.db.note_graph_projection_store
                    deleted_title = projection_store.get_note_title(note_id, conn=conn)
                    self._mark_note_semantic_tombstone(
                        conn,
                        dataset_id=semantic_dataset_id,
                        note_id=note_id,
                        title=str(row["title"]),
                        content=str(row["content"]),
                        content_version=cur_ver + 1,
                        hard_delete=True,
                    )
                    self._delete_note_clipper_sidecars(note_id, conn=conn)
                    conn.execute("DELETE FROM note_studio_documents WHERE note_id = ?", (note_id,))
                    self._delete_note_row(conn, note_id, cur_ver)
                    # [[Title]] links that resolved here fall back to another note or go unresolved.
                    projection_store.refresh_title_referrers((deleted_title,), conn=conn)
                    return True
                deleted_val = True if self._ctx.backend_type == BackendType.POSTGRESQL else 1
                rc = conn.execute(
                    "UPDATE notes SET deleted = ?, last_modified = ?, version = ?, client_id = ? "
                    f"WHERE id = ? AND version = ? AND deleted = 0{owner_clause}",  # nosec B608 - fixed owner SQL fragments; values stay bound.
                    (deleted_val, now, cur_ver + 1, self._ctx.client_id, note_id, cur_ver) + owner_params,
                ).rowcount
                if rc != 1:
                    raise ConflictError("Version mismatch deleting note", entity="notes", identifier=note_id)  # noqa: TRY003, TRY301
                self._tombstone_provenance(note_id, conn)
                self._invalidate_note_clipper_sidecars(note_id, conn=conn, deleted=True)
                self._ctx.db.note_graph_projection_store.mark_lifecycle(
                    note_id=note_id,
                    source_version=cur_ver + 1,
                    conn=conn,
                )
                self._advance_studio_lifecycle(conn, note_id=note_id, deleted=True)
                self._mark_note_semantic_tombstone(
                    conn,
                    dataset_id=semantic_dataset_id,
                    note_id=note_id,
                    title=str(row["title"]),
                    content=str(row["content"]),
                    content_version=cur_ver + 1,
                )
                self._ctx.db.note_graph_suggestion_store.invalidate_for_note_change(
                    note_id=note_id,
                    conn=conn,
                )
                return True
        except BackendDatabaseError as e:
            raise CharactersRAGDBError(f"Failed to delete note: {e}") from e  # noqa: TRY003
        except sqlite3.Error as e:
            raise CharactersRAGDBError(f"Failed to delete note: {e}") from e  # noqa: TRY003

    def _table_exists(self, conn: Any, table_name: str) -> bool:
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            row = conn.execute(
                "SELECT 1 FROM information_schema.tables WHERE table_schema = current_schema() AND table_name = ?",
                (table_name,),
            ).fetchone()
            return row is not None
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        return row is not None

    def _column_exists(self, conn: Any, table_name: str, column_name: str) -> bool:
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            row = conn.execute(
                "SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = ? AND column_name = ?",
                (table_name, column_name),
            ).fetchone()
            return row is not None
        sqlite_pragmas = {
            "task_events": "PRAGMA table_info(task_events)",
            "note_tasks": "PRAGMA table_info(note_tasks)",
            "note_studio_documents": "PRAGMA table_info(note_studio_documents)",
        }
        pragma = sqlite_pragmas.get(table_name)
        if pragma is None:
            return False
        rows = conn.execute(pragma).fetchall()
        return any(str(r["name"] if isinstance(r, dict) or hasattr(r, "keys") else r[1]) == column_name for r in rows)

    def _resolve_purge_dependent_schema(self, conn: Any) -> dict[str, bool]:
        """Inspect optional dependent tables/columns once per purge transaction."""
        has_task_events = self._table_exists(conn, "task_events")
        has_note_tasks = self._table_exists(conn, "note_tasks")
        has_note_studio_documents = self._table_exists(conn, "note_studio_documents")
        return {
            "has_task_events": has_task_events,
            "task_events_has_owner_user_id": (
                has_task_events and self._column_exists(conn, "task_events", "owner_user_id")
            ),
            "task_events_has_corrects_activity_id": (
                has_task_events and self._column_exists(conn, "task_events", "corrects_activity_id")
            ),
            "has_note_tasks": has_note_tasks,
            "note_tasks_has_owner_user_id": (
                has_note_tasks and self._column_exists(conn, "note_tasks", "owner_user_id")
            ),
            "has_note_attachments": self._table_exists(conn, "note_attachments"),
            "has_note_graph_suggestions": self._table_exists(conn, "note_graph_suggestions"),
            "has_note_graph_suggestion_runs": self._table_exists(conn, "note_graph_suggestion_runs"),
            "has_note_studio_documents": has_note_studio_documents,
            "note_studio_documents_has_owner_user_id": (
                has_note_studio_documents and self._column_exists(conn, "note_studio_documents", "owner_user_id")
            ),
        }

    def _purge_note_restricted_dependents(
        self,
        note_id: str,
        *,
        conn: Any,
        schema_info: dict[str, bool] | None = None,
    ) -> None:
        """Delete tenant-scoped ON DELETE RESTRICT / NO ACTION child records before hard-deleting a trashed note."""
        info = schema_info if schema_info is not None else self._resolve_purge_dependent_schema(conn)
        tenant_id = str(self._ctx.client_id)
        if info["has_task_events"]:
            if info["task_events_has_owner_user_id"]:
                if info["task_events_has_corrects_activity_id"]:
                    if info["has_note_tasks"] and info["note_tasks_has_owner_user_id"]:
                        conn.execute(
                            "UPDATE task_events SET corrects_activity_id = NULL "
                            "WHERE owner_user_id = ? AND ("
                            "  note_id = ? "
                            "  OR corrects_activity_id IN ("
                            "    SELECT id FROM task_events WHERE owner_user_id = ? AND ("
                            "      note_id = ? OR task_id IN ("
                            "        SELECT id FROM note_tasks WHERE note_id = ? AND owner_user_id = ?"
                            "      )"
                            "    )"
                            "  )"
                            ")",
                            (tenant_id, note_id, tenant_id, note_id, note_id, tenant_id),
                        )
                    else:
                        conn.execute(
                            "UPDATE task_events SET corrects_activity_id = NULL "
                            "WHERE owner_user_id = ? AND ("
                            "  note_id = ? "
                            "  OR corrects_activity_id IN ("
                            "    SELECT id FROM task_events WHERE note_id = ? AND owner_user_id = ?"
                            "  )"
                            ")",
                            (tenant_id, note_id, note_id, tenant_id),
                        )
                if info["has_note_tasks"] and info["note_tasks_has_owner_user_id"]:
                    conn.execute(
                        "DELETE FROM task_events WHERE owner_user_id = ? AND ("
                        "  note_id = ? OR task_id IN ("
                        "    SELECT id FROM note_tasks WHERE note_id = ? AND owner_user_id = ?"
                        "  )"
                        ")",
                        (tenant_id, note_id, note_id, tenant_id),
                    )
                else:
                    conn.execute(
                        "DELETE FROM task_events WHERE note_id = ? AND owner_user_id = ?",
                        (note_id, tenant_id),
                    )
            else:
                if info["task_events_has_corrects_activity_id"]:
                    conn.execute(
                        "UPDATE task_events SET corrects_activity_id = NULL "
                        "WHERE client_id = ? AND ("
                        "  note_id = ? "
                        "  OR corrects_activity_id IN ("
                        "    SELECT id FROM task_events WHERE note_id = ? AND client_id = ?"
                        "  )"
                        ")",
                        (tenant_id, note_id, note_id, tenant_id),
                    )
                conn.execute(
                    "DELETE FROM task_events WHERE note_id = ? AND client_id = ?",
                    (note_id, tenant_id),
                )
        if info["has_note_attachments"]:
            conn.execute(
                "DELETE FROM note_attachments WHERE note_id = ? AND client_id = ?",
                (note_id, tenant_id),
            )
        if info["has_note_graph_suggestions"]:
            conn.execute(
                "DELETE FROM note_graph_suggestions WHERE owner_user_id = ? AND (source_note_id = ? OR target_note_id = ?)",
                (tenant_id, note_id, note_id),
            )
        if info["has_note_graph_suggestion_runs"]:
            conn.execute(
                "DELETE FROM note_graph_suggestion_runs WHERE source_note_id = ? AND owner_user_id = ?",
                (note_id, tenant_id),
            )
        if info["has_note_studio_documents"]:
            if info["note_studio_documents_has_owner_user_id"]:
                conn.execute(
                    "DELETE FROM note_studio_documents WHERE note_id = ? AND owner_user_id = ?",
                    (note_id, tenant_id),
                )
            else:
                conn.execute(
                    "DELETE FROM note_studio_documents WHERE note_id = ? AND EXISTS ("
                    "  SELECT 1 FROM notes WHERE id = ? AND client_id = ?"
                    ")",
                    (note_id, note_id, tenant_id),
                )

    def purge_deleted_note(
        self,
        note_id: str,
        expected_version: int,
        semantic_dataset_id: str | None = None,
    ) -> bool:
        """Permanently purge a single soft-deleted note with optimistic concurrency."""
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        try:
            with self._ctx.transaction() as conn:
                lock_clause = " FOR UPDATE" if self._ctx.backend_type == BackendType.POSTGRESQL else ""
                row = conn.execute(
                    f"SELECT id, version, deleted, title, content FROM notes WHERE id = ?{owner_clause}{lock_clause}",  # nosec B608 - fixed owner/lock SQL fragments; values stay bound.
                    (note_id,) + owner_params,
                ).fetchone()
                if not row:
                    return False
                self._ctx.require_owner_row(conn, "notes", note_id, self._ctx.client_id, include_deleted=True)
                cur_ver = int(row["version"])
                if not bool(row["deleted"]):
                    raise ConflictError(
                        "Move the note to Trash before permanently deleting it.",
                        entity="notes",
                        entity_id=note_id,
                    )
                if cur_ver != int(expected_version):
                    raise ConflictError(
                        f"Permanent delete for Note ID {note_id} failed: version mismatch (db has {cur_ver}, client expected {expected_version}).",
                        entity="notes",
                        entity_id=note_id,
                    )
                schema_info = self._resolve_purge_dependent_schema(conn)
                projection_store = self._ctx.db.note_graph_projection_store
                deleted_title = projection_store.get_note_title(note_id, conn=conn)
                self._mark_note_semantic_tombstone(
                    conn,
                    dataset_id=semantic_dataset_id,
                    note_id=note_id,
                    title=str(row["title"]),
                    content=str(row["content"]),
                    content_version=cur_ver + 1,
                    hard_delete=True,
                )
                self._delete_note_clipper_sidecars(note_id, conn=conn)
                self._purge_note_restricted_dependents(note_id, conn=conn, schema_info=schema_info)
                self._delete_note_row(conn, note_id, cur_ver)
                projection_store.refresh_title_referrers((deleted_title,), conn=conn)
                return True
        except ConflictError:
            raise
        except BackendDatabaseError as e:
            raise CharactersRAGDBError(f"Failed to purge deleted note: {e}") from e
        except sqlite3.Error as e:
            raise CharactersRAGDBError(f"Failed to purge deleted note: {e}") from e

    def empty_notes_trash(
        self,
        semantic_dataset_id: str | None = None,
        *,
        purged_ids_out: list[str] | None = None,
    ) -> int:
        """Permanently purge all soft-deleted notes owned by the current client."""
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        deleted_val = True if self._ctx.backend_type == BackendType.POSTGRESQL else 1
        try:
            with self._ctx.transaction() as conn:
                lock_clause = " FOR UPDATE" if self._ctx.backend_type == BackendType.POSTGRESQL else ""
                rows = conn.execute(
                    f"SELECT id, version, title, content FROM notes WHERE deleted = ?{owner_clause}{lock_clause}",  # nosec B608 - fixed owner/lock SQL fragments; values stay bound.
                    (deleted_val,) + owner_params,
                ).fetchall()
                if not rows:
                    return 0
                schema_info = self._resolve_purge_dependent_schema(conn)
                projection_store = self._ctx.db.note_graph_projection_store
                deleted_titles: list[str] = []
                purged_ids: list[str] = []
                for row in rows:
                    nid = str(row["id"])
                    cur_ver = int(row["version"])
                    deleted_title = projection_store.get_note_title(nid, conn=conn)
                    if deleted_title:
                        deleted_titles.append(deleted_title)
                    self._mark_note_semantic_tombstone(
                        conn,
                        dataset_id=semantic_dataset_id,
                        note_id=nid,
                        title=str(row["title"]),
                        content=str(row["content"]),
                        content_version=cur_ver + 1,
                        hard_delete=True,
                    )
                    self._delete_note_clipper_sidecars(nid, conn=conn)
                    self._purge_note_restricted_dependents(nid, conn=conn, schema_info=schema_info)
                    conn.execute(
                        f"DELETE FROM notes WHERE id = ?{owner_clause}",  # nosec B608 - fixed owner SQL fragments; values stay bound.
                        (nid,) + owner_params,
                    )
                    purged_ids.append(nid)
                if deleted_titles:
                    projection_store.refresh_title_referrers(tuple(deleted_titles), conn=conn)
                if purged_ids_out is not None:
                    purged_ids_out.extend(purged_ids)
                return len(rows)
        except BackendDatabaseError as e:
            raise CharactersRAGDBError(f"Failed to empty notes trash: {e}") from e
        except sqlite3.Error as e:
            raise CharactersRAGDBError(f"Failed to empty notes trash: {e}") from e

    def list_trash_purge_candidates(
        self,
        older_than: str | None = None,
        limit: int | None = None,
        after: tuple[Any, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return ``{"id", "version", "last_modified"}`` for the current owner's notes in Trash, oldest first.

        Trash keeps no ``deleted_at``. A soft delete stamps ``last_modified``, and
        a note in Trash changes again only when it is restored or a Sync tombstone
        restamps it, so ``last_modified`` is when it went to Trash (or later).

        Args:
            older_than: ISO 8601 instant. When given, only notes trashed before it
                are returned. On SQLite the column mixes the app's
                ``2026-01-02T03:04:05.678Z`` with ``CURRENT_TIMESTAMP``'s
                ``2026-01-02 03:04:05``, which do not compare as text, so both
                sides go through ``julianday``. On PostgreSQL the column is
                ``timestamptz``.
            limit: Maximum number of notes; ``None`` returns them all.
            after: ``(last_modified, id)`` of the last note of the previous page,
                as this method returned them. Only notes after it in this order
                are returned, so a caller paging through Trash moves past notes it
                left in place.

        Returns:
            One dict per note with its ``id``, its current ``version`` (the
            version a guarded purge expects) and its ``last_modified``.
        """
        is_postgres = self._ctx.backend_type == BackendType.POSTGRESQL
        params: list[Any] = [self._deleted_value(True)]
        age_clause = ""
        if older_than is not None:
            age_clause = (
                " AND last_modified < CAST(? AS TIMESTAMPTZ)"
                if is_postgres
                else " AND julianday(last_modified) < julianday(?)"
            )
            params.append(str(older_than))
        if after is not None:
            after_modified, after_id = after
            if is_postgres:
                age_clause += " AND (last_modified, id) > (CAST(? AS TIMESTAMPTZ), ?)"
                modified_text = after_modified.isoformat() if hasattr(after_modified, "isoformat") else after_modified
                params.extend([str(modified_text), str(after_id)])
            else:
                age_clause += (
                    " AND (julianday(last_modified) > julianday(?)"
                    " OR (julianday(last_modified) = julianday(?) AND id > ?))"
                )
                params.extend([str(after_modified), str(after_modified), str(after_id)])
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        params.extend(owner_params)
        order_column = "last_modified" if is_postgres else "julianday(last_modified)"
        limit_clause = ""
        if limit is not None:
            limit_clause = " LIMIT ?"
            params.append(max(0, int(limit)))
        query = (
            f"SELECT id, version, last_modified FROM notes WHERE deleted = ?{age_clause}{owner_clause} "  # nosec B608 - fixed SQL fragments; values stay bound.
            f"ORDER BY {order_column} ASC, id ASC{limit_clause}"
        )
        cursor = self._ctx.execute_query(query, tuple(params), read_only=True)
        return [
            {"id": str(row["id"]), "version": int(row["version"]), "last_modified": row["last_modified"]}
            for row in cursor.fetchall()
        ]

    def restore_note(
        self,
        note_id: str,
        expected_version: int,
        semantic_dataset_id: str | None = None,
    ) -> bool | None:
        """
        Restores a soft-deleted note using optimistic locking.

        Sets the ``deleted`` flag to 0, updates ``last_modified``, increments ``version``,
        and sets ``client_id``. The operation succeeds only if ``expected_version`` matches
        the current database version and the note is currently deleted.

        If the note is already active (not deleted), the method considers
        this a success and returns True (idempotency).

        Args:
            note_id: The ID of the note to restore.
            expected_version: The version number the client expects the record to have.

        Returns:
            True if the restore was successful or if the note was already active.

        Raises:
            ConflictError: If the note is not found, or if ``expected_version`` does
                           not match, or if a concurrent modification prevents the update.
            CharactersRAGDBError: For other database-related errors.
        """
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        now = self._ctx.utc_now_iso()
        next_version_val = expected_version + 1

        query = f"UPDATE notes SET deleted = 0, last_modified = ?, version = ?, client_id = ? WHERE id = ? AND version = ? AND deleted = 1{owner_clause}"  # nosec B608
        params = (now, next_version_val, self._ctx.client_id, note_id, expected_version) + owner_params

        try:
            with self._ctx.transaction() as conn:
                # First check if record exists at all
                check_cursor = conn.execute(f"SELECT deleted, version, title, content FROM notes WHERE id = ?{owner_clause}", (note_id,) + owner_params)  # nosec B608 - fixed owner SQL fragments; values stay bound.
                record_status = check_cursor.fetchone()

                if not record_status:
                    raise ConflictError(  # noqa: TRY003, TRY301
                        f"Note ID {note_id} not found.",
                        entity="notes", entity_id=note_id
                    )

                # If already active, return success (idempotent)
                if not record_status['deleted']:
                    logger.info("note_already_active")
                    return True

                # Check version matches
                current_db_version = record_status['version']
                if current_db_version != expected_version:
                    raise ConflictError(  # noqa: TRY003, TRY301
                        f"Restore for Note ID {note_id} failed: version mismatch (db has {current_db_version}, client expected {expected_version}).",
                        entity="notes", entity_id=note_id
                    )

                cursor = conn.execute(query, params)

                if cursor.rowcount == 0:
                    # Race condition: Record changed between pre-check and UPDATE.
                    check_again_cursor = conn.execute(f"SELECT version, deleted FROM notes WHERE id = ?{owner_clause}", (note_id,) + owner_params)  # nosec B608 - fixed owner SQL fragments; values stay bound.
                    final_state = check_again_cursor.fetchone()
                    msg = f"Restore for Note ID {note_id} (expected v{expected_version}) affected 0 rows."
                    if not final_state:
                        msg = f"Note ID {note_id} disappeared before restore (expected deleted version {expected_version})."
                    elif not final_state['deleted']:
                        # If it got restored by another process. Consider this success.
                        logger.info("note_restored_concurrently")
                        return True
                    elif final_state['version'] != expected_version:
                        msg = f"Restore for Note ID {note_id} failed: version changed to {final_state['version']} concurrently (expected {expected_version})."
                    else:
                        msg = f"Restore for Note ID {note_id} (expected version {expected_version}) affected 0 rows for an unknown reason after passing initial checks."
                    raise ConflictError(msg, entity="notes", entity_id=note_id)  # noqa: TRY301

                self._invalidate_note_clipper_sidecars(note_id, conn=conn, deleted=False)
                self._ctx.db.note_graph_projection_store.mark_lifecycle(
                    note_id=note_id,
                    source_version=next_version_val,
                    conn=conn,
                )
                self._advance_studio_lifecycle(conn, note_id=note_id, deleted=False)
                self._mark_note_semantic_dirty(
                    conn,
                    dataset_id=semantic_dataset_id,
                    note_id=note_id,
                    title=str(record_status["title"]),
                    content=str(record_status["content"]),
                    content_version=next_version_val,
                )
                logger.info("note_restored")
                return True
        except ConflictError:
            raise
        except BackendDatabaseError as e:
            logger.error("note_restore_backend_error")
            raise CharactersRAGDBError(f"Backend error during restore: {e}") from e  # noqa: TRY003
        except CharactersRAGDBError:
            logger.error("note_restore_failed")
            raise

    # ------------------------------------------------------------------
    # Note search
    # ------------------------------------------------------------------

    def note_text_indexed(self, search_term: str) -> bool:
        """Whether the notes index matches any live note for search box text.

        When it matches none, text searches and their totals match every word as a
        substring instead (``note_search_substring_filter``). Deciding once per query,
        not per page, keeps every page and the total on the same rule.
        """
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            tsquery = postgres_note_search_tsquery(search_term)
            if not tsquery:
                return False
            owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id, "n")
            query = (
                f"SELECT 1 AS hit FROM notes n WHERE n.deleted = FALSE{owner_clause} "  # nosec B608 - owner clause is fixed SQL
                "AND n.notes_fts_tsv @@ to_tsquery('english', ?) LIMIT 1"
            )
            return self._ctx.execute_query(query, (*owner_params, tsquery)).fetchone() is not None
        query = (
            "SELECT 1 AS hit FROM notes_fts JOIN notes AS main ON notes_fts.rowid = main.rowid "
            "WHERE notes_fts MATCH ? AND main.deleted = 0 LIMIT 1"
        )
        return self._ctx.execute_query(query, (sqlite_note_search_match(search_term),)).fetchone() is not None

    def search_notes(
        self,
        search_term: str,
        limit: int = 10,
        offset: int = 0,
        *,
        match_any: bool = False,
        sort_by: str | None = None,
        sort_order: str | None = None,
        pinned_first: bool = False,
    ) -> list[dict[str, Any]]:
        """Search note text with the search box rules of ``note_search_phrases``; RAG (``match_any``) wants any word.

        Results come in relevance order (bm25 / ts_rank, then most recently
        modified). ``sort_by`` ``last_modified``, ``created_at`` or ``title``
        with ``sort_order`` orders the whole result in SQL instead (NL-07), and
        ``pinned_first`` then puts pinned notes first (NL-10). Relevance order
        ignores ``pinned_first``.
        """
        # ponytail: bound questions to 64 lexical terms; semantic expansion stays in RAG.
        self._require_deletion_authority()
        terms = list(dict.fromkeys(re.findall(r"\w+", search_term[:MAX_FTS_QUERY_LENGTH])))[:64] if match_any else []
        if match_any and not terms:
            return []
        # Debug: Log FTS table state to help diagnose E2E test failures
        # Only run for SQLite; PostgreSQL uses tsvector columns, not a notes_fts table.
        if self._ctx.backend_type == BackendType.SQLITE:
            try:
                fts_count = self._ctx.execute_query("SELECT COUNT(*) as cnt FROM notes_fts").fetchone()
                notes_count = self._ctx.execute_query("SELECT COUNT(*) as cnt FROM notes WHERE deleted = 0").fetchone()
                logger.debug(
                    f"search_notes: term='{search_term[:50] if search_term else ''}' notes_fts_count={fts_count['cnt'] if fts_count else 0} "
                    f"notes_count={notes_count['cnt'] if notes_count else 0}"
                )
            except _CHACHA_NONCRITICAL_EXCEPTIONS as diag_err:
                logger.debug(f"search_notes diagnostic query failed: {diag_err}")

        if self._ctx.backend_type == BackendType.POSTGRESQL:
            if not search_term or not str(search_term).strip():
                logger.debug("Empty notes search term; returning no results.")
                return []
            owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id, "n")
            sort_select, order_clause = self._note_search_order(
                sort_by,
                sort_order,
                "n",
                "ORDER BY rank DESC, n.last_modified DESC, n.id ASC",
                pinned_first=pinned_first,
            )
            fallback_select, fallback_order = self._note_search_order(
                sort_by, sort_order, "n", "ORDER BY n.last_modified DESC, n.id ASC", pinned_first=pinned_first
            )
            if match_any:
                tsquery = " | ".join(f"'{term}'" for term in terms)
                fallback_match = " OR ".join(["n.title ILIKE ? OR n.content ILIKE ?"] * len(terms))
                fallback_values = tuple(value for term in terms for value in ["%" + term.replace("_", "\\_") + "%"] * 2)
            else:
                # An empty tsquery sends the search box straight to the substring match below.
                tsquery = postgres_note_search_tsquery(search_term) if self.note_text_indexed(search_term) else ""
                fallback_match, substring_params = note_search_substring_filter(search_term, "n", "ILIKE")
                fallback_values = tuple(substring_params)
            fallback_query = """
                SELECT n.*{fallback_select}
                FROM notes n
                WHERE n.deleted = FALSE{owner_clause}
                  AND ({fallback_match})
                {fallback_order}
                LIMIT ? OFFSET ?
            """.format_map(
                locals()
            )  # nosec B608
            fallback_params = (*owner_params, *fallback_values, limit, offset)
            if not tsquery:
                logger.debug("Notes search term normalized to empty tsquery for input '{}'", search_term)
                cursor = self._ctx.execute_query(fallback_query, fallback_params)
                return [dict(row) for row in cursor.fetchall()]

            query = """
                SELECT n.*, ts_rank(n.notes_fts_tsv, to_tsquery('english', ?)) AS rank{sort_select}
                FROM notes n
                WHERE n.deleted = FALSE{owner_clause}
                  AND n.notes_fts_tsv @@ to_tsquery('english', ?)
                {order_clause}
                LIMIT ? OFFSET ?
            """.format_map(
                locals()
            )  # nosec B608
            try:
                cursor = self._ctx.execute_query(query, (tsquery, *owner_params, tsquery, limit, offset))
                rows = cursor.fetchall()
                if rows or not match_any:  # the search box chose its rule up front (note_text_indexed)
                    return [dict(row) for row in rows]
                # Fallback: if FTS vectors are missing/stale, use ILIKE search.
                cursor = self._ctx.execute_query(fallback_query, fallback_params)
                return [dict(row) for row in cursor.fetchall()]
            except CharactersRAGDBError as exc:
                logger.error("PostgreSQL FTS search failed for notes term '{}': {}", search_term, exc)
                raise

        if not match_any and not self.note_text_indexed(search_term):
            substring_match, substring_params = note_search_substring_filter(search_term, "main", "LIKE")
            _, substring_order = self._note_search_order(
                sort_by,
                sort_order,
                "main",
                "ORDER BY main.last_modified DESC, main.id ASC",
                pinned_first=pinned_first,
            )
            query = """
                SELECT main.*
                FROM notes AS main
                WHERE main.deleted = 0
                  AND ({substring_match})
                {substring_order}
                LIMIT ? OFFSET ?
                """.format_map(locals())  # nosec B608 - fixed SQL; values stay bound.
            cursor = self._ctx.execute_query(query, (*substring_params, limit, offset))
            return [dict(row) for row in cursor.fetchall()]

        safe_search_term = (
            " OR ".join(f'"{term}"' for term in terms) if match_any else sqlite_note_search_match(search_term)
        )
        _, order_clause = self._note_search_order(
            sort_by,
            sort_order,
            "main",
            "ORDER BY bm25_score, main.last_modified DESC, main.id ASC",
            pinned_first=pinned_first,
        )

        query = """
                SELECT main.*, bm25(notes_fts) AS bm25_score
                FROM notes_fts
                JOIN notes AS main ON notes_fts.rowid = main.rowid
                WHERE notes_fts MATCH ?
                  AND main.deleted = 0
                {order_clause}
                LIMIT ? OFFSET ?
                """.format_map(locals())  # nosec B608 - whitelisted ORDER BY; values stay bound.
        try:
            cursor = self._ctx.execute_query(query, (safe_search_term, limit, offset))
            return [dict(row) for row in cursor.fetchall()]
        except CharactersRAGDBError as e:
            logger.error(f"Error searching notes for '{search_term}': {e}")
            raise

    def note_search_snippets(self, search_term: str, note_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        """Return a short, highlighted body excerpt for each note on a search page (NL-07).

        Reads only the owner's live notes among ``note_ids``, matched with the
        same phrase (SQLite) or tsquery (PostgreSQL) as ``search_notes``. Each
        value is a list of ``{"text", "match"}`` segments (see
        ``note_search_snippet_segments``). A note whose body has no match, such
        as a title-only hit, is left out.
        """
        self._require_deletion_authority()
        term = str(search_term or "").strip()
        ids = list(dict.fromkeys(str(note_id) for note_id in note_ids if note_id))[:_SNIPPET_MAX_NOTES]
        if not term or not ids:
            return {}
        placeholders = ", ".join(["?"] * len(ids))
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            tsquery = postgres_note_search_tsquery(term)
            if not tsquery:
                return {}
            owner_clause, owner_params = self._owner_filter("n")
            options = (
                f"StartSel={_SNIPPET_OPEN}, StopSel={_SNIPPET_CLOSE}, MaxWords={_SNIPPET_TOKENS}, "
                f"MinWords={_SNIPPET_TOKENS // 2}, MaxFragments=1"
            )
            # The note's own marker characters are removed before marking.
            query = (
                "SELECT n.id AS id, ts_headline('english', translate(LEFT(n.content, ?), ?, ''), "  # nosec B608
                "to_tsquery('english', ?), ?) "
                f"AS marked FROM notes n WHERE n.deleted = FALSE{owner_clause} AND n.id IN ({placeholders})"
            )
            params: tuple[Any, ...] = (
                _SNIPPET_SOURCE_MAX_CHARS,
                _SNIPPET_MARKERS,
                tsquery,
                options,
                *owner_params,
                *ids,
            )
        else:
            phrase = sqlite_note_search_match(term)
            # Column 1 is the body; the title already shows in the row. The
            # unmarked copy tells inserted markers from the note's own.
            query = (
                "SELECT main.id AS id, snippet(notes_fts, 1, ?, ?, ?, ?) AS marked, "  # nosec B608
                "snippet(notes_fts, 1, '', '', ?, ?) AS plain "
                "FROM notes_fts JOIN notes AS main ON notes_fts.rowid = main.rowid "
                f"WHERE notes_fts MATCH ? AND main.deleted = 0 AND main.id IN ({placeholders})"
            )
            params = (
                _SNIPPET_OPEN,
                _SNIPPET_CLOSE,
                _SNIPPET_ELLIPSIS,
                _SNIPPET_TOKENS,
                _SNIPPET_ELLIPSIS,
                _SNIPPET_TOKENS,
                phrase,
                *ids,
            )
        rows = self._ctx.execute_query(query, params, read_only=True).fetchall()
        snippets: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            marked = row["marked"]
            if self._ctx.backend_type != BackendType.POSTGRESQL:
                marked = _keep_inserted_snippet_markers(marked, row["plain"])
            segments = note_search_snippet_segments(marked)
            if segments:
                snippets[str(row["id"])] = segments
        return snippets

    @staticmethod
    def _escape_like(value: str) -> str:
        return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    def _title_match_sql(self) -> tuple[str, str, tuple[str, ...]]:
        """Return the case-insensitive title match operator and the owner filter."""

        # SQLite LIKE ignores ASCII case; PostgreSQL needs ILIKE.
        operator = "ILIKE" if self._ctx.backend_type == BackendType.POSTGRESQL else "LIKE"
        owner_clause, owner_params = self._owner_filter()
        return operator, owner_clause, owner_params

    def _owner_filter(self, alias: str = "") -> tuple[str, tuple[str, ...]]:
        """Return the PostgreSQL owner predicate for this db's client (empty on SQLite)."""

        return self._ctx.owner_filter(self._ctx.client_id, alias)

    def find_live_title(self, title: str) -> dict[str, Any] | None:
        """Return the identity of one exact live title in this note library."""
        params: tuple[str, ...]
        self._require_deletion_authority()
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            query = "SELECT id, title FROM notes WHERE title = ? AND client_id = ? AND deleted = FALSE LIMIT 1"
            params = (title, self._ctx.client_id)
        else:
            query = "SELECT id, title FROM notes WHERE title = ? AND deleted = 0 LIMIT 1"
            params = (title,)
        row = self._ctx.execute_query(query, params, read_only=True).fetchone()
        return dict(row) if row else None

    def search_note_titles(self, search_term: str, limit: int = 10, offset: int = 0) -> list[dict[str, Any]]:
        """Find live notes whose title contains ``search_term`` (case-insensitive).

        Used for ``[[wikilink]]`` autocomplete across the whole library. Titles
        that start with the term sort first, then the most recently modified.
        LIKE wildcards in the term match literally.
        """

        self._require_deletion_authority()
        term = str(search_term or "").strip()
        if not term:
            return []
        operator, owner_clause, owner_params = self._title_match_sql()
        escaped = self._escape_like(term)
        query = (
            f"SELECT * FROM notes WHERE deleted = ? AND title {operator} ? ESCAPE '\\'{owner_clause} "  # nosec B608
            f"ORDER BY CASE WHEN title {operator} ? ESCAPE '\\' THEN 0 ELSE 1 END, "  # nosec B608
            "last_modified DESC, id ASC LIMIT ? OFFSET ?"
        )
        params = (
            self._deleted_value(False),
            f"%{escaped}%",
            *owner_params,
            f"{escaped}%",
            limit,
            offset,
        )
        cursor = self._ctx.execute_query(query, params)
        return [dict(row) for row in cursor.fetchall()]

    def count_note_titles_matching(self, search_term: str) -> int:
        """Count live notes whose title contains ``search_term`` (case-insensitive)."""

        term = str(search_term or "").strip()
        if not term:
            return 0
        operator, owner_clause, owner_params = self._title_match_sql()
        query = (
            f"SELECT COUNT(*) AS cnt FROM notes WHERE deleted = ? AND title {operator} ? ESCAPE '\\'{owner_clause}"  # nosec B608
        )
        row = self._ctx.execute_query(
            query,
            (self._deleted_value(False), f"%{self._escape_like(term)}%", *owner_params),
        ).fetchone()
        return int(row["cnt"]) if row else 0

    def _active_keyword_ids_by_identity(self, tokens: list[str], keyword_table: str) -> dict[str, list[int]]:
        """Map each token's ``normalize_keyword_identity`` to every active keyword id with it.

        SQL cannot compare the identity (NFC plus casefold): SQLite's LOWER() and NOCASE
        fold ASCII only, so a stored "Éclair" never matched "éclair", and Postgres LOWER()
        misses ß/SS. As Media does (TASK-13950.5), one lookup reads the case-insensitive
        SQL matches, which hold every ASCII row (an ASCII row's casefold is its
        lowercase), plus every row with a non-ASCII character, and Python compares the
        identities. Legacy rows that share an identity all count.
        """
        wanted = {normalize_keyword_identity(token) for token in tokens}
        postgres = self._ctx.backend_type == BackendType.POSTGRESQL
        values = [*tokens, *(wanted - set(tokens))]
        placeholders = ", ".join(["LOWER(?)" if postgres else "?"] * len(values))
        # SQLite's keyword column is NOCASE, so its IN folds ASCII case too.
        match = f"{'LOWER(keyword)' if postgres else 'keyword'} IN ({placeholders})"
        # ponytail: reads every non-ASCII keyword row; add a stored identity column if
        # non-ASCII vocabularies get large.
        non_ascii = "keyword ~ '[^[:ascii:]]'" if postgres else "keyword GLOB '*[^ -~]*'"
        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id)
        query = (
            f"SELECT id, keyword FROM {keyword_table} "  # nosec B608 - fixed SQL fragments; values stay bound.
            f"WHERE deleted = {'FALSE' if postgres else '0'} AND ({match} OR {non_ascii}){owner_clause}"
        )
        ids: dict[str, list[int]] = {}
        for row in self._ctx.execute_query(query, (*values, *owner_params)).fetchall():
            identity = normalize_keyword_identity(str(row["keyword"]))
            if identity in wanted:
                ids.setdefault(identity, []).append(int(row["id"]))
        return ids

    def _keyword_token_filter(
        self,
        tokens: list[str],
        match: str,
        keyword_table: str,
        required_tokens: list[str] | None = None,
    ) -> tuple[str, list[Any]]:
        """Build the keyword-token predicate for a notes search (NL-N1).

        Tokens match keywords by ``normalize_keyword_identity``: exactly, ignoring
        case on every backend. ``match="any"`` keeps a note that has at least one
        of the tokens; ``match="all"`` keeps only a note that has every token. The
        caller joins ``nk`` (note_keywords) and ``n`` (notes). The keyword ids come
        from the owner's active keywords, so they carry the owner and deleted filters.

        ``required_tokens`` must all match too, whatever ``match`` is (NL-12): the
        tags a view implies, such as the Inbox's "captured".
        """
        if match not in ("all", "any"):
            raise ValueError(f"Unsupported keyword match mode: {match!r}")
        required = list(required_tokens or [])
        if not tokens:
            tokens, match, required = required, "all", []
        found = self._active_keyword_ids_by_identity([*tokens, *required], keyword_table)
        groups = [found.get(normalize_keyword_identity(token), []) for token in tokens]
        if match == "all" and not all(groups):
            return "1 = 0", []
        groups = [ids for ids in groups if ids]
        if not groups:
            return "1 = 0", []
        all_ids = [keyword_id for ids in groups for keyword_id in ids]
        clause = f"nk.keyword_id IN ({', '.join(['?'] * len(all_ids))})"
        params: list[Any] = list(all_ids)
        if match == "all" and len(groups) > 1:
            for ids in groups:
                clause += (
                    " AND EXISTS (SELECT 1 FROM note_keywords nk2 WHERE nk2.note_id = n.id "
                    f"AND nk2.keyword_id IN ({', '.join(['?'] * len(ids))}))"
                )
                params.extend(ids)
        for token in required:
            ids = found.get(normalize_keyword_identity(token), [])
            if not ids:
                return "1 = 0", []
            clause += (
                " AND EXISTS (SELECT 1 FROM note_keywords nk3 WHERE nk3.note_id = n.id "
                f"AND nk3.keyword_id IN ({', '.join(['?'] * len(ids))}))"
            )
            params.extend(ids)
        return clause, params

    def _note_substring_filter(self, search_term: str | None) -> tuple[str, list[str]]:
        """``note_search_substring_filter`` for alias ``n`` on this backend; a no-op filter without text."""
        if search_term is None:
            return "1 = 1", []
        like = "ILIKE" if self._ctx.backend_type == BackendType.POSTGRESQL else "LIKE"
        return note_search_substring_filter(str(search_term), "n", like)

    def search_notes_with_keywords(
        self,
        search_term: str | None,
        keyword_tokens: list[str],
        limit: int = 10,
        offset: int = 0,
        match: str = "all",
        *,
        sort_by: str | None = None,
        sort_order: str | None = None,
        required_tokens: list[str] | None = None,
        pinned_first: bool = False,
    ) -> list[dict[str, Any]]:
        """Search notes with an optional FTS query and keyword-token filter.

        Tokens match keywords exactly (case-insensitive); ``match`` is "all"
        (every token, the default) or "any" (at least one). ``required_tokens``
        must all match as well, whatever ``match`` is (NL-12). With a query the
        order is relevance; tokens alone list the most recently modified first.
        ``sort_by``/``sort_order`` order the whole result in SQL instead, as
        in ``search_notes`` (NL-07), with ``pinned_first`` as there (NL-10).
        Tokens alone have no best match, so their default order is a plain
        ``last_modified`` sort and ``pinned_first`` applies to it as well.
        """
        self._require_deletion_authority()
        tokens = dedupe_keywords(t for t in keyword_tokens if isinstance(t, str))
        required = dedupe_keywords(t for t in (required_tokens or []) if isinstance(t, str))
        if not tokens and not required:
            if not search_term or not str(search_term).strip():
                return []
            return self.search_notes(
                search_term=str(search_term),
                limit=limit,
                offset=offset,
                sort_by=sort_by,
                sort_order=sort_order,
                pinned_first=pinned_first,
            )

        keyword_table = self._ctx.map_table("keywords")
        like_clause, like_params = self._keyword_token_filter(tokens, match, keyword_table, required)
        has_query = bool(search_term and str(search_term).strip())
        # Text the index cannot match falls back to substrings, which carry no rank (note_text_indexed).
        ranked = has_query and self.note_text_indexed(str(search_term))
        substring_match, substring_params = self._note_substring_filter(search_term if has_query and not ranked else None)
        if not ranked and (sort_by is None or str(sort_by).strip().lower() == NOTE_SEARCH_RELEVANCE_SORT):
            sort_by, sort_order = "last_modified", "desc"
        # ``n.id`` breaks ties, so pages never overlap or skip notes.
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            relevance_clause = "ORDER BY rank DESC, n.last_modified DESC, n.id ASC"
        else:
            relevance_clause = "ORDER BY bm25(notes_fts), n.last_modified DESC, n.id ASC"
        sort_select, order_clause = self._note_search_order(
            sort_by, sort_order, "n", relevance_clause, pinned_first=pinned_first
        )

        if self._ctx.backend_type == BackendType.POSTGRESQL:
            note_scope, note_owner_params = self._ctx.owner_filter(self._ctx.client_id, "n")
            keyword_scope, keyword_owner_params = self._ctx.owner_filter(self._ctx.client_id, "k")
            if ranked:
                tsquery = postgres_note_search_tsquery(str(search_term))
                if not tsquery:
                    logger.debug("Notes search term normalized to empty tsquery for input '{}'", search_term)
                    return []
                query = """
                    SELECT DISTINCT n.*, ts_rank(n.notes_fts_tsv, to_tsquery('english', ?)) AS rank{sort_select}
                    FROM notes n
                    JOIN note_keywords nk ON n.id = nk.note_id
                    JOIN {keyword_table} k ON k.id = nk.keyword_id
                    WHERE n.deleted = FALSE{note_scope}{keyword_scope}
                      AND k.deleted = FALSE
                      AND n.notes_fts_tsv @@ to_tsquery('english', ?)
                      AND ({like_clause})
                    {order_clause}
                    LIMIT ? OFFSET ?
                """.format_map(
                    locals()
                )  # nosec B608
                params = (tsquery, *note_owner_params, *keyword_owner_params, tsquery, *like_params, limit, offset)
            else:
                query = """
                    SELECT DISTINCT n.*{sort_select}
                    FROM notes n
                    JOIN note_keywords nk ON n.id = nk.note_id
                    JOIN {keyword_table} k ON k.id = nk.keyword_id
                    WHERE n.deleted = FALSE{note_scope}{keyword_scope}
                      AND k.deleted = FALSE
                      AND ({substring_match})
                      AND ({like_clause})
                    {order_clause}
                    LIMIT ? OFFSET ?
                """.format_map(
                    locals()
                )  # nosec B608
                params = (*note_owner_params, *keyword_owner_params, *substring_params, *like_params, limit, offset)
            cursor = self._ctx.execute_query(query, params)
            return [dict(row) for row in cursor.fetchall()]

        if ranked:
            safe_search_term = sqlite_note_search_match(search_term)
            query = """
                    SELECT DISTINCT n.*
                    FROM notes_fts
                    JOIN notes AS n ON notes_fts.rowid = n.rowid
                    JOIN note_keywords nk ON n.id = nk.note_id
                    JOIN {keyword_table} k ON k.id = nk.keyword_id
                    WHERE notes_fts MATCH ?
                      AND n.deleted = 0
                      AND k.deleted = 0
                      AND ({like_clause})
                    {order_clause}
                    LIMIT ? OFFSET ?
                    """.format_map(locals())  # nosec B608
            params = (safe_search_term, *like_params, limit, offset)
        else:
            query = """
                    SELECT DISTINCT n.*
                    FROM notes n
                    JOIN note_keywords nk ON n.id = nk.note_id
                    JOIN {keyword_table} k ON k.id = nk.keyword_id
                    WHERE n.deleted = 0
                      AND k.deleted = 0
                      AND ({substring_match})
                      AND ({like_clause})
                    {order_clause}
                    LIMIT ? OFFSET ?
                    """.format_map(locals())  # nosec B608
            params = (*substring_params, *like_params, limit, offset)

        cursor = self._ctx.execute_query(query, params)
        return [dict(row) for row in cursor.fetchall()]

    def count_notes_matching_keywords(
        self,
        search_term: str | None,
        keyword_tokens: list[str],
        match: str = "all",
        *,
        required_tokens: list[str] | None = None,
    ) -> int:
        """Return the total active notes matching an optional FTS query and keyword-token filter.

        Uses the same exact, ``match``-mode and ``required_tokens`` rules as
        ``search_notes_with_keywords``.
        """
        tokens = dedupe_keywords(t for t in keyword_tokens if isinstance(t, str))
        required = dedupe_keywords(t for t in (required_tokens or []) if isinstance(t, str))
        if not tokens and not required:
            if not search_term or not str(search_term).strip():
                return 0
            return self._ctx.db.count_notes_matching(str(search_term))

        keyword_table = self._ctx.map_table("keywords")
        like_clause, like_params = self._keyword_token_filter(tokens, match, keyword_table, required)
        has_query = bool(search_term and str(search_term).strip())
        ranked = has_query and self.note_text_indexed(str(search_term))  # as search_notes_with_keywords decides
        substring_match, substring_params = self._note_substring_filter(search_term if has_query and not ranked else None)

        if self._ctx.backend_type == BackendType.POSTGRESQL:
            note_scope, note_owner_params = self._ctx.owner_filter(self._ctx.client_id, "n")
            keyword_scope, keyword_owner_params = self._ctx.owner_filter(self._ctx.client_id, "k")
            if ranked:
                tsquery = postgres_note_search_tsquery(str(search_term))
                if not tsquery:
                    logger.debug("Notes search term normalized to empty tsquery for input '{}'", search_term)
                    return 0
                query = """
                    SELECT COUNT(DISTINCT n.id) AS cnt
                    FROM notes n
                    JOIN note_keywords nk ON n.id = nk.note_id
                    JOIN {keyword_table} k ON k.id = nk.keyword_id
                    WHERE n.deleted = FALSE{note_scope}{keyword_scope}
                      AND k.deleted = FALSE
                      AND n.notes_fts_tsv @@ to_tsquery('english', ?)
                      AND ({like_clause})
                """.format_map(
                    locals()
                )  # nosec B608
                params = (*note_owner_params, *keyword_owner_params, tsquery, *like_params)
            else:
                query = """
                    SELECT COUNT(DISTINCT n.id) AS cnt
                    FROM notes n
                    JOIN note_keywords nk ON n.id = nk.note_id
                    JOIN {keyword_table} k ON k.id = nk.keyword_id
                    WHERE n.deleted = FALSE{note_scope}{keyword_scope}
                      AND k.deleted = FALSE
                      AND ({substring_match})
                      AND ({like_clause})
                """.format_map(
                    locals()
                )  # nosec B608
                params = (*note_owner_params, *keyword_owner_params, *substring_params, *like_params)
            cursor = self._ctx.execute_query(query, params)
            row = cursor.fetchone()
            return int(row["cnt"]) if row else 0

        if ranked:
            safe_search_term = sqlite_note_search_match(search_term)
            query = """
                    SELECT COUNT(DISTINCT n.id) AS cnt
                    FROM notes_fts
                    JOIN notes AS n ON notes_fts.rowid = n.rowid
                    JOIN note_keywords nk ON n.id = nk.note_id
                    JOIN {keyword_table} k ON k.id = nk.keyword_id
                    WHERE notes_fts MATCH ?
                      AND n.deleted = 0
                      AND k.deleted = 0
                      AND ({like_clause})
                    """.format_map(locals())  # nosec B608
            params = (safe_search_term, *like_params)
        else:
            query = """
                    SELECT COUNT(DISTINCT n.id) AS cnt
                    FROM notes n
                    JOIN note_keywords nk ON n.id = nk.note_id
                    JOIN {keyword_table} k ON k.id = nk.keyword_id
                    WHERE n.deleted = 0
                      AND k.deleted = 0
                      AND ({substring_match})
                      AND ({like_clause})
                    """.format_map(locals())  # nosec B608
            params = (*substring_params, *like_params)

        cursor = self._ctx.execute_query(query, params)
        row = cursor.fetchone()
        return int(row["cnt"]) if row else 0

    # ------------------------------------------------------------------
    # Note <-> Keyword links
    # ------------------------------------------------------------------

    def link_note_to_keyword(self, note_id: str, keyword_id: int) -> bool:  # note_id is str
        return self._ctx.db.manage_link("note_keywords", "note_id", note_id, "keyword_id", keyword_id, "link", owner_client_id=self._ctx.client_id)

    def unlink_note_from_keyword(self, note_id: str, keyword_id: int) -> bool:  # note_id is str
        return self._ctx.db.manage_link("note_keywords", "note_id", note_id, "keyword_id", keyword_id, "unlink", owner_client_id=self._ctx.client_id)

    def unlink_note_to_keyword(self, note_id: str, keyword_id: int) -> bool:  # pragma: no cover - compat alias
        """Backward-compatible alias for the extracted facade delegation typo."""
        return self.unlink_note_from_keyword(note_id, keyword_id)

    def get_keywords_for_note(self, note_id: str) -> list[dict[str, Any]]:  # note_id is str
        owner_clause, owner_params = self._ctx.keyword_link_filter("note_keywords", "nk", owner_client_id=self._ctx.client_id)
        keyword_table = self._ctx.map_table("keywords")
        order_clause = self._ctx.case_insensitive_order_clause("k.keyword")
        query = """
                SELECT k.* \
                FROM {keyword_table} k \
                         JOIN note_keywords nk ON k.id = nk.keyword_id
                WHERE nk.note_id = ? \
                  AND k.deleted = 0{owner_clause} \
                {order_clause}
                """.format_map(locals())  # nosec B608
        cursor = self._ctx.execute_query(query, (note_id,) + owner_params, read_only=True)
        return [dict(row) for row in cursor.fetchall()]

    def get_keywords_for_notes(self, note_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        """Return keywords for multiple notes as a map of note_id -> keywords list."""
        if not note_ids:
            return {}
        owner_clause, owner_params = self._ctx.keyword_link_filter("note_keywords", "nk", owner_client_id=self._ctx.client_id)
        keyword_table = self._ctx.map_table("keywords")
        order_clause = self._ctx.case_insensitive_order_clause("k.keyword")
        out: dict[str, list[dict[str, Any]]] = {nid: [] for nid in note_ids}
        # SQLite has a default variable cap of 999; keep a buffer to be safe.
        max_vars = 900
        for start in range(0, len(note_ids), max_vars):
            batch = note_ids[start:start + max_vars]
            placeholders = ",".join(["?"] * len(batch))
            query = """
                    SELECT nk.note_id AS note_id, k.* \
                    FROM {keyword_table} k \
                             JOIN note_keywords nk ON k.id = nk.keyword_id
                    WHERE nk.note_id IN ({placeholders}) \
                      AND k.deleted = 0{owner_clause} \
                    {order_clause}
                    """.format_map(locals())  # nosec B608
            cursor = self._ctx.execute_query(query, tuple(batch) + owner_params, read_only=True)
            rows = cursor.fetchall()
            for row in rows:
                record = dict(row)
                note_id = record.pop("note_id", None)
                if not note_id:
                    continue
                out.setdefault(note_id, []).append(record)
        return out

    def get_notes_for_keyword(self, keyword_id: int, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        self._require_deletion_authority()
        owner_clause, owner_params = self._ctx.keyword_link_filter("note_keywords", "nk", owner_client_id=self._ctx.client_id)
        query = """
                SELECT n.* \
                FROM notes n \
                         JOIN note_keywords nk ON n.id = nk.note_id
                WHERE nk.keyword_id = ? \
                  AND n.deleted = 0{owner_clause}
                ORDER BY n.last_modified DESC LIMIT ? \
                OFFSET ? \
                """.format_map(locals())  # nosec B608
        cursor = self._ctx.execute_query(query, (keyword_id,) + owner_params + (limit, offset))
        return [dict(row) for row in cursor.fetchall()]

    def get_note_counts_for_keywords(self, keyword_ids: list[int] | None = None) -> dict[int, int]:
        """Return active-note usage counts keyed by keyword ID."""
        normalized_ids: list[int] = []
        if keyword_ids:
            seen = set()
            for raw in keyword_ids:
                try:
                    value = int(raw)
                except (TypeError, ValueError):
                    continue
                if value <= 0 or value in seen:
                    continue
                seen.add(value)
                normalized_ids.append(value)

        keyword_table = self._ctx.map_table("keywords")
        notes_table = self._ctx.map_table("notes")
        keyword_filter = ""
        params: list[Any] = []
        if normalized_ids:
            placeholders = ", ".join(["?"] * len(normalized_ids))
            keyword_filter = f" AND nk.keyword_id IN ({placeholders})"
            params.extend(normalized_ids)

        deleted_note_value = "FALSE" if self._ctx.backend_type == BackendType.POSTGRESQL else "0"
        deleted_keyword_value = "FALSE" if self._ctx.backend_type == BackendType.POSTGRESQL else "0"

        owner_clause, owner_params = self._ctx.owner_filter(self._ctx.client_id, "n")
        keyword_clause, keyword_params = self._ctx.owner_filter(self._ctx.client_id, "k")
        params.extend(owner_params + keyword_params)
        query = """
            SELECT nk.keyword_id AS keyword_id, COUNT(DISTINCT nk.note_id) AS note_count
            FROM note_keywords nk
            JOIN {notes_table} n ON n.id = nk.note_id
            JOIN {keyword_table} k ON k.id = nk.keyword_id
            WHERE n.deleted = {deleted_note_value}
              AND k.deleted = {deleted_keyword_value}
              {keyword_filter}{owner_clause}{keyword_clause}
            GROUP BY nk.keyword_id
        """.format_map(locals())  # nosec B608

        cursor = self._ctx.execute_query(query, tuple(params) if params else None, read_only=True)
        out: dict[int, int] = {}
        for row in cursor.fetchall():
            try:
                keyword_id_val = int(row["keyword_id"])
                out[keyword_id_val] = int(row["note_count"] or 0)
            except (TypeError, ValueError):
                continue
        return out

    def _invalidate_note_clipper_sidecars(
        self,
        note_id: str,
        *,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        deleted: bool,
    ) -> None:
        deleted_value = True if self._ctx.backend_type == BackendType.POSTGRESQL else 1
        active_value = False if self._ctx.backend_type == BackendType.POSTGRESQL else 0
        flag_value = deleted_value if deleted else active_value
        now = self._ctx.utc_now_iso()

        owner_clause = "client_id = ? AND " if self._ctx.backend_type == BackendType.POSTGRESQL else ""
        owner_params: tuple[Any, ...] = (self._ctx.client_id,) if owner_clause else ()
        document = conn.execute(
            f"SELECT clip_id FROM note_clipper_documents WHERE {owner_clause}note_id = ?",  # nosec B608
            (*owner_params, note_id),
        ).fetchone()
        if document is None:
            return
        clip_id = document["clip_id"]
        conn.execute(
            f"UPDATE note_clipper_documents SET deleted = ?, last_modified = ? "  # nosec B608
            f"WHERE {owner_clause}clip_id = ?",
            (flag_value, now, *owner_params, clip_id),
        )
        conn.execute(
            f"UPDATE note_clipper_workspace_placements SET deleted = ?, last_modified = ? "  # nosec B608
            f"WHERE {owner_clause}clip_id = ?",
            (flag_value, now, *owner_params, clip_id),
        )

    def _delete_note_clipper_sidecars(self, note_id: str, *, conn: sqlite3.Connection) -> None:
        owner_clause = "client_id = ? AND " if self._ctx.backend_type == BackendType.POSTGRESQL else ""
        owner_params: tuple[Any, ...] = (self._ctx.client_id,) if owner_clause else ()
        document = conn.execute(
            f"SELECT clip_id FROM note_clipper_documents WHERE {owner_clause}note_id = ?",  # nosec B608
            (*owner_params, note_id),
        ).fetchone()
        if document is None:
            conn.execute(
                f"DELETE FROM note_clipper_workspace_placements "  # nosec B608
                f"WHERE {owner_clause}source_note_id = ?",
                (*owner_params, note_id),
            )
            return
        clip_id = document["clip_id"]
        conn.execute(
            f"DELETE FROM note_clipper_workspace_placements WHERE {owner_clause}clip_id = ?",  # nosec B608
            (*owner_params, clip_id),
        )
        conn.execute(
            f"DELETE FROM note_clipper_documents WHERE {owner_clause}clip_id = ?",  # nosec B608
            (*owner_params, clip_id),
        )
