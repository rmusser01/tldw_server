# ChaChaNotes_DB.py
# Description: DB Library for Character Cards, Chats, and Notes.
#
from __future__ import annotations

"""
ChaChaNotes_DB.py
-----------------

A comprehensive SQLite-based library for managing data related to character cards,
chat conversations, messages, notes, keywords, and their interconnections.

This library provides a structured approach to database interactions, including:
- Schema management with versioning.
- Thread-safe database connections using `threading.local`.
- CRUD (Create, Read, Update, Delete) operations for all major entities.
- Optimistic locking for concurrent update and delete operations using a `version` field.
- Soft deletion for records, preserving data history.
- Full-Text Search (FTS5) capabilities for character cards, conversations, messages,
  notes, keywords, and keyword collections, primarily managed by SQL triggers.
- Automated change tracking via a `sync_log` table, largely populated by SQL triggers,
  with manual logging for linking table modifications.
- A transaction context manager for safe and explicit transaction handling.
- Custom exceptions for database-specific errors, schema issues, input validation,
  and concurrency conflicts.

Key entities managed:
- Character Cards: Detailed profiles for characters.
- Conversations: Chat sessions, potentially linked to characters.
- Messages: Individual messages within conversations, supporting text and images.
- Notes: Free-form text notes.
- Keywords: Tags or labels that can be associated with conversations, notes, and collections.
- Keyword Collections: Groupings of keywords.

The library requires a `client_id` upon initialization, which is used to attribute
changes in the `sync_log` and in individual records.
"""
# Imports
import enum
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import queue  # noqa: E402
import re  # noqa: E402
import sqlite3  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import uuid  # noqa: E402
from collections.abc import Iterable, Iterator, Mapping, Sequence
from configparser import ConfigParser  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402
from functools import cached_property, wraps
from pathlib import Path  # noqa: E402
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Protocol, TypeAlias, cast, overload

from loguru import logger  # noqa: E402

if TYPE_CHECKING:
    from typing import Concatenate, ParamSpec, TypeVar

    from tldw_Server_API.app.api.v1.schemas.quizzes import OsceQuizExportV2
    from tldw_Server_API.app.core.Chat.assistant_startup import AssistantStartup
    from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import (
        PostgreSQLBackend,
        PostgreSQLConnectionPool,
    )
    from tldw_Server_API.app.core.DB_Management.chacha.character_store import CharacterStore
    from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext
    from tldw_Server_API.app.core.DB_Management.chacha.conversation_store import ConversationStore
    from tldw_Server_API.app.core.DB_Management.chacha.keyword_store import KeywordStore
    from tldw_Server_API.app.core.DB_Management.chacha.message_store import (
        MAX_CHAT_ATTACHMENT_READ_BYTES,
        MessageStore,
    )
    from tldw_Server_API.app.core.DB_Management.chacha.note_store import NoteStore
    from tldw_Server_API.app.core.DB_Management.chacha.persona_state_store import PersonaStateStore
    from tldw_Server_API.app.core.DB_Management.chacha.task_store import TaskConnection

    _Store = TypeVar("_Store")
    _Params = ParamSpec("_Params")
    _Result = TypeVar("_Result")

    def _store_signature(
        method: Callable[Concatenate[_Store, _Params], _Result],
    ) -> Callable[Concatenate[CharactersRAGDB, _Params], _Result]:
        """The runtime delegate replaces the store receiver and forwards the remaining arguments."""
        raise NotImplementedError


try:  # Prefer psycopg v3 sql helper, fall back to psycopg2 if available
    from psycopg import sql as psycopg_sql
except ImportError:  # pragma: no cover - compatibility fallback
    try:
        from psycopg2 import sql as psycopg_sql  # type: ignore
    except ImportError:  # pragma: no cover - driver not installed
        psycopg_sql = None  # type: ignore
#
# Third-Party Libraries
#
# Local Imports
#
import contextlib  # noqa: E402

from tldw_Server_API.app.core.config import load_comprehensive_config  # noqa: E402
from tldw_Server_API.app.core.DB_Management.backends.base import (  # noqa: E402
    BackendType,
    DatabaseBackend,
    DatabaseConfig,
    QueryResult,
    UniqueConstraintError,  # noqa: F401 -- re-exported for compatibility, chacha.context imports it from here
)
from tldw_Server_API.app.core.DB_Management.backends.base import (  # noqa: E402
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.backends.factory import (  # noqa: E402
    DatabaseBackendFactory,
    release_managed_backend,
)
from tldw_Server_API.app.core.DB_Management.backends.fts_translator import FTSQueryTranslator  # noqa: E402
from tldw_Server_API.app.core.DB_Management.backends.publication_control import (  # noqa: E402
    PublicationControlError,
    guard_publication_lifecycle,
)
from tldw_Server_API.app.core.DB_Management.backends.query_utils import (  # noqa: E402
    normalise_params,
    prepare_backend_many_statement,
    transform_sqlite_query_for_postgres,
)
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import (  # noqa: E402
    SQLiteBackend,
    SQLiteConnectionPool,
)
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (  # noqa: E402
    ChaChaOperation,
    ClosedChaChaOperationError,
    ConnectionState,
    ExternalConnection,
    chacha_operation,
    current_connection_state,
)
from tldw_Server_API.app.core.DB_Management.content_backend import get_content_backend  # noqa: E402
from tldw_Server_API.app.core.DB_Management.db_errors import (
    NotFoundError,  # noqa: E402,F401 -- re-exported for compatibility, Chat persistence and Buddy import it from here
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths  # noqa: E402
from tldw_Server_API.app.core.DB_Management.sqlite_policy import begin_immediate_if_needed  # noqa: E402
from tldw_Server_API.app.core.Flashcards.scheduler_fsrs import (  # noqa: E402
    FsrsSettingsError,
    build_fsrs_next_interval_previews,
    normalize_fsrs_settings,
    simulate_fsrs_review_transition,
)
from tldw_Server_API.app.core.Flashcards.scheduler_sm2 import (  # noqa: E402
    SchedulerSettingsError,
    build_next_interval_previews,
    coerce_queue_state,
    normalize_scheduler_settings,
    simulate_review_transition,
)
from tldw_Server_API.app.core.Utils.iso_datetime import utc_iso_sort_key
from tldw_Server_API.app.core.Utils.sync_wire.notes_moodboard_studio_contract import (
    NotesMoodboardStudioContractError,
    notes_moodboard_note_object_hash,
    notes_moodboard_object_hash,
    parse_notes_moodboard_note_v1,
    parse_notes_moodboard_v1,
    placement_object_id,
)
from tldw_Server_API.app.core.Utils.sync_wire.notes_moodboard_studio_contract import (
    canonical_json_bytes as canonical_moodboard_studio_json_bytes,
)
from tldw_Server_API.app.core.Utils.sync_wire.notes_moodboard_studio_contract import (
    legacy_source_diagnostic as moodboard_studio_legacy_source_diagnostic,
)

#
########################################################################################################################
#
# Functions:

_SUPPORTED_FLASHCARD_SCHEDULERS = {"sm2_plus", "fsrs"}
_SUPPORTED_NOTE_STUDIO_TEMPLATE_TYPES = {"lined", "grid", "cornell"}
_SUPPORTED_NOTE_STUDIO_HANDWRITING_MODES = {"off", "accented"}
_FLASHCARD_REVIEW_SESSION_STATUSES = frozenset({"active", "completed", "abandoned"})
_FLASHCARD_REVIEW_MODES = frozenset({"due", "cram"})
_FLASHCARD_REVIEW_SESSION_TIMEOUT = timedelta(minutes=30)
_FLASHCARD_REVIEW_SESSION_JSON_FIELDS = ["source_bundle_json"]
_FLASHCARD_SQLITE_FTS_COLUMN_ALIASES = {
    "front": "front_search",
    "back": "back_search",
    "notes": "notes_search",
}
_SUPPORTED_WEB_CLIPPER_DESTINATIONS = {"note", "workspace", "both"}
_SUPPORTED_WEB_CLIPPER_OUTCOME_STATES = {"saved", "saved_with_warnings", "partially_saved", "failed"}
_SUPPORTED_WEB_CLIPPER_ENRICHMENT_TYPES = {"ocr", "vlm"}
_FLASHCARD_TEMPLATE_FIELD_NAMES = ("front_template", "back_template", "notes_template", "extra_template")
_FLASHCARD_TEMPLATE_TOKEN_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_DECK_VISIBILITIES = frozenset({"private", "team", "org", "public"})
_DECK_SHARE_ROLES = frozenset({"owner", "editor", "viewer"})


def _coerce_scheduler_type(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    return normalized if normalized in _SUPPORTED_FLASHCARD_SCHEDULERS else "sm2_plus"


def _normalize_deck_visibility(value: Any) -> str:
    normalized = str(value or "private").strip().lower()
    if normalized not in _DECK_VISIBILITIES:
        raise InputError(
            "Invalid deck visibility. Must be one of: private, team, org, public"
        )
    return normalized


def _normalize_deck_share_role(value: Any) -> str:
    normalized = str(value or "viewer").strip().lower()
    if normalized not in _DECK_SHARE_ROLES:
        raise InputError("Invalid deck share role. Must be one of: owner, editor, viewer")
    return normalized


def _normalize_scheduler_settings_envelope(raw: Mapping[str, Any] | str | None) -> dict[str, Any]:
    if raw is None:
        source: dict[str, Any] = {}
    elif isinstance(raw, str):
        if not raw.strip():
            source = {}
        else:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise SchedulerSettingsError("scheduler_settings must be valid JSON") from exc
            if not isinstance(parsed, dict):
                raise SchedulerSettingsError("scheduler_settings must be a JSON object")
            source = parsed
    elif isinstance(raw, Mapping):
        source = dict(raw)
    else:
        raise SchedulerSettingsError("scheduler_settings must be a mapping or JSON string")

    if "sm2_plus" in source or "fsrs" in source:
        sm2_source = source.get("sm2_plus")
        fsrs_source = source.get("fsrs")
    else:
        sm2_source = source
        fsrs_source = None

    try:
        return {
            "sm2_plus": normalize_scheduler_settings(sm2_source),
            "fsrs": normalize_fsrs_settings(fsrs_source),
        }
    except FsrsSettingsError as exc:
        raise SchedulerSettingsError(str(exc)) from exc


def _simulate_scheduler_review_transition(
    card: Mapping[str, Any],
    *,
    scheduler_type: str,
    scheduler_settings_envelope: Mapping[str, Any],
    rating: int,
    now: datetime,
) -> dict[str, Any]:
    queue_state = coerce_queue_state(card)
    if scheduler_type == "fsrs" and queue_state == "review":
        return simulate_fsrs_review_transition(card, scheduler_settings_envelope["fsrs"], rating, now=now)
    return simulate_review_transition(card, scheduler_settings_envelope["sm2_plus"], rating, now=now)


def _build_scheduler_next_interval_previews(
    card: Mapping[str, Any],
    *,
    scheduler_type: str,
    scheduler_settings_envelope: Mapping[str, Any],
    now: datetime,
) -> dict[str, str]:
    queue_state = coerce_queue_state(card)
    if scheduler_type == "fsrs" and queue_state == "review":
        return build_fsrs_next_interval_previews(card, scheduler_settings_envelope["fsrs"], now=now)
    return build_next_interval_previews(card, scheduler_settings_envelope["sm2_plus"], now=now)


def _quiz_question_points(question: dict[str, Any]) -> int:
    """Treat negative point values in older question data as zero."""
    return max(0, int(question.get("points") or 0))


# --- Order-by validation helpers (defense in depth) ---
_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CHAT_GRAMMAR_VALIDATION_STATUSES = frozenset({"unchecked", "valid", "invalid"})

from tldw_Server_API.app.core.DB_Management.chacha.schema_sql import (  # noqa: E402,F401 -- publish the split schema constants on the legacy database interface
    RETIRED_SYNC_PLACEHOLDER_ASSISTANT_ID,
    RETIRED_SYNC_PLACEHOLDER_ASSISTANT_KIND,
)


# --- Custom Exceptions ---
class CharactersRAGDBError(Exception):
    """Base exception for CharactersRAGDB related errors."""
    pass


class KeywordPublicationCommittedCleanupError(CharactersRAGDBError):
    """Publication is durable, but the checkout had to be discarded."""


class SchemaError(CharactersRAGDBError):
    """Exception for schema version mismatches or migration failures."""
    pass


class InputError(ValueError):
    """Custom exception for input validation errors."""
    pass


class ConflictError(CharactersRAGDBError):
    """
    Indicates a conflict due to concurrent modification or unique constraint violation.

    This can occur if a record's version doesn't match an expected version during
    an update/delete operation (optimistic locking), or if an insert/update
    violates a unique constraint (e.g., duplicate name).

    Attributes:
        entity (Optional[str]): The type of entity involved in the conflict (e.g., "character_cards").
        entity_id (Any): The ID or unique identifier of the entity involved.
    """

    def __init__(
        self,
        message: str = "Conflict detected.",
        entity: str | None = None,
        entity_id: Any = None,
        identifier: Any = None,
    ):
        super().__init__(message)
        if entity_id is None and identifier is not None:
            entity_id = identifier
        self.entity = entity
        self.entity_id = entity_id

    def __str__(self):
        base = super().__str__()
        details = []
        if self.entity:
            details.append(f"Entity: {self.entity}")
        if self.entity_id:
            details.append(f"ID: {self.entity_id}")
        return f"{base} ({', '.join(details)})" if details else base


class NoteAlreadyExistsError(ConflictError):
    """An insert encountered an existing note with the requested ID."""


class KeywordPublicationBusyError(ConflictError):
    """A fresh keyword publication could not acquire its writer guard."""


class MergedKeywordIdentityConflict(ConflictError):
    """A participating writer attempted to reuse a merged keyword identity."""


class OwnerScopeRequiredError(CharactersRAGDBError):
    """A PostgreSQL owner-scoped helper was called with no owner and no opt-out."""

    def __init__(self, helper: str, table: str):
        super().__init__(f"{helper} needs an owner on PostgreSQL (table {table})")


class OwnerScope(enum.Enum):
    """Explicit opt-out from owner scoping on PostgreSQL.

    NOT_APPLICABLE: the table has no tenant ``client_id``, or a parent lock taken
    with the owner in this transaction already proved ownership.
    """

    NOT_APPLICABLE = "not_applicable"


def _owner_is_scoped(backend_type: Any, owner_client_id: str | OwnerScope | None, helper: str, table: str) -> bool:
    """Say whether to apply an owner predicate; raise on PostgreSQL when none was given."""
    if backend_type != BackendType.POSTGRESQL or owner_client_id is OwnerScope.NOT_APPLICABLE:
        return False
    if owner_client_id is None:
        raise OwnerScopeRequiredError(helper, table)
    return True


SOURCE_VIEW_MAX_COUNT = 100
SOURCE_VIEW_MAX_STATE_BYTES = 16 * 1024
SOURCE_VIEW_MIN_NAME_LENGTH = 1
SOURCE_VIEW_MAX_NAME_LENGTH = 120
SOURCE_VIEW_MAX_INTEGER = 2_147_483_647
SOURCE_VIEW_NAME_EXISTS = "source_view_name_exists"
SOURCE_VIEW_LIMIT_REACHED = "source_view_limit_reached"
SOURCE_VIEW_VERSION_CONFLICT = "source_view_version_conflict"
SOURCE_VIEW_NOT_FOUND = "source_view_not_found"


class WorkspaceSourceSavedViewConflictError(ConflictError):
    """Saved-view conflict with a stable code and non-sensitive metadata."""

    def __init__(self, code: str, metadata: Mapping[str, Any]) -> None:
        super().__init__("Workspace source saved view conflict.")
        self.code = code
        self.metadata = dict(metadata)


class WorkspaceSourceSavedViewNotFoundError(CharactersRAGDBError):
    """Scoped saved-view/workspace lookup failure without existence leakage."""

    code = SOURCE_VIEW_NOT_FOUND

    def __init__(self) -> None:
        super().__init__("Workspace source saved view not found.")
        self.metadata: dict[str, Any] = {}


class RestoreWindowExpiredError(ConflictError):
    """Raised when a soft-deleted character is outside the configured restore window."""

    def __init__(
        self,
        *,
        character_id: int,
        retention_days: int,
        deleted_at_iso: str,
        restore_expires_at_iso: str,
    ):
        message = (
            f"Restore window expired for character ID {character_id}. "
            f"This character was deleted at {deleted_at_iso} and can only be restored within "
            f"{retention_days} days."
        )
        super().__init__(
            message,
            entity="character_cards",
            entity_id=character_id,
        )
        self.retention_days = retention_days
        self.deleted_at_iso = deleted_at_iso
        self.restore_expires_at_iso = restore_expires_at_iso


_CHACHA_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    UnicodeDecodeError,
    json.JSONDecodeError,
    sqlite3.Error,
    BackendDatabaseError,
    CharactersRAGDBError,
    SchemaError,
    InputError,
    ConflictError,
)

_DROPPED_CHECKOUTS: queue.SimpleQueue[tuple[Any, Any, Any, int]] = queue.SimpleQueue()


class _LegacyCheckout:
    """Queue a legacy PostgreSQL checkout for return when its thread-local slot is dropped.

    Outside a ChaCha operation each thread keeps its checkout in the handle's
    ``threading.local``. psycopg's ``Connection.__del__`` skips pooled connections,
    so without this guard the checkout and its pool slot are lost with the slot.

    - Dropped on its owning thread (that thread's exit, which CPython finalizes on
      that thread, or that thread's own collection of the handle), the guard closes
      the connection, so a session left in a transaction does not keep its locks and
      snapshot, and queues it so the pool gets its slot back.
    - Dropped on any other thread (the handle collected elsewhere), it only queues
      the checkout, with a strong reference to its owner ``Thread``. The owner may
      be inside libpq on that connection: psycopg's C generators keep the raw
      ``PGconn*`` across yields and call libpq without the GIL, so closing or
      returning it from another thread would free it in use.
      ``_return_dropped_checkouts`` keeps such an entry queued while the owner
      ``is_alive()``. The reference is strong because a handle is cyclic garbage,
      and the collector clears weak references inside garbage before any
      finalizer runs (bpo-38006). So a collected handle used on a long-lived
      thread (the main thread, an executor thread) holds its pool slot until that
      thread exits, and a thread never seen to exit (a ``_DummyThread``) holds it
      for good; dev lost those slots anyway.
    - ``close_all_connections()`` keeps the ``threading.local`` on PostgreSQL, so it
      never drops another thread's slot. Another live thread's session then stays
      open, idle in a transaction if it left one, and keeps serving that thread
      until the thread closes it or exits; dev ended an idle one. That only
      happens in tests and shutdown, on a caller's own pool.
    - Each entry records the pid that queued it. A forked child inherits a copy of
      the queue, and its drain forgets the parent's entries untouched: they are the
      parent's sockets.
    """

    __slots__ = ("backend", "conn", "owner", "pid", "thread_id")

    def __init__(self, conn: Any, backend: Any) -> None:
        self.conn = conn
        self.backend = backend
        self.owner = threading.current_thread()  # strong: see the class docstring
        self.pid = os.getpid()
        self.thread_id = threading.get_ident()

    def disarm(self) -> None:
        """The checkout was returned or closed explicitly."""
        self.conn = None

    def __del__(self) -> None:
        # A finalizer must never raise, even at interpreter teardown with module globals gone.
        try:
            if self.conn is None or os.getpid() != self.pid:
                return  # disarmed, or a forked child: the parent still owns this session
            owner = self.owner
            if threading.get_ident() == self.thread_id:
                close = getattr(self.conn, "_close_legacy_checkout", self.conn.close)
                if close() is not False:
                    owner = None  # closed, so the drain may return it at once
            # Lock-free: a collection can run this on any thread, even one holding the
            # pool's own lock, so the pool's bookkeeping waits for _return_dropped_checkouts().
            _DROPPED_CHECKOUTS.put((self.backend, self.conn, owner, self.pid))
        except Exception:  # noqa: BLE001  # nosec B110
            pass  # nothing may escape a finalizer


def _disarm_legacy_checkout(state: Any) -> None:
    guard = getattr(state, "checkout_guard", None)
    if guard is not None:
        guard.disarm()
        state.checkout_guard = None


def _return_dropped_checkouts() -> None:
    """Return checkouts queued by _LegacyCheckout, outside any finalizer.

    An entry whose owner thread is still alive goes back on the queue: that thread may
    be inside libpq on the connection (see ``_LegacyCheckout``). An entry queued by
    another process (inherited across fork) is dropped untouched.
    """
    still_owned = []
    while True:
        try:
            entry = _DROPPED_CHECKOUTS.get_nowait()
        except queue.Empty:
            break
        backend, conn, owner, pid = entry
        if pid != os.getpid():
            continue  # the parent's socket: neither return nor close it here
        try:
            owner_alive = owner is not None and owner.is_alive()
        except AssertionError:  # a stopped _DummyThread asserts instead of answering
            owner_alive = False
        if owner_alive:
            still_owned.append(entry)
            continue
        try:
            backend.get_pool().return_connection(conn)
        except Exception as exc:  # noqa: BLE001 - keep draining; one bad return must not strand the rest
            logger.warning("Returning a dropped legacy checkout failed ({})", type(exc).__name__)
    for entry in still_owned:
        _DROPPED_CHECKOUTS.put(entry)


class BackendCursorAdapter:
    """Adapter exposing QueryResult via a cursor-like interface."""

    def __init__(self, result: QueryResult):
        self._result = result
        self._index = 0
        self.rowcount = result.rowcount
        self.lastrowid = result.lastrowid
        self.description = result.description

    def fetchall(self):
        return list(self._result.rows)

    def fetchone(self):
        if self._index >= len(self._result.rows):
            return None
        row = self._result.rows[self._index]
        self._index += 1
        return row

    def fetchmany(self, size: int | None = None):
        if size is None or size <= 0:
            size = len(self._result.rows) - self._index
        end = min(self._index + size, len(self._result.rows))
        rows = self._result.rows[self._index:end]
        self._index = end
        return list(rows)

    def __iter__(self):
        return iter(self._result.rows)

    def close(self):
        self._result = QueryResult(rows=[], rowcount=0)
        self.rowcount = 0
        self.lastrowid = None
        self.description = None


def _owned_database_call(method):
    """Keep the complete DB command, including transaction decisions, in use."""
    @wraps(method)
    def guarded(self, *args, **kwargs):
        state = self._connection_state()
        with state.use() if isinstance(state, ConnectionState) else contextlib.nullcontext():
            return method(self, *args, **kwargs)
    return guarded


def _owned_wrapper_call(method):
    """Reject escaped wrappers and retain a checkout through direct commands."""
    @wraps(method)
    def guarded(self, *args, **kwargs):
        state = self._operation_state
        if state is not None and current_connection_state(self._db) is not state:
            raise ClosedChaChaOperationError("The connection belongs to another ChaCha operation")
        with state.use() if state is not None else contextlib.nullcontext():
            if state is not None and state.conn is not self._connection:
                raise ClosedChaChaOperationError("The ChaCha checkout has been returned")
            return method(self, *args, **kwargs)
    return guarded


class BackendCursorWrapper:
    """Cursor wrapper that routes operations through the configured backend."""

    def __init__(
        self,
        db: CharactersRAGDB,
        connection,
        backend: DatabaseBackend,
        *,
        log_errors: bool = True,
        operation_owned: bool = True,
    ):
        self._db = db
        self._connection = connection
        self._backend = backend
        self._operation_state = (
            current_connection_state(db)
            if operation_owned and backend.backend_type == BackendType.POSTGRESQL
            else None
        )
        self._log_errors = log_errors
        self._result: QueryResult | None = None
        self._adapter: BackendCursorAdapter | None = None
        self.rowcount: int = -1
        self.lastrowid: int | None = None
        self.description: Sequence[Sequence[Any]] | None = None

    @_owned_wrapper_call
    def execute(self, query: str, params: tuple | list | dict | None = None):
        prepared_query, prepared_params = self._db._prepare_backend_statement(query, params)
        backend_options = {} if self._log_errors else {"log_errors": False}
        self._result = self._backend.execute(
            prepared_query,
            prepared_params,
            connection=self._connection,
            **backend_options,
        )
        self._adapter = BackendCursorAdapter(self._result)
        self.rowcount = self._result.rowcount
        self.lastrowid = self._result.lastrowid
        self.description = self._result.description
        return self

    @_owned_wrapper_call
    def executemany(self, query: str, params_list: list[tuple | list | dict]):
        prepared_query, prepared_params_list = self._db._prepare_backend_many_statement(query, params_list)
        self._result = self._backend.execute_many(
            prepared_query,
            prepared_params_list,
            connection=self._connection,
        )
        self._adapter = BackendCursorAdapter(self._result)
        self.rowcount = self._result.rowcount
        self.lastrowid = self._result.lastrowid
        self.description = self._result.description
        return self

    def fetchone(self) -> dict[str, Any] | None:
        if not self._adapter:
            return None
        row = self._adapter.fetchone()
        return dict(row) if row else None

    def fetchall(self) -> list[dict[str, Any]]:
        if not self._adapter:
            return []
        return [dict(row) for row in self._adapter.fetchall()]

    def fetchmany(self, size: int | None = None) -> list[dict[str, Any]]:
        if not self._adapter:
            return []
        rows = self._adapter.fetchmany(size)
        return [dict(row) for row in rows]

    def close(self):
        if self._adapter:
            self._adapter.close()
        self._result = None
        self._adapter = None
        self.rowcount = -1
        self.lastrowid = None
        self.description = None


class BackendConnectionWrapper:
    """Connection wrapper that returns backend-aware cursors."""

    def __init__(
        self,
        db: CharactersRAGDB,
        connection,
        backend: DatabaseBackend,
        *,
        operation_owned: bool = True,
    ):
        """Wrap a connection.

        Args:
            operation_owned: False for a connection the backend handed out directly
                (schema bootstrap/migration), which is never the current ChaCha
                operation's checkout and so must not be bound to that state.
        """
        self._db = db
        self._connection = connection
        self._backend = backend
        self._operation_owned = operation_owned
        self._operation_state = (
            current_connection_state(db)
            if operation_owned and backend.backend_type == BackendType.POSTGRESQL
            else None
        )

    @_owned_wrapper_call
    def cursor(self, *, log_errors: bool = True):
        if self._backend.backend_type == BackendType.SQLITE:
            return self._connection.cursor()
        return BackendCursorWrapper(
            self._db,
            self._connection,
            self._backend,
            log_errors=log_errors,
            operation_owned=self._operation_owned,
        )

    @_owned_wrapper_call
    def execute(self, query: str, params: tuple | list | dict | None = None):
        cursor = self.cursor()
        return cursor.execute(query, params)

    @_owned_wrapper_call
    def executemany(self, query: str, params_list: list[tuple | list | dict]):
        cursor = self.cursor()
        return cursor.executemany(query, params_list)

    @_owned_wrapper_call
    def executescript(self, script: str, *, log_errors: bool = True):
        guard_publication_lifecycle(self._connection)
        statements = [stmt.strip() for stmt in script.split(';') if stmt.strip()]
        cursor = self.cursor(log_errors=log_errors)
        for stmt in statements:
            cursor.execute(stmt)
        return cursor

    @_owned_wrapper_call
    def commit(self):
        return self._connection.commit()

    @_owned_wrapper_call
    def rollback(self):
        return self._connection.rollback()

    @property
    def in_transaction(self) -> bool:
        if self._backend.backend_type == BackendType.SQLITE:
            in_transaction: bool = self._connection.in_transaction
            return in_transaction
        state = self._operation_state
        if state is None and self._operation_owned:
            state = self._db._connection_state()
        status = getattr(getattr(self._connection, "info", None), "transaction_status", None)
        return bool(
            getattr(state, "tx_depth", 0)
            or getattr(self._backend, "_tx_depth")(self._connection)  # noqa: B009 - lazy duck typing
            or getattr(status, "name", None) != "IDLE"
        )

    def __getattr__(self, item):
        return getattr(self._connection, item)


class SupportsRawBackendConnection(Protocol):
    """Protocol for pooled backend connections handled outside sqlite3."""

    def close(self) -> Any: ...

    def commit(self) -> Any: ...

    def rollback(self) -> Any: ...

    def cursor(self) -> Any: ...


RawBackendConnection: TypeAlias = sqlite3.Connection | SupportsRawBackendConnection


class BackendManagedTransaction:
    """Context manager leveraging the backend's native transaction handling."""

    def __init__(
        self, db: CharactersRAGDB, *, preserve_existing: bool = False, publication_admission: Any = None
    ):
        self._db = db
        self._preserve_existing = preserve_existing
        self._publication_admission = publication_admission
        self._raw_conn: RawBackendConnection | None = None
        self._wrapper: BackendConnectionWrapper | None = None
        self._managed = False
        self._depth = 0
        self._claimed = False

    def __enter__(self):
        self._state = self._db._connection_state()
        self._use = self._state.use() if isinstance(self._state, ConnectionState) else contextlib.nullcontext()
        self._use.__enter__()
        try:
            # An operation's threads share this state: one transaction at a time (TASK-13899).
            self._claimed = isinstance(self._state, ConnectionState) and self._state.enter_transaction()
        except BaseException:
            self._use.__exit__(*sys.exc_info())
            raise
        self._depth = getattr(self._state, "tx_depth", 0)
        try:
            admission = self._publication_admission
            if admission is not None:
                self._raw_conn = admission.connection
                if self._depth or admission.connection.in_transaction:
                    raise InputError("Keyword publication requires a fresh transaction-free connection")
                admission.connection._publication_owner_begin(admission)
                self.conn = self._raw_conn
            else:
                self._raw_conn = self._db._get_thread_connection()
            self._managed = self._depth == 0
            backend = self._db._get_pinned_backend() or self._db.backend
            if self._preserve_existing:
                status = getattr(getattr(self._raw_conn, "info", None), "transaction_status", None)
                self._managed = bool(
                    self._managed
                    and getattr(status, "name", None) == "IDLE"
                    and getattr(backend, "_tx_depth")(self._raw_conn) == 0  # noqa: B009 - lazy duck typing
                )
            self._state.tx_depth = self._depth + 1
            self._wrapper = BackendConnectionWrapper(self._db, self._raw_conn, backend)
            return self._wrapper
        except BaseException:
            self._state.tx_depth = self._depth
            if self._claimed:
                self._state.leave_transaction()
            self._use.__exit__(*sys.exc_info())
            raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            admission = getattr(self._state, "publication_admission", None)
            if admission is not None:
                if exc_type is not None:
                    admission.rollback_only = True
                if self._publication_admission is admission and self._managed:
                    try:
                        return TransactionContextManager._exit_publication(self, exc_type)
                    except CharactersRAGDBError:
                        # A body conflict must not invite a retry when rollback could not be verified.
                        if exc_val is None or (
                            admission.native_outcome == "unknown" and isinstance(exc_val, ConflictError)
                        ):
                            raise
                        logger.error("Keyword publication settlement failed while preserving the primary body error")
                return False
            if self._managed and self._raw_conn is not None:
                if exc_type is None:
                    try:
                        self._raw_conn.commit()
                    except _CHACHA_NONCRITICAL_EXCEPTIONS as commit_exc:
                        logger.error(
                            'Commit failed for backend transaction on {}: {}',
                            self._db.db_path_str,
                            commit_exc,
                            exc_info=True,
                        )
                        try:
                            self._raw_conn.rollback()
                        except _CHACHA_NONCRITICAL_EXCEPTIONS as rollback_exc:  # noqa: BLE001
                            logger.error(
                                'Rollback after commit failure also failed on {}: {}',
                                self._db.db_path_str,
                                rollback_exc,
                                exc_info=True,
                            )
                        raise CharactersRAGDBError(f"Database commit failed: {commit_exc}") from commit_exc  # noqa: TRY003
                else:
                    try:
                        self._raw_conn.rollback()
                    except _CHACHA_NONCRITICAL_EXCEPTIONS as rollback_exc:  # noqa: BLE001
                        logger.error(
                            'Rollback failed for backend transaction on {}: {}',
                            self._db.db_path_str,
                            rollback_exc,
                            exc_info=True,
                        )
        finally:
            self._state.tx_depth = self._depth
            if self._claimed:
                self._state.leave_transaction()
            self._wrapper = None
            self._raw_conn = None
            cleanup_error = sys.exc_info()
            self._use.__exit__(*(cleanup_error if cleanup_error[0] is not None else (exc_type, exc_val, exc_tb)))
        return False

    def _finish_publication(self, *, discard: bool = False) -> None:
        """Keep the PostgreSQL fence through disposal and retire the outcome."""
        admission = self._publication_admission
        if admission.phase == "retired":
            return
        if not admission.owner_began:
            with admission.pool._lock:
                if admission.untracked_checkout:
                    admission.pool._connections[:] = [
                        item for item in admission.pool._connections if item is not admission.connection
                    ]
                admission.retire()
            return
        admission.phase = "settling"
        conn = admission.connection
        process_control_error = None
        try:
            if admission.native_outcome == "pending" and conn.in_transaction:
                conn._publication_owner_rollback(admission)
        except BaseException as exc:  # noqa: BLE001 - invalidate before preserving process control
            discard = True
            if not isinstance(exc, Exception):
                process_control_error = exc
        if admission.native_outcome == "pending":
            admission.native_outcome = "unknown"
        try:
            discard = discard or conn.in_transaction or admission.native_outcome == "unknown"
        except BaseException as exc:  # noqa: BLE001 - uncertain native verification must invalidate
            discard = True
            if not isinstance(exc, Exception) and process_control_error is None:
                process_control_error = exc
        if discard:
            try:
                conn._publication_owner_dispose(admission)
            except BaseException as exc:  # noqa: BLE001 - detach even on interrupted native disposal
                logger.error("Keyword publication native checkout disposal failed")
                if not isinstance(exc, Exception) and process_control_error is None:
                    process_control_error = exc
        with admission.pool._lock:
            if discard:
                _disarm_legacy_checkout(admission.state)
                admission.state.conn = None
                admission.state.backend_ref = None
            if admission.untracked_checkout:
                admission.pool._connections[:] = [item for item in admission.pool._connections if item is not conn]
            admission.retire()
        if discard:
            try:
                admission.pool.discard_connection(conn)
            except BaseException as exc:  # noqa: BLE001 - preserve process control after pool invalidation
                logger.error("Keyword publication checkout invalidation failed")
                if not isinstance(exc, Exception) and process_control_error is None:
                    process_control_error = exc
        if process_control_error is not None:
            raise process_control_error
        if discard:
            if admission.native_outcome == "committed":
                raise KeywordPublicationCommittedCleanupError("Keyword publication committed but cleanup failed") from None
            if admission.native_outcome == "rolled_back":
                raise CharactersRAGDBError("Keyword publication rolled back but cleanup failed") from None
            raise CharactersRAGDBError("Keyword publication settlement outcome is unknown; cleanup failed") from None


def _utc_timestamp_expr(backend_type: BackendType, column: str) -> str:
    """Normalize SQLite's stored offsets; PostgreSQL uses native TIMESTAMPTZ."""
    return f"tldw_utc_timestamp({column})" if backend_type == BackendType.SQLITE else column


# --- Database Class ---
class CharactersRAGDB:
    """
    Manages SQLite connections and operations for the Character Cards, Chats, and Notes database.

    This class provides a high-level API for interacting with the SQLite database,
    encapsulating schema management, connection handling, and data manipulation.
    It ensures thread-safety for database connections through `threading.local`.

    Key features:
    - Initialization with a specific database path and a unique `client_id`.
    - Automatic schema creation and version checking/migration (currently to V4).
    - Thread-local SQLite connection management, including WAL mode and checkpointing.
    - Methods for CRUD operations on all entities, many featuring optimistic locking.
    - Soft deletion for most entities.
    - Full-Text Search (FTS5) support, with updates primarily handled by database triggers.
    - Synchronization logging to `sync_log` table, mostly via triggers, except for
      many-to-many link table changes which are logged by Python methods.
    - A transaction context manager for grouping operations.

    Attributes:
        db_path (Path): The absolute path to the SQLite database file, or Path(":memory:").
        client_id (str): The identifier for the client instance using this database.
        is_memory_db (bool): True if the database is in-memory.
        db_path_str (str): String representation of the database path for SQLite connection.
    """
    if TYPE_CHECKING:

        get_character_card_by_id = _store_signature(CharacterStore.get_character_card_by_id)

        count_conversations_grouped = _store_signature(ConversationStore.count_conversations_grouped)
        get_conversation_settings = _store_signature(ConversationStore.get_conversation_settings)
        get_conversations_for_character = _store_signature(ConversationStore.get_conversations_for_character)
        search_conversations_by_title = _store_signature(ConversationStore.search_conversations_by_title)
        search_conversations_page = _store_signature(ConversationStore.search_conversations_page)
        upsert_conversation_settings = _store_signature(ConversationStore.upsert_conversation_settings)

        count_conversation_keyword_links_for_ids = _store_signature(KeywordStore.count_conversation_keyword_links_for_ids)
        get_keywords_for_conversations = _store_signature(KeywordStore.get_keywords_for_conversations)
        list_conversation_keyword_links_for_ids = _store_signature(KeywordStore.list_conversation_keyword_links_for_ids)

        confirm_legacy_history_projection = _store_signature(MessageStore.confirm_legacy_history_projection)
        count_messages_for_conversation = _store_signature(MessageStore.count_messages_for_conversation)
        count_messages_for_conversations = _store_signature(MessageStore.count_messages_for_conversations)
        count_root_messages_for_conversation = _store_signature(MessageStore.count_root_messages_for_conversation)
        get_conversation_history_selected_content = _store_signature(MessageStore.get_conversation_history_selected_content)
        get_conversation_history_snapshot = _store_signature(MessageStore.get_conversation_history_snapshot)
        get_latest_message_for_conversation = _store_signature(MessageStore.get_latest_message_for_conversation)
        get_message_metadata_map = _store_signature(MessageStore.get_message_metadata_map)
        get_messages_for_conversation_by_parent_ids = _store_signature(MessageStore.get_messages_for_conversation_by_parent_ids)
        get_messages_with_rag_context = _store_signature(MessageStore.get_messages_with_rag_context)
        get_root_messages_for_conversation = _store_signature(MessageStore.get_root_messages_for_conversation)
        has_system_message_for_conversation = _store_signature(MessageStore.has_system_message_for_conversation)
        set_message_metadata_extra = _store_signature(MessageStore.set_message_metadata_extra)
        set_message_rag_context = _store_signature(MessageStore.set_message_rag_context)
        validate_history_admission = _store_signature(MessageStore.validate_history_admission)
        validate_history_selection = _store_signature(MessageStore.validate_history_selection)

        count_notes_per_tag = _store_signature(NoteStore.count_notes_per_tag)
        count_user_notes = _store_signature(NoteStore.count_user_notes)
        get_all_note_ids_for_graph = _store_signature(NoteStore.get_all_note_ids_for_graph)
        get_note_ids_by_source_for_graph = _store_signature(NoteStore.get_note_ids_by_source_for_graph)
        get_note_ids_by_tag_for_graph = _store_signature(NoteStore.get_note_ids_by_tag_for_graph)
        get_note_source_info = _store_signature(NoteStore.get_note_source_info)
        get_note_tag_edges = _store_signature(NoteStore.get_note_tag_edges)
        get_notes_batch = _store_signature(NoteStore.get_notes_batch)
        ensure_note_studio_document = _store_signature(NoteStore.ensure_note_studio_document)
        update_note_studio_diagram_manifest = _store_signature(NoteStore.update_note_studio_diagram_manifest)
        upsert_note_studio_document = _store_signature(NoteStore.upsert_note_studio_document)

        activate_persona_visual_pack = _store_signature(PersonaStateStore.activate_persona_visual_pack)
        add_persona_memory_entry = _store_signature(PersonaStateStore.add_persona_memory_entry)
        backfill_persona_memory_scope_namespace = _store_signature(PersonaStateStore.backfill_persona_memory_scope_namespace)
        create_persona_exemplar = _store_signature(PersonaStateStore.create_persona_exemplar)
        create_persona_visual_asset = _store_signature(PersonaStateStore.create_persona_visual_asset)
        create_persona_visual_pack = _store_signature(PersonaStateStore.create_persona_visual_pack)
        create_persona_visual_pack_review = _store_signature(PersonaStateStore.create_persona_visual_pack_review)
        deactivate_persona_visual_pack = _store_signature(PersonaStateStore.deactivate_persona_visual_pack)
        get_persona_buddy = _store_signature(PersonaStateStore.get_persona_buddy)
        get_persona_buddy_preferences = _store_signature(PersonaStateStore.get_persona_buddy_preferences)
        get_persona_exemplar = _store_signature(PersonaStateStore.get_persona_exemplar)
        get_persona_live_voice_session_summary = _store_signature(PersonaStateStore.get_persona_live_voice_session_summary)
        get_persona_memory_entry_by_id = _store_signature(PersonaStateStore.get_persona_memory_entry_by_id)
        get_persona_profile = _store_signature(PersonaStateStore.get_persona_profile)
        get_persona_session = _store_signature(PersonaStateStore.get_persona_session)
        get_persona_setup_analytics_summary = _store_signature(PersonaStateStore.get_persona_setup_analytics_summary)
        get_persona_visual_asset = _store_signature(PersonaStateStore.get_persona_visual_asset)
        get_persona_visual_candidate = _store_signature(PersonaStateStore.get_persona_visual_candidate)
        get_persona_visual_pack = _store_signature(PersonaStateStore.get_persona_visual_pack)
        get_persona_visual_pack_current_review = _store_signature(PersonaStateStore.get_persona_visual_pack_current_review)
        get_persona_visual_pack_for_user = _store_signature(PersonaStateStore.get_persona_visual_pack_for_user)
        list_persona_buddies = _store_signature(PersonaStateStore.list_persona_buddies)
        list_persona_exemplars = _store_signature(PersonaStateStore.list_persona_exemplars)
        list_persona_live_voice_session_summaries = _store_signature(PersonaStateStore.list_persona_live_voice_session_summaries)
        list_persona_memory_entries = _store_signature(PersonaStateStore.list_persona_memory_entries)
        list_persona_policy_rules = _store_signature(PersonaStateStore.list_persona_policy_rules)
        list_persona_policy_rules_for_personas = _store_signature(PersonaStateStore.list_persona_policy_rules_for_personas)
        list_persona_profiles = _store_signature(PersonaStateStore.list_persona_profiles)
        list_persona_scope_rules = _store_signature(PersonaStateStore.list_persona_scope_rules)
        list_persona_sessions = _store_signature(PersonaStateStore.list_persona_sessions)
        list_persona_visual_assets = _store_signature(PersonaStateStore.list_persona_visual_assets)
        list_persona_visual_candidates = _store_signature(PersonaStateStore.list_persona_visual_candidates)
        list_persona_visual_pack_current_reviews = _store_signature(PersonaStateStore.list_persona_visual_pack_current_reviews)
        list_persona_visual_packs = _store_signature(PersonaStateStore.list_persona_visual_packs)
        patch_persona_buddy_overlay_preferences = _store_signature(PersonaStateStore.patch_persona_buddy_overlay_preferences)
        record_persona_setup_event = _store_signature(PersonaStateStore.record_persona_setup_event)
        replace_persona_policy_rules = _store_signature(PersonaStateStore.replace_persona_policy_rules)
        replace_persona_scope_rules = _store_signature(PersonaStateStore.replace_persona_scope_rules)
        restore_persona_profile = _store_signature(PersonaStateStore.restore_persona_profile)
        set_persona_memory_archived = _store_signature(PersonaStateStore.set_persona_memory_archived)
        soft_delete_persona_exemplar = _store_signature(PersonaStateStore.soft_delete_persona_exemplar)
        soft_delete_persona_memory_entry = _store_signature(PersonaStateStore.soft_delete_persona_memory_entry)
        soft_delete_persona_profile = _store_signature(PersonaStateStore.soft_delete_persona_profile)
        soft_delete_persona_visual_pack_with_assets = _store_signature(PersonaStateStore.soft_delete_persona_visual_pack_with_assets)
        update_persona_exemplar = _store_signature(PersonaStateStore.update_persona_exemplar)
        update_persona_memory_entry = _store_signature(PersonaStateStore.update_persona_memory_entry)
        update_persona_profile = _store_signature(PersonaStateStore.update_persona_profile)
        update_persona_visual_candidate_status = _store_signature(PersonaStateStore.update_persona_visual_candidate_status)
        update_persona_visual_pack_manifest = _store_signature(PersonaStateStore.update_persona_visual_pack_manifest)
        update_persona_visual_pack_payload = _store_signature(PersonaStateStore.update_persona_visual_pack_payload)
        update_persona_visual_pack_status = _store_signature(PersonaStateStore.update_persona_visual_pack_status)
        upsert_persona_buddy_preferences = _store_signature(PersonaStateStore.upsert_persona_buddy_preferences)
        upsert_persona_live_voice_session_summary = _store_signature(PersonaStateStore.upsert_persona_live_voice_session_summary)

        def add_character_card(self, card_data: dict[str, Any]) -> int | None: ...

        def get_character_card_by_name(self, name: str, *, include_deleted: bool = False) -> dict[str, Any] | None: ...

        def add_conversation(
            self,
            conv_data: dict[str, Any],
            *,
            conn: Any | None = None,
            assistant_startup: AssistantStartup | None = None,
            create_request_fingerprint: str | None = None,
        ) -> str | None: ...

        def upsert_conversation_from_sync(
            self,
            *,
            conversation_id: str,
            title: str | None,
            sync_client_id: str,
            object_revision: int,
            object_hash: str,
            root_id: str | None = None,
            created_at: str | None = None,
            assistant_kind: str | None = None,
            assistant_id: str | None = None,
            character_id: int | str | None = None,
            persona_memory_mode: str | None = None,
            state: str | None = None,
            topic_label: str | None = None,
            cluster_id: str | None = None,
            source: str | None = None,
            external_ref: str | None = None,
            rating: int | None = None,
            scope_type: str | None = None,
            workspace_id: str | None = None,
        ) -> bool: ...

        def tombstone_conversation_from_sync(
            self, *, conversation_id: str, sync_client_id: str, object_revision: int, object_hash: str
        ) -> bool: ...

        def tombstone_unsynced_conversation_from_sync(
            self, *, conversation_id: str, sync_client_id: str, object_revision: int, object_hash: str
        ) -> str: ...

        def unsynced_conversation_is_foreign(self, *, conversation_id: str, sync_client_id: str) -> bool: ...

        def update_conversation(
            self, conversation_id: str, update_data: dict[str, Any], expected_version: int, *, conn: Any | None = None
        ) -> bool | None: ...

        def restore_conversation(
            self, conversation_id: str, expected_version: int, *, require_already_active: bool = False
        ) -> bool | None: ...

        def count_keywords(self) -> int: ...

        def add_message(self, msg_data: dict[str, Any], *, conn: Any | None = None) -> str | None: ...

        def append_message_image(
            self, message_id: str, image_bytes: bytes, mime_type: str, *, commit: bool = True, conn: Any | None = None
        ) -> int: ...

        def get_message_images(self, message_id: str, *, strict: bool = False) -> list[dict[str, Any]]: ...

        def insert_or_validate_user_turn(
            self,
            conversation_id: str,
            user_message_id: str,
            content: str,
            *,
            owner_client_id: str,
            conversation_context: dict[str, Any],
            history_limit: int = 200,
        ) -> list[dict[str, Any]]: ...

        def read_history_recovery_messages(
            self,
            conversation_id: str,
            *,
            owner_client_id: str,
            owner_key: str,
            scope: Mapping[str, Any],
            message_id: str | None = None,
            limit: int = 50,
            offset: int = 0,
        ) -> tuple[list[dict[str, Any]], int]: ...

        def append_message_from_sync(
            self,
            *,
            stable_message_id: str,
            conversation_id: str,
            sender: str,
            content: str | None,
            timestamp: str | None,
            sync_client_id: str,
            object_revision: int,
            payload_hash: str,
            parent_message_id: str | None = None,
            ranking: int | None = None,
            projection_message_id: str | None = None,
        ) -> dict[str, Any]: ...

        def tombstone_message_from_sync(
            self,
            *,
            stable_message_id: str,
            sync_client_id: str,
            object_revision: int,
            object_hash: str,
            owner_client_id: str | None = None,
        ) -> bool: ...

        def tombstone_unsynced_message_from_sync(
            self,
            *,
            stable_message_id: str,
            sync_client_id: str,
            object_revision: int,
            object_hash: str,
        ) -> str: ...

        def unsynced_message_is_foreign(
            self, *, stable_message_id: str, sync_client_id: str, object_hash: str
        ) -> bool: ...

        def get_message_by_id(
            self, message_id: str, include_deleted: bool = False, *, strict_images: bool = False
        ) -> dict[str, Any] | None: ...

        def count_messages_by_content(self, content_query: str, conversation_id: str) -> int: ...

        def search_messages_by_content(
            self, content_query: str, conversation_id: str | None = None, limit: int = 10, offset: int = 0
        ) -> list[dict[str, Any]]: ...

        def get_message_metadata(
            self, message_id: str, *, conn: Any | None = None, strict: bool = True
        ) -> dict[str, Any] | None: ...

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
        ) -> dict[str, Any]: ...

        def create_persona_profile(self, profile_data: dict[str, Any]) -> str: ...

        def resolve_task_compatibility_dataset_id(
            self, *, owner_user_id: str, conn: TaskConnection | None = None
        ) -> str: ...

        def bind_local_task_graph_to_dataset(
            self, *, owner_user_id: str, target_dataset_id: str, conn: TaskConnection | None = None
        ) -> dict[str, int]: ...
        # Runtime methods below delegate to NoteStore and remain replaceable by callers.
        def add_note(
            self,
            title: str,
            content: str,
            note_id: str | None = None,
            conversation_id: str | None = None,
            message_id: str | None = None,
            conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
            semantic_dataset_id: str | None = None,
        ) -> str | None: ...

        def get_note_by_id(
            self,
            note_id: str,
            include_deleted: bool = False,
            include_studio_summary: bool = False,
        ) -> dict[str, Any] | None: ...

        def get_notes_by_ids(
            self, note_ids: list[str], include_deleted: bool = False
        ) -> list[dict[str, Any]]: ...

        def update_note(
            self,
            note_id: str,
            update_data: dict[str, Any],
            expected_version: int,
            conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
            semantic_dataset_id: str | None = None,
        ) -> bool | None: ...

        def _ensure_conversation_settings_table(self, *, connection: Any | None = None) -> None: ...

        def _ensure_persona_live_voice_session_summaries_table(
            self, *, connection: Any | None = None, force: bool = False
        ) -> None: ...
        def _ensure_persona_setup_events_table(self, *, force: bool = False) -> None: ...

        def add_keyword(self, keyword_text: str) -> int | None: ...

        def add_keyword_collection(self, name: str, parent_id: int | None = None) -> int | None: ...

        def add_message_metadata(
            self, message_id: str, tool_calls: Any | None = None, extra: Any | None = None, *, conn: Any | None = None
        ) -> bool: ...

        def count_collection_keyword_links(self) -> int: ...

        def count_conversation_keyword_links(self) -> int: ...

        def count_deleted_notes(self) -> int: ...

        def count_keyword_collections(self) -> int: ...

        def count_note_titles_matching(self, search_term: str) -> int: ...

        def count_notes(self, include_deleted: bool = False, only_deleted: bool = False) -> int: ...

        def count_notes_matching_keywords(
            self,
            search_term: str | None,
            keyword_tokens: list[str],
            match: str = "all",
            *,
            required_tokens: list[str] | None = None,
        ) -> int: ...

        def get_conversation_by_id(
            self, conversation_id: str, include_deleted: bool = False
        ) -> dict[str, Any] | None: ...

        def get_keyword_by_id(self, keyword_id: int) -> dict[str, Any] | None: ...

        def get_keyword_by_text(self, keyword_text: str) -> dict[str, Any] | None: ...

        def get_keyword_collection_by_id(self, collection_id: int) -> dict[str, Any] | None: ...

        def get_keywords_for_collection(self, collection_id: int) -> list[dict[str, Any]]: ...

        def get_keywords_for_conversation(self, conversation_id: str) -> list[dict[str, Any]]: ...

        def get_keywords_for_note(self, note_id: str) -> list[dict[str, Any]]: ...

        def get_keywords_for_notes(self, note_ids: list[str]) -> dict[str, list[dict[str, Any]]]: ...

        def get_message_conversation_id(self, message_id: str) -> str | None: ...

        def get_message_rag_context(self, message_id: str) -> dict[str, Any] | None: ...

        def get_messages_for_conversation(
            self,
            conversation_id: str,
            limit: int = 100,
            offset: int = 0,
            order_by_timestamp: str = "ASC",
            include_deleted: bool = False,
            *,
            strict_images: bool = False,
            image_byte_limit: int = MAX_CHAT_ATTACHMENT_READ_BYTES,
        ) -> list[dict[str, Any]]: ...

        def get_note_counts_for_keywords(self, keyword_ids: list[int] | None = None) -> dict[int, int]: ...

        def get_note_studio_document(
            self,
            note_id: str,
            *,
            conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
            for_update: bool = False,
        ) -> dict[str, Any] | None: ...

        def get_notes_for_keyword(self, keyword_id: int, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]: ...

        def hard_delete_conversation(self, conversation_id: str) -> bool: ...

        def link_collection_to_keyword(self, collection_id: int, keyword_id: int) -> bool: ...

        def link_conversation_to_keyword(self, conversation_id: str, keyword_id: int) -> bool: ...

        def link_note_to_keyword(self, note_id: str, keyword_id: int) -> bool: ...

        def list_collection_keyword_links(self, limit: int, offset: int) -> list[dict[str, Any]]: ...

        def list_conversation_keyword_links(self, limit: int, offset: int) -> list[dict[str, Any]]: ...

        def list_deleted_notes(
            self,
            limit: int = 100,
            offset: int = 0,
            sort_by: str = "last_modified",
            sort_order: str = "desc",
        ) -> list[dict[str, Any]]: ...

        def list_keyword_collections(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]: ...

        def list_keywords(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]: ...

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
        ) -> list[dict[str, Any]]: ...

        def merge_keywords(
            self,
            *,
            source_keyword_id: int,
            target_keyword_id: int,
            expected_source_version: int,
            expected_target_version: int | None = None,
        ) -> dict[str, Any]: ...

        def rename_keyword(self, keyword_id: int, new_keyword_text: str, expected_version: int) -> dict[str, Any]: ...

        def resolve_moodboard_compatibility_dataset_id(
            self, *, owner_user_id: str, conn: sqlite3.Connection | BackendConnectionWrapper | None = None
        ) -> str: ...

        def resolve_studio_compatibility_dataset_id(
            self, *, owner_user_id: str, conn: sqlite3.Connection | BackendConnectionWrapper | None = None
        ) -> str: ...

        def restore_note(
            self, note_id: str, expected_version: int, semantic_dataset_id: str | None = None
        ) -> bool | None: ...

        def search_keywords(self, search_term: str, limit: int = 10) -> list[dict[str, Any]]: ...

        def search_note_titles(self, search_term: str, limit: int = 10, offset: int = 0) -> list[dict[str, Any]]: ...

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
        ) -> list[dict[str, Any]]: ...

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
        ) -> list[dict[str, Any]]: ...

        def soft_delete_conversation(self, conversation_id: str, expected_version: int) -> bool | None: ...

        def soft_delete_keyword(self, keyword_id: int, expected_version: int) -> bool: ...

        def soft_delete_keyword_collection(self, collection_id: int, expected_version: int) -> bool: ...

        def soft_delete_message(
            self,
            message_id: str,
            expected_version: int,
            *,
            require_leaf: bool = False,
            expected_revision: str | None = None,
            conn: Any | None = None,
        ) -> bool | None: ...

        def soft_delete_note(
            self, note_id: str, expected_version: int, semantic_dataset_id: str | None = None
        ) -> bool | None: ...

        def tombstone_note_from_sync(
            self,
            *,
            note_id: str,
            sync_client_id: str,
            object_revision: int,
            object_hash: str,
            conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
            semantic_dataset_id: str | None = None,
        ) -> bool: ...

        def tombstone_unsynced_note_from_sync(
            self,
            *,
            note_id: str,
            sync_client_id: str,
            object_revision: int,
            object_hash: str,
            conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
        ) -> str: ...

        def unlink_collection_from_keyword(self, collection_id: int, keyword_id: int) -> bool: ...

        def unlink_conversation_from_keyword(self, conversation_id: str, keyword_id: int) -> bool: ...

        def unlink_note_from_keyword(self, note_id: str, keyword_id: int) -> bool: ...

        def update_keyword_collection(
            self, collection_id: int, update_data: dict[str, Any], expected_version: int
        ) -> bool: ...

        def update_message(
            self, message_id: str, update_data: dict[str, Any], expected_version: int, *, conn: Any | None = None
        ) -> bool | None: ...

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
        ) -> bool: ...

    _CURRENT_SCHEMA_VERSION = 104  # Index Sync projections after the Chat catalog upgrade
    _POSTGRES_SCHEMA_VERSION = 110
    _SCHEMA_NAME = "rag_char_chat_schema"  # Used for the db_schema_version table
    runtime_schema_version: int | None = None  # the bootstrap writes it; a DB built without init reads None (R29)
    from tldw_Server_API.app.core.DB_Management.chacha.schema_sql import (  # noqa: F401 -- publish the split schema constants on the legacy database interface
        _CHAT_MACROS_SCHEMA_SQL,
        _CONVERSATION_CREATE_FINGERPRINT_SCHEMA_POSTGRES,
        _CONVERSATION_CREATE_FINGERPRINT_SCHEMA_SQLITE,
        _FTS_CONFIG,
        _FULL_SCHEMA_SQL_V4,
        _HISTORY_PROJECTIONS_SCHEMA_SQL,
        _LOCAL_UNBOUND_TASK_DATASET_ID,
        _MIGRATION_SQL_V4_TO_V5,
        _MIGRATION_SQL_V5_TO_V6,
        _MIGRATION_SQL_V6_TO_V7,
        _MIGRATION_SQL_V7_TO_V8,
        _MIGRATION_SQL_V8_TO_V9,
        _MIGRATION_SQL_V9_TO_V10,
        _MIGRATION_SQL_V10_TO_V11,
        _MIGRATION_SQL_V10_TO_V11_POSTGRES,
        _MIGRATION_SQL_V11_TO_V12,
        _MIGRATION_SQL_V12_TO_V13,
        _MIGRATION_SQL_V13_TO_V14,
        _MIGRATION_SQL_V14_TO_V15,
        _MIGRATION_SQL_V15_TO_V16,
        _MIGRATION_SQL_V16_TO_V17,
        _MIGRATION_SQL_V17_TO_V18,
        _MIGRATION_SQL_V18_TO_V19,
        _MIGRATION_SQL_V19_TO_V20,
        _MIGRATION_SQL_V20_TO_V21,
        _MIGRATION_SQL_V21_TO_V22,
        _MIGRATION_SQL_V22_TO_V23,
        _MIGRATION_SQL_V23_TO_V24,
        _MIGRATION_SQL_V24_TO_V25,
        _MIGRATION_SQL_V25_TO_V26,
        _MIGRATION_SQL_V26_TO_V27,
        _MIGRATION_SQL_V27_TO_V28,
        _MIGRATION_SQL_V28_TO_V29,
        _MIGRATION_SQL_V29_TO_V30,
        _MIGRATION_SQL_V30_TO_V31,
        _MIGRATION_SQL_V31_TO_V32,
        _MIGRATION_SQL_V32_TO_V33,
        _MIGRATION_SQL_V32_TO_V33_POSTGRES,
        _MIGRATION_SQL_V33_TO_V34,
        _MIGRATION_SQL_V34_TO_V35,
        _MIGRATION_SQL_V35_TO_V36_POSTGRES,
        _MIGRATION_SQL_V36_TO_V37,
        _MIGRATION_SQL_V36_TO_V37_POSTGRES,
        _MIGRATION_SQL_V37_TO_V38,
        _MIGRATION_SQL_V37_TO_V38_POSTGRES,
        _MIGRATION_SQL_V38_TO_V39,
        _MIGRATION_SQL_V38_TO_V39_POSTGRES,
        _MIGRATION_SQL_V39_TO_V40,
        _MIGRATION_SQL_V39_TO_V40_POSTGRES,
        _MIGRATION_SQL_V40_TO_V41,
        _MIGRATION_SQL_V40_TO_V41_POSTGRES,
        _MIGRATION_SQL_V41_TO_V42,
        _MIGRATION_SQL_V41_TO_V42_POSTGRES,
        _MIGRATION_SQL_V42_TO_V43,
        _MIGRATION_SQL_V42_TO_V43_POSTGRES,
        _MIGRATION_SQL_V43_TO_V44,
        _MIGRATION_SQL_V43_TO_V44_POSTGRES,
        _MIGRATION_SQL_V44_TO_V45,
        _MIGRATION_SQL_V44_TO_V45_POSTGRES,
        _MIGRATION_SQL_V45_TO_V46,
        _MIGRATION_SQL_V45_TO_V46_POSTGRES,
        _MIGRATION_SQL_V46_TO_V47,
        _MIGRATION_SQL_V46_TO_V47_POSTGRES,
        _MIGRATION_SQL_V47_TO_V48,
        _MIGRATION_SQL_V47_TO_V48_POSTGRES,
        _MIGRATION_SQL_V48_TO_V49,
        _MIGRATION_SQL_V48_TO_V49_POSTGRES,
        _MIGRATION_SQL_V49_TO_V50,
        _MIGRATION_SQL_V49_TO_V50_POSTGRES,
        _MIGRATION_SQL_V50_TO_V51,
        _MIGRATION_SQL_V50_TO_V51_POSTGRES,
        _MIGRATION_SQL_V51_TO_V52,
        _MIGRATION_SQL_V52_TO_V53,
        _MIGRATION_SQL_V52_TO_V53_POSTGRES,
        _MIGRATION_SQL_V60_TO_V61,
        _MIGRATION_SQL_V60_TO_V61_POSTGRES,
        _MIGRATION_SQL_V61_TO_V62,
        _MIGRATION_SQL_V61_TO_V62_POSTGRES,
        _MIGRATION_SQL_V63_TO_V64,
        _MIGRATION_SQL_V63_TO_V64_POSTGRES,
        _MIGRATION_SQL_V64_TO_V65,
        _MIGRATION_SQL_V64_TO_V65_POSTGRES,
        _MIGRATION_SQL_V66_TO_V67,
        _MIGRATION_SQL_V66_TO_V67_POSTGRES,
        _MIGRATION_SQL_V68_TO_V69,
        _MIGRATION_SQL_V69_TO_V70,
        _MIGRATION_SQL_V72_TO_V73_PERSONA_COMPANION,
        _MIGRATION_SQL_V72_TO_V73_POSTGRES,
        _MIGRATION_SQL_V73_TO_V74_POSTGRES,
        _MIGRATION_SQL_V74_TO_V75,
        _MIGRATION_SQL_V76_TO_V77_PERSONA_COMPANION_POSTGRES,
        _MIGRATION_SQL_V78_TO_V79_POSTGRES,
        _MIGRATION_SQL_V81_TO_V82,
        _MIGRATION_SQL_V82_TO_V83,
        _MIGRATION_SQL_V83_TO_V84,
        _MIGRATION_SQL_V85_TO_V86_POSTGRES,
        _MIGRATION_SQL_V86_TO_V87_POSTGRES,
        _MIGRATION_SQL_V87_TO_V88_POSTGRES,
        _NOTE_GRAPH_SUGGESTION_RECEIPT_DELETE_POSTGRES_TRIGGER_STATEMENTS,
        _NOTE_GRAPH_SUGGESTION_RECEIPT_DELETE_SQLITE_TRIGGER_SQL,
        _NOTE_TASK_SCOPE_AUTHORITY_TABLE,
        _NOTE_TASK_V60_RELATIONS,
        _NOTE_TASK_V60_TABLES,
        _NOTES_MOODBOARD_STUDIO_V61_MIGRATION_ID,
        _NOTES_MOODBOARD_STUDIO_V61_MIGRATION_PAGE_SECONDS,
        _NOTES_MOODBOARD_STUDIO_V61_MIGRATION_PAGE_SIZE,
        _NOTES_MOODBOARD_STUDIO_V61_POSTGRES_LOCK_TIMEOUT,
        _NOTES_MOODBOARD_STUDIO_V61_POSTGRES_STATEMENT_TIMEOUT,
        _NOTES_MOODBOARD_STUDIO_V61_RELATIONS,
        _POSTGRES_SEQUENCE_TABLES,
        _RETIRED_SYNC_PLACEHOLDER_REPAIR_SQL,
        _SHARED_WORKSPACE_CHAT_V61_POSTGRES_VERIFY_SQL,
        _SQLITE_CORE_SCHEMA_TABLES,
        _SQLITE_MIGRATION_FIXTURE_DROP_STATEMENTS,
        _SQLITE_SCHEMA_INDEX_LIST_STATEMENTS,
        _SQLITE_SCHEMA_TABLE_INFO_STATEMENTS,
    )
    _SQLITE_SCHEMA_INIT_LOCKS: ClassVar[tuple[threading.RLock, ...]] = tuple(
        threading.RLock() for _ in range(64)
    )
    _ALLOWED_PERSONA_MODES: tuple[str, ...] = ("session_scoped", "persistent_scoped")
    _DEFAULT_PERSONA_MODE = "session_scoped"
    _ALLOWED_PERSONA_SCOPE_RULE_TYPES: tuple[str, ...] = (
        "conversation_id",
        "character_id",
        "media_id",
        "media_tag",
        "note_id",
    )
    _ALLOWED_PERSONA_POLICY_RULE_KINDS: tuple[str, ...] = ("mcp_tool", "skill")
    _ALLOWED_PERSONA_SESSION_STATUSES: tuple[str, ...] = ("active", "paused", "closed", "archived")
    _ALLOWED_PERSONA_EXEMPLAR_KINDS: tuple[str, ...] = (
        "style",
        "catchphrase",
        "boundary",
        "scenario_demo",
        "tool_behavior",
    )
    _ALLOWED_PERSONA_EXEMPLAR_SOURCE_TYPES: tuple[str, ...] = (
        "manual",
        "transcript_import",
        "character_seed",
        "generated_candidate",
    )
    _ALLOWED_PERSONA_VISUAL_PACK_STATUSES: tuple[str, ...] = (
        "draft",
        "review",
        "active",
        "archived",
        "failed",
    )
    _ALLOWED_PERSONA_VISUAL_RENDERER_TYPES: tuple[str, ...] = (
        "sprite_frames",
        "sprite_sheet",
        "static_image",
        "live2d",
        "video_clips",
    )
    _ALLOWED_PERSONA_VISUAL_PROVENANCE_TYPES: tuple[str, ...] = (
        "uploaded",
        "generated",
        "imported",
        "mixed",
    )
    _ALLOWED_PERSONA_VISUAL_ASSET_ROLES: tuple[str, ...] = (
        "frame",
        "still_pose",
        "sprite_sheet",
        "preview",
        "generated_candidate",
        "video_clip",
    )
    _ALLOWED_PERSONA_VISUAL_CANDIDATE_STATUSES: tuple[str, ...] = (
        "review",
        "accepted",
        "rejected",
        "failed",
    )

    @staticmethod
    def _path_is_within(path: Path, base: Path) -> bool:
        try:
            path.relative_to(base)
            return True
        except ValueError:
            return False

    @classmethod
    def _sqlite_allowed_roots(cls) -> tuple[Path, ...]:
        roots: list[Path] = [Path(tempfile.gettempdir()).resolve(strict=False), Path.cwd().resolve(strict=False)]
        try:
            roots.append(DatabasePaths.get_user_db_base_dir().resolve(strict=False))
        except _CHACHA_NONCRITICAL_EXCEPTIONS:
            pass

        unique_roots: list[Path] = []
        seen: set[str] = set()
        for root in roots:
            marker = str(root)
            if marker in seen:
                continue
            seen.add(marker)
            unique_roots.append(root)
        return tuple(unique_roots)

    @classmethod
    def _resolve_sqlite_db_path(cls, db_path: str | Path) -> tuple[bool, Path]:
        if isinstance(db_path, Path):
            raw_path = db_path
            is_memory = False
        else:
            raw_text = str(db_path).strip()
            is_memory = raw_text == ":memory:"
            raw_path = Path(raw_text) if raw_text else Path(str(db_path))

        if is_memory:
            return True, Path(":memory:")

        raw_text = str(raw_path)
        if "\x00" in raw_text:
            raise CharactersRAGDBError("Database path contains invalid null byte.")

        candidate = raw_path.expanduser()
        if not candidate.is_absolute():
            candidate = Path.cwd() / candidate
        resolved_path = candidate.resolve(strict=False)

        allowed_roots = cls._sqlite_allowed_roots()
        if not any(cls._path_is_within(resolved_path, root) for root in allowed_roots):
            allowed_display = ", ".join(str(root) for root in allowed_roots)
            raise CharactersRAGDBError(
                f"Database path must be under an approved root directory: {allowed_display}"
            )
        return False, resolved_path

    def __init__(
        self,
        db_path: str | Path,
        client_id: str,
        *,
        backend: DatabaseBackend | None = None,
        config: ConfigParser | None = None,
        owner_user_id: str | None = None,
        require_existing_sqlite: bool = False,
        sqlite_preflight: Callable[[Path], None] | None = None,
    ) -> None:
        """
        Initializes the CharactersRAGDB instance.

        Sets up the database path, client ID, and ensures the schema is
        initialized or migrated to the current version (_CURRENT_SCHEMA_VERSION).

        Args:
            db_path: Path to the SQLite database file (e.g., "data/app.db")
                     or ":memory:" for an in-memory database.
            client_id: A unique identifier for this client instance. Used for
                       tracking changes in the sync log and records. Must not be empty.
            owner_user_id: Canonical owner supplied by trusted dependency construction,
                           never request metadata. Defaults to the initial client_id
                           for standalone callers that already use it as their owner.
            sqlite_preflight: Optional read-only check before opening the resolved SQLite file.
            require_existing_sqlite: Open file-backed SQLite with ``mode=rw`` so
                                     construction cannot create a missing database.

        Raises:
            ValueError: If `client_id` is empty or None.
            CharactersRAGDBError: If database directory creation fails, or if
                                  database initialization/schema setup encounters
                                  a critical error.
            SchemaError: If schema migration or versioning issues occur.
        """
        is_memory, resolved_path = self._resolve_sqlite_db_path(db_path)

        self.is_memory_db = is_memory
        self.db_path = resolved_path
        self.db_path_str = ':memory:' if self.is_memory_db else str(self.db_path)

        if not client_id:
            raise ValueError("Client ID cannot be empty or None.")
        if not isinstance(require_existing_sqlite, bool):
            raise ValueError("require_existing_sqlite must be a boolean.")
        self.client_id = client_id
        self._owner_user_id = str(client_id if owner_user_id is None else owner_user_id)
        self._require_existing_sqlite = require_existing_sqlite
        self._local = threading.local()
        self._schema_lock = threading.RLock()
        self._bootstrapped_backend_targets: set[str] = set()
        self._backend_refresh_suspended = False
        # Ownership marker for backend lifecycle:
        # - True: this wrapper directly owns the backend lifecycle and cleanup.
        # - False: lifecycle is managed externally (factory-managed shared backend or injected backend).
        self._owner_managed_backend = False
        self._uses_shared_content_backend = False
        self._backend, self._uses_shared_content_backend = self._resolve_backend(
            backend=backend,
            config=config,
        )
        from tldw_Server_API.app.core.DB_Management.chacha.character_store import (
            CharacterStore,
        )
        from tldw_Server_API.app.core.DB_Management.chacha.chat_import_store import ChatImportStore
        from tldw_Server_API.app.core.DB_Management.chacha.conversation_resume_store import (
            ConversationResumeStore,
        )
        from tldw_Server_API.app.core.DB_Management.chacha.conversation_store import (
            ConversationStore,
        )
        from tldw_Server_API.app.core.DB_Management.chacha.default_character_state import DefaultCharacterState
        from tldw_Server_API.app.core.DB_Management.chacha.flashcard_store import FlashcardStore
        from tldw_Server_API.app.core.DB_Management.chacha.keyword_store import (
            KeywordStore,
        )
        from tldw_Server_API.app.core.DB_Management.chacha.message_store import (
            MessageStore,
        )
        from tldw_Server_API.app.core.DB_Management.chacha.moodboard_sync_store import (
            MoodboardSyncStore,
        )
        from tldw_Server_API.app.core.DB_Management.chacha.native_chat_asset_store import NativeChatAssetStore
        from tldw_Server_API.app.core.DB_Management.chacha.native_fork_store import NativeForkStore
        from tldw_Server_API.app.core.DB_Management.chacha.note_attachment_store import (
            NoteAttachmentStore,
        )
        from tldw_Server_API.app.core.DB_Management.chacha.note_clipper_store import NoteClipperStore
        from tldw_Server_API.app.core.DB_Management.chacha.note_graph_projection_store import (
            NoteGraphProjectionStore,
        )
        from tldw_Server_API.app.core.DB_Management.chacha.note_graph_suggestion_store import (
            NoteGraphSuggestionStore,
        )
        from tldw_Server_API.app.core.DB_Management.chacha.note_link_store import NotesLinkStore
        from tldw_Server_API.app.core.DB_Management.chacha.note_provenance_store import NoteProvenanceStore
        from tldw_Server_API.app.core.DB_Management.chacha.note_semantic_store import NoteSemanticStore
        from tldw_Server_API.app.core.DB_Management.chacha.note_store import NoteStore
        from tldw_Server_API.app.core.DB_Management.chacha.persona_state_store import (
            PersonaStateStore,
        )
        from tldw_Server_API.app.core.DB_Management.chacha.quiz_store import QuizStore
        from tldw_Server_API.app.core.DB_Management.chacha.shared_workspace_chat_store import (
            SharedWorkspaceChatStore,
        )
        from tldw_Server_API.app.core.DB_Management.chacha.study_assistant_store import StudyAssistantStore
        from tldw_Server_API.app.core.DB_Management.chacha.sync_outbox_store import SyncOutboxStore
        from tldw_Server_API.app.core.DB_Management.chacha.task_store import TaskStore
        from tldw_Server_API.app.core.DB_Management.chacha.workspace_chat_startup_store import WorkspaceChatStartupStore
        from tldw_Server_API.app.core.DB_Management.chacha.workspace_store import WorkspaceStore
        from tldw_Server_API.app.core.DB_Management.chacha.writing_store import WritingStore

        ctx = self.ctx  # one context, built before the stores that share it
        self.default_character_state = DefaultCharacterState()
        self.character_store = CharacterStore(self)
        self.conversation_store = ConversationStore(ctx)
        self.native_forks = NativeForkStore(self)
        self.workspace_chat_startups = WorkspaceChatStartupStore(self)
        self.native_assets = NativeChatAssetStore(self)
        self.conversation_resume_store = ConversationResumeStore(self)
        self.message_store = MessageStore(ctx)
        self.chat_imports = ChatImportStore(self)
        self.note_store = NoteStore(ctx)
        self.note_provenance_store = NoteProvenanceStore(self)
        self.moodboard_sync_store = MoodboardSyncStore(self)
        self.note_attachment_store = NoteAttachmentStore(self)
        self.notes_link_store = NotesLinkStore(self)
        self.note_graph_projection_store = NoteGraphProjectionStore(self)
        self.note_graph_suggestion_store = NoteGraphSuggestionStore(self)
        self.note_semantic_store = NoteSemanticStore(self)
        self.task_store = TaskStore(self)
        self.keyword_store = KeywordStore(ctx)
        self.workspace_store = WorkspaceStore(ctx)
        self.flashcard_store = FlashcardStore(ctx)
        self.persona_state_store = PersonaStateStore(self)
        from tldw_Server_API.app.core.DB_Management.chacha.persona_transcript_store import PersonaTranscriptStore
        self.persona_transcript_store = PersonaTranscriptStore(self)
        self.shared_workspace_chat_store = SharedWorkspaceChatStore(self)
        self.writing_store = WritingStore(self)
        self.quiz_store = QuizStore(self)
        self.study_assistant_store = StudyAssistantStore(self)
        self.note_clipper_store = NoteClipperStore(self)
        self.sync_outbox = SyncOutboxStore(ctx)

        if self.backend_type != BackendType.SQLITE:
            self.is_memory_db = False

        if self.backend_type == BackendType.SQLITE and not self.is_memory_db:
            if self._require_existing_sqlite and not self.db_path.is_file():
                raise CharactersRAGDBError(
                    "Existing SQLite database is required."
                )
            db_parent = self.db_path.parent.resolve(strict=False)
            allowed_roots = self._sqlite_allowed_roots()
            if not any(self._path_is_within(db_parent, root) for root in allowed_roots):
                raise CharactersRAGDBError(
                    f"Rejected SQLite directory outside approved roots: {db_parent}"
                )
            if sqlite_preflight is not None:
                sqlite_preflight(self.db_path)
            try:
                db_parent.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                raise CharactersRAGDBError(
                    f"Failed to create database directory {db_parent}: {e}"
                ) from e

        logger.info(
            f"Initializing CharactersRAGDB for path: {self.db_path_str} "
            f"[Client ID: {self.client_id}] (backend={self.backend_type.value})"
        )
        try:
            ran_maintenance = self._initialize_schema()
            key = self._backend_target_key(self._backend)
            if key:
                self._bootstrapped_backend_targets.add(key)
            if self._owner_managed_backend and self.backend_type == BackendType.SQLITE and not self.is_memory_db:
                # Retire this checkout before runtime work. A TRUNCATE checkpoint
                # here would wait on other writers even after a read-only probe.
                self.close_connection(checkpoint=ran_maintenance)
            logger.debug(f"CharactersRAGDB initialization completed successfully for {self.db_path_str}")
        except (CharactersRAGDBError, sqlite3.Error) as e:
            logger.critical(f"FATAL: DB Initialization failed for {self.db_path_str}: {e}", exc_info=True)
            self.close_connection()  # Attempt to clean up
            raise CharactersRAGDBError(f"Database initialization failed: {e}") from e
        except _CHACHA_NONCRITICAL_EXCEPTIONS as e:
            logger.critical(f"FATAL: Unexpected error during DB Initialization for {self.db_path_str}: {e}",
                            exc_info=True)
            self.close_connection()
            raise CharactersRAGDBError(f"Unexpected database initialization error: {e}") from e

    @property
    def owner_user_id(self) -> str:
        """Return construction-time ownership, independent of writer attribution."""
        return self._owner_user_id

    @cached_property
    def ctx(self) -> ChaChaContext:
        """The stores' shared context (R19). Lazy, so a DB built with ``__new__`` reaches it too."""
        from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext

        return ChaChaContext(self)

    # --- Backend Resolution Helpers ---
    def _resolve_backend(
        self,
        *,
        backend: DatabaseBackend | None,
        config: ConfigParser | None,
    ) -> tuple[DatabaseBackend, bool]:
        """Select the database backend instance for this content store."""
        if backend is not None:
            self._owner_managed_backend = False
            return backend, False

        parser: ConfigParser | None = config
        if parser is None:
            try:
                parser = load_comprehensive_config()
            except _CHACHA_NONCRITICAL_EXCEPTIONS:
                parser = None

        if parser is not None:
            candidate = get_content_backend(parser)
            if candidate and candidate.backend_type == BackendType.POSTGRESQL:
                self._owner_managed_backend = False
                return candidate, True

        sqlite_path = self.db_path_str
        if self._require_existing_sqlite and not self.is_memory_db:
            sqlite_path = f"{self.db_path.as_uri()}?mode=rw"
        fallback_config = DatabaseConfig(
            backend_type=BackendType.SQLITE,
            sqlite_path=sqlite_path,
        )
        if not self.is_memory_db:
            # Contract: default file-backed SQLite for CharactersRAGDB is intentionally
            # isolated from the global factory registry. This wrapper owns cleanup for
            # that backend and it is not affected by factory-wide reset/close calls.
            self._owner_managed_backend = True
            return SQLiteBackend(fallback_config), False
        self._owner_managed_backend = False
        return DatabaseBackendFactory.create_backend(fallback_config), False

    def _backend_target_key(self, backend: DatabaseBackend | None) -> str | None:
        if backend is None:
            return None
        config = getattr(backend, "config", None)
        if backend.backend_type == BackendType.POSTGRESQL:
            if config and getattr(config, "connection_string", None):
                return str(config.connection_string)
            if config:
                host = getattr(config, "pg_host", None) or "localhost"
                port = getattr(config, "pg_port", None) or 5432
                database = getattr(config, "pg_database", None) or "<postgres>"
                return f"{host}:{port}/{database}"
            return f"postgres:{id(backend)}"
        if config and getattr(config, "sqlite_path", None):
            return str(config.sqlite_path)
        return f"sqlite:{id(backend)}"

    def _connection_state(self) -> Any:
        """Use an explicit PostgreSQL operation, retaining legacy/SQLite state."""
        if self._backend.backend_type == BackendType.POSTGRESQL:
            state = current_connection_state(self)
            if state is not None:
                return state
        return self._local

    def _get_pinned_backend(self) -> DatabaseBackend | None:
        return getattr(self._connection_state(), "backend_ref", None)

    def backend_schema_ready(self) -> bool:
        """Whether schema initialization succeeded for the current backend target."""
        return self._backend_target_key(self.backend) in self._bootstrapped_backend_targets

    def _ensure_bootstrap_for_backend(self, backend: DatabaseBackend) -> None:
        if backend.backend_type != BackendType.POSTGRESQL:
            return
        key = self._backend_target_key(backend)
        if key in self._bootstrapped_backend_targets:
            return
        previous_suspend = self._backend_refresh_suspended
        self._backend_refresh_suspended = True
        try:
            self._backend = backend
            self._initialize_schema()
        finally:
            self._backend_refresh_suspended = previous_suspend
        if key:
            self._bootstrapped_backend_targets.add(key)

    @property
    def backend(self) -> DatabaseBackend:
        pinned_backend = self._get_pinned_backend()
        if pinned_backend is not None:
            return pinned_backend
        if not self._uses_shared_content_backend:
            return self._backend
        if self._backend_refresh_suspended:
            return self._backend
        with self._schema_lock:
            pinned_backend = self._get_pinned_backend()
            if pinned_backend is not None:
                return pinned_backend
            if not self._uses_shared_content_backend:
                return self._backend
            if self._backend_refresh_suspended:
                return self._backend

            current_key = self._backend_target_key(self._backend)
            refreshed_backend, uses_shared_backend = self._resolve_backend(backend=None, config=None)
            self._uses_shared_content_backend = uses_shared_backend
            self._backend = refreshed_backend
            refreshed_key = self._backend_target_key(refreshed_backend)
            if (
                uses_shared_backend
                and refreshed_backend.backend_type == BackendType.POSTGRESQL
                and refreshed_key != current_key
            ):
                self._ensure_bootstrap_for_backend(refreshed_backend)
            return self._backend

    @property
    def backend_type(self) -> BackendType:
        return self.backend.backend_type

    @overload
    def _prepare_backend_statement(
        self,
        query: str,
        params: tuple | dict,
    ) -> tuple[str, tuple | dict]: ...

    @overload
    def _prepare_backend_statement(
        self,
        query: str,
        params: tuple | list | dict | None = None,
    ) -> tuple[str, tuple | list | dict | None]: ...

    def _prepare_backend_statement(
        self,
        query: str,
        params: tuple | list | dict | None = None,
    ) -> tuple[str, tuple | list | dict | None]:
        return self.ctx.prepare_statement(query, params)

    def _prepare_backend_many_statement(
        self,
        query: str,
        params_list: Sequence[tuple | list | dict],
    ) -> tuple[str, list[tuple | list | dict]]:
        converted_query, prepared_params = prepare_backend_many_statement(
            self.backend_type,
            query,
            params_list,
            transformer=self._transform_query_for_backend
            if self.backend_type == BackendType.POSTGRESQL
            else None,
            ensure_returning=False,
        )
        return converted_query, prepared_params

    def _normalise_params(
        self,
        params: list | tuple | dict | Any | None,
    ) -> tuple | dict | None:
        return normalise_params(params)

    def _transform_query_for_backend(self, query: str) -> str:
        if self.backend_type != BackendType.POSTGRESQL:
            return query
        return transform_sqlite_query_for_postgres(query)

    def _open_new_connection(self, backend: DatabaseBackend | None = None) -> RawBackendConnection:
        _return_dropped_checkouts()
        active_backend = backend or self.backend
        try:
            pool = active_backend.get_pool()
            conn: RawBackendConnection = pool.get_connection()
            # Apply per-tenant session guard for PostgreSQL (RLS via current_setting('app.current_user_id'))
            if active_backend.backend_type == BackendType.POSTGRESQL and self.client_id:
                conn = self._apply_postgres_client_scope(conn, pool)
            return conn
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to acquire database connection: {exc}") from exc

    def _apply_postgres_client_scope(
        self,
        conn: RawBackendConnection,
        pool,
    ) -> RawBackendConnection:
        """Best-effort helper to set session-scoped client_id in PostgreSQL.

        Ensures failed SET/COMMIT attempts do not leave pooled connections in a
        broken transaction state by rolling back (or replacing) the connection.
        """
        user_value = str(self.client_id)

        def _set_session(target) -> None:
            cur = target.cursor()
            if psycopg_sql is not None:
                statement = psycopg_sql.SQL(
                    "SELECT set_config('app.current_user_id', {}, false)"
                ).format(psycopg_sql.Literal(user_value))
                cur.execute(statement)
            else:
                cur.execute(
                    "SELECT set_config('app.current_user_id', %s, false)",
                    (user_value,),
                )

        def _replace_connection(bad_conn: RawBackendConnection) -> RawBackendConnection:
            with contextlib.suppress(*_CHACHA_NONCRITICAL_EXCEPTIONS):
                bad_conn.close()
            with contextlib.suppress(*_CHACHA_NONCRITICAL_EXCEPTIONS):
                pool.return_connection(bad_conn)
            replacement: RawBackendConnection = pool.get_connection()
            return replacement

        def _safe_rollback(target, context: str) -> bool:
            try:
                target.rollback()
                return True
            except _CHACHA_NONCRITICAL_EXCEPTIONS as rollback_exc:
                logger.warning(
                    'Rollback failed after {} while setting PostgreSQL session scope: {}',
                    context,
                    rollback_exc,
                )
                return False

        try:
            _set_session(conn)
            try:
                conn.commit()
            except _CHACHA_NONCRITICAL_EXCEPTIONS as commit_exc:
                logger.warning(
                    'Commit failed after setting PostgreSQL session scope; attempting rollback: {}',
                    commit_exc,
                )
                if not _safe_rollback(conn, "commit failure"):
                    conn = _replace_connection(conn)
                    try:
                        _set_session(conn)
                        conn.commit()
                    except _CHACHA_NONCRITICAL_EXCEPTIONS as retry_exc:
                        logger.warning(
                            'Retrying PostgreSQL session scope setup failed: {}',
                            retry_exc,
                        )
                        _safe_rollback(conn, "retry failure")
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning(
                'Failed to set PostgreSQL session scope; attempting rollback: {}',
                exc,
            )
            if not _safe_rollback(conn, "SET failure"):
                conn = _replace_connection(conn)
                try:
                    _set_session(conn)
                    conn.commit()
                except _CHACHA_NONCRITICAL_EXCEPTIONS as retry_exc:
                    logger.warning(
                        'Retrying PostgreSQL session scope setup failed: {}',
                        retry_exc,
                    )
                    _safe_rollback(conn, "retry failure")
        return conn

    def _release_connection(
        self,
        connection: RawBackendConnection,
        backend: DatabaseBackend | None = None,
    ) -> None:
        guard_publication_lifecycle(connection, self._connection_state())
        active_backend = backend or self._get_pinned_backend() or self._backend
        try:
            if active_backend.backend_type == BackendType.SQLITE:
                thread_id = threading.get_ident()
                try:
                    pool = cast(SQLiteConnectionPool, active_backend.get_pool())
                    with pool._lock:
                        guard_publication_lifecycle(connection)
                        if pool._connections.get(thread_id) is connection:
                            pool._detach_connection(connection)
                except AttributeError:
                    pass
                with contextlib.suppress(sqlite3.Error):
                    connection.close()
            else:
                active_backend.get_pool().return_connection(connection)
        except PublicationControlError:
            raise
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning("Error while releasing connection: {}", exc)

    # --- Connection Management ---
    def _get_thread_connection(self) -> Any:
        """
        Retrieve (or open) the thread-local connection for the configured backend.

        For SQLite we maintain a single `sqlite3.Connection` per thread and ensure it
        stays usable (re-opening on failure). For PostgreSQL we borrow a pooled
        connection owned by the active operation, or by the legacy thread when
        no operation was established.

        Returns:
            Backend-specific connection handle suitable for use with
            :class:`BackendConnectionWrapper`.

        Raises:
            CharactersRAGDBError: If acquiring a connection from the backend fails.
        """
        state = self._connection_state()
        with getattr(state, 'allocation_lock', contextlib.nullcontext()):
            return self._get_connection_for_state(state)

    def _get_connection_for_state(self, state: Any) -> Any:
        conn = getattr(state, 'conn', None)
        admission = getattr(state, "publication_admission", None)
        if admission is None and isinstance(conn, sqlite3.Connection):
            admission = getattr(conn, "_publication_control", None)
        if admission is not None:
            return admission.acquire(conn)
        backend = self._get_pinned_backend() or self.backend

        if backend.backend_type == BackendType.SQLITE:
            pool = backend.get_pool()
            if conn is not None:
                try:
                    conn.execute("SELECT 1")
                    return conn
                except (sqlite3.ProgrammingError, sqlite3.OperationalError):
                    logger.warning(
                        'Thread-local connection for {} was closed or became unusable. Reopening.',
                        self.db_path_str,
                    )
                    try:
                        conn.close()
                    except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
                        logger.warning("Failed to close database connection: {}", exc)
                    try:
                        # Prefer public helper to clear thread-local connection state
                        if hasattr(pool, 'clear_thread_local_connection'):
                            pool.clear_thread_local_connection()
                    except _CHACHA_NONCRITICAL_EXCEPTIONS:
                        # Best-effort; ignore if pool doesn't expose the helper
                        pass
                    conn = None
                    state.conn = None

            if conn is None:
                conn = self._open_new_connection(backend)
                state.conn = conn
                logger.debug(
                    'Opened/Reopened SQLite connection to {} for thread {}',
                    self.db_path_str,
                    threading.get_ident(),
                )
            return conn

        # Non-SQLite backend: reuse connection if still open, otherwise borrow anew.
        if conn is not None and getattr(conn, "closed", False):
            if getattr(state, "borrowed", False):
                raise CharactersRAGDBError("The borrowed database connection is closed")
            if isinstance(state, ConnectionState) and state.prepared_checkout:
                raise CharactersRAGDBError("The prepared database connection is closed")
            self._release_connection(conn, backend=backend)
            _disarm_legacy_checkout(state)
            conn = None
            state.conn = None
            state.backend_ref = None
            backend = self.backend

        if conn is None:
            conn = self._open_new_connection(backend)
            state.conn = conn
            state.backend_ref = backend
            if state is self._local:
                state.checkout_guard = _LegacyCheckout(conn, backend)
            logger.debug(
                'Acquired backend connection ({}) for thread {}',
                backend.backend_type.value,
                threading.get_ident(),
            )
        return conn

    @_owned_database_call
    def get_connection(self) -> Any:
        """Return the active connection wrapper for the current thread."""
        raw_conn = self._get_thread_connection()
        backend = self._get_pinned_backend() or self.backend
        if backend.backend_type == BackendType.SQLITE:
            return raw_conn
        return BackendConnectionWrapper(self, raw_conn, backend)

    def close_connection(self, *, checkpoint: bool = True) -> None:
        """
        Closes the current thread's database connection.

        File-backed SQLite connections in WAL mode normally attempt a TRUNCATE
        checkpoint before closing. The read-only bootstrap probe opts out.
        If a transaction is active and uncommitted on this connection, it attempts a rollback.
        Clears the connection reference from `threading.local` for the current thread.
        """
        _return_dropped_checkouts()
        state = self._connection_state()
        guard_publication_lifecycle(getattr(state, "conn", None), state)
        if state is not self._local:
            state.release()
            return
        conn = getattr(self._local, 'conn', None)
        if conn is None:
            return
        backend = self._get_pinned_backend() or self._backend
        cached = False
        pool = getattr(backend, "_pool", None)
        if backend.backend_type == BackendType.SQLITE and isinstance(pool, SQLiteConnectionPool):
            with pool._lock:
                guard_publication_lifecycle(conn, state)
                cached = pool._connections.get(threading.get_ident()) is conn
                if cached:
                    pool._detach_connection(conn)

        try:
            if backend.backend_type == BackendType.SQLITE:
                if not self.is_memory_db:
                    if conn.in_transaction:
                        try:
                            logger.warning(
                                'Connection to {} is in an uncommitted transaction during close. Attempting rollback.',
                                self.db_path_str,
                            )
                            conn.rollback()
                        except sqlite3.Error as rb_err:
                            logger.error(
                                'Rollback attempt during close for {} failed: {}',
                                self.db_path_str,
                                rb_err,
                            )

                    if checkpoint and not conn.in_transaction:
                        mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
                        if mode_row and mode_row[0].lower() == 'wal':
                            try:
                                logger.debug(
                                    'Attempting WAL checkpoint (TRUNCATE) before closing {} on thread {}.',
                                    self.db_path_str,
                                    threading.get_ident(),
                                )
                                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                                logger.debug("WAL checkpoint TRUNCATE executed for {}.", self.db_path_str)
                            except sqlite3.Error as cp_err:
                                logger.warning("WAL checkpoint failed for {}: {}", self.db_path_str, cp_err)

                conn.close()
                logger.debug(
                    'Closed SQLite connection for thread {} to {}.',
                    threading.get_ident(),
                    self.db_path_str,
                )
            else:
                _disarm_legacy_checkout(self._local)
                backend.get_pool().return_connection(conn)
                logger.debug(
                    'Returned backend connection ({}) for thread {}.',
                    backend.backend_type.value,
                    threading.get_ident(),
                )
        except sqlite3.Error as exc:
            logger.warning(
                'Error during SQLite connection close/checkpoint for {} on thread {}: {}',
                self.db_path_str,
                threading.get_ident(),
                exc,
            )
        finally:
            if backend.backend_type != BackendType.SQLITE or getattr(self._local, "conn", None) is conn:
                if hasattr(self._local, "conn"):
                    self._local.conn = None
                if hasattr(self._local, "backend_ref"):
                    self._local.backend_ref = None
            if cached and isinstance(pool, SQLiteConnectionPool):
                pool._close_rejected_connection(conn, threading.get_ident())
            elif backend.backend_type == BackendType.SQLITE and not isinstance(pool, SQLiteConnectionPool):
                try:
                    legacy_pool = pool if pool is not None else backend.get_pool()
                    clear = getattr(legacy_pool, "clear_thread_local_connection", None)
                    if callable(clear):
                        clear()
                except PublicationControlError:
                    raise
                except _CHACHA_NONCRITICAL_EXCEPTIONS:
                    pass

    def _discard_legacy_checkout(self) -> None:
        """Close this thread's legacy PostgreSQL checkout instead of queuing its return."""
        conn = getattr(self._local, "conn", None) if self._connection_state() is self._local else None
        if conn is None:
            self.close_connection()
            return
        backend = self._get_pinned_backend() or self._backend
        self._local.conn = None
        self._local.backend_ref = None
        _disarm_legacy_checkout(self._local)
        cast("PostgreSQLConnectionPool", backend.get_pool()).discard_connection(conn)

    def close_all_connections(self) -> None:
        """
        Force-close all backend connections managed by this instance.

        Primarily used in tests/shutdown to ensure no background SQLite threads remain.
        On PostgreSQL the shared content pool is never closed here: every user's
        handle draws from it, and content-backend shutdown owns it. Other threads'
        checkouts are left to those threads, which close them on their own exit.
        """
        state = self._connection_state()
        guard_publication_lifecycle(getattr(state, "conn", None), state)
        backend = self._get_pinned_backend() or self._backend
        if backend.backend_type == BackendType.SQLITE:
            if getattr(backend, "_retired", False):
                self.close_connection()
                with contextlib.suppress(*_CHACHA_NONCRITICAL_EXCEPTIONS):
                    self._local = threading.local()
                self._last_healthy_at = None
                return
            managed = release_managed_backend(backend)
            try:
                pool = backend.get_pool()
            except PublicationControlError:
                raise
            except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
                logger.warning("Unable to retrieve SQLite pool while closing connections: {}", exc)
                pool = None

            if isinstance(pool, SQLiteConnectionPool):
                with pool._lock:
                    pool._check_publication_lifecycle()
                    connections = None if managed else pool._take_all_connections()
                self.close_connection()
                if connections is not None:
                    pool._close_connections(connections)
                with pool._lock:
                    pool._check_publication_lifecycle()
                    if not managed:
                        with contextlib.suppress(*_CHACHA_NONCRITICAL_EXCEPTIONS):
                            self._local = threading.local()
            else:
                self.close_connection()
                if not managed:
                    close_all = getattr(pool, "close_all", None)
                    if callable(close_all):
                        try:
                            close_all()
                        except PublicationControlError:
                            raise
                        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
                            logger.warning("Error closing all SQLite connections for {}: {}", self.db_path_str, exc)
                with contextlib.suppress(*_CHACHA_NONCRITICAL_EXCEPTIONS):
                    self._local = threading.local()
            self._last_healthy_at = None
            return

        if self._uses_shared_content_backend:
            self._last_healthy_at = None
            self.close_connection()
            return
        try:
            pool = backend.get_pool()
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning("Unable to retrieve backend pool while closing connections: {}", exc)
            pool = None

        reserve_shutdown = getattr(pool, "_reserve_shutdown", None)
        if callable(reserve_shutdown):
            reserve_shutdown()
        self._last_healthy_at = None
        try:
            self._discard_legacy_checkout()
        finally:
            if pool is not None:
                try:
                    pool.close_all()
                except AttributeError:
                    pass
                except PublicationControlError:
                    raise
                except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
                    logger.warning("Error closing all backend connections for {}: {}", self.db_path_str, exc)

    def backup_database(self, backup_file_path: str) -> bool:
        """
        Creates a backup of the current database to the specified file path.

        Args:
            backup_file_path (str): The path to save the backup database file.

        Returns:
            bool: True if the backup was successful, False otherwise.
        """
        logger.info(f"Starting database backup from '{self.db_path_str}' to '{backup_file_path}'")
        # src_conn is managed by get_connection and should not be closed by this method directly
        # backup_conn is local to this method and must be closed
        backup_conn: sqlite3.Connection | None = None
        try:
            # Ensure the backup file path is not the same as the source for file-based DBs
            if not self.is_memory_db and self.db_path.resolve() == Path(backup_file_path).resolve():
                logger.error("Backup path cannot be the same as the source database path.")
                raise ValueError("Backup path cannot be the same as the source database path.")

            src_conn = self.get_connection()

            # Ensure parent directory for backup_file_path exists
            backup_db_path_obj = Path(backup_file_path)
            backup_db_path_obj.parent.mkdir(parents=True, exist_ok=True)

            backup_conn = sqlite3.connect(str(backup_db_path_obj)) # Use string path for connect

            logger.debug(f"Source DB connection: {src_conn}")
            logger.debug(f"Backup DB connection: {backup_conn} to file {str(backup_db_path_obj)}")

            # Perform the backup
            src_conn.backup(backup_conn, pages=0, progress=None)

            logger.info(f"Database backup successful from '{self.db_path_str}' to '{str(backup_db_path_obj)}'")
            return True
        except ValueError as ve: # Catch specific ValueError for path mismatch first
            logger.error(f"ValueError during database backup: {ve}", exc_info=True)
            return False
        except sqlite3.Error as e:
            logger.error(f"SQLite error during database backup: {e}", exc_info=True)
            return False
        except _CHACHA_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Unexpected error during database backup: {e}", exc_info=True)
            return False
        finally:
            if backup_conn:
                try:
                    backup_conn.close()
                    logger.debug("Closed backup database connection.")
                except sqlite3.Error as e:
                    logger.warning(f"Error closing backup database connection: {e}")
            # Source connection (src_conn) is managed by the thread-local mechanism
            # and should not be closed here to allow continued use of the DB instance.

    # --- Query Execution ---
    @_owned_database_call
    def execute_query(
        self,
        query: str,
        params: tuple | dict[str, Any] | None = None,
        *,
        commit: bool = False,
        script: bool = False,
        log_params: bool = True,
        log_errors: bool = True,
        read_only: bool = False,
    ) -> Any:
        """
        Executes a single SQL query or an entire SQL script.

        Args:
            query: The SQL query string or script.
            params: Optional parameters for the query (tuple or dict).
                    Not used if `script` is True. Defaults to None.
            commit: If True, and not within an explicit transaction context managed
                    by `with db.transaction():`, commits the transaction after execution.
                    Defaults to False.
            script: If True, executes the query string as an SQL script using `executescript`.
                    `params` are ignored if `script` is True. Defaults to False.
            log_params: Whether debug logs may include bounded parameter values.
                    Sensitive query paths set this to False. Defaults to True.
            log_errors: Whether driver errors may be logged verbatim. Sensitive
                    source reads set this to False. Defaults to True.
            read_only: Opt in a known side-effect-free read to completing its own
                    PostgreSQL transaction. Pre-existing or explicitly managed
                    transactions and SQLite are unchanged. Defaults to False.

        Returns:
            The sqlite3.Cursor object after execution.

        Raises:
            ConflictError: If an SQLite IntegrityError due to a "unique constraint failed" occurs.
            CharactersRAGDBError: For other SQLite errors or general query execution failures.
        """
        conn = self.get_connection()
        read_scope: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
        if read_only and self.backend_type == BackendType.POSTGRESQL:
            raw_conn = conn._connection
            backend = conn._backend
            status = getattr(getattr(raw_conn, "info", None), "transaction_status", None)
            if (
                getattr(status, "name", None) == "IDLE"
                and getattr(self._connection_state(), "tx_depth", 0) == 0
                and backend._tx_depth(raw_conn) == 0
            ):
                # Own only this new read; never settle an existing caller's work.
                read_scope = backend.transaction(connection=raw_conn)
        try:
            logger.debug(
                'Executing SQL (script={}, backend={}): {}... Params: {}...',
                script,
                self.backend_type.value,
                query[:300],
                str(params)[:200] if log_params else "[redacted]",
            )

            with read_scope:
                if script:
                    if self.backend_type == BackendType.SQLITE:
                        cursor = conn.executescript(query)
                    else:
                        cursor = conn.executescript(query, log_errors=log_errors)
                else:
                    prepared_query, prepared_params = self._prepare_backend_statement(query, params)
                    if self.backend_type == BackendType.SQLITE:
                        cursor = conn.cursor()
                    else:
                        cursor = conn.cursor(log_errors=log_errors)
                    cursor.execute(prepared_query, prepared_params or ())

            if commit:
                try:
                    if self.backend_type == BackendType.SQLITE:
                        if not conn.in_transaction:
                            conn.commit()
                            logger.debug("Committed directly by execute_query.")
                    else:
                        conn.commit()
                except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
                    if not log_errors:
                        logger.error(
                            'Redacted commit failure after execute_query ({})',
                            type(exc).__name__,
                        )
                        raise CharactersRAGDBError("Database commit failed.") from None
                    logger.error(
                        'Commit failed after execute_query on backend {}: {}',
                        self.backend_type.value,
                        exc,
                        exc_info=True,
                    )
                    raise CharactersRAGDBError(f"Database commit failed: {exc}") from exc
            return cursor
        except sqlite3.IntegrityError as e:
            if not log_errors:
                logger.warning("Redacted SQLite integrity failure ({})", type(e).__name__)
                raise CharactersRAGDBError("Database constraint violation.") from None
            logger.warning(f"Integrity constraint violation: {query[:300]}... Error: {e}")
            # Distinguish unique constraint from other integrity errors if possible
            if "unique constraint failed" in str(e).lower():
                raise ConflictError(message=f"Unique constraint violation: {e}") from e
            raise CharactersRAGDBError(
                f"Database constraint violation: {e}") from e  # Broader for other integrity issues
        except sqlite3.Error as e:
            if not log_errors:
                logger.error("Redacted SQLite query failure ({})", type(e).__name__)
                raise CharactersRAGDBError("Query execution failed.") from None
            logger.error(f"Query execution failed: {query[:300]}... Error: {e}", exc_info=True)
            raise CharactersRAGDBError(f"Query execution failed: {e}") from e
        except BackendDatabaseError as exc:
            if not log_errors:
                logger.error("Redacted backend query failure ({})", type(exc).__name__)
                raise CharactersRAGDBError("Query execution failed.") from None
            msg = str(exc).lower()
            if "duplicate key" in msg or "unique constraint" in msg:
                raise ConflictError(message=f"Database constraint violation: {exc}") from exc
            logger.error(
                'Backend query execution failed ({}): {}',
                self.backend_type.value,
                exc,
                exc_info=True,
            )
            raise CharactersRAGDBError(f"Query execution failed: {exc}") from exc

    def discard_voice_confirmation(
        self, session_id: str, user_id: int, pending: dict[str, Any], history: list[dict[str, Any]]
    ) -> None:
        """Clear only the failed confirmation, leaving a newer or already claimed turn intact."""
        with self.transaction() as conn:
            row = conn.execute(
                """SELECT pending_intent, conversation_history, last_activity FROM voice_sessions
                   WHERE session_id = ? AND user_id = ? AND state = 'awaiting_confirmation'""",
                (session_id, user_id),
            ).fetchone()
            if not row or not row["pending_intent"]:
                return
            # Older saves and resumed sessions can encode the same JSON with different whitespace.
            if json.loads(row["pending_intent"]) != pending or json.loads(row["conversation_history"]) != history:
                return
            conn.execute(
                """UPDATE voice_sessions SET state = 'idle', pending_intent = NULL
                   WHERE session_id = ? AND user_id = ? AND state = 'awaiting_confirmation'
                     AND last_activity = ? AND pending_intent = ?""",
                (session_id, user_id, row["last_activity"], row["pending_intent"]),
            )

    def delete_owned_voice_command(
        self, command_id: str, user_id: int, *, persona_id: str | None = None, hard_delete: bool = False
    ) -> dict[str, Any] | None:
        """Delete one live user command and return the actual registry bucket in the same statement."""
        if user_id == 0:
            return None
        params: list[Any] = []
        if hard_delete:
            query = "DELETE FROM voice_commands"
        else:
            query = "UPDATE voice_commands SET deleted = ?, updated_at = ?"
            params.extend((1, self._get_current_utc_timestamp_iso()))
        query += " WHERE id = ? AND user_id = ? AND deleted = ?"
        params.extend((command_id, user_id, 0))
        if persona_id is not None:
            query += " AND persona_id = ?"
            params.append(persona_id)
        with self.transaction() as conn:
            row = conn.execute(query + " RETURNING id, persona_id", tuple(params)).fetchone()
            return dict(row) if row else None

    def upsert_voice_command(
        self,
        *,
        command_id: str,
        user_id: int,
        persona_id: str | None,
        connection_id: str | None,
        name: str,
        phrases: list[str] | str,
        action_type: str,
        action_config: dict[str, Any] | str,
        priority: int,
        enabled: bool,
        requires_confirmation: bool,
        description: str | None,
        created_at: str,
        updated_at: str,
    ) -> None:
        """Persist a user-defined voice command for VoiceAssistant helpers."""
        phrases_json = phrases if isinstance(phrases, str) else json.dumps(phrases)
        action_config_json = (
            action_config if isinstance(action_config, str) else json.dumps(action_config)
        )
        self.execute_query(
            """
            INSERT INTO voice_commands (
                id, user_id, persona_id, connection_id, name, phrases,
                action_type, action_config, priority, enabled,
                requires_confirmation, description, created_at, updated_at, deleted
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                user_id = excluded.user_id,
                persona_id = excluded.persona_id,
                connection_id = excluded.connection_id,
                name = excluded.name,
                phrases = excluded.phrases,
                action_type = excluded.action_type,
                action_config = excluded.action_config,
                priority = excluded.priority,
                enabled = excluded.enabled,
                requires_confirmation = excluded.requires_confirmation,
                description = excluded.description,
                updated_at = excluded.updated_at,
                deleted = excluded.deleted
            """,
            (
                command_id,
                user_id,
                persona_id,
                connection_id,
                name,
                phrases_json,
                action_type,
                action_config_json,
                priority,
                1 if enabled else 0,
                1 if requires_confirmation else 0,
                description,
                created_at,
                updated_at,
                0,
            ),
            commit=True,
        )

    def transition_voice_session(
        self, session_id: str, user_id: int, *, activity: str, previous: str, target: str
    ) -> bool:
        """Claim a specific snapshot for a command or cancel its pending confirmation."""
        # Older SQLite rows can spell the same instant with different UTC offsets.
        observed = _utc_timestamp_expr(self.backend_type, "last_activity")
        with self.transaction() as conn:
            row = conn.execute(
                f"""UPDATE voice_sessions SET state = ?, pending_intent = NULL
                   WHERE session_id = ? AND user_id = ? AND {observed} = ? AND state = ?
                   RETURNING session_id""",  # nosec B608 - fixed last_activity expression, all values bound
                (target, session_id, user_id, utc_iso_sort_key(activity), previous),
            ).fetchone()
            return row is not None

    def complete_voice_turn(
        self, session_id: str, user_id: int, *, activity: str, state: str, context: str,
        history: str, pending: str | None, result: str | None, last_activity: str,
    ) -> None:
        """Finish a claimed turn without recreating a session deleted during the action."""
        # Older SQLite rows can spell the same instant with different UTC offsets.
        observed = _utc_timestamp_expr(self.backend_type, "last_activity")
        with self.transaction() as conn:
            row = conn.execute(
                f"""UPDATE voice_sessions SET state = ?, context = ?, conversation_history = ?,
                          pending_intent = ?, last_action_result = ?, last_activity = ?
                   WHERE session_id = ? AND user_id = ? AND {observed} = ? AND state = 'processing'
                   RETURNING session_id""",  # nosec B608 - fixed last_activity expression, all values bound
                (state, context, history, pending, result, last_activity, session_id, user_id, utc_iso_sort_key(activity)),
            ).fetchone()
            if row is None:
                raise CharactersRAGDBError("Voice session changed during command")

    @_owned_database_call
    def execute_many(
        self,
        query: str,
        params_list: list[tuple],
        *,
        commit: bool = False,
    ) -> Any | None:
        """
        Executes a parameterized SQL query multiple times with a list of parameter sets.

        Args:
            query: The SQL query string.
            params_list: A list of tuples, where each tuple contains parameters for one execution.
                         If empty or invalid, the method returns None without executing.
            commit: If True, and not within an explicit transaction context,
                    commits the transaction after execution. Defaults to False.

        Returns:
            The sqlite3.Cursor object after execution, or None if params_list is empty/invalid.

        Raises:
            ConflictError: If an SQLite IntegrityError due to a "unique constraint failed" occurs during batch.
            CharactersRAGDBError: For other SQLite errors or general batch execution failures.
        """
        conn = self.get_connection()
        if not isinstance(params_list, list) or not params_list:
            logger.debug("execute_many called with empty or invalid params_list.")
            return None
        try:
            logger.debug(
                'Executing Many on backend {}: {}... with {} sets.',
                self.backend_type.value,
                query[:150],
                len(params_list),
            )
            prepared_query, prepared_params_list = self._prepare_backend_many_statement(query, params_list)
            cursor = conn.cursor()
            cursor.executemany(prepared_query, prepared_params_list)
            if commit:
                try:
                    if self.backend_type == BackendType.SQLITE:
                        if not conn.in_transaction:
                            conn.commit()
                            logger.debug("Committed Many directly by execute_many.")
                    else:
                        conn.commit()
                except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
                    logger.error(
                        'Commit failed after execute_many on backend {}: {}',
                        self.backend_type.value,
                        exc,
                        exc_info=True,
                    )
                    raise CharactersRAGDBError(f"Database commit failed: {exc}") from exc
            return cursor
        except sqlite3.IntegrityError as e:
            logger.warning(f"Integrity constraint violation during batch: {query[:150]}... Error: {e}")
            if "unique constraint failed" in str(e).lower():
                raise ConflictError(message=f"Unique constraint violation during batch: {e}") from e
            raise CharactersRAGDBError(f"Database constraint violation during batch: {e}") from e
        except sqlite3.Error as e:
            logger.error(f"Execute Many failed: {query[:150]}... Error: {e}", exc_info=True)
            raise CharactersRAGDBError(f"Execute Many failed: {e}") from e
        except BackendDatabaseError as exc:
            msg = str(exc).lower()
            if "duplicate key" in msg or "unique constraint" in msg:
                raise ConflictError(message=f"Database constraint violation during batch: {exc}") from exc
            logger.error(
                'Backend execute_many failed ({}): {}',
                self.backend_type.value,
                exc,
                exc_info=True,
            )
            raise CharactersRAGDBError(f"Execute Many failed: {exc}") from exc

    # --- Transaction Context ---
    @property
    def in_transaction(self) -> bool:
        """Whether the current operation already has a transaction.

        Endpoint publication owners use this before acquiring process locks to
        avoid borrowing an outer transaction with a reversed lock order.
        PostgreSQL cannot distinguish raw BEGIN from an implicit transaction by
        driver status. Publication owners must check before their own reads and
        treat any pre-existing transaction as borrowed, never settle it.
        """
        if self.backend_type == BackendType.SQLITE:
            return bool(self.get_connection().in_transaction)
        backend = self._get_pinned_backend() or self.backend
        raw = self._get_thread_connection()
        driver_status = getattr(getattr(raw, "info", None), "transaction_status", None)
        return bool(
            getattr(self._connection_state(), "tx_depth", 0)
            or cast("PostgreSQLBackend", backend)._tx_depth(raw)
            or getattr(driver_status, "name", None) not in {None, "IDLE"}
        )

    def require_managed_transaction_connection(self, conn: Any) -> None:
        """Require the current operation's ChaCha transaction before publication.

        Native PostgreSQL backend transactions cannot safely use ambient ChaCha
        metadata methods, which otherwise may commit the caller's transaction.
        Foreign, idle, or native-only connections reject before any insertion.
        """
        current = self.get_connection()
        if self.backend_type == BackendType.SQLITE:
            valid = conn is current and current.in_transaction
        else:
            valid = (
                isinstance(conn, BackendConnectionWrapper)
                and conn._db is self
                and conn._connection is current._connection
                and getattr(self._connection_state(), "tx_depth", 0) > 0
                and cast("PostgreSQLBackend", conn._backend)._tx_depth(conn._connection) == 0
            )
        if not valid:
            raise InputError("Publication requires a connection from the current ChaCha transaction.")

    def _lock_workspace_for_content_write(self, conn: Any, workspace_id: str) -> None:
        """Use the same live-parent check as the Workspace store's child writers."""
        self.workspace_store.lock_workspace_for_content_write(conn, workspace_id)

    @contextlib.contextmanager
    def _tagging_read_snapshot(self) -> Iterator[object | None]:
        """Own a short read snapshot, yielding no checkout for caller-owned work."""
        state = self._connection_state()
        if getattr(state, "borrowed", False) or getattr(state, "tx_depth", 0):
            yield None
            return
        if getattr(getattr(state, "conn", None), "in_transaction", False) or self.get_connection().in_transaction:
            yield None
            return
        checkout = state.conn
        if self.backend_type == BackendType.SQLITE:
            # Ordinary writes take BEGIN IMMEDIATE, which would block behind a deleter.
            checkout.execute("BEGIN DEFERRED")
            try:
                yield checkout
            finally:
                checkout.rollback()
        else:
            read = BackendManagedTransaction(self, preserve_existing=True)
            with read as conn:
                if not read._managed or state.conn is not checkout:
                    yield None
                    return
                conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                yield checkout

    def _keyword_publication(
        self, *, owner_client_ids: tuple[str, ...] | None = None
    ) -> contextlib.AbstractContextManager[Any]:
        """Enter a private fresh publication or join its current generation."""
        from .chacha.keyword_publication import keyword_publication

        return keyword_publication(self, owner_client_ids=owner_client_ids)

    def _require_keyword_publication(self, conn: Any, *, owner_client_id: str | None = None) -> None:
        """Require the actual current admitted connection without acquiring."""
        from .chacha.keyword_publication import require_keyword_publication

        require_keyword_publication(self, conn, owner_client_id=owner_client_id)

    def transaction(self, *, preserve_existing: bool = False) -> TransactionContextManager | BackendManagedTransaction:
        """Optionally join driver-open caller work without committing or rolling it back."""
        if self.backend_type == BackendType.SQLITE:
            return TransactionContextManager(self)
        return BackendManagedTransaction(self, preserve_existing=preserve_existing)

    @contextlib.contextmanager
    def savepoint_transaction(self, *, conn: Any | None = None) -> Iterator[Any]:
        """Keep one compound operation atomic, including within a caller-owned transaction."""
        transaction = contextlib.nullcontext(conn) if conn is not None else self.transaction(preserve_existing=True)
        with transaction as conn:
            conn.execute("SAVEPOINT chacha_compound_write")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK TO SAVEPOINT chacha_compound_write")
                conn.execute("RELEASE SAVEPOINT chacha_compound_write")
                raise
            else:
                conn.execute("RELEASE SAVEPOINT chacha_compound_write")

    # --- Schema Initialization and Migration ---
    @classmethod
    def _prepare_sqlite_schema_drift_fixture(
        cls,
        db_path: Path | str,
        *,
        version: int,
        drop_tables: tuple[str, ...],
    ) -> None:
        """Prepare a controlled SQLite schema drift fixture for migration regression tests."""
        if version < 0 or version > cls._CURRENT_SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema fixture version: {version}")

        unsupported_tables = set(drop_tables) - set(cls._SQLITE_MIGRATION_FIXTURE_DROP_STATEMENTS)
        if unsupported_tables:
            raise ValueError(f"Unsupported schema fixture table drops: {sorted(unsupported_tables)}")

        with sqlite3.connect(str(db_path)) as conn:
            conn.execute("PRAGMA foreign_keys = OFF")
            conn.execute(
                "UPDATE db_schema_version SET version = ? WHERE schema_name = ?",
                (version, cls._SCHEMA_NAME),
            )
            for table_name in drop_tables:
                conn.execute(cls._SQLITE_MIGRATION_FIXTURE_DROP_STATEMENTS[table_name])
            conn.commit()

    def _sqlite_linear_migration_steps(self) -> dict[int, Callable[[sqlite3.Connection], None]]:
        """Return SQLite schema migrations keyed by their source schema version."""
        return {version: bind(getattr(sqlite_steps, name), self.ctx) for version, name in sqlite_steps.SQLITE_STEPS.items()}

    def _run_sqlite_linear_migration_step(
        self,
        conn: sqlite3.Connection,
        *,
        from_version: int,
        target_version: int,
        initial_version: int,
    ) -> int:
        steps = self._sqlite_linear_migration_steps()
        step = steps.get(from_version)
        if step is None:
            raise SchemaError(
                f"Migration path undefined for '{self._SCHEMA_NAME}' from version {from_version} to {target_version} "
                f"while migrating from {initial_version} to {target_version}. Manual migration or a new database may be required."
            )
        step(conn)
        next_version = sqlite_schema._get_db_version(self.ctx, conn)
        expected_version = from_version + 1
        if next_version != expected_version:
            raise SchemaError(
                f"SQLite migration for '{self._SCHEMA_NAME}' advanced from version {from_version} to {next_version}; "
                f"expected {expected_version} while migrating from {initial_version} to {target_version}."
            )
        return next_version

    @staticmethod
    def _sqlite_table_names(conn: sqlite3.Connection) -> set[str]:
        """Return the SQLite table names visible to a migration connection."""
        return sqlite_schema._sqlite_table_names(conn)

    @classmethod
    def _sqlite_column_names(cls, conn: sqlite3.Connection, table_name: str) -> set[str]:
        """Return column names for controlled SQLite schema introspection."""
        return sqlite_schema._sqlite_column_names(conn, table_name)

    @classmethod
    def _sqlite_index_names(cls, conn: sqlite3.Connection, table_name: str) -> set[str]:
        """Return index names for controlled SQLite schema introspection."""
        return sqlite_schema._sqlite_index_names(conn, table_name)

    def _get_db_version(self, conn: sqlite3.Connection) -> int:
        """
        Retrieves the current schema version from the `db_schema_version` table
        for the schema named `self._SCHEMA_NAME`.

        Args:
            conn: The active sqlite3.Connection.

        Returns:
            The current schema version as an integer, or 0 if the table or entry
            for `self._SCHEMA_NAME` does not exist (indicating a fresh database).

        Raises:
            SchemaError: If there is an unexpected SQL error while querying the version,
                         other than "no such table".
        """
        return sqlite_schema._get_db_version(self.ctx, conn)

    @staticmethod
    def _note_task_v60_hash(value: object) -> str:
        """Forward to ``ChaChaContext.note_task_v60_hash``."""
        from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext

        return ChaChaContext.note_task_v60_hash(value)

    def _canonicalize_legacy_task_v60(
        self, row: Mapping[str, Any], *, owner_user_id: str
    ) -> tuple[str, str | None, str | None]:
        """Forward to ``ChaChaContext.canonicalize_legacy_task_v60``."""
        from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext

        return ChaChaContext.canonicalize_legacy_task_v60(row, owner_user_id=owner_user_id)

    @staticmethod
    def _normalize_postgres_catalog_expression(value: Any) -> str:
        """Forward to ``ChaChaContext.normalize_postgres_catalog_expression``."""
        from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext

        return ChaChaContext.normalize_postgres_catalog_expression(value)

    @classmethod
    def _note_task_v60_json_safe(cls, value: Any) -> Any:
        """Forward to ``ChaChaContext.note_task_v60_json_safe``."""
        from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext

        return ChaChaContext.note_task_v60_json_safe(value)

    @staticmethod
    def _canonical_json_text_v61(value: object) -> str:
        """Forward to ``ChaChaContext.canonical_json_text_v61``."""
        from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext

        return ChaChaContext.canonical_json_text_v61(value)

    def _prove_moodboard_collection_sync_ids_v61(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        *,
        owner_user_id: str,
        collection_sync_ids: Iterable[str],
    ) -> None:
        """Require each portable collection identity to resolve once for its owner."""
        requested = sorted({str(value).strip() for value in collection_sync_ids})
        if not requested:
            return
        resolved: dict[str, list[str]] = {sync_id: [] for sync_id in requested}
        for offset in range(0, len(requested), 400):
            batch = requested[offset : offset + 400]
            placeholders = ",".join("?" for _ in batch)
            query, params = self._prepare_backend_statement(
                "SELECT sync_id,client_id FROM keyword_collections "
                f"WHERE sync_id IN ({placeholders})",  # nosec B608 - placeholders only.
                tuple(batch),
            )
            for row in conn.execute(query, params or ()).fetchall():
                sync_id = str(row["sync_id"]).strip()
                if sync_id in resolved:
                    resolved[sync_id].append(str(row["client_id"]).strip())
        for owners in resolved.values():
            if owners != [owner_user_id]:
                raise ValueError(
                    "moodboard portable collection identity is unavailable"
                )

    def legacy_moodboard_rule_v61(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        raw_value: object,
        *,
        owner_user_id: str,
    ) -> tuple[dict[str, Any] | None, str | None, str | None]:
        if raw_value is None:
            return None, None, None
        source = raw_value
        try:
            parsed = json.loads(str(raw_value)) if isinstance(raw_value, str) else raw_value
            if not isinstance(parsed, Mapping):
                raise ValueError("legacy moodboard smart rule is not an object")
            allowed = {
                "query", "keyword_tokens", "collection_ids", "notebook_collection_ids",
                "collection_sync_ids", "sources", "updated", "updated_after", "updated_before",
            }
            if set(parsed) - allowed:
                raise ValueError("legacy moodboard smart rule has unknown fields")
            collection_sync_ids = list(parsed.get("collection_sync_ids") or [])
            self._prove_moodboard_collection_sync_ids_v61(
                conn,
                owner_user_id=owner_user_id,
                collection_sync_ids=collection_sync_ids,
            )
            legacy_collection_ids = list(parsed.get("collection_ids") or [])
            legacy_collection_ids.extend(parsed.get("notebook_collection_ids") or [])
            for collection_id in legacy_collection_ids:
                rows = conn.execute(
                    "SELECT sync_id FROM keyword_collections WHERE id=? AND client_id=?",
                    (collection_id, owner_user_id),
                ).fetchall()
                if len(rows) != 1 or not str(rows[0]["sync_id"]).strip():
                    raise ValueError("legacy moodboard collection identity is unavailable")
                collection_sync_ids.append(str(rows[0]["sync_id"]))
            self._prove_moodboard_collection_sync_ids_v61(
                conn,
                owner_user_id=owner_user_id,
                collection_sync_ids=collection_sync_ids,
            )
            updated = parsed.get("updated")
            if updated is None:
                updated = {
                    "after": parsed.get("updated_after"),
                    "before": parsed.get("updated_before"),
                }
            canonical = {
                "query": parsed.get("query"),
                "keyword_tokens": list(parsed.get("keyword_tokens") or []),
                "collection_sync_ids": collection_sync_ids,
                "sources": list(parsed.get("sources") or []),
                "updated": updated,
            }
            return canonical, None, None
        except (LookupError, TypeError, ValueError, json.JSONDecodeError) as exc:
            try:
                diagnostic = moodboard_studio_legacy_source_diagnostic(
                    "legacy_moodboard_rule_invalid", {"smart_rule": source}
                )
            except NotesMoodboardStudioContractError as diagnostic_exc:
                raise SchemaError(
                    "Notes moodboard v61 migration found oversized canonical state."
                ) from diagnostic_exc
            logger.warning("Legacy moodboard smart rule blocked canonical readiness: {}", type(exc).__name__)
            return None, diagnostic["code"], diagnostic["source_hash"]




    def repair_conversation_assistant_identity(self, conn: Any) -> None:
        """Repair only historical missing Character fields, comparing locked normalized bindings."""
        repair_scope: contextlib.AbstractContextManager[ChaChaOperation | None]
        if self.backend_type == BackendType.POSTGRESQL:
            # Schema transactions own their checkout independently of a live request.
            repair_scope = chacha_operation(
                independent=True,
                bindings=(ExternalConnection(self, conn._connection, conn._backend),),
            )
        else:
            repair_scope = contextlib.nullcontext()
        with repair_scope:
            if self.backend_type == BackendType.POSTGRESQL:
                conn = BackendConnectionWrapper(self, conn._connection, conn._backend)
            query = """
                SELECT id, character_id, assistant_kind, assistant_id, persona_memory_mode,
                       assistant_startup_json
                  FROM conversations
                 WHERE character_id IS NOT NULL
                   AND (COALESCE(TRIM(assistant_kind), '') = ''
                        OR COALESCE(TRIM(assistant_id), '') = '')
            """
            if self.backend_type == BackendType.POSTGRESQL:
                # Clean storage needs validation without requesting write permissions.
                if conn.execute(query + " LIMIT 1").fetchone() is None:
                    return
                query += " FOR UPDATE"
            rows = conn.execute(query).fetchall()
            for row in rows:
                kind = row["assistant_kind"]
                assistant_id = row["assistant_id"]
                if kind is None or not kind.strip(" "):
                    kind = "character"
                if assistant_id is None or not assistant_id.strip(" "):
                    assistant_id = str(row["character_id"])
                try:
                    binding = self.conversation_store._normalize_conversation_assistant_identity(
                        character_id=row["character_id"], assistant_kind=kind,
                        assistant_id=assistant_id, persona_memory_mode=row["persona_memory_mode"],
                    )
                except InputError:
                    preserve_origin = False
                else:
                    preserve_origin = self.conversation_store._assistant_identity_matches(row, binding)
                conn.execute(
                    "UPDATE conversations SET assistant_kind = ?, assistant_id = ?, assistant_startup_json = ? WHERE id = ?",
                    (kind, assistant_id, row["assistant_startup_json"] if preserve_origin else None, row["id"]),
                )

    def supports_notes_moodboard_studio_v61(self) -> bool:
        """Return whether this database instance has the v61 product catalog revision."""
        if self.backend_type == BackendType.POSTGRESQL:
            cached = getattr(self, "runtime_schema_version", None)
            if cached is not None:
                return int(cached) >= 63
            return postgres_schema._get_schema_version_postgres(self.ctx, None) >= 63
        return self._CURRENT_SCHEMA_VERSION >= 63

    @staticmethod
    def _serialize_note_clipper_json_field(value: Any, field_name: str) -> str:
        if value is None:
            return "{}"
        if isinstance(value, str):
            try:
                json.loads(value)
            except json.JSONDecodeError as exc:
                raise InputError(f"{field_name} must be valid JSON when provided as a string.") from exc
            return value
        if isinstance(value, (dict, list)):
            try:
                return json.dumps(value)
            except TypeError as exc:
                raise InputError(f"{field_name} must be JSON serializable.") from exc
        raise InputError(f"{field_name} must be a mapping, list, JSON string, or None.")

    @staticmethod
    def _is_canonical_uuid4(value: str) -> bool:
        try:
            parsed = uuid.UUID(value)
        except (AttributeError, ValueError):
            return False
        return parsed.version == 4 and str(parsed) == value

    def _fetch_note_clipper_document_row(
        self,
        *,
        column: str,
        value: str,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
        include_deleted: bool = False,
    ) -> dict[str, Any] | None:
        if column not in {"clip_id", "note_id"}:
            raise InputError("Unsupported note clipper document lookup column.")
        owner_clause = "client_id = ? AND " if self.backend_type == BackendType.POSTGRESQL else ""
        query = f"SELECT * FROM note_clipper_documents WHERE {owner_clause}{column} = ?"  # nosec B608
        params: list[Any] = []
        if owner_clause:
            params.append(self.client_id)
        params.append(value)
        if not include_deleted:
            query += " AND deleted = ?"
            params.append(False if self.backend_type == BackendType.POSTGRESQL else 0)
        if conn is None:
            cursor = self.execute_query(query, tuple(params), read_only=True)
        else:
            prepared_query, prepared_params = self._prepare_backend_statement(query, tuple(params))
            cursor = conn.execute(prepared_query, prepared_params or ())
        row = cursor.fetchone()
        return self._deserialize_row_fields(
            row,
            ["capture_metadata_json", "analysis_json", "content_budget_json"],
        ) if row else None

    def get_note_clipper_document_by_clip_id(self, clip_id: str) -> dict[str, Any] | None:
        """Return the active clipper document for a clip id."""
        return self._fetch_note_clipper_document_row(column="clip_id", value=clip_id)

    def get_note_clipper_document_by_note_id(self, note_id: str) -> dict[str, Any] | None:
        """Return the active clipper document for a note id."""
        return self._fetch_note_clipper_document_row(column="note_id", value=note_id)

    def upsert_note_clipper_document(
        self,
        *,
        clip_id: str,
        note_id: str,
        clip_type: str,
        source_url: str | None = None,
        source_title: str | None = None,
        capture_metadata: dict[str, Any] | list[Any] | str | None = None,
        enrichments: dict[str, Any] | list[Any] | str | None = None,
        content_budget: dict[str, Any] | list[Any] | str | None = None,
        source_note_version: int | None = None,
        conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
    ) -> dict[str, Any]:
        normalized_clip_id = str(clip_id).strip()
        normalized_note_id = str(note_id).strip()
        normalized_clip_type = str(clip_type).strip()
        if not normalized_clip_id or not normalized_note_id:
            raise InputError("clip_id and note_id are required.")
        if not self._is_canonical_uuid4(normalized_note_id):
            raise InputError("note_id must be a canonical UUIDv4 string.")
        if not normalized_clip_type:
            raise InputError("clip_type cannot be empty.")
        if source_note_version is not None and (not isinstance(source_note_version, int) or source_note_version < 1):
            raise InputError("source_note_version must be an integer >= 1 when provided.")

        now = self._get_current_utc_timestamp_iso()
        capture_metadata_json = self._serialize_note_clipper_json_field(capture_metadata, "capture_metadata")
        analysis_json = self._serialize_note_clipper_json_field(enrichments, "enrichments")
        content_budget_json = self._serialize_note_clipper_json_field(content_budget, "content_budget")
        deleted_value = False if self.backend_type == BackendType.POSTGRESQL else 0
        postgres = self.backend_type == BackendType.POSTGRESQL
        if postgres:
            query = (
                "INSERT INTO note_clipper_documents ("
                "client_id, clip_id, note_id, clip_type, source_url, source_title, capture_metadata_json, "
                "analysis_json, content_budget_json, source_note_version, created_at, last_modified, deleted"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(client_id, clip_id) DO UPDATE SET "
                "clip_type = excluded.clip_type, "
                "source_url = excluded.source_url, "
                "source_title = excluded.source_title, "
                "capture_metadata_json = excluded.capture_metadata_json, "
                "analysis_json = excluded.analysis_json, "
                "content_budget_json = excluded.content_budget_json, "
                "source_note_version = excluded.source_note_version, "
                "last_modified = excluded.last_modified, "
                "deleted = excluded.deleted"
            )
        else:
            query = (
                "INSERT INTO note_clipper_documents ("
                "clip_id, note_id, clip_type, source_url, source_title, capture_metadata_json, "
                "analysis_json, content_budget_json, source_note_version, created_at, last_modified, deleted"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(clip_id) DO UPDATE SET "
                "clip_type = excluded.clip_type, "
                "source_url = excluded.source_url, "
                "source_title = excluded.source_title, "
                "capture_metadata_json = excluded.capture_metadata_json, "
                "analysis_json = excluded.analysis_json, "
                "content_budget_json = excluded.content_budget_json, "
                "source_note_version = excluded.source_note_version, "
                "last_modified = excluded.last_modified, "
                "deleted = excluded.deleted"
            )
        # A delayed save can finish its status write after a newer capture committed.
        query += (
            " WHERE note_clipper_documents.source_note_version IS NULL "
            "OR excluded.source_note_version IS NULL "
            "OR note_clipper_documents.source_note_version <= excluded.source_note_version"
        )
        params = (
            *((self.client_id,) if postgres else ()),
            normalized_clip_id,
            normalized_note_id,
            normalized_clip_type,
            source_url,
            source_title,
            capture_metadata_json,
            analysis_json,
            content_budget_json,
            source_note_version,
            now,
            now,
            deleted_value,
        )

        def _execute(inner_conn: sqlite3.Connection | BackendConnectionWrapper) -> dict[str, Any]:
            owner_clause = "client_id = ? AND " if postgres else ""
            owner_params: tuple[Any, ...] = (self.client_id,) if postgres else ()
            existing_mapping = inner_conn.execute(
                f"SELECT note_id FROM note_clipper_documents WHERE {owner_clause}clip_id = ?",  # nosec B608
                (*owner_params, normalized_clip_id),
            ).fetchone()
            if (
                existing_mapping is not None
                and str(existing_mapping["note_id"]) != normalized_note_id
            ):
                raise ConflictError(
                    "Clip ID is already mapped to a different canonical note.",
                    entity="note_clipper_documents",
                    entity_id=normalized_clip_id,
                )
            note_row = inner_conn.execute(
                f"SELECT id FROM notes WHERE {owner_clause}id = ? AND deleted = ?",  # nosec B608
                (
                    *owner_params,
                    normalized_note_id,
                    False if self.backend_type == BackendType.POSTGRESQL else 0,
                ),
            ).fetchone()
            if note_row is None:
                raise ConflictError(
                    "Canonical note not found or deleted.",
                    entity="notes",
                    entity_id=normalized_note_id,
                )
            prepared_query, prepared_params = self._prepare_backend_statement(query, params)
            inner_conn.execute(prepared_query, prepared_params or ())
            document = self._fetch_note_clipper_document_row(
                column="clip_id",
                value=normalized_clip_id,
                conn=inner_conn,
            )
            if document is None:
                raise CharactersRAGDBError(
                    f"Failed to read web clipper document for clip ID '{normalized_clip_id}'."
                )
            return document

        if conn is None:
            with self.transaction() as transaction_conn:
                return _execute(transaction_conn)
        return _execute(conn)

    def record_note_clipper_save_outcome(
        self,
        *,
        clip_id: str,
        note_id: str,
        expected_pending_budget: dict[str, Any],
        content_budget: dict[str, Any],
    ) -> bool:
        """Replace the uniquely marked budget of the capture that produced the outcome."""
        postgres = self.backend_type == BackendType.POSTGRESQL
        owner_clause = " AND client_id = ?" if postgres else ""
        owner_params = (self.client_id,) if postgres else ()
        with self.transaction() as conn:
            result = conn.execute(
                "UPDATE note_clipper_documents SET content_budget_json = ?, last_modified = ? "
                "WHERE clip_id = ? AND note_id = ? AND content_budget_json = ? "
                f"AND deleted = ?{owner_clause}",  # nosec B608 - fixed owner clause.
                (
                    self._serialize_note_clipper_json_field(content_budget, "content_budget"),
                    self._get_current_utc_timestamp_iso(),
                    clip_id,
                    note_id,
                    self._serialize_note_clipper_json_field(expected_pending_budget, "content_budget"),
                    False if postgres else 0,
                    *owner_params,
                ),
            )
            return result.rowcount == 1

    def update_note_clipper_analysis(
        self,
        *,
        clip_id: str,
        note_id: str,
        enrichments: dict[str, Any],
        source_note_version: int,
        conn: sqlite3.Connection | BackendConnectionWrapper,
    ) -> None:
        """Update a live clip's analysis on the note checkout, without replacing its capture budget."""
        postgres = self.backend_type == BackendType.POSTGRESQL
        owner_clause = " AND client_id = ?" if postgres else ""
        owner_params = (self.client_id,) if postgres else ()
        result = conn.execute(
            "UPDATE note_clipper_documents SET analysis_json = ?, source_note_version = ?, last_modified = ? "
            f"WHERE clip_id = ? AND note_id = ? AND deleted = ?{owner_clause}",  # nosec B608 - fixed owner clause.
            (
                self._serialize_note_clipper_json_field(enrichments, "enrichments"),
                source_note_version,
                self._get_current_utc_timestamp_iso(),
                clip_id,
                note_id,
                False if postgres else 0,
                *owner_params,
            ),
        )
        if result.rowcount != 1:
            raise ConflictError("Clip document not found.", entity="note_clipper_documents", entity_id=clip_id)

    def _initialize_schema(self) -> bool:
        """Initialize stores and report whether this was more than a SQLite probe."""
        from tldw_Server_API.app.core.DB_Management.chacha import feedback_schema, manuscript_word_counts
        from tldw_Server_API.app.core.DB_Management.chacha.document_generator_schema import ensure_document_schema
        from tldw_Server_API.app.core.DB_Management.chacha.manuscript_version_schema import (
            ensure_manuscript_version_schema,
        )

        if self.backend_type == BackendType.SQLITE:
            backend = self.backend
            storage_file = backend.database_file_path if isinstance(backend, SQLiteBackend) else None
            guard = (
                contextlib.nullcontext()
                if storage_file is None and self.is_memory_db
                else self._sqlite_schema_init_lock_for_path(str(storage_file) if storage_file else self.db_path_str)
            )
            with guard, schema_bootstrap.sqlite_schema_maintenance(self.ctx, storage_file) as needs_repair:
                if needs_repair:
                    self._initialize_schema_sqlite()
                    feedback_schema.ensure_sqlite(self)
                else:
                    self._message_metadata_table_ready = True
                # These schemas have independent version markers. Check them
                # even on a healthy reopen and finish them before publication.
                manuscript_word_counts.ensure_manuscript_word_counts(self)
                ensure_document_schema(self)
                ensure_manuscript_version_schema(self)
            return needs_repair
        elif self.backend_type == BackendType.POSTGRESQL:
            self._initialize_schema_postgres()
            feedback_schema.ensure_postgres(self.backend)
        else:
            raise NotImplementedError(
                f"Schema initialization not implemented for backend {self.backend_type}"
            )
        manuscript_word_counts.ensure_manuscript_word_counts(self)
        ensure_document_schema(self)
        ensure_manuscript_version_schema(self)
        return True

    @classmethod
    def _sqlite_schema_init_lock_for_path(cls, db_path_str: str) -> threading.RLock:
        """Return a stable bounded stripe for one SQLite DB path."""
        digest = hashlib.blake2b(str(db_path_str).encode("utf-8"), digest_size=8).digest()
        stripe = int.from_bytes(digest, "big") % len(cls._SQLITE_SCHEMA_INIT_LOCKS)
        return cls._SQLITE_SCHEMA_INIT_LOCKS[stripe]

    def ensure_character_tables_ready(self) -> None:
        """
        Ensure the core character tables exist for this database instance.

        Tests occasionally delete the underlying SQLite files while keeping the cached
        CharactersRAGDB instance alive. When a new connection is opened afterwards,
        SQLite creates a fresh, empty database which no longer has the expected schema.
        This guard re-runs schema initialization if we detect that the character_cards
        table is missing.
        """
        if not hasattr(self, "_schema_lock"):
            self._schema_lock = threading.RLock()
        with self._schema_lock:
            try:
                self.execute_query("SELECT 1 FROM character_cards LIMIT 1", read_only=True)
                return
            except CharactersRAGDBError as exc:
                msg = str(exc).lower()
                missing_markers = (
                    "no such table",
                    "does not exist",
                    "missing relation",
                    "undefined table",
                )
                if "character_cards" not in msg or not any(marker in msg for marker in missing_markers):
                    raise
                logger.warning(
                    'Detected missing character_cards table for {}; re-initializing schema.',
                    self.db_path_str,
                )

            # If we reach here the core table is missing; attempt to re-initialize.
            self.default_character_state.invalidate()
            self.close_connection()
            self._initialize_schema()

            # Verify that the table now exists; if not, escalate as SchemaError.
            try:
                self.execute_query("SELECT 1 FROM character_cards LIMIT 1", read_only=True)
            except CharactersRAGDBError as exc:
                logger.error(
                    'Failed to verify character_cards table after schema re-initialization for {}: {}',
                    self.db_path_str,
                    exc,
                )
                raise SchemaError(
                    "Character cards table missing after schema re-initialization."
                ) from exc

    @staticmethod
    def _is_missing_character_table_error(error: CharactersRAGDBError) -> bool:
        message = str(error).lower()
        if "character_cards" not in message:
            return False
        missing_markers = (
            "no such table",
            "does not exist",
            "missing relation",
            "undefined table",
        )
        return any(marker in message for marker in missing_markers)

    def _initialize_schema_sqlite(self) -> None:
        """Finish legacy initialization before transactionally applying post-v67 migrations.

        Legacy schema helpers include scripts that implicitly commit. Run every
        compatibility helper and catalog check before the final transaction,
        including the shared conversation-table helpers used by PostgreSQL.
        """
        from .chacha.migrations.flashcard_sessions import ensure_sqlite_review_session_scope

        conn = self.get_connection()
        target_version = self._CURRENT_SCHEMA_VERSION
        current_db_version = sqlite_schema._get_db_version(self.ctx, conn)
        if target_version >= 93 and current_db_version < 87:
            from .chacha.migrations.sync_history import verify_sqlite_predecessor

            verify_sqlite_predecessor(conn, current_db_version)
        if target_version >= 93 and current_db_version >= 87:
            from .chacha.migrations.sync_history import incoming_sqlite_history, upgrade_sqlite

            if current_db_version > target_version:
                raise SchemaError(f"ChaCha database version {current_db_version} is newer than supported ({target_version}).")
            if current_db_version == target_version:
                incoming_sqlite_history(conn, current_db_version)
                if current_db_version >= 94:
                    from .chacha.owned_workspace_schema import verify_sqlite

                    verify_sqlite(conn)
                if current_db_version >= 95:
                    from .chacha.research_source_schema import verify_sqlite as verify_research_sources

                    verify_research_sources(conn)
                if current_db_version >= 96:
                    from .chacha.research_quick_note_schema import verify_sqlite as verify_quick_notes

                    verify_quick_notes(conn)
                if current_db_version >= 97:
                    from .chacha.research_chat_schema import verify_sqlite as verify_research_chat

                    verify_research_chat(conn)
                if current_db_version >= 98:
                    from .chacha.research_chat_details_schema import verify_sqlite as verify_research_chat_details

                    verify_research_chat_details(conn)
                if current_db_version >= 99:
                    from .chacha.research_studio_schema import verify_sqlite as verify_research_studio

                    verify_research_studio(conn, files=current_db_version >= 100, history=current_db_version >= 101)
            else:
                # Take the writer lock and re-read the version. The SQLite
                # v88 table-copy procedure requires FK actions off before BEGIN.
                conn.execute("PRAGMA foreign_keys = OFF")
                try:
                    with TransactionContextManager(self):
                        current_db_version = sqlite_schema._get_db_version(self.ctx, conn)
                        if current_db_version <= 93:
                            upgrade_sqlite(self.ctx, conn, current_db_version)
                            current_db_version = sqlite_schema._get_db_version(self.ctx, conn)
                        if current_db_version > target_version:
                            raise SchemaError("SQLite schema advanced beyond the supported version.")
                        initial_version = current_db_version
                        while current_db_version < target_version:
                            current_db_version = self._run_sqlite_linear_migration_step(
                                conn, from_version=current_db_version, target_version=target_version,
                                initial_version=initial_version,
                            )
                        ensure_sqlite_review_session_scope(conn)
                        if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                            raise SchemaError("SQLite schema upgrade failed foreign-key verification.")
                finally:
                    conn.execute("PRAGMA foreign_keys = ON")
        if target_version > 67 and current_db_version == target_version:
            with TransactionContextManager(self):
                missing_core_tables = sqlite_schema._missing_current_schema_core_tables_sqlite(self.ctx, conn)
                if missing_core_tables:
                    sqlite_schema._reset_empty_partial_current_schema_marker_sqlite(self.ctx, conn, missing_core_tables)
                    current_db_version = 0
        legacy_target = target_version
        if target_version > 67 and current_db_version < target_version:
            legacy_target = max(67, current_db_version)
        schema_bootstrap._initialize_schema_sqlite_legacy(self.ctx, target_version=legacy_target)
        from tldw_Server_API.app.core.DB_Management.ingestion_sink_receipts import SINK_RECEIPT_DDL

        conn.execute(SINK_RECEIPT_DDL)
        if target_version >= 91:
            from .chacha.migrations.study_pack_jobs import ensure_sqlite_study_pack_job_receipts

            ensure_sqlite_study_pack_job_receipts(conn)
        self.ensure_message_metadata_table(force=True)
        self._ensure_persona_live_voice_session_summaries_table(force=True)
        self._ensure_persona_setup_events_table(force=True)
        self._ensure_conversation_settings_table()
        if target_version >= 20:
            self._ensure_skill_registry_table(initialize_sqlite=True)
        self.ensure_chat_grammars_table()

        if legacy_target == target_version:
            if target_version >= 85:
                from tldw_Server_API.app.core.DB_Management.chacha.persona_transcript_store import (
                    verify_persona_transcript_sqlite,
                )
                verify_persona_transcript_sqlite(conn)
            if target_version >= 86:
                with TransactionContextManager(self):
                    ensure_sqlite_review_session_scope(conn)
            if target_version >= 87:
                sqlite_steps.verify_sqlite_v87_catalog(conn)
            return
        linear_target = 87 if current_db_version < 88 <= target_version else target_version
        with TransactionContextManager(self):
            current_db_version = sqlite_schema._get_db_version(self.ctx, conn)
            # Earlier H1/H2 and ambient companion branches used Persona's version numbers.
            # Repair their marker only when the actual catalog proves that lineage.
            if (
                current_db_version in (68, 69, 70)
                and (
                    self.backend.table_exists("conversation_history_projections", connection=conn)
                    or (
                        current_db_version == 69
                        and self.backend.table_exists("persona_buddy_preferences", connection=conn)
                        and self.backend.table_exists("persona_visual_pack_reviews", connection=conn)
                        and "companion_behavior_json" in {
                            column[1] for column in conn.execute("PRAGMA table_info(persona_visual_packs)")
                        }
                    )
                )
                and "assistant_defaults_explicit_none" not in {
                    column[1] for column in conn.execute("PRAGMA table_info(workspaces)")
                }
            ):
                current_db_version = (
                    68 if "merged_into_sync_id" in {
                        column[1] for column in conn.execute("PRAGMA table_info(keywords)")
                    } else 67
                )
                conn.execute(
                    "UPDATE db_schema_version SET version = ? WHERE schema_name = ?",
                    (current_db_version, self._SCHEMA_NAME),
                )
            while current_db_version < linear_target:
                current_db_version = self._run_sqlite_linear_migration_step(
                    conn,
                    from_version=current_db_version,
                    target_version=linear_target,
                    initial_version=legacy_target,
                )
            if target_version >= 86 and linear_target == target_version:
                ensure_sqlite_review_session_scope(conn)
        if linear_target < target_version:
            # SQLite's table-copy procedure must disable FK actions before BEGIN.
            # Commit the copy only after the remaining steps have succeeded.
            conn.execute("PRAGMA foreign_keys = OFF")
            try:
                with TransactionContextManager(self):
                    current_db_version = sqlite_schema._get_db_version(self.ctx, conn)
                    while current_db_version < target_version:
                        current_db_version = self._run_sqlite_linear_migration_step(
                            conn,
                            from_version=current_db_version,
                            target_version=target_version,
                            initial_version=linear_target,
                        )
                    ensure_sqlite_review_session_scope(conn)
                    if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                        raise SchemaError("SQLite schema upgrade failed foreign-key verification.")
            finally:
                conn.execute("PRAGMA foreign_keys = ON")
        if current_db_version != target_version:
            raise SchemaError("SQLite schema changed during initialization.")
        logger.info("Database schema '{}' migrated to version {}.", self._SCHEMA_NAME, target_version)

    def _initialize_schema_postgres(self):
        """Bootstrap or migrate the ChaCha schema on PostgreSQL."""
        result = schema_bootstrap._initialize_schema_postgres(self.ctx)
        schema_bootstrap.ensure_chat_auxiliary_tables_postgres(self.ctx)
        self._message_metadata_table_ready = True
        self.ensure_chat_grammars_table()
        return result

    def refresh_postgres_tsvectors(self, connection=None) -> None:
        """Populate/refresh tsvector columns backing Postgres FTS searches."""
        if self.backend_type != BackendType.POSTGRESQL:
            return

        for alias, table, columns in self._FTS_CONFIG:
            cast("PostgreSQLBackend", self.backend).create_fts_table(
                table_name=alias,
                source_table=self._map_table_for_backend(table),
                columns=columns,
                connection=connection,
                rebuild=True,
            )

    def rebuild_full_text_indexes(self) -> None:
        """Rebuild FTS indexes for the active backend."""

        if self.backend_type == BackendType.POSTGRESQL:
            try:
                with self.transaction() as conn:
                    raw_conn: RawBackendConnection = getattr(conn, "_connection")  # noqa: B009 -- only the PostgreSQL transaction wraps a raw connection
                    self.refresh_postgres_tsvectors(connection=raw_conn)
            except BackendDatabaseError as exc:
                raise CharactersRAGDBError(f"Failed to rebuild PostgreSQL FTS structures: {exc}") from exc
            return

        if self.backend_type == BackendType.SQLITE:
            try:
                with self.transaction() as conn:
                    for fts_table, _, _ in self._FTS_CONFIG:
                        conn.execute(f"INSERT INTO {fts_table}({fts_table}) VALUES('rebuild')")  # nosec B608
            except sqlite3.Error as exc:
                raise CharactersRAGDBError(f"Failed to rebuild SQLite FTS structures: {exc}") from exc
            return

        raise NotImplementedError(f"FTS rebuild not supported for backend {self.backend_type.value}")

    # ----------------------
    # Message metadata (tool calls)
    # ----------------------
    def ensure_message_metadata_table(self, *, connection: Any | None = None, force: bool = False) -> None:
        """Ensure the message_metadata table exists for the active backend.

        Skipped once the instance has verified the table, unless ``force`` is set:
        the store re-verifies that way after healing a table dropped mid-run.
        """
        # Once-per-instance guard: this DDL used to run (and commit) on every
        # metadata read/write call, costing a statement per message on the
        # chat-history hot path.
        if not force and getattr(self, "_message_metadata_table_ready", False):
            return
        if self.backend_type == BackendType.SQLITE:
            self.execute_query(
                """
                CREATE TABLE IF NOT EXISTS message_metadata(
                  message_id TEXT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
                  tool_calls_json TEXT,
                  extra_json TEXT,
                  last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """,
                script=False,
                commit=True,
            )
            if force and self._CURRENT_SCHEMA_VERSION >= 104:
                from .chacha.migrations import sqlite_steps

                self.execute_query(sqlite_steps.SYNC_MESSAGE_METADATA_INDEX, commit=True)
            self._message_metadata_table_ready = True
            return

        if self.backend_type == BackendType.POSTGRESQL:
            self.backend.execute(
                """
                CREATE TABLE IF NOT EXISTS message_metadata(
                  message_id TEXT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
                  tool_calls_json TEXT,
                  extra_json TEXT,
                  last_modified TIMESTAMP NOT NULL DEFAULT NOW()
                )
                """,
                connection=connection,
            )
            if force and self._POSTGRES_SCHEMA_VERSION >= 110:
                from .chacha.migrations import postgres_steps

                self.backend.execute(postgres_steps.SYNC_MESSAGE_METADATA_INDEX, connection=connection)
            self._message_metadata_table_ready = True
            return

        raise NotImplementedError(
            f"message_metadata table creation not supported for backend {self.backend_type.value}"
        )

    # Message metadata CRUD methods are delegated to MessageStore at module bottom.

    # Persona state CRUD/analytics methods are delegated to PersonaStateStore at module bottom.

    # Message metadata extra / RAG helpers are delegated to MessageStore at module bottom.

    def get_conversation_citations(self, conversation_id: str) -> list[dict[str, Any]]:
        """Return unique retrieved documents and their source messages in citation order."""
        return self.message_store.get_conversation_citations(conversation_id)

    def backfill_tool_calls_from_inline(self, strip_inline: bool = False, limit: int | None = None) -> dict[str, int]:
        """Scan assistant messages for an inline "[tool_calls]: <json>" suffix and backfill message_metadata.

        - Extracts JSON array/object after the last occurrence of "[tool_calls]:" (case-sensitive).
        - Persists it into `message_metadata.tool_calls_json`.
        - If `strip_inline=True`, removes the suffix from message content using optimistic locking.

        Returns counts: { scanned, matched, backfilled, stripped }
        """
        counts = {"scanned": 0, "matched": 0, "backfilled": 0, "stripped": 0}
        pattern = re.compile(r"\[tool_calls\]\s*:\s*(\{.*|\[.*)$", re.DOTALL)

        def _extract(content: str) -> dict[str, Any] | None:
            if not content:
                return None
            m = pattern.search(content)
            if not m:
                return None
            json_str = m.group(1).strip()
            try:
                data = json.loads(json_str)
                # Normalize: ensure list for tool_calls when object provided
                tool_calls = data.get('tool_calls') if isinstance(data, dict) and 'tool_calls' in data else data
                if isinstance(tool_calls, (list, dict)):
                    return {"tool_calls": tool_calls, "prefix_end": m.start(), "json_end": m.end()}
                return None
            except _CHACHA_NONCRITICAL_EXCEPTIONS:
                return None

        try:
            rows: list[dict[str, Any]] = []
            params: tuple[str] | tuple[str, int]
            if self.backend_type == BackendType.SQLITE:
                query = "SELECT id, content, version FROM messages WHERE sender = ? AND deleted = 0"
                params = ("assistant",)
                if limit and isinstance(limit, int):
                    query += " LIMIT ?"
                    params = ("assistant", limit)
                cur = self.execute_query(query, params)
                rows = [dict(r) for r in cur.fetchall()]
            else:
                q = "SELECT id, content, version FROM messages WHERE sender = %s AND deleted = false"
                params = ("assistant",)
                if limit and isinstance(limit, int):
                    q += " LIMIT %s"
                    params = ("assistant", limit)
                res = self.backend.execute(q, params)
                fetched = res.rows
                # The backend normalizes native result rows to named dictionaries.
                for r in fetched:
                    with contextlib.suppress(*_CHACHA_NONCRITICAL_EXCEPTIONS):
                        rows.append({"id": r["id"], "content": r["content"], "version": r["version"]})

            for row in rows:
                counts["scanned"] += 1
                mid = row.get('id')
                if not isinstance(mid, str) or not mid:
                    continue
                content = row.get('content') or ""
                version = row.get('version') or 1
                extracted = _extract(content)
                if not extracted:
                    continue
                counts["matched"] += 1
                tool_calls = extracted.get('tool_calls')
                # Persist tool_calls array/object
                try:
                    if self.add_message_metadata(mid, tool_calls=tool_calls):
                        counts["backfilled"] += 1
                except _CHACHA_NONCRITICAL_EXCEPTIONS:
                    pass
                # Optionally strip inline suffix
                if strip_inline:
                    try:
                        # Trim content up to prefix_end
                        new_content = content[: int(extracted.get('prefix_end') or len(content))].rstrip()
                        self.update_message(mid, {"content": new_content}, expected_version=version)
                        counts["stripped"] += 1
                    except _CHACHA_NONCRITICAL_EXCEPTIONS:
                        # If version changed, skip silently
                        pass
        except _CHACHA_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"backfill_tool_calls_from_inline encountered an error: {e}")
        return counts

    def _apply_postgres_migration_script(self, script: str, conn, *, expected_version: int) -> None:
        return postgres_schema._apply_postgres_migration_script(self.ctx, script, conn, expected_version=expected_version)

    def _get_schema_version_postgres(self, conn, *, lock: bool = False) -> int:
        return postgres_schema._get_schema_version_postgres(self.ctx, conn, lock=lock)

    def _set_schema_version_postgres(self, conn, version: int) -> None:
        return postgres_schema._set_schema_version_postgres(self.ctx, conn, version)

    # --- Internal Helpers ---
    def _get_current_utc_timestamp_iso(self) -> str:
        """Forward to ``ctx.utc_now_iso``."""
        return self.ctx.utc_now_iso()

    def _generate_uuid(self) -> str:
        """Forward to ``ctx.new_uuid``."""
        return self.ctx.new_uuid()

    def _map_table_for_backend(self, table_name: str) -> str:
        """Forward to ``ctx.map_table``."""
        return self.ctx.map_table(table_name)

    # ----------------------
    # Notes Graph: manual edges (note_edges)
    # ----------------------
    def create_manual_note_edge(
        self,
        *,
        user_id: str,
        from_note_id: str,
        to_note_id: str,
        directed: bool = False,
        weight: float | None = 1.0,
        metadata: dict[str, Any] | None = None,
        created_by: str,
    ) -> dict[str, Any]:
        """Create one owner-bound manual link using the canonical lifecycle store."""

        if str(user_id) != str(self.client_id):
            raise InputError("Manual links must use the authenticated owner")
        source_note_id, target_note_id = from_note_id, to_note_id
        if not directed and source_note_id > target_note_id:
            source_note_id, target_note_id = target_note_id, source_note_id
        properties = dict(metadata or {})
        label = properties.pop("label", None)
        if label is not None and not isinstance(label, str):
            raise InputError("Manual link metadata.label must be a string or null")
        timestamp = datetime.fromisoformat(
            self._get_current_utc_timestamp_iso().replace("Z", "+00:00")
        ).astimezone(timezone.utc).isoformat()
        result = self.notes_link_store.upsert(
            edge_id=self._generate_uuid(),
            payload={
                "source_note_id": source_note_id,
                "target_note_id": target_note_id,
                "type": "manual",
                "directed": bool(directed),
                "weight": 1.0 if weight is None else weight,
                "label": label,
                "properties": properties,
                "created_at": timestamp,
                "last_modified": timestamp,
                "created_by": created_by,
            },
            expected_version=None,
        )
        return self.notes_link_store.legacy_dict(result.link)

    def delete_manual_note_edge(self, *, user_id: str, edge_id: str) -> bool:
        """Soft-delete one owner-bound manual link; repeated deletion is idempotent."""

        if str(user_id) != str(self.client_id):
            raise InputError("Manual links must use the authenticated owner")
        existing = self.notes_link_store.get(edge_id)
        if existing is None:
            return False
        if existing.deleted:
            return True
        timestamp = datetime.fromisoformat(
            self._get_current_utc_timestamp_iso().replace("Z", "+00:00")
        ).astimezone(timezone.utc).isoformat()
        self.notes_link_store.tombstone(
            edge_id=edge_id,
            payload={
                "source_note_id": existing.source_note_id,
                "target_note_id": existing.target_note_id,
                "type": existing.type,
                "directed": existing.directed,
                "weight": existing.weight,
                "label": existing.label,
                "properties": dict(existing.properties),
                "created_at": existing.created_at,
                "last_modified": timestamp,
                "created_by": existing.created_by,
                "deleted_at": timestamp,
                "reason": "legacy-api-delete",
            },
            expected_version=existing.version,
        )
        return True

    # ----------------------
    # Notes Graph: batch query helpers
    # ----------------------

    def get_manual_edges_for_notes(self, user_id: str, note_ids: list[str]) -> list[dict[str, Any]]:
        """Return all manual edges touching any of *note_ids* for *user_id*."""
        if str(user_id) != str(self.client_id):
            return []
        return [
            self.notes_link_store.legacy_dict(link)
            for link in self.notes_link_store.list_for_notes(note_ids)
        ]

    # Note graph helper methods are delegated to NoteStore at module bottom.

    def _get_current_db_version(self, conn: sqlite3.Connection, table_name: str, pk_col_name: str,
                                pk_value: Any, *, owner_client_id: str | OwnerScope | None = None) -> int:
        """Forward to ``ctx.current_db_version``."""
        return self.ctx.current_db_version(
            conn, table_name, pk_col_name, pk_value, owner_client_id=owner_client_id
        )

    def _ensure_json_string(self, data: list | dict | set | None) -> str | None:
        """
        Serializes Python list, dict, or set to a JSON string.

        If data is None, returns None. Converts sets to lists before serialization.

        Args:
            data: The Python object (list, dict, set) to serialize, or None.

        Returns:
            A JSON string representation of the data, or None if input was None.
        """
        if data is None:
            return None
        if isinstance(data, set):
            data = list(data)  # Convert set to list before dumping
        return json.dumps(data)

    def _is_unique_violation(self, error: Exception) -> bool:
        """Forward to ``ctx.is_unique_violation``."""
        return self.ctx.is_unique_violation(error)

    # ----------------------
    # Skill registry
    # ----------------------
    def history_skills_may_be_visible(self) -> bool:
        """Read potential model-visible registry state without creating/syncing tables."""
        with self.transaction() as conn:
            if self.backend_type == BackendType.POSTGRESQL:
                from tldw_Server_API.app.core.DB_Management.chacha.skill_registry_schema import (
                    verify_postgres_skill_registry,
                )

                verify_postgres_skill_registry(
                    self.backend, getattr(conn, "_connection", conn), self._normalize_postgres_catalog_expression
                )
            elif not self.backend.table_exists("skill_registry", connection=conn):
                return False
            row = conn.execute(
                "SELECT 1 FROM skill_registry WHERE deleted = FALSE "
                "AND user_invocable = TRUE AND disable_model_invocation = FALSE LIMIT 1"
            ).fetchone()
            return row is not None

    def _ensure_skill_registry_table(self, *, initialize_sqlite: bool = False) -> None:
        """Install the local schema at bootstrap or verify PostgreSQL owner isolation at access."""
        if self.backend_type == BackendType.SQLITE:
            if not initialize_sqlite:
                return
            self.execute_query(
                """
                CREATE TABLE IF NOT EXISTS skill_registry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    description TEXT,
                    argument_hint TEXT,
                    disable_model_invocation BOOLEAN DEFAULT 0,
                    user_invocable BOOLEAN DEFAULT 1,
                    allowed_tools TEXT,
                    model TEXT,
                    context TEXT DEFAULT 'inline',
                    directory_path TEXT NOT NULL,
                    last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    file_hash TEXT,
                    uuid TEXT UNIQUE NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    deleted BOOLEAN DEFAULT 0,
                    version INTEGER NOT NULL DEFAULT 1
                )
                """,
                script=False,
                commit=True,
            )
            self.execute_query(
                "CREATE INDEX IF NOT EXISTS idx_skill_name ON skill_registry(name)",
                script=False,
                commit=True,
            )
            self.execute_query(
                "CREATE INDEX IF NOT EXISTS idx_skill_user_invocable ON skill_registry(user_invocable)",
                script=False,
                commit=True,
            )
            self.execute_query(
                "CREATE INDEX IF NOT EXISTS idx_skill_deleted ON skill_registry(deleted)",
                script=False,
                commit=True,
            )
            return

        if self.backend_type == BackendType.POSTGRESQL:
            with self.transaction() as conn:
                from tldw_Server_API.app.core.DB_Management.chacha.skill_registry_schema import (
                    verify_postgres_skill_registry,
                )

                verify_postgres_skill_registry(
                    self.backend, getattr(conn, "_connection", conn), self._normalize_postgres_catalog_expression
                )
            return

        raise NotImplementedError(
            f"skill_registry table creation not supported for backend {self.backend_type.value}"
        )

    def _coerce_skill_datetime(self, value: Any) -> datetime | None:
        """Best-effort conversion of database timestamps to datetime."""
        if value is None:
            return None
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
        return None

    def _skill_row_to_dict(self, row: Any) -> dict[str, Any] | None:
        """Convert a skill_registry row to a dict with JSON fields decoded."""
        if not row:
            return None
        item = dict(row)
        allowed_tools = item.get("allowed_tools")
        if isinstance(allowed_tools, str):
            try:
                item["allowed_tools"] = json.loads(allowed_tools)
            except json.JSONDecodeError:
                item["allowed_tools"] = [tool.strip() for tool in allowed_tools.split(",") if tool.strip()]
        elif allowed_tools is None:
            item["allowed_tools"] = None
        else:
            item["allowed_tools"] = allowed_tools

        item["disable_model_invocation"] = bool(item.get("disable_model_invocation", False))
        item["user_invocable"] = bool(item.get("user_invocable", True))
        item["deleted"] = bool(item.get("deleted", False))
        item["created_at"] = self._coerce_skill_datetime(item.get("created_at"))
        item["last_modified"] = self._coerce_skill_datetime(item.get("last_modified"))
        return item

    def _skill_bool_value(self, value: bool) -> bool | int:
        return value if self.backend_type == BackendType.POSTGRESQL else int(value)

    _SKILL_REGISTRY_CONTEXTS = {"inline", "fork"}
    _SKILL_REGISTRY_SORT_FIELDS = {"name", "context", "created_at", "last_modified"}
    _SKILL_REGISTRY_SORT_DIRECTIONS = {
        "asc",
        "desc",
    }
    _SKILL_REGISTRY_SORT_CLAUSES = {
        ("name", "asc"): "ORDER BY name ASC",
        ("name", "desc"): "ORDER BY name DESC",
        ("context", "asc"): "ORDER BY context ASC, name ASC",
        ("context", "desc"): "ORDER BY context DESC, name ASC",
        ("created_at", "asc"): "ORDER BY created_at ASC, name ASC",
        ("created_at", "desc"): "ORDER BY created_at DESC, name ASC",
        ("last_modified", "asc"): "ORDER BY last_modified ASC, name ASC",
        ("last_modified", "desc"): "ORDER BY last_modified DESC, name ASC",
    }

    @staticmethod
    def _skill_search_like_pattern(query: str | None) -> str | None:
        """Return an escaped SQL LIKE pattern for skill search, or None when blank."""
        normalized = (query or "").strip().lower()
        if not normalized:
            return None
        escaped = (
            normalized
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        return f"%{escaped}%"

    @staticmethod
    def _normalized_skill_text_filter(value: str | None) -> str | None:
        """Return normalized filter text, or None when blank."""
        normalized = (value or "").strip().lower()
        return normalized or None

    def _skill_registry_sort_clause(self, sort: str, order: str) -> str:
        """Return a safe ORDER BY clause for whitelisted skill registry fields."""
        sort_key = (sort or "name").strip().lower()
        if sort_key not in self._SKILL_REGISTRY_SORT_FIELDS:
            raise InputError("Unsupported skill registry sort field")

        order_key = (order or "asc").strip().lower()
        if order_key not in self._SKILL_REGISTRY_SORT_DIRECTIONS:
            raise InputError("Unsupported skill registry sort order")

        return self._SKILL_REGISTRY_SORT_CLAUSES[(sort_key, order_key)]

    def _skill_registry_filter_clauses(
        self,
        *,
        include_hidden: bool,
        include_deleted: bool,
        q: str | None,
        context: str | None,
        user_invocable: bool | None,
        has_tools: bool | None,
        model: str | None,
    ) -> tuple[list[str], list[Any]]:
        """Build shared skill registry WHERE clauses for list and count queries."""
        clauses: list[str] = []
        params: list[Any] = []
        if not include_deleted:
            clauses.append("deleted = ?")
            params.append(self._skill_bool_value(False))

        if user_invocable is not None:
            clauses.append("user_invocable = ?")
            params.append(self._skill_bool_value(user_invocable))
        elif not include_hidden:
            clauses.append("user_invocable = ?")
            params.append(self._skill_bool_value(True))

        search_pattern = self._skill_search_like_pattern(q)
        if search_pattern is not None:
            clauses.append(
                "("
                "LOWER(name) LIKE ? ESCAPE '\\' "
                "OR LOWER(COALESCE(description, '')) LIKE ? ESCAPE '\\' "
                "OR LOWER(COALESCE(argument_hint, '')) LIKE ? ESCAPE '\\'"
                ")"
            )
            params.extend([search_pattern, search_pattern, search_pattern])

        context_filter = self._normalized_skill_text_filter(context)
        if context_filter is not None:
            if context_filter not in self._SKILL_REGISTRY_CONTEXTS:
                raise InputError("Unsupported skill registry context")
            clauses.append("context = ?")
            params.append(context_filter)

        if has_tools is True:
            clauses.append("allowed_tools IS NOT NULL AND TRIM(allowed_tools) NOT IN ('', '[]')")
        elif has_tools is False:
            clauses.append("(allowed_tools IS NULL OR TRIM(allowed_tools) IN ('', '[]'))")

        model_filter = self._normalized_skill_text_filter(model)
        if model_filter is not None:
            clauses.append("LOWER(COALESCE(model, '')) = ?")
            params.append(model_filter)

        return clauses, params

    def list_skill_registry(
        self,
        *,
        include_hidden: bool = False,
        include_deleted: bool = False,
        q: str | None = None,
        context: str | None = None,
        user_invocable: bool | None = None,
        has_tools: bool | None = None,
        model: str | None = None,
        sort: str = "name",
        order: str = "asc",
        limit: int | None = 100,
        offset: int = 0,
        after_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """List skill registry entries with optional filters."""
        self._ensure_skill_registry_table()
        clauses, params = self._skill_registry_filter_clauses(
            include_hidden=include_hidden,
            include_deleted=include_deleted,
            q=q,
            context=context,
            user_invocable=user_invocable,
            has_tools=has_tools,
            model=model,
        )
        if after_name is not None:
            if sort != "name" or order != "asc" or offset:
                raise InputError("A skill name cursor requires ascending name order and zero offset")
            clauses.append("name > ?")
            params.append(after_name)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_sql = self._skill_registry_sort_clause(sort, order)
        query = (
            "SELECT * FROM skill_registry "  # nosec B608
            f"{where_sql} "
            f"{order_sql}"
        )
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        try:
            cursor = self.execute_query(query, tuple(params))
            return [item for row in cursor.fetchall() if (item := self._skill_row_to_dict(row))]
        except CharactersRAGDBError as exc:
            logger.error(f"Database error listing skills: {exc}")
            raise

    def count_skill_registry(
        self,
        *,
        include_hidden: bool = False,
        include_deleted: bool = False,
        q: str | None = None,
        context: str | None = None,
        user_invocable: bool | None = None,
        has_tools: bool | None = None,
        model: str | None = None,
    ) -> int:
        """Return count of skills in registry."""
        self._ensure_skill_registry_table()
        clauses, params = self._skill_registry_filter_clauses(
            include_hidden=include_hidden,
            include_deleted=include_deleted,
            q=q,
            context=context,
            user_invocable=user_invocable,
            has_tools=has_tools,
            model=model,
        )
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT COUNT(*) AS cnt FROM skill_registry {where_sql}"  # nosec B608
        try:
            cursor = self.execute_query(query, tuple(params))
            row = cursor.fetchone()
            return int(row["cnt"]) if row else 0
        except CharactersRAGDBError as exc:
            logger.error(f"Database error counting skills: {exc}")
            raise

    def get_skill_registry(self, name: str, *, include_deleted: bool = False) -> dict[str, Any] | None:
        """Fetch a skill registry entry by name."""
        self._ensure_skill_registry_table()
        query = "SELECT * FROM skill_registry WHERE name = ?"
        params: list[Any] = [name]
        if not include_deleted:
            query += " AND deleted = ?"
            params.append(self._skill_bool_value(False))
        try:
            cursor = self.execute_query(query, tuple(params))
            return self._skill_row_to_dict(cursor.fetchone())
        except CharactersRAGDBError as exc:
            logger.error(f"Database error fetching skill '{name}': {exc}")
            raise

    def get_skill_registry_by_uuid(self, skill_uuid: str) -> dict[str, Any] | None:
        """Fetch an active or deleted skill registry entry by immutable UUID."""
        self._ensure_skill_registry_table()
        normalized_uuid = str(skill_uuid or "").strip()
        if not normalized_uuid:
            return None
        try:
            cursor = self.execute_query(
                "SELECT * FROM skill_registry WHERE uuid = ?",
                (normalized_uuid,),
            )
            return self._skill_row_to_dict(cursor.fetchone())
        except CharactersRAGDBError as exc:
            logger.error(f"Database error fetching skill UUID '{normalized_uuid}': {exc}")
            raise

    def insert_skill_registry(self, skill_data: dict[str, Any]) -> str:
        """Insert a new skill registry row and return its UUID."""
        self._ensure_skill_registry_table()
        name = str(skill_data.get("name") or "").strip().lower()
        if not name:
            raise InputError("Skill name is required.")
        directory_path = str(skill_data.get("directory_path") or "")
        if not directory_path:
            raise InputError("directory_path is required for skill registry.")

        now = self._get_current_utc_timestamp_iso()
        skill_uuid = str(skill_data.get("uuid") or self._generate_uuid())
        allowed_tools_json = self._ensure_json_string(skill_data.get("allowed_tools"))

        query = (
            "INSERT INTO skill_registry ("
            "name, description, argument_hint, disable_model_invocation, user_invocable, "
            "allowed_tools, model, context, directory_path, last_modified, file_hash, uuid, "
            "created_at, deleted, version"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            name,
            skill_data.get("description"),
            skill_data.get("argument_hint"),
            self._skill_bool_value(bool(skill_data.get("disable_model_invocation", False))),
            self._skill_bool_value(bool(skill_data.get("user_invocable", True))),
            allowed_tools_json,
            skill_data.get("model"),
            skill_data.get("context", "inline"),
            directory_path,
            now,
            skill_data.get("file_hash"),
            skill_uuid,
            skill_data.get("created_at") or now,
            self._skill_bool_value(bool(skill_data.get("deleted", False))),
            int(skill_data.get("version", 1)),
        )
        try:
            self.execute_query(query, params, commit=True)
            return skill_uuid
        except sqlite3.IntegrityError as exc:
            if "unique constraint failed: skill_registry.name" in str(exc).lower():
                raise ConflictError(
                    f"Skill '{name}' already exists.",
                    entity="skill_registry",
                    entity_id=name,
                ) from exc
            if "unique constraint failed: skill_registry.uuid" in str(exc).lower():
                raise ConflictError(
                    "Skill UUID already exists.",
                    entity="skill_registry",
                    entity_id=skill_uuid,
                ) from exc
            raise CharactersRAGDBError(f"Database integrity error adding skill '{name}': {exc}") from exc
        except BackendDatabaseError as exc:
            if self._is_unique_violation(exc):
                raise ConflictError(
                    f"Skill '{name}' already exists.",
                    entity="skill_registry",
                    entity_id=name,
                ) from exc
            raise CharactersRAGDBError(f"Database integrity error adding skill '{name}': {exc}") from exc

    def update_skill_registry(
        self,
        name: str,
        update_data: dict[str, Any],
        expected_version: int,
    ) -> bool:
        """Update a skill registry row using optimistic locking."""
        if not update_data:
            raise InputError(f"No data provided for update of skill '{name}'.")

        self._ensure_skill_registry_table()
        now = self._get_current_utc_timestamp_iso()
        allowed_fields = {
            "description",
            "argument_hint",
            "disable_model_invocation",
            "user_invocable",
            "allowed_tools",
            "model",
            "context",
            "directory_path",
            "file_hash",
            "deleted",
        }

        set_parts: list[str] = []
        params: list[Any] = []
        for key, value in update_data.items():
            if key not in allowed_fields:
                continue
            if key == "allowed_tools":
                params.append(self._ensure_json_string(value))
                set_parts.append("allowed_tools = ?")
            elif key in {"disable_model_invocation", "user_invocable", "deleted"}:
                params.append(self._skill_bool_value(bool(value)))
                set_parts.append(f"{key} = ?")
            else:
                params.append(value)
                set_parts.append(f"{key} = ?")

        if not set_parts:
            raise InputError(f"No supported data provided for update of skill '{name}'.")

        set_parts.extend(["last_modified = ?", "version = version + 1"])
        params.append(now)
        params.extend([name, expected_version])
        query = (
            f"UPDATE skill_registry SET {', '.join(set_parts)} "  # nosec B608
            "WHERE name = ? AND version = ? AND deleted = ?"
        )
        params.append(self._skill_bool_value(False))

        try:
            with self.transaction() as conn:
                current_db_version = self._get_current_db_version(
                    conn, "skill_registry", "name", name,
                    owner_client_id=OwnerScope.NOT_APPLICABLE,  # OwnerScope.NOT_APPLICABLE: skill_registry has no client_id
                )
                if current_db_version != expected_version:
                    raise ConflictError(
                        f"Skill '{name}' was modified (db has {current_db_version}, expected {expected_version}).",
                        entity="skill_registry",
                        entity_id=name,
                    )

                prepared_query, prepared_params = self._prepare_backend_statement(query, tuple(params))
                cursor = conn.execute(prepared_query, prepared_params)
                if cursor.rowcount == 0:
                    raise ConflictError(
                        f"Skill '{name}' update affected 0 rows.",
                        entity="skill_registry",
                        entity_id=name,
                    )
                return True
        except ConflictError:
            raise
        except CharactersRAGDBError as exc:
            logger.error(f"Database error updating skill '{name}': {exc}")
            raise

    def mark_skill_registry_deleted(
        self,
        name: str,
        expected_version: int,
        directory_path: str | None = None,
    ) -> bool:
        """Soft-delete a skill registry row and optionally record its archive path."""
        self._ensure_skill_registry_table()
        now = self._get_current_utc_timestamp_iso()
        next_version = expected_version + 1
        params: tuple[str | int, ...]
        if directory_path is None:
            query = (
                "UPDATE skill_registry SET deleted = ?, last_modified = ?, version = ? "
                "WHERE name = ? AND version = ? AND deleted = ?"
            )
            params = (
                self._skill_bool_value(True),
                now,
                next_version,
                name,
                expected_version,
                self._skill_bool_value(False),
            )
        else:
            query = (
                "UPDATE skill_registry SET deleted = ?, directory_path = ?, "
                "last_modified = ?, version = ? "
                "WHERE name = ? AND version = ? AND deleted = ?"
            )
            params = (
                self._skill_bool_value(True),
                directory_path,
                now,
                next_version,
                name,
                expected_version,
                self._skill_bool_value(False),
            )

        try:
            with self.transaction() as conn:
                try:
                    current_db_version = self._get_current_db_version(
                        conn, "skill_registry", "name", name,
                        owner_client_id=OwnerScope.NOT_APPLICABLE,  # OwnerScope.NOT_APPLICABLE: skill_registry has no client_id
                    )
                except ConflictError:
                    check_deleted = conn.execute(
                        "SELECT deleted, version FROM skill_registry WHERE name = ?",
                        (name,),
                    ).fetchone()
                    if check_deleted and check_deleted["deleted"]:
                        logger.info("Skill '{}' already deleted; soft-delete is idempotent.", name)
                        return True
                    raise

                if current_db_version != expected_version:
                    raise ConflictError(
                        f"Skill '{name}' version mismatch (db has {current_db_version}, expected {expected_version}).",
                        entity="skill_registry",
                        entity_id=name,
                    )

                prepared_query, prepared_params = self._prepare_backend_statement(query, params)
                cursor = conn.execute(prepared_query, prepared_params)
                if cursor.rowcount == 0:
                    raise ConflictError(
                        f"Skill '{name}' delete affected 0 rows.",
                        entity="skill_registry",
                        entity_id=name,
                    )
                return True
        except ConflictError:
            raise
        except CharactersRAGDBError as exc:
            logger.error(f"Database error deleting skill '{name}': {exc}")
            raise

    def bulk_mark_skill_registry_deleted(
        self,
        items: list[tuple[str, int | None]],
        archive_paths: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Soft-delete multiple skill rows and record archive paths atomically."""
        if not items:
            return []

        self._ensure_skill_registry_table()
        now = self._get_current_utc_timestamp_iso()
        deleted_value = self._skill_bool_value(True)
        active_value = self._skill_bool_value(False)
        select_query = "SELECT * FROM skill_registry WHERE name = ?"
        update_query = (
            "UPDATE skill_registry SET deleted = ?, directory_path = ?, "
            "last_modified = ?, version = ? "
            "WHERE name = ? AND version = ? AND deleted = ?"
        )

        try:
            with self.transaction() as conn:
                validated_rows: list[dict[str, Any]] = []
                for name, expected_version in items:
                    prepared_query, prepared_params = self._prepare_backend_statement(select_query, (name,))
                    row = self._skill_row_to_dict(conn.execute(prepared_query, prepared_params).fetchone())
                    if not row:
                        raise InputError(f"Skill not found: {name}")

                    current_version = int(row.get("version") or 1)
                    if expected_version is not None and current_version != expected_version:
                        raise ConflictError(
                            f"Skill '{name}' version mismatch (db has {current_version}, expected {expected_version}).",
                            entity="skill_registry",
                            entity_id=name,
                        )

                    row["previous_version"] = current_version
                    row["was_deleted"] = bool(row.get("deleted", False))
                    validated_rows.append(row)

                for row in validated_rows:
                    if row["was_deleted"]:
                        continue

                    current_version = int(row["previous_version"])
                    next_version = current_version + 1
                    directory_path = (archive_paths or {}).get(
                        str(row["name"]),
                        row.get("directory_path"),
                    )
                    if not isinstance(directory_path, str) or not directory_path.strip():
                        raise InputError(
                            f"Skill '{row['name']}' has no valid directory path."
                        )
                    params = (
                        deleted_value,
                        directory_path,
                        now,
                        next_version,
                        row["name"],
                        current_version,
                        active_value,
                    )
                    prepared_query, prepared_params = self._prepare_backend_statement(update_query, params)
                    cursor = conn.execute(prepared_query, prepared_params)
                    if cursor.rowcount == 0:
                        raise ConflictError(
                            f"Skill '{row['name']}' delete affected 0 rows.",
                            entity="skill_registry",
                            entity_id=row["name"],
                        )
                    row["version"] = next_version
                    row["deleted"] = True

                return validated_rows
        except (ConflictError, InputError):
            raise
        except CharactersRAGDBError as exc:
            logger.error(f"Database error bulk deleting skills: {exc}")
            raise

    def list_deleted_skill_registry(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List soft-deleted skills newest-first for the Trash view."""
        self._ensure_skill_registry_table()
        query = (
            "SELECT * FROM skill_registry WHERE deleted = ? "
            "ORDER BY last_modified DESC, name ASC LIMIT ? OFFSET ?"
        )
        try:
            cursor = self.execute_query(
                query,
                (self._skill_bool_value(True), limit, offset),
            )
            return [item for row in cursor.fetchall() if (item := self._skill_row_to_dict(row))]
        except CharactersRAGDBError as exc:
            logger.error(f"Database error listing deleted skills: {exc}")
            raise

    def count_deleted_skill_registry(self) -> int:
        """Return the number of soft-deleted skills."""
        self._ensure_skill_registry_table()
        try:
            cursor = self.execute_query(
                "SELECT COUNT(*) AS cnt FROM skill_registry WHERE deleted = ?",
                (self._skill_bool_value(True),),
            )
            row = cursor.fetchone()
            return int(row["cnt"]) if row else 0
        except CharactersRAGDBError as exc:
            logger.error(f"Database error counting deleted skills: {exc}")
            raise

    def purge_skill_registry(self, name: str, expected_version: int) -> bool:
        """Permanently remove one soft-deleted skill using optimistic locking."""
        self._ensure_skill_registry_table()
        try:
            with self.transaction() as conn:
                select_query, select_params = self._prepare_backend_statement(
                    "SELECT version, deleted FROM skill_registry WHERE name = ?",
                    (name,),
                )
                row = conn.execute(select_query, select_params).fetchone()
                if not row:
                    raise InputError(f"Skill not found: {name}")

                current_version = int(row["version"])
                if not bool(row["deleted"]):
                    raise ConflictError(
                        f"Skill '{name}' must be deleted before it can be purged.",
                        entity="skill_registry",
                        entity_id=name,
                    )
                if current_version != expected_version:
                    raise ConflictError(
                        f"Skill '{name}' version mismatch (db has {current_version}, expected {expected_version}).",
                        entity="skill_registry",
                        entity_id=name,
                    )

                delete_query, delete_params = self._prepare_backend_statement(
                    "DELETE FROM skill_registry WHERE name = ? AND version = ? AND deleted = ?",
                    (name, expected_version, self._skill_bool_value(True)),
                )
                cursor = conn.execute(delete_query, delete_params)
                if cursor.rowcount == 0:
                    raise ConflictError(
                        f"Skill '{name}' purge affected 0 rows.",
                        entity="skill_registry",
                        entity_id=name,
                    )
                return True
        except (ConflictError, InputError):
            raise
        except CharactersRAGDBError as exc:
            logger.error(f"Database error purging skill '{name}': {exc}")
            raise

    def restore_skill_registry(
        self,
        name: str,
        update_data: dict[str, Any] | None,
        expected_version: int,
    ) -> bool:
        """Restore a soft-deleted skill registry row using optimistic locking."""
        self._ensure_skill_registry_table()
        now = self._get_current_utc_timestamp_iso()
        allowed_fields = {
            "description",
            "argument_hint",
            "disable_model_invocation",
            "user_invocable",
            "allowed_tools",
            "model",
            "context",
            "directory_path",
            "file_hash",
        }

        set_parts: list[str] = []
        params: list[Any] = []
        for key, value in (update_data or {}).items():
            if key not in allowed_fields:
                continue
            if key == "allowed_tools":
                params.append(self._ensure_json_string(value))
                set_parts.append("allowed_tools = ?")
            elif key in {"disable_model_invocation", "user_invocable"}:
                params.append(self._skill_bool_value(bool(value)))
                set_parts.append(f"{key} = ?")
            else:
                params.append(value)
                set_parts.append(f"{key} = ?")

        set_parts.extend(["deleted = ?", "last_modified = ?", "version = version + 1"])
        params.extend([self._skill_bool_value(False), now, name, expected_version])
        query = (
            f"UPDATE skill_registry SET {', '.join(set_parts)} "  # nosec B608
            "WHERE name = ? AND version = ? AND deleted = ?"
        )
        params.append(self._skill_bool_value(True))

        try:
            with self.transaction() as conn:
                row = conn.execute(
                    "SELECT version, deleted FROM skill_registry WHERE name = ?",
                    (name,),
                ).fetchone()
                if not row:
                    raise ConflictError(
                        f"Skill '{name}' restore target was not found.",
                        entity="skill_registry",
                        entity_id=name,
                    )

                current_db_version = int(row["version"])
                if current_db_version != expected_version:
                    raise ConflictError(
                        f"Skill '{name}' version mismatch (db has {current_db_version}, expected {expected_version}).",
                        entity="skill_registry",
                        entity_id=name,
                    )

                if not row["deleted"]:
                    logger.info("Skill '{}' already active; restore is idempotent.", name)
                    return True

                prepared_query, prepared_params = self._prepare_backend_statement(query, tuple(params))
                cursor = conn.execute(prepared_query, prepared_params)
                if cursor.rowcount == 0:
                    raise ConflictError(
                        f"Skill '{name}' restore affected 0 rows.",
                        entity="skill_registry",
                        entity_id=name,
                    )
                return True
        except ConflictError:
            raise
        except CharactersRAGDBError as exc:
            logger.error(f"Database error restoring skill '{name}': {exc}")
            raise

    def _deserialize_row_fields(self, row: sqlite3.Row, json_fields: Sequence[str]) -> dict[str, Any] | None:
        """Forward to ``ctx.deserialize_row_fields``."""
        return self.ctx.deserialize_row_fields(row, json_fields)

    _CHARACTER_CARD_JSON_FIELDS = ['alternate_greetings', 'tags', 'extensions']
    _CHARACTER_FOLDER_TAG_PREFIX = "__tldw_folder_id:"
    _CHARACTER_EXEMPLAR_JSON_FIELDS = ['rhetorical', 'safety_allowed', 'safety_blocked']
    _PERSONA_EXEMPLAR_JSON_FIELDS = ['scenario_tags_json', 'capability_tags_json']
    _ALLOWED_EXEMPLAR_SOURCE_TYPES = ('audio_transcript', 'video_transcript', 'article', 'other')
    _ALLOWED_EXEMPLAR_NOVELTY_HINTS = ('post_cutoff', 'unknown', 'pre_cutoff')
    _ALLOWED_EXEMPLAR_EMOTIONS = ('angry', 'neutral', 'happy', 'other')
    _ALLOWED_EXEMPLAR_SCENARIOS = ('press_challenge', 'fan_banter', 'debate', 'boardroom', 'small_talk', 'other')

    # --- Character Card Methods ---
    @staticmethod
    def ensure_json_string_from_mixed(data: list | dict | set | str | None) -> str | None:
        """
        Serializes Python list, dict, or set to a JSON string, or passes through an existing string.

        - If data is None, returns None.
        - If data is a list, dict, or set (converted to list), it is serialized to JSON.
        - If data is already a string, it attempts to validate it as JSON.
          - If valid JSON, the string is returned as is.
          - If not valid JSON, the string is returned as is (logged with DEBUG level).
          This behavior assumes that if a string is passed, it is either pre-formatted JSON
          or a plain string intended for a text field that happens to be JSON-serializable.

        Args:
            data: The Python object (list, dict, set, str) to process, or None.

        Returns:
            A JSON string representation of the data, the original string if it is
            valid JSON or a plain string, or None if input `data` was None.
        """
        if data is None:
            return None
        if isinstance(data, str):  # If it's already a string, assume it's valid JSON or pass it through
            try:
                json.loads(data)  # Validate if it's a JSON string
                return data
            except json.JSONDecodeError:
                logger.debug(f"Input string is not valid JSON, passing through: '{data[:100]}...'")
                return data
        if isinstance(data, set):
            new_data = list(data)
            return json.dumps(new_data)
        return json.dumps(data)

    # Character card CRUD / tag-search methods are delegated to CharacterStore at module bottom.

    @staticmethod
    def _normalize_nullable_text(value: Any) -> str | None:
        """Forward to ``ChaChaContext.normalize_nullable_text``."""
        from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext

        return ChaChaContext.normalize_nullable_text(value)

    # Message count/query helpers are delegated to MessageStore at module bottom.

    def upsert_conversation_cluster(
        self,
        cluster_id: str,
        *,
        title: str | None = None,
        centroid: str | None = None,
        size: int = 0,
    ) -> bool:
        """Insert or update a conversation cluster metadata row."""
        now = self._get_current_utc_timestamp_iso()
        try:
            if self.backend_type == BackendType.SQLITE:
                query = (
                    "INSERT INTO conversation_clusters "
                    "(cluster_id, title, centroid, size, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(cluster_id) DO UPDATE SET "
                    "title = excluded.title, centroid = excluded.centroid, size = excluded.size, "
                    "updated_at = excluded.updated_at"
                )
                self.execute_query(query, (cluster_id, title, centroid, int(size), now, now), commit=True)
                return True

            query = (
                "INSERT INTO conversation_clusters "
                "(cluster_id, title, centroid, size, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, NOW(), NOW()) "
                "ON CONFLICT (cluster_id) DO UPDATE SET "
                "title = EXCLUDED.title, centroid = EXCLUDED.centroid, size = EXCLUDED.size, "
                "updated_at = NOW()"
            )
            self.backend.execute(query, (cluster_id, title, centroid, int(size)))
            return True
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            logger.error("Failed to upsert conversation cluster {}: {}", cluster_id, exc)
            return False

    # Conversation CRUD/search methods are delegated to ConversationStore at module bottom.

    # Workspace methods live on WorkspaceStore (``db.workspace_store``).

    # --- Message Methods ---
    # Message CRUD/search methods are delegated to MessageStore at module bottom.

    # --- Keyword, KeywordCollection, Note Methods (CRUD + Search) ---
    # These follow similar patterns to CharacterCard, Conversation, Message methods:
    # - add: INSERT with default version 1, set last_modified, client_id.
    # - get_by_id/name: SELECT WHERE deleted = 0.
    # - list: SELECT WHERE deleted = 0.
    # - update: UPDATE SET fields, last_modified, version, client_id WHERE id/name = ? AND version = ? AND deleted = 0.
    # - soft_delete: UPDATE SET deleted = 1, last_modified, version, client_id WHERE id/name = ? AND version = ? AND deleted = 0.
    # - search: Use respective FTS table.

    def _selected_owner_filter(
        self, owner_client_id: str | OwnerScope | None, alias: str = "", *, table: str = "?",
    ) -> tuple[str, tuple[str, ...]]:
        """Forward to ``ctx.owner_filter``."""
        return self.ctx.owner_filter(owner_client_id, alias, table=table)

    def _require_selected_owner_row(
        self, conn: Any, table_name: str, item_id: Any, owner_client_id: str | OwnerScope | None,
        *, include_deleted: bool = False,
    ) -> None:
        """Forward to ``ctx.require_owner_row``."""
        self.ctx.require_owner_row(conn, table_name, item_id, owner_client_id, include_deleted=include_deleted)

    def add_generic_item(self, table_name: str, unique_col_name: str, item_data: dict[str, Any], main_col_value: str,
                          other_fields_map: dict[str, str], *, owner_client_id: str | OwnerScope | None = None) -> int | None:
        """
        Internal helper to add items to tables with an auto-increment ID and a unique text column.

        Handles creation or undeletion if an item with the `main_col_value` exists
        but is soft-deleted. `version` is set to 1 on new creation or incremented on undelete.
        `last_modified` and `client_id` (from `item_data` or instance) are set.
        `created_at` is set on new creation or remains from original on undelete (implicitly).

        FTS and sync_log entries are expected to be handled by SQL triggers for these tables.

        Args:
            table_name: Name of the database table (e.g., "keywords").
            unique_col_name: Name of the column that must be unique (e.g., "keyword").
                             This column usually has `COLLATE NOCASE` in schema.
            item_data: Dictionary possibly containing 'client_id' or other values
                       mapped by `other_fields_map`.
            main_col_value: The value for the `unique_col_name` (e.g., the keyword text).
                            This value is typically stripped of whitespace before use.
            other_fields_map: A map of DB column names to keys in `item_data` for additional fields.
                              Example: {"parent_id_db_col": "parent_id_item_data_key"}.

        Returns:
            The integer ID of the added or undeleted item.

        Raises:
            ConflictError: If an active item with `main_col_value` already exists,
                           or if undelete fails due to version mismatch or concurrent activation.
            CharactersRAGDBError: For other database errors.
        """
        now = self._get_current_utc_timestamp_iso()
        owner_clause, owner_params = self._selected_owner_filter(owner_client_id, table=table_name)
        client_id_to_use = owner_client_id if owner_params else item_data.get('client_id', self.client_id)

        other_cols = list(other_fields_map.keys())
        other_placeholders_list = ['?'] * len(other_cols)
        other_values = [item_data.get(other_fields_map[col_db]) for col_db in other_cols]

        cols_str_list = [unique_col_name]
        placeholders_str_list = ["?"]
        if other_cols:
            cols_str_list.extend(other_cols)
            placeholders_str_list.extend(other_placeholders_list)

        # Add created_at for new inserts
        cols_str_list_insert = cols_str_list + ['created_at', 'last_modified', 'client_id', 'version', 'deleted']
        deleted_value: bool | int
        if self.backend_type == BackendType.POSTGRESQL:
            placeholders_str_list_insert = placeholders_str_list + ['?', '?', '?', '?', '?']
            version_value = 1
            deleted_value = False
        else:
            placeholders_str_list_insert = placeholders_str_list + ['?', '?', '?', '1', '0']
            version_value = 1
            deleted_value = 0

        unique_match_sql = self._unique_text_match_sql(table_name, unique_col_name)
        table_name = self._map_table_for_backend(table_name)
        insert_cols_sql = ', '.join(cols_str_list_insert)
        insert_placeholders_sql = ', '.join(placeholders_str_list_insert)
        query = """
            INSERT INTO {table_name} (
                {insert_cols_sql}
            ) VALUES ({insert_placeholders_sql})
        """.format_map(locals())  # nosec B608
        # Params for INSERT: main_value, other_values..., created_at, last_modified, client_id
        if self.backend_type == BackendType.POSTGRESQL:
            params_tuple_insert = tuple([main_col_value] + other_values + [now, now, client_id_to_use, version_value, deleted_value])
        else:
            params_tuple_insert = tuple([main_col_value] + other_values + [now, now, client_id_to_use])

        try:
            with self.transaction() as conn:
                # Check if a soft-deleted item exists and undelete it
                undelete_cursor = conn.execute(
                    f"SELECT id, version FROM {table_name} WHERE {unique_match_sql} AND deleted = 1{owner_clause}",  # nosec B608
                    (main_col_value,) + owner_params)
                existing_deleted = undelete_cursor.fetchone()
                if existing_deleted:
                    item_id: int = existing_deleted["id"]
                    current_version = existing_deleted["version"]
                    next_version = current_version + 1

                    update_set_parts = [f"{unique_col_name} = ?"]
                    update_params_list: list[object] = [main_col_value]
                    for i, col_db in enumerate(other_cols):
                        if col_db == "sync_id":
                            continue
                        update_set_parts.append(f"{col_db} = ?")
                        update_params_list.append(other_values[i])
                    update_set_parts.extend(["deleted = 0", "last_modified = ?", "version = ?", "client_id = ?"])
                    # WHERE clause params for undelete
                    undelete_where_params = [item_id, current_version] + list(owner_params)
                    full_undelete_params = tuple(update_params_list + [now, next_version, client_id_to_use] + undelete_where_params)

                    undelete_query = f"UPDATE {table_name} SET {', '.join(update_set_parts)} WHERE id = ? AND version = ?{owner_clause}"  # nosec B608

                    row_count_undelete = conn.execute(undelete_query, full_undelete_params).rowcount
                    if row_count_undelete == 0:
                        raise ConflictError(
                            f"Failed to undelete {table_name} '{main_col_value}' due to version mismatch or it became active/disappeared.",
                            entity=table_name, entity_id=main_col_value)
                    logger.info(
                        f"Undeleted and updated {table_name} '{main_col_value}' with ID: {item_id}, new version {next_version}.")
                    return item_id

                # If not undeleting, proceed with insert
                cursor_insert = conn.execute(query, params_tuple_insert)
                item_id_insert = cursor_insert.lastrowid if hasattr(cursor_insert, 'lastrowid') else None
                if item_id_insert is None and self.backend_type == BackendType.POSTGRESQL:
                    sel = conn.execute(
                        f"SELECT id FROM {table_name} WHERE {unique_match_sql}{owner_clause}",  # nosec B608
                        (main_col_value,) + owner_params
                    )
                    row = sel.fetchone()
                    if row is not None:
                        item_id_insert = int(row['id'] if isinstance(row, dict) else row[0])
                logger.info(f"Added {table_name} '{main_col_value}' with ID: {item_id_insert}.")
                return item_id_insert
        except sqlite3.IntegrityError as e:
            if f"unique constraint failed: {table_name}.{unique_col_name}" in str(e).lower(): # Use lower for robustness
                logger.warning(f"{table_name} with {unique_col_name} '{main_col_value}' already exists and is active.")
                raise ConflictError(f"{table_name} '{main_col_value}' already exists and is active.", entity=table_name,
                                    entity_id=main_col_value) from e
            raise CharactersRAGDBError(f"Database integrity error adding {table_name}: {e}") from e
        except ConflictError: # From undelete path
            raise
        except CharactersRAGDBError as e:
            logger.error(f"Database error adding {table_name} '{main_col_value}': {e}")
            raise
        return None  # Should not be reached if exceptions are raised properly

    def get_generic_item_by_unique_text(self, table_name: str, unique_col_name: str, value: str, *, owner_client_id: str | OwnerScope | None = None) -> dict[str, Any] | None:
        """
        Internal helper: Retrieves a non-deleted item by a unique text column value.
        Assumes the column has `COLLATE NOCASE` if case-insensitive search is desired.

        Args:
            table_name: The database table name.
            unique_col_name: The name of the unique text column.
            value: The text value to search for.

        Returns:
            A dictionary of the item's data if found and active, else None.

        Raises:
            CharactersRAGDBError: For database errors.
        """
        unique_match_sql = self._unique_text_match_sql(table_name, unique_col_name)
        table_name = self._map_table_for_backend(table_name)
        owner_clause, owner_params = self._selected_owner_filter(owner_client_id, table=table_name)
        query = f"SELECT * FROM {table_name} WHERE {unique_match_sql} AND deleted = 0{owner_clause}"  # nosec B608
        try:
            cursor = self.execute_query(query, (value,) + owner_params, read_only=True)
            row = cursor.fetchone()
            return dict(row) if row else None
        except CharactersRAGDBError as e:
            logger.error(f"Database error fetching {table_name} by {unique_col_name} '{value}': {e}")
            raise

    def _unique_text_match_sql(self, table_name: str, column: str) -> str:
        """Forward to ``ctx.unique_text_match_sql``."""
        return self.ctx.unique_text_match_sql(table_name, column)

    def _case_insensitive_order_expression(self, column: str, direction: str | None = None) -> str:
        """Forward to ``ctx.case_insensitive_order_expression``."""
        return self.ctx.case_insensitive_order_expression(column, direction)

    def _case_insensitive_order_clause(self, column: str, direction: str | None = None) -> str:
        """Forward to ``ctx.case_insensitive_order_clause``."""
        return self.ctx.case_insensitive_order_clause(column, direction)

    def update_generic_item(self, table_name: str, item_id: int | str,
                             update_data: dict[str, Any], expected_version: int,
                             allowed_fields: list[str], pk_col_name: str = "id",
                             unique_col_name_in_data: str | None = None, *, owner_client_id: str | OwnerScope | None = None) -> bool | None:
        """
        Internal helper: Updates an item in a table using optimistic locking.

        Args:
            table_name: The table to update.
            item_id: The ID (PK) of the item to update (int or str for UUIDs).
            update_data: Dictionary containing data to update. Must not be empty.
            expected_version: Client's expected version for optimistic locking.
            allowed_fields: List of field names that are permitted to be updated from `update_data`.
            pk_col_name: Name of the primary key column. Defaults to "id".
            unique_col_name_in_data: If an updatable field has a unique constraint
                                     (e.g., 'name' for collections), specify its data key name
                                     here for targeted ConflictError on unique violation.

        Returns:
            True if the update was successful.

        Raises:
            InputError: If `update_data` is empty or contains no allowed fields to update.
            ConflictError: For version mismatch, record not found/deleted, or unique constraint violation
                           if `unique_col_name_in_data` is specified and violated.
            CharactersRAGDBError: For other database errors.
        """
        if not update_data:
            raise InputError(f"No data provided for update of {table_name} ID {item_id}.")

        owner_clause, owner_params = self._selected_owner_filter(owner_client_id, table=table_name)
        now = self._get_current_utc_timestamp_iso()
        fields_to_update_sql = []
        params_for_set_clause = []

        for key, value in update_data.items():
            if key in allowed_fields:
                fields_to_update_sql.append(f"{key} = ?")
                # Special handling for specific field types if necessary, e.g., stripping title
                if table_name == "notes" and key == "title" and isinstance(value, str):
                    params_for_set_clause.append(value.strip())
                else:
                    params_for_set_clause.append(value)
            elif key not in [pk_col_name, 'created_at', 'last_modified', 'version', 'client_id', 'deleted']:
                logger.warning(
                    f"Attempted to update immutable or unknown field '{key}' in {table_name} ID {item_id}, skipping.")

        if not fields_to_update_sql:
            # This means update_data either was empty (caught above) or contained only non-allowed fields.
            # Depending on desired behavior, this could be an error or a "no fields to update" success.
            # Current behavior implies if allowed_fields are updated, it proceeds. If not, it may not update anything.
            # For safety, ensure metadata is only updated if there are actual field changes or if it's an explicit "touch".
            # The calling methods (e.g., update_note) handle this: "if not fields_to_update_sql: return True"
            # This helper should proceed if there's anything to set.
            logger.info(f"No recognized updatable fields provided in update_data for {table_name} ID {item_id}. Will only update metadata if version matches.")
            # If we must update metadata anyway if version matches:
            # Fall through to add metadata updates. The query will work fine.

        next_version_val = expected_version + 1
        current_fields_to_update_sql = list(fields_to_update_sql) # clone
        current_params_for_set_clause: list[object] = list(params_for_set_clause) # clone

        current_fields_to_update_sql.extend(["last_modified = ?", "version = ?", "client_id = ?"])
        current_params_for_set_clause.extend([now, next_version_val, self.client_id])

        # Values for the WHERE clause
        where_clause_values = [item_id, expected_version]
        final_query_params = tuple(current_params_for_set_clause + where_clause_values) + owner_params

        query = f"UPDATE {table_name} SET {', '.join(current_fields_to_update_sql)} WHERE {pk_col_name} = ? AND version = ? AND deleted = 0{owner_clause}"  # nosec B608

        try:
            with self.transaction() as conn:
                # Explicit pre-check. _get_current_db_version raises ConflictError if not found or soft-deleted.
                current_db_version = self._get_current_db_version(conn, table_name, pk_col_name, item_id, owner_client_id=owner_client_id)

                if current_db_version != expected_version:
                    raise ConflictError(
                        f"{table_name} ID {item_id} was modified: version mismatch (db has {current_db_version}, client expected {expected_version}).",
                        entity=table_name, entity_id=item_id
                    )

                # If current_db_version == expected_version, proceed with the update.
                cursor = conn.execute(query, final_query_params)

                if cursor.rowcount == 0:
                    # This state implies the record was active with expected_version during the _get_current_db_version check,
                    # but was either deleted or its version changed *just before* the UPDATE SQL executed.
                    check_again_cursor = conn.execute(
                        f"SELECT version, deleted FROM {table_name} WHERE {pk_col_name} = ?{owner_clause}", (item_id,) + owner_params)  # nosec B608
                    final_state = check_again_cursor.fetchone()
                    msg = f"Update for {table_name} ID {item_id} (expected version {expected_version}) affected 0 rows."
                    if not final_state:
                        msg = f"{table_name} ID {item_id} disappeared before update completion (was version {expected_version})."
                    elif final_state['deleted']:
                        msg = f"{table_name} ID {item_id} was soft-deleted concurrently (expected version {expected_version} for update)."
                    elif final_state['version'] != expected_version:
                        msg = f"{table_name} ID {item_id} version changed to {final_state['version']} concurrently (expected {expected_version} for update)."
                    raise ConflictError(msg, entity=table_name, entity_id=item_id)

                logger.info(
                    f"Updated {table_name} ID {item_id} from version {expected_version} to version {next_version_val}.")
                return True
        except sqlite3.IntegrityError as e:
            if unique_col_name_in_data and unique_col_name_in_data in update_data:
                # More specific check for the unique column mentioned
                db_unique_col_name = unique_col_name_in_data # Assuming it matches DB col name for this check
                if f"UNIQUE constraint failed: {table_name}.{db_unique_col_name}".lower() in str(e).lower():
                    val = update_data[unique_col_name_in_data]
                    logger.warning(
                        f"Update failed for {table_name} ID {item_id}: {db_unique_col_name} '{val}' already exists.")
                    raise ConflictError(
                        f"Cannot update {table_name} ID {item_id}: {db_unique_col_name} '{val}' already exists.",
                        entity=table_name, entity_id=val) from e
            logger.error(
                f"SQLite integrity error during update of {table_name} ID {item_id} (expected version {expected_version}): {e}",
                exc_info=True)
            raise CharactersRAGDBError(f"Database integrity error updating {table_name} ({item_id}): {e}") from e
        except ConflictError:
            raise
        except InputError: # Should be caught by callers if they check 'update_data' emptiness first
            raise
        except CharactersRAGDBError as e:
            logger.error(
                f"Database error updating {table_name} ID {item_id} (expected version {expected_version}): {e}",
                exc_info=True)
            raise
        # No implicit return None, function should return True or raise.

    def soft_delete_generic_item(self, table_name: str, item_id: int | str,
                                  expected_version: int, pk_col_name: str = "id", *, owner_client_id: str | OwnerScope | None = None) -> bool | None:
        """
        Internal helper: Soft-deletes an item in a table using optimistic locking.

        Sets `deleted = 1`, updates `last_modified`, `version`, `client_id`.

        Args:
            table_name: The table to update.
            item_id: The ID (PK) of the item to soft-delete (int or str).
            expected_version: Client's expected version for optimistic locking.
            pk_col_name: Name of the primary key column. Defaults to "id".

        Returns:
            True if successful or if the item was already soft-deleted.

        Raises:
            ConflictError: For version mismatch if active, or if record not found (and not already deleted),
                           or if a concurrent modification prevents the update.
            CharactersRAGDBError: For other database errors.
        """
        logical_table_name = table_name
        table_name = self._map_table_for_backend(table_name)
        owner_clause, owner_params = self._selected_owner_filter(owner_client_id, table=table_name)
        now = self._get_current_utc_timestamp_iso()
        next_version_val = expected_version + 1

        query = f"UPDATE {table_name} SET deleted = 1, last_modified = ?, version = ?, client_id = ? WHERE {pk_col_name} = ? AND version = ? AND deleted = 0{owner_clause}"  # nosec B608
        params = (now, next_version_val, self.client_id, item_id, expected_version) + owner_params

        if logical_table_name == "keywords":
            if owner_client_id is OwnerScope.NOT_APPLICABLE:
                raise InputError("Keyword deletion requires a selected owner")
            self._require_keyword_publication(self.get_connection(), owner_client_id=owner_client_id)
        try:
            with self.transaction() as conn:
                try:
                    current_db_version = self._get_current_db_version(conn, table_name, pk_col_name, item_id, owner_client_id=owner_client_id)
                    # If we are here, record is active and current_db_version is its version.
                except ConflictError:
                    # Check if the ConflictError is because it's already soft-deleted.
                    # Query again to be absolutely sure of the 'deleted' status.
                    check_deleted_cursor = conn.execute(
                        f"SELECT deleted, version FROM {table_name} WHERE {pk_col_name} = ?{owner_clause}", (item_id,) + owner_params)  # nosec B608
                    record_status = check_deleted_cursor.fetchone()

                    if record_status and record_status['deleted']:
                        logger.info(
                            f"{logical_table_name} ID {item_id} already soft-deleted. Operation considered successful (idempotent).")
                        return True
                    raise # Re-raise if not found or other conflict

                if current_db_version != expected_version:
                    raise ConflictError(
                        f"Soft delete failed for {logical_table_name} ID {item_id}: version mismatch (db has {current_db_version}, client expected {expected_version}).",
                        entity=logical_table_name, entity_id=item_id
                    )

                cursor = conn.execute(query, params)

                if cursor.rowcount == 0:
                    # This means the record (which was active with expected_version) changed state
                    # between the _get_current_db_version check and the UPDATE execution.
                    check_again_cursor = conn.execute(
                        f"SELECT deleted, version FROM {table_name} WHERE {pk_col_name} = ?{owner_clause}", (item_id,) + owner_params)  # nosec B608
                    changed_record = check_again_cursor.fetchone()
                    if not changed_record:
                        raise ConflictError(
                            f"{logical_table_name} ID {item_id} disappeared before soft-delete completion (expected version {expected_version}).",
                            entity=logical_table_name, entity_id=item_id)

                    if changed_record['deleted']:
                        # If it got deleted by another process, and the new version matches what we intended, it's fine.
                        if changed_record['version'] == next_version_val:
                            logger.info(
                                f"{logical_table_name} ID {item_id} was soft-deleted concurrently to version {next_version_val}. Operation successful.")
                            return True
                        else:
                            raise ConflictError(
                                f"{logical_table_name} ID {item_id} was soft-deleted concurrently to an unexpected version {changed_record['version']} (expected to set to {next_version_val}).",
                                entity=logical_table_name, entity_id=item_id)

                    if changed_record['version'] != expected_version:  # Still active, but version changed
                        raise ConflictError(
                            f"Soft delete failed for {logical_table_name} ID {item_id}: version changed to {changed_record['version']} concurrently (expected {expected_version}).",
                            entity=logical_table_name, entity_id=item_id)

                    raise ConflictError(
                        f"Soft delete for {logical_table_name} ID {item_id} (expected version {expected_version}) affected 0 rows for an unknown reason after passing initial checks.",
                        entity=logical_table_name, entity_id=item_id)

                logger.info(
                    f"Soft-deleted {logical_table_name} ID {item_id} (was version {expected_version}), new version {next_version_val}.")
                return True
        except ConflictError:
            raise
        except CharactersRAGDBError as e:  # Catches sqlite3.Error from conn.execute
            logger.error(
                f"Database error soft-deleting {logical_table_name} ID {item_id} (expected version {expected_version}): {e}",
                exc_info=True)
            raise
        # No implicit return None.

    # Keywords
    # Keyword CRUD/search methods and note-count helper are delegated to extracted stores at module bottom.

    # Notes (Now with UUID and specific methods)
    # Note CRUD/search methods are delegated to NoteStore at module bottom.

    def count_notes_matching(self, search_term: str) -> int:
        """Returns the total number of active notes ``search_notes`` finds for ``search_term``."""
        from tldw_Server_API.app.core.DB_Management.chacha.note_store import (
            note_search_substring_filter,
            postgres_note_search_tsquery,
            sqlite_note_search_match,
        )

        is_postgres = self.backend_type == BackendType.POSTGRESQL
        if not self.note_store.note_text_indexed(search_term):
            # search_notes matches every word as a substring when the index matches nothing; so does its total.
            substring_match, substring_params = note_search_substring_filter(
                search_term, "n", "ILIKE" if is_postgres else "LIKE"
            )
            owner_sql, owner_params = (" AND n.client_id = ?", [self.client_id]) if is_postgres else ("", [])
            deleted = "FALSE" if is_postgres else "0"
            query = f"SELECT COUNT(*) AS cnt FROM notes n WHERE n.deleted = {deleted}{owner_sql} AND ({substring_match})"  # nosec B608
            row = self.execute_query(query, (*owner_params, *substring_params)).fetchone()
            return int(row["cnt"]) if row else 0

        if is_postgres:
            tsquery = postgres_note_search_tsquery(search_term)
            query = """
                SELECT COUNT(*) AS cnt
                FROM notes n
                WHERE n.deleted = FALSE AND n.client_id = ?
                  AND n.notes_fts_tsv @@ to_tsquery('english', ?)
            """
            try:
                cursor = self.execute_query(query, (self.client_id, tsquery))
                row = cursor.fetchone()
                return int(row["cnt"]) if row else 0
            except CharactersRAGDBError as exc:
                logger.error("PostgreSQL FTS count failed for notes term '{}': {}", search_term, exc)
                raise

        safe_search_term = sqlite_note_search_match(search_term)
        query = """
                SELECT COUNT(*) AS cnt
                FROM notes_fts
                JOIN notes AS main ON notes_fts.rowid = main.rowid
                WHERE notes_fts MATCH ?
                  AND main.deleted = 0
        """
        try:
            cursor = self.execute_query(query, (safe_search_term,))
            row = cursor.fetchone()
            return int(row["cnt"]) if row else 0
        except CharactersRAGDBError as exc:
            logger.error("SQLite FTS count failed for notes term '{}': {}", search_term, exc)
            raise

    def count_chatbook_scope_category(self, category: str) -> int:
        """Return the active row count for a Chatbooks account-scope category."""
        if category == "tags_categories_relationships":
            return self.count_keywords()
        queries = {
            "conversations": "SELECT COUNT(*) AS count FROM conversations WHERE deleted = 0",
            "notes": "SELECT COUNT(*) AS count FROM notes WHERE deleted = 0",
            "characters": "SELECT COUNT(*) AS count FROM character_cards WHERE deleted = 0",
            "world_books": "SELECT COUNT(*) AS count FROM world_books WHERE deleted = 0",
            "dictionaries": "SELECT COUNT(*) AS count FROM chat_dictionaries WHERE deleted = 0",
            "generated_documents": "SELECT COUNT(*) AS count FROM generated_documents",
        }
        query = queries.get(category)
        if query is None:
            return 0
        params: tuple[str, ...] = ()
        if category == "world_books" and self.backend_type == BackendType.POSTGRESQL:
            query = "SELECT COUNT(*) AS count FROM world_books WHERE deleted = FALSE AND client_id = ?"
            params = (self.client_id,)
        try:
            # Category selects a fixed allowlisted query; no user input enters SQL.
            cursor = self.execute_query(query, params)  # nosec B608
            row = cursor.fetchone()
            if not row:
                return 0
            try:
                value = row["count"]
            except (TypeError, KeyError, IndexError):
                value = row[0]
            return max(0, int(value or 0))
        except CharactersRAGDBError as exc:
            logger.error("Failed counting Chatbooks account-scope category '{}': {}", category, exc)
            raise
        except (TypeError, ValueError):
            return 0

    def list_chatbook_scope_ids(self, category: str) -> list[str]:
        """Return active row IDs for a Chatbooks account-scope category."""
        queries = {
            "conversations": "SELECT id FROM conversations WHERE deleted = 0 ORDER BY id ASC",
            "notes": "SELECT id FROM notes WHERE deleted = 0 ORDER BY id ASC",
            "characters": "SELECT id FROM character_cards WHERE deleted = 0 ORDER BY id ASC",
            "world_books": "SELECT id FROM world_books WHERE deleted = 0 ORDER BY id ASC",
            "dictionaries": "SELECT id FROM chat_dictionaries WHERE deleted = 0 ORDER BY id ASC",
            "generated_documents": "SELECT id FROM generated_documents ORDER BY id ASC",
        }
        query = queries.get(category)
        if query is None:
            return []
        params: tuple[str, ...] = ()
        if category == "world_books" and self.backend_type == BackendType.POSTGRESQL:
            query = "SELECT id FROM world_books WHERE deleted = FALSE AND client_id = ? ORDER BY id ASC"
            params = (self.client_id,)
        try:
            # Category selects a fixed allowlisted query; no user input enters SQL.
            cursor = self.execute_query(query, params)  # nosec B608
            ids: list[str] = []
            for row in cursor.fetchall() or []:
                try:
                    value = row["id"]
                except (TypeError, KeyError, IndexError):
                    value = row[0]
                if value is not None:
                    ids.append(str(value))
            return ids
        except CharactersRAGDBError as exc:
            logger.error("Failed listing Chatbooks account-scope IDs for '{}': {}", category, exc)
            raise

    # Moodboards
    @staticmethod
    def _normalize_moodboard_name(name: str) -> str:
        text = str(name or "").strip()
        if not text:
            raise InputError("Moodboard name cannot be empty.")
        return text

    @staticmethod
    def _serialize_moodboard_smart_rule(smart_rule: Any) -> str | None:
        if smart_rule is None:
            return None
        if isinstance(smart_rule, str):
            text = smart_rule.strip()
            if not text:
                return None
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise InputError("smart_rule must be valid JSON if provided as a string.") from exc
            return json.dumps(parsed, ensure_ascii=False)
        if not isinstance(smart_rule, (dict, list)):
            raise InputError("smart_rule must be a JSON object/array or JSON string.")

        def _json_default(value: Any) -> str:
            if isinstance(value, datetime):
                if value.tzinfo is None:
                    return value.replace(tzinfo=timezone.utc).isoformat()
                return value.astimezone(timezone.utc).isoformat()
            return str(value)

        return json.dumps(smart_rule, ensure_ascii=False, default=_json_default)

    def _deserialize_moodboard_row(self, row: Any) -> dict[str, Any] | None:
        item = self._deserialize_row_fields(row, ["smart_rule_json", "canvas_json"])
        if not item:
            return None
        item["smart_rule"] = item.pop("smart_rule_json", None)
        return item

    def _canonical_moodboard_state_v61(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        *,
        sync_id: str,
        name: str,
        description: str | None,
        raw_smart_rule: object,
        raw_canvas: object,
        owner_user_id: str,
        revision: int,
        deleted: bool,
    ) -> tuple[str | None, str, str, str | None, str | None]:
        """Normalize one complete compatibility row and rebuild its whole-object lineage."""
        rule, diagnostic_code, diagnostic_hash = self.legacy_moodboard_rule_v61(
            conn,
            raw_smart_rule,
            owner_user_id=owner_user_id,
        )
        raw_rule_text = (
            None
            if raw_smart_rule is None
            else (
                str(raw_smart_rule)
                if isinstance(raw_smart_rule, str)
                else self._canonical_json_text_v61(raw_smart_rule)
            )
        )
        try:
            canvas_value = (
                json.loads(raw_canvas)
                if isinstance(raw_canvas, str)
                else raw_canvas
            )
            if not isinstance(canvas_value, Mapping):
                raise ValueError("moodboard canvas must be an object")
            parsed = parse_notes_moodboard_v1(
                {
                    "moodboard_id": sync_id,
                    "name": name,
                    "description": description,
                    "smart_rule": rule,
                    "canvas": dict(canvas_value),
                }
            )
            if diagnostic_code is not None:
                raise NotesMoodboardStudioContractError(
                    "moodboard smart rule is not canonical"
                )
            smart_rule_text = (
                None
                if parsed.smart_rule is None
                else self._canonical_json_text_v61(
                    parsed.smart_rule.model_dump(mode="json")
                )
            )
            canvas_text = self._canonical_json_text_v61(
                parsed.canvas.model_dump(mode="json")
            )
            canonical_hash = notes_moodboard_object_hash(
                parsed,
                revision=revision,
                deleted=deleted,
            )
            return smart_rule_text, canvas_text, canonical_hash, None, None
        except (
            NotesMoodboardStudioContractError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ):
            if diagnostic_code is None:
                diagnostic = moodboard_studio_legacy_source_diagnostic(
                    "legacy_moodboard_payload_invalid",
                    {
                        "moodboard_id": sync_id,
                        "name": name,
                        "description": description,
                        "smart_rule": raw_smart_rule,
                        "canvas": raw_canvas,
                    },
                )
                diagnostic_code = diagnostic["code"]
                diagnostic_hash = diagnostic["source_hash"]
            canvas_text = (
                str(raw_canvas)
                if isinstance(raw_canvas, str)
                else self._canonical_json_text_v61(raw_canvas)
            )
            canonical_hash = self._note_task_v60_hash(
                {
                    "domain": "notes.moodboard.blocked",
                    "moodboard_id": sync_id,
                    "revision": revision,
                    "deleted": deleted,
                    "diagnostic": diagnostic_hash,
                }
            )
            return (
                raw_rule_text,
                canvas_text,
                canonical_hash,
                diagnostic_code,
                diagnostic_hash,
            )

    def _set_notes_moodboard_studio_v61_dataset_scope(
        self,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        dataset_id: str,
    ) -> None:
        if (
            self.backend_type == BackendType.POSTGRESQL
            and self.supports_notes_moodboard_studio_v61()
        ):
            conn.execute(
                "SELECT set_config('app.current_dataset_id', ?, true)",
                (str(dataset_id),),
            )

    def add_moodboard(
        self,
        name: str,
        description: str | None = None,
        smart_rule: Any = None,
    ) -> int | None:
        moodboard_name = self._normalize_moodboard_name(name)
        now = self._get_current_utc_timestamp_iso()
        smart_rule_json = self._serialize_moodboard_smart_rule(smart_rule)
        description_value = self._normalize_nullable_text(description)
        deleted_value = False if self.backend_type == BackendType.POSTGRESQL else 0

        legacy_query = (
            "INSERT INTO moodboards(name,description,smart_rule_json,created_at,last_modified,deleted,client_id,version) "
            "VALUES(?,?,?,?,?,?,?,?)"
        )
        legacy_params = (moodboard_name, description_value, smart_rule_json, now, now, deleted_value, self.client_id, 1)
        try:
            with self.transaction() as conn:
                if not self.supports_notes_moodboard_studio_v61():
                    cursor = conn.execute(legacy_query, legacy_params)
                    legacy_moodboard_id = cursor.lastrowid
                    if legacy_moodboard_id is None:
                        raise CharactersRAGDBError("Failed to determine moodboard ID after insert.")
                    return int(legacy_moodboard_id)
                owner = str(self.client_id)
                dataset = self.resolve_moodboard_compatibility_dataset_id(
                    owner_user_id=owner, conn=conn
                )
                sync_id = str(uuid.uuid4())
                smart_rule_value, diagnostic_code, diagnostic_hash = self.legacy_moodboard_rule_v61(
                    conn,
                    smart_rule_json,
                    owner_user_id=owner,
                )
                canvas = {"layout_mode": "masonry", "metadata": {}}
                try:
                    parsed = parse_notes_moodboard_v1(
                        {
                            "moodboard_id": sync_id,
                            "name": moodboard_name,
                            "description": description_value,
                            "smart_rule": smart_rule_value,
                            "canvas": canvas,
                        }
                    )
                    canonical_hash = notes_moodboard_object_hash(parsed, revision=1, deleted=False)
                except NotesMoodboardStudioContractError:
                    diagnostic = moodboard_studio_legacy_source_diagnostic(
                        "legacy_moodboard_payload_invalid",
                        {"name": moodboard_name, "smart_rule": smart_rule_value},
                    )
                    diagnostic_code, diagnostic_hash = diagnostic["code"], diagnostic["source_hash"]
                    canonical_hash = self._note_task_v60_hash(
                        {"domain": "notes.moodboard", "moodboard_id": sync_id, "version": 1}
                    )
                query = (
                    "INSERT INTO moodboards("
                    "owner_user_id,dataset_id,sync_id,name,description,smart_rule_json,canvas_json,"
                    "created_at,last_modified,deleted,client_id,version,canonical_revision,canonical_hash,"
                    "source_diagnostic_code,source_diagnostic_hash"
                    ") VALUES(?,?,?,?,?,?,?,?,?,?,?,1,1,?,?,?)"
                )
                params = (
                    owner,
                    dataset,
                    sync_id,
                    moodboard_name,
                    description_value,
                    None if smart_rule_value is None else self._canonical_json_text_v61(smart_rule_value),
                    self._canonical_json_text_v61(canvas),
                    now,
                    now,
                    deleted_value,
                    owner,
                    canonical_hash,
                    diagnostic_code,
                    diagnostic_hash,
                )
                if self.backend_type == BackendType.POSTGRESQL:
                    cursor = conn.execute(query + " RETURNING id", params)
                    row = cursor.fetchone()
                    moodboard_id = int(row["id"]) if row else None
                else:
                    cursor = conn.execute(query, params)
                    moodboard_id = cursor.lastrowid
                if moodboard_id is None:
                    raise CharactersRAGDBError("Failed to determine moodboard ID after insert.")
                moodboard_id = int(moodboard_id)
                return moodboard_id
        except sqlite3.IntegrityError as exc:
            raise CharactersRAGDBError(f"Database integrity error adding moodboard: {exc}") from exc
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Backend error adding moodboard: {exc}") from exc

    def get_moodboard_by_id(self, moodboard_id: int, include_deleted: bool = False) -> dict[str, Any] | None:
        params: list[Any] = [moodboard_id]
        scope = ""
        if self.supports_notes_moodboard_studio_v61():
            owner = str(self.client_id)
            with self.transaction() as conn:
                dataset = self.resolve_moodboard_compatibility_dataset_id(
                    owner_user_id=owner,
                    conn=conn,
                )
                scope = " AND owner_user_id=? AND dataset_id=?"
                scoped_params = [*params, owner, dataset]
                where_deleted = ""
                if not include_deleted:
                    where_deleted = " AND deleted = ?"
                    scoped_params.append(
                        False if self.backend_type == BackendType.POSTGRESQL else 0
                    )
                query = f"SELECT * FROM moodboards WHERE id = ?{scope}{where_deleted}"  # nosec B608
                cursor = conn.execute(query, tuple(scoped_params))
                return self._deserialize_moodboard_row(cursor.fetchone())
        where_deleted = ""
        if not include_deleted:
            where_deleted = " AND deleted = ?"
            params.append(False if self.backend_type == BackendType.POSTGRESQL else 0)
        query = f"SELECT * FROM moodboards WHERE id = ?{scope}{where_deleted}"  # nosec B608
        cursor = self.execute_query(query, tuple(params))
        return self._deserialize_moodboard_row(cursor.fetchone())

    def list_moodboards(
        self,
        limit: int = 100,
        offset: int = 0,
        include_deleted: bool = False,
        only_deleted: bool = False,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []

        predicates: list[str] = []
        params: list[Any] = []
        if self.supports_notes_moodboard_studio_v61():
            owner = str(self.client_id)
            with self.transaction() as conn:
                dataset = self.resolve_moodboard_compatibility_dataset_id(
                    owner_user_id=owner,
                    conn=conn,
                )
                predicates.extend(("owner_user_id=?", "dataset_id=?"))
                params.extend((owner, dataset))
                if only_deleted:
                    predicates.append("deleted = ?")
                    params.append(
                        True if self.backend_type == BackendType.POSTGRESQL else 1
                    )
                elif not include_deleted:
                    predicates.append("deleted = ?")
                    params.append(
                        False if self.backend_type == BackendType.POSTGRESQL else 0
                    )
                where_clause = " WHERE " + " AND ".join(predicates)
                query = (
                    f"SELECT * FROM moodboards{where_clause} "  # nosec B608
                    "ORDER BY last_modified DESC, id DESC "
                    "LIMIT ? OFFSET ?"
                )
                params.extend([limit, offset])
                cursor = conn.execute(query, tuple(params))
                rows = cursor.fetchall()
                return [item for row in rows if (item := self._deserialize_moodboard_row(row)) is not None]
        if only_deleted:
            predicates.append("deleted = ?")
            params.append(True if self.backend_type == BackendType.POSTGRESQL else 1)
        elif not include_deleted:
            predicates.append("deleted = ?")
            params.append(False if self.backend_type == BackendType.POSTGRESQL else 0)
        where_clause = " WHERE " + " AND ".join(predicates) if predicates else ""

        query = (
            f"SELECT * FROM moodboards{where_clause} "  # nosec B608
            "ORDER BY last_modified DESC, id DESC "
            "LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])
        cursor = self.execute_query(query, tuple(params))
        rows = cursor.fetchall()
        return [item for row in rows if (item := self._deserialize_moodboard_row(row)) is not None]

    def count_moodboards(
        self,
        include_deleted: bool = False,
        only_deleted: bool = False,
    ) -> int:
        predicates: list[str] = []
        params: list[Any] = []
        if self.supports_notes_moodboard_studio_v61():
            owner = str(self.client_id)
            with self.transaction() as conn:
                dataset = self.resolve_moodboard_compatibility_dataset_id(
                    owner_user_id=owner,
                    conn=conn,
                )
                predicates.extend(("owner_user_id=?", "dataset_id=?"))
                params.extend((owner, dataset))
                if only_deleted:
                    predicates.append("deleted = ?")
                    params.append(
                        True if self.backend_type == BackendType.POSTGRESQL else 1
                    )
                elif not include_deleted:
                    predicates.append("deleted = ?")
                    params.append(
                        False if self.backend_type == BackendType.POSTGRESQL else 0
                    )
                where_clause = " WHERE " + " AND ".join(predicates)
                query = f"SELECT COUNT(*) AS total FROM moodboards{where_clause}"  # nosec B608
                cursor = conn.execute(query, tuple(params))
                row = cursor.fetchone()
                return int(row["total"]) if row and row["total"] is not None else 0
        if only_deleted:
            predicates.append("deleted = ?")
            params.append(True if self.backend_type == BackendType.POSTGRESQL else 1)
        elif not include_deleted:
            predicates.append("deleted = ?")
            params.append(False if self.backend_type == BackendType.POSTGRESQL else 0)
        where_clause = " WHERE " + " AND ".join(predicates) if predicates else ""

        query = f"SELECT COUNT(*) AS total FROM moodboards{where_clause}"  # nosec B608
        cursor = self.execute_query(query, tuple(params))
        row = cursor.fetchone()
        return int(row["total"]) if row and row["total"] is not None else 0

    def update_moodboard(self, moodboard_id: int, update_data: dict[str, Any], expected_version: int) -> bool | None:
        if not update_data:
            raise InputError("No data provided for moodboard update.")

        if self.supports_notes_moodboard_studio_v61():
            return self._update_moodboard_v61(
                moodboard_id=moodboard_id,
                update_data=update_data,
                expected_version=expected_version,
            )

        now = self._get_current_utc_timestamp_iso()
        fields_to_update_sql: list[str] = []
        params_for_set_clause: list[Any] = []

        for key, value in update_data.items():
            if key == "name":
                fields_to_update_sql.append("name = ?")
                params_for_set_clause.append(self._normalize_moodboard_name(str(value or "")))
            elif key == "description":
                fields_to_update_sql.append("description = ?")
                params_for_set_clause.append(self._normalize_nullable_text(value))
            elif key in {"smart_rule", "smart_rule_json"}:
                fields_to_update_sql.append("smart_rule_json = ?")
                params_for_set_clause.append(self._serialize_moodboard_smart_rule(value))
            elif key not in {"id", "created_at", "last_modified", "version", "client_id", "deleted"}:
                logger.warning(
                    "Attempted to update immutable or unknown field '{}' in moodboard ID {}, skipping.",
                    key,
                    moodboard_id,
                )

        if not fields_to_update_sql:
            logger.info("No updatable fields provided for moodboard ID {}.", moodboard_id)
            return True

        next_version_val = expected_version + 1
        fields_to_update_sql.extend(["last_modified = ?", "version = ?", "client_id = ?"])

        all_set_values = params_for_set_clause[:]
        all_set_values.extend([now, next_version_val, self.client_id])
        scope_clause = ""
        where_values: list[Any] = [moodboard_id, expected_version]
        if self.supports_notes_moodboard_studio_v61():
            owner = str(self.client_id)
            dataset = self.resolve_moodboard_compatibility_dataset_id(owner_user_id=owner)
            fields_to_update_sql.extend(["canonical_revision = ?", "canonical_hash = ?"])
            all_set_values.extend(
                [
                    next_version_val,
                    self._note_task_v60_hash(
                        {"domain": "notes.moodboard", "id": moodboard_id, "revision": next_version_val, "update": update_data}
                    ),
                ]
            )
            scope_clause = " AND owner_user_id=? AND dataset_id=?"
            where_values.extend((owner, dataset))
        final_params_for_execute = tuple(all_set_values + where_values)
        deleted_false = "FALSE" if self.backend_type == BackendType.POSTGRESQL else "0"

        query = (
            f"UPDATE moodboards SET {', '.join(fields_to_update_sql)} "  # nosec B608
            f"WHERE id = ? AND version = ?{scope_clause} AND deleted = {deleted_false}"
        )

        try:
            with self.transaction() as conn:
                current_db_version = self._get_current_db_version(conn, "moodboards", "id", moodboard_id, owner_client_id=str(self.client_id))
                if current_db_version != expected_version:
                    raise ConflictError(
                        f"Moodboard ID {moodboard_id} update failed: version mismatch "
                        f"(db has {current_db_version}, client expected {expected_version}).",
                        entity="moodboards",
                        entity_id=moodboard_id,
                    )

                cursor = conn.execute(query, final_params_for_execute)
                if cursor.rowcount == 0:
                    check_cursor = conn.execute("SELECT version, deleted FROM moodboards WHERE id = ?", (moodboard_id,))
                    final_state = check_cursor.fetchone()
                    if not final_state:
                        msg = f"Moodboard ID {moodboard_id} disappeared."
                    elif final_state["deleted"]:
                        msg = f"Moodboard ID {moodboard_id} was soft-deleted concurrently."
                    elif final_state["version"] != expected_version:
                        msg = (
                            f"Moodboard ID {moodboard_id} version changed "
                            f"to {final_state['version']} concurrently."
                        )
                    else:
                        msg = (
                            f"Update for moodboard ID {moodboard_id} "
                            f"(expected v{expected_version}) affected 0 rows."
                        )
                    raise ConflictError(msg, entity="moodboards", entity_id=moodboard_id)
                return True
        except ConflictError:
            raise
        except sqlite3.IntegrityError as exc:
            raise CharactersRAGDBError(f"Database integrity error updating moodboard: {exc}") from exc
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Backend error updating moodboard: {exc}") from exc

    def _update_moodboard_v61(
        self,
        *,
        moodboard_id: int,
        update_data: dict[str, Any],
        expected_version: int,
    ) -> bool:
        allowed = {"name", "description", "smart_rule", "smart_rule_json", "canvas", "canvas_json"}
        if not set(update_data).intersection(allowed):
            return True
        now = self._get_current_utc_timestamp_iso()
        owner = str(self.client_id)
        try:
            with self.transaction() as conn:
                dataset = self.resolve_moodboard_compatibility_dataset_id(
                    owner_user_id=owner,
                    conn=conn,
                )
                row = conn.execute(
                    "SELECT * FROM moodboards WHERE id=? AND owner_user_id=? "
                    "AND dataset_id=? AND deleted=?",
                    (
                        moodboard_id,
                        owner,
                        dataset,
                        False if self.backend_type == BackendType.POSTGRESQL else 0,
                    ),
                ).fetchone()
                if row is None:
                    raise ConflictError(
                        f"Moodboard ID {moodboard_id} not found or deleted.",
                        entity="moodboards",
                        entity_id=moodboard_id,
                    )
                if int(row["version"]) != expected_version:
                    raise ConflictError(
                        f"Moodboard ID {moodboard_id} update failed: version mismatch "
                        f"(db has {row['version']}, client expected {expected_version}).",
                        entity="moodboards",
                        entity_id=moodboard_id,
                    )

                name = (
                    self._normalize_moodboard_name(str(update_data["name"] or ""))
                    if "name" in update_data
                    else str(row["name"])
                )
                description = (
                    self._normalize_nullable_text(update_data["description"])
                    if "description" in update_data
                    else row["description"]
                )
                smart_key = (
                    "smart_rule"
                    if "smart_rule" in update_data
                    else "smart_rule_json"
                    if "smart_rule_json" in update_data
                    else None
                )
                raw_rule = (
                    self._serialize_moodboard_smart_rule(update_data[smart_key])
                    if smart_key is not None
                    else row["smart_rule_json"]
                )
                canvas_key = (
                    "canvas"
                    if "canvas" in update_data
                    else "canvas_json"
                    if "canvas_json" in update_data
                    else None
                )
                raw_canvas = (
                    update_data[canvas_key]
                    if canvas_key is not None
                    else row["canvas_json"]
                )
                revision = int(row["canonical_revision"]) + 1
                (
                    smart_rule_text,
                    canvas_text,
                    canonical_hash,
                    diagnostic_code,
                    diagnostic_hash,
                ) = self._canonical_moodboard_state_v61(
                    conn,
                    sync_id=str(row["sync_id"]),
                    name=name,
                    description=description,
                    raw_smart_rule=raw_rule,
                    raw_canvas=raw_canvas,
                    owner_user_id=owner,
                    revision=revision,
                    deleted=False,
                )
                cursor = conn.execute(
                    "UPDATE moodboards SET name=?,description=?,smart_rule_json=?,canvas_json=?,"
                    "last_modified=?,version=?,client_id=?,canonical_revision=?,canonical_hash=?,"
                    "source_diagnostic_code=?,source_diagnostic_hash=? "
                    "WHERE id=? AND owner_user_id=? AND dataset_id=? AND version=? AND deleted=?",
                    (
                        name,
                        description,
                        smart_rule_text,
                        canvas_text,
                        now,
                        expected_version + 1,
                        owner,
                        revision,
                        canonical_hash,
                        diagnostic_code,
                        diagnostic_hash,
                        moodboard_id,
                        owner,
                        dataset,
                        expected_version,
                        False if self.backend_type == BackendType.POSTGRESQL else 0,
                    ),
                )
                if cursor.rowcount != 1:
                    raise ConflictError(
                        f"Moodboard ID {moodboard_id} changed concurrently.",
                        entity="moodboards",
                        entity_id=moodboard_id,
                    )
                return True
        except (sqlite3.IntegrityError, BackendDatabaseError) as exc:
            raise CharactersRAGDBError(
                f"Database error updating moodboard: {exc}"
            ) from exc

    def delete_moodboard(self, moodboard_id: int, expected_version: int | None = None, hard_delete: bool = False) -> bool:
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                scope_clause = ""
                scope_params: tuple[Any, ...] = ()
                if self.supports_notes_moodboard_studio_v61():
                    owner = str(self.client_id)
                    dataset = self.resolve_moodboard_compatibility_dataset_id(
                        owner_user_id=owner, conn=conn
                    )
                    scope_clause = " AND owner_user_id=? AND dataset_id=?"
                    scope_params = (owner, dataset)
                row = conn.execute(
                    f"SELECT * FROM moodboards WHERE id=?{scope_clause}",  # nosec B608
                    (moodboard_id, *scope_params),
                ).fetchone()
                if not row:
                    return False
                current_version = int(row["version"])
                deleted = bool(row["deleted"])
                if hard_delete:
                    conn.execute(
                        f"DELETE FROM moodboards WHERE id=?{scope_clause}",  # nosec B608
                        (moodboard_id, *scope_params),
                    )
                    return True
                if deleted:
                    return True
                if expected_version is not None and current_version != expected_version:
                    raise ConflictError(
                        "Version mismatch deleting moodboard",
                        entity="moodboards",
                        identifier=moodboard_id,
                    )
                deleted_val = True if self.backend_type == BackendType.POSTGRESQL else 1
                lineage_sql = ""
                lineage_params: tuple[Any, ...] = ()
                if self.supports_notes_moodboard_studio_v61():
                    revision = int(row["canonical_revision"]) + 1
                    try:
                        smart_rule = (
                            None
                            if row["smart_rule_json"] is None
                            else json.loads(str(row["smart_rule_json"]))
                        )
                        canvas = json.loads(str(row["canvas_json"]))
                        canonical_hash = notes_moodboard_object_hash(
                            parse_notes_moodboard_v1(
                                {
                                    "moodboard_id": row["sync_id"],
                                    "name": row["name"],
                                    "description": row["description"],
                                    "smart_rule": smart_rule,
                                    "canvas": canvas,
                                }
                            ),
                            revision=revision,
                            deleted=True,
                        )
                    except (NotesMoodboardStudioContractError, TypeError, ValueError, json.JSONDecodeError):
                        canonical_hash = self._note_task_v60_hash(
                            {
                                "domain": "notes.moodboard",
                                "sync_id": row["sync_id"],
                                "revision": revision,
                                "deleted": True,
                            }
                        )
                    lineage_sql = ", canonical_revision = ?, canonical_hash = ?"
                    lineage_params = (revision, canonical_hash)
                rowcount = conn.execute(
                    "UPDATE moodboards SET deleted = ?, last_modified = ?, version = ?, client_id = ? "
                    f"{lineage_sql} "
                    f"WHERE id = ?{scope_clause} AND deleted = ?",  # nosec B608
                    (
                        deleted_val,
                        now,
                        current_version + 1,
                        self.client_id,
                        *lineage_params,
                        moodboard_id,
                        *scope_params,
                        False if self.backend_type == BackendType.POSTGRESQL else 0,
                    ),
                ).rowcount
                return rowcount > 0
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to delete moodboard: {exc}") from exc
        except sqlite3.Error as exc:
            raise CharactersRAGDBError(f"Failed to delete moodboard: {exc}") from exc

    def link_note_to_moodboard(self, moodboard_id: int, note_id: str) -> bool:
        moodboard = self.get_moodboard_by_id(moodboard_id)
        if not moodboard:
            raise ConflictError("Moodboard not found.", entity="moodboards", entity_id=moodboard_id)
        note = self.get_note_by_id(note_id=note_id)
        if not note:
            raise ConflictError("Note not found.", entity="notes", entity_id=note_id)
        if not self.supports_notes_moodboard_studio_v61():
            # OwnerScope.NOT_APPLICABLE: moodboard_notes has no tenant client_id (legacy pre-v63 branch, unreachable after schema init)
            return self.manage_link(
                "moodboard_notes", "moodboard_id", moodboard_id, "note_id", note_id, "link",
                owner_client_id=OwnerScope.NOT_APPLICABLE,
            )
        owner = str(self.client_id)
        dataset = str(moodboard["dataset_id"])
        now = self._get_current_utc_timestamp_iso()
        placement_source = {
            "moodboard_id": moodboard["sync_id"],
            "note_id": note_id,
            "x": 0,
            "y": 0,
            "width": 320,
            "height": 220,
            "order_index": 0,
            "display": {},
        }
        diagnostic_code = diagnostic_hash = None
        try:
            parsed = parse_notes_moodboard_note_v1(placement_source)
            placement_id = placement_object_id(parsed)
            canonical_hash = notes_moodboard_note_object_hash(parsed, revision=1, deleted=False)
        except NotesMoodboardStudioContractError:
            digest = hashlib.sha256(canonical_moodboard_studio_json_bytes(placement_source)).hexdigest()
            placement_id = f"notes.moodboard_note:sha256:{digest}"
            canonical_hash = self._note_task_v60_hash(
                {"domain": "notes.moodboard_note", "source": placement_source}
            )
            diagnostic = moodboard_studio_legacy_source_diagnostic(
                "legacy_moodboard_placement_identity_invalid", placement_source
            )
            diagnostic_code, diagnostic_hash = diagnostic["code"], diagnostic["source_hash"]
        with self.transaction() as conn:
            self._set_notes_moodboard_studio_v61_dataset_scope(conn, dataset)
            existing = conn.execute(
                "SELECT * FROM moodboard_notes "
                "WHERE owner_user_id=? AND dataset_id=? AND moodboard_id=? AND note_id=?",
                (owner, dataset, moodboard_id, note_id),
            ).fetchone()
            if existing is not None and not bool(existing["deleted"]):
                return False
            if existing is not None:
                revision = int(existing["canonical_revision"]) + 1
                version = int(existing["version"]) + 1
                placement_source.update(
                    {
                        "x": int(existing["x"]),
                        "y": int(existing["y"]),
                        "width": int(existing["width"]),
                        "height": int(existing["height"]),
                        "order_index": int(existing["order_index"]),
                        "display": json.loads(str(existing["display_json"])),
                    }
                )
                try:
                    parsed = parse_notes_moodboard_note_v1(placement_source)
                    canonical_hash = notes_moodboard_note_object_hash(
                        parsed,
                        revision=revision,
                        deleted=False,
                    )
                except NotesMoodboardStudioContractError:
                    canonical_hash = self._note_task_v60_hash(
                        {"domain": "notes.moodboard_note", "source": placement_source, "revision": revision}
                    )
                conn.execute(
                    "UPDATE moodboard_notes SET deleted=?,last_modified=?,version=?,canonical_revision=?,canonical_hash=? "
                    "WHERE owner_user_id=? AND dataset_id=? AND moodboard_id=? AND note_id=? AND deleted=?",
                    (
                        False,
                        now,
                        version,
                        revision,
                        canonical_hash,
                        owner,
                        dataset,
                        moodboard_id,
                        note_id,
                        True,
                    ),
                )
                return True
            order_row = conn.execute(
                "SELECT COALESCE(MAX(order_index),-1)+1 AS next_order_index "
                "FROM moodboard_notes "
                "WHERE owner_user_id=? AND dataset_id=? AND moodboard_id=?",
                (owner, dataset, moodboard_id),
            ).fetchone()
            order_index = int(
                order_row["next_order_index"]
                if isinstance(order_row, Mapping)
                else order_row[0]
            )
            placement_source["order_index"] = order_index
            try:
                parsed = parse_notes_moodboard_note_v1(placement_source)
                placement_id = placement_object_id(parsed)
                canonical_hash = notes_moodboard_note_object_hash(parsed, revision=1, deleted=False)
            except NotesMoodboardStudioContractError:
                digest = hashlib.sha256(canonical_moodboard_studio_json_bytes(placement_source)).hexdigest()
                placement_id = f"notes.moodboard_note:sha256:{digest}"
            conn.execute(
                "INSERT INTO moodboard_notes("
                "owner_user_id,dataset_id,moodboard_id,note_id,placement_id,x,y,width,height,order_index,"
                "display_json,created_at,last_modified,deleted,version,canonical_revision,canonical_hash,"
                "source_diagnostic_code,source_diagnostic_hash"
                ") VALUES(?,?,?,?,?,0,0,320,220,?,'{}',?,?,?,1,1,?,?,?)",
                (
                    owner,
                    dataset,
                    moodboard_id,
                    note_id,
                    placement_id,
                    order_index,
                    now,
                    now,
                    False,
                    canonical_hash,
                    diagnostic_code,
                    diagnostic_hash,
                ),
            )
            return True

    def unlink_note_from_moodboard(self, moodboard_id: int, note_id: str) -> bool:
        moodboard = self.get_moodboard_by_id(moodboard_id)
        if not moodboard:
            raise ConflictError("Moodboard not found.", entity="moodboards", entity_id=moodboard_id)
        if not self.supports_notes_moodboard_studio_v61():
            # OwnerScope.NOT_APPLICABLE: moodboard_notes has no tenant client_id (legacy pre-v63 branch, unreachable after schema init)
            return self.manage_link(
                "moodboard_notes", "moodboard_id", moodboard_id, "note_id", note_id, "unlink",
                owner_client_id=OwnerScope.NOT_APPLICABLE,
            )
        owner = str(self.client_id)
        dataset = str(moodboard["dataset_id"])
        now = self._get_current_utc_timestamp_iso()
        with self.transaction() as conn:
            self._set_notes_moodboard_studio_v61_dataset_scope(conn, dataset)
            row = conn.execute(
                "SELECT * FROM moodboard_notes WHERE owner_user_id=? AND dataset_id=? "
                "AND moodboard_id=? AND note_id=?",
                (owner, dataset, moodboard_id, note_id),
            ).fetchone()
            if row is None or bool(row["deleted"]):
                return False
            revision = int(row["canonical_revision"]) + 1
            source = {
                "moodboard_id": moodboard["sync_id"], "note_id": note_id,
                "x": int(row["x"]), "y": int(row["y"]), "width": int(row["width"]),
                "height": int(row["height"]), "order_index": int(row["order_index"]),
                "display": json.loads(str(row["display_json"])),
            }
            try:
                canonical_hash = notes_moodboard_note_object_hash(
                    parse_notes_moodboard_note_v1(source), revision=revision, deleted=True
                )
            except NotesMoodboardStudioContractError:
                canonical_hash = self._note_task_v60_hash(
                    {"domain": "notes.moodboard_note", "source": source, "revision": revision, "deleted": True}
                )
            cursor = conn.execute(
                "UPDATE moodboard_notes SET deleted=?,last_modified=?,version=version+1,"
                "canonical_revision=?,canonical_hash=? WHERE owner_user_id=? AND dataset_id=? "
                "AND moodboard_id=? AND note_id=? AND deleted=?",
                (
                    True if self.backend_type == BackendType.POSTGRESQL else 1,
                    now,
                    revision,
                    canonical_hash,
                    owner,
                    dataset,
                    moodboard_id,
                    note_id,
                    False if self.backend_type == BackendType.POSTGRESQL else 0,
                ),
            )
            return cursor.rowcount == 1

    @staticmethod
    def _moodboard_content_preview_expr(note_alias: str = "n") -> str:
        return (
            f"CASE "
            f"WHEN {note_alias}.content IS NULL OR {note_alias}.content = '' THEN NULL "
            f"WHEN LENGTH({note_alias}.content) <= 280 THEN {note_alias}.content "
            f"ELSE SUBSTR({note_alias}.content, 1, 277) || '...' "
            f"END"
        )

    def _build_moodboard_smart_rule_sql_parts(
        self,
        smart_rule: dict[str, Any],
        *,
        owner_user_id: str,
        note_alias: str = "n",
    ) -> tuple[list[str], list[str], list[Any]]:
        if not isinstance(smart_rule, dict):
            return [], [], []

        query_text = self._normalize_nullable_text(smart_rule.get("query"))
        keyword_tokens = [
            str(token).strip().lower()
            for token in (smart_rule.get("keyword_tokens") or [])
            if str(token).strip()
        ]
        sources = [
            str(source).strip().lower()
            for source in (smart_rule.get("sources") or [])
            if str(source).strip()
        ]

        updated_after = None
        updated_before = None
        updated = smart_rule.get("updated")
        if isinstance(updated, dict):
            updated_after = self._normalize_nullable_text(updated.get("after"))
            updated_before = self._normalize_nullable_text(updated.get("before"))
        if not updated_after:
            updated_after = self._normalize_nullable_text(smart_rule.get("updated_after"))
        if not updated_before:
            updated_before = self._normalize_nullable_text(smart_rule.get("updated_before"))

        joins: list[str] = []
        where_clauses: list[str] = []
        params: list[Any] = []
        deleted_false = "FALSE" if self.backend_type == BackendType.POSTGRESQL else "0"
        where_clauses.append(f"{note_alias}.deleted = {deleted_false}")
        where_clauses.append(f"{note_alias}.client_id = ?")
        params.append(owner_user_id)

        if query_text:
            # FTS match instead of a LOWER(...) LIKE scan over every note row, with the
            # notes search box rules. PostgreSQL has no notes_fts table/rowid — it
            # matches the notes_fts_tsv column.
            from tldw_Server_API.app.core.DB_Management.chacha.note_store import (
                postgres_note_search_tsquery,
                sqlite_note_search_match,
            )

            if self.backend_type == BackendType.POSTGRESQL:
                tsquery = postgres_note_search_tsquery(query_text)
                if not tsquery:
                    where_clauses.append("1 = 0")
                else:
                    where_clauses.append(f"{note_alias}.notes_fts_tsv @@ to_tsquery('english', ?)")
                    params.append(tsquery)
            else:
                joins.append(f"JOIN notes_fts ON notes_fts.rowid = {note_alias}.rowid")
                where_clauses.append("notes_fts MATCH ?")
                params.append(sqlite_note_search_match(query_text))

        if sources:
            joins.append(f"JOIN conversations c ON c.id = {note_alias}.conversation_id")
            placeholders = ",".join(["?"] * len(sources))
            where_clauses.append(f"LOWER(COALESCE(c.source, '')) IN ({placeholders})")
            params.extend(sources)

        if keyword_tokens:
            keyword_table = self._map_table_for_backend("keywords")
            joins.append(f"JOIN note_keywords nk ON nk.note_id = {note_alias}.id")
            joins.append(f"JOIN {keyword_table} k ON k.id = nk.keyword_id")  # nosec B608
            where_clauses.append(f"k.deleted = {deleted_false}")
            keyword_match = " OR ".join(["LOWER(k.keyword) LIKE ?"] * len(keyword_tokens))
            where_clauses.append(f"({keyword_match})")
            params.extend([f"%{token}%" for token in keyword_tokens])

        # The same note may match a keyword token and a collection via different keywords.
        collections = [
            *(smart_rule.get("notebook_collection_ids") or []),
            *(smart_rule.get("collection_ids") or []),
        ]
        sync_ids = smart_rule.get("collection_sync_ids") or []
        if collections or sync_ids:
            selectors: list[str] = []
            for column, values in (("kc.id", collections), ("kc.sync_id", sync_ids)):
                if values:
                    selectors.append(f"{column} IN ({','.join('?' for _ in values)})")
                    params.extend(values)
            keyword_table = self._map_table_for_backend("keywords")
            where_clauses.append(
                "EXISTS (SELECT 1 FROM note_keywords member "
                f"JOIN {keyword_table} kw ON kw.id = member.keyword_id "  # nosec B608
                "JOIN collection_keywords ck ON ck.keyword_id = kw.id "
                "JOIN keyword_collections kc ON kc.id = ck.collection_id "
                f"WHERE member.note_id = {note_alias}.id AND kc.client_id = {note_alias}.client_id "
                f"AND kw.deleted = {deleted_false} AND kc.deleted = {deleted_false} "
                f"AND ({' OR '.join(selectors)}))"
            )

        modified = _utc_timestamp_expr(self.backend_type, f"{note_alias}.last_modified")
        for operator, bound in ((">=", updated_after), ("<=", updated_before)):
            if bound:
                where_clauses.append(f"{modified} {operator} ?")
                params.append(utc_iso_sort_key(bound))

        return joins, where_clauses, params

    def _build_moodboard_note_union_query(
        self,
        moodboard_id: int,
        smart_rule: dict[str, Any] | None,
        *,
        owner_user_id: str,
        dataset_id: str | None,
    ) -> tuple[str, tuple[Any, ...]]:
        preview_expr = self._moodboard_content_preview_expr("n")
        deleted_false_value = False if self.backend_type == BackendType.POSTGRESQL else 0

        # preview_expr is derived from a fixed internal alias and does not include user input.
        manual_select = (  # nosec B608
            "SELECT n.id AS id, n.title AS title, n.last_modified AS last_modified, "
            f"{preview_expr} AS content_preview, "  # nosec B608
            "1 AS manual_hit, 0 AS smart_hit "
            "FROM moodboard_notes mn "
            "JOIN notes n ON n.id = mn.note_id "
            "WHERE mn.moodboard_id = ? AND mn.deleted = ? AND n.deleted = ? "
            "AND n.client_id = ?"
        )
        select_queries: list[str] = [manual_select]
        params: list[Any] = [
            moodboard_id,
            deleted_false_value,
            deleted_false_value,
            owner_user_id,
        ]
        if self.supports_notes_moodboard_studio_v61():
            manual_select += " AND mn.owner_user_id = ? AND mn.dataset_id = ?"
            select_queries[0] = manual_select
            params.extend((owner_user_id, dataset_id))

        if isinstance(smart_rule, dict) and smart_rule:
            joins, where_clauses, smart_params = self._build_moodboard_smart_rule_sql_parts(
                smart_rule,
                owner_user_id=owner_user_id,
                note_alias="n",
            )
            if where_clauses:
                smart_select = (
                    "SELECT DISTINCT n.id AS id, n.title AS title, n.last_modified AS last_modified, "
                    f"{preview_expr} AS content_preview, "
                    "0 AS manual_hit, 1 AS smart_hit "
                    f"FROM notes n {' '.join(joins)} "  # nosec B608
                    f"WHERE {' AND '.join(where_clauses)}"  # nosec B608
                )
                select_queries.append(smart_select)
                params.extend(smart_params)

        union_query = " UNION ALL ".join(select_queries)
        return union_query, tuple(params)

    def _list_notes_matching_moodboard_rule(self, smart_rule: dict[str, Any]) -> list[dict[str, Any]]:
        joins, where_clauses, params = self._build_moodboard_smart_rule_sql_parts(
            smart_rule,
            owner_user_id=str(self.client_id),
            note_alias="n",
        )
        if not where_clauses:
            return []

        query = (
            f"SELECT DISTINCT n.* FROM notes n {' '.join(joins)} "  # nosec B608
            f"WHERE {' AND '.join(where_clauses)} "
            f"ORDER BY {_utc_timestamp_expr(self.backend_type, 'n.last_modified')} DESC, n.id DESC"
        )
        cursor = self.execute_query(query, tuple(params))
        return [dict(row) for row in cursor.fetchall()]

    def count_moodboard_notes(self, moodboard_id: int) -> int:
        moodboard = self.get_moodboard_by_id(moodboard_id)
        if not moodboard:
            raise ConflictError("Moodboard not found.", entity="moodboards", entity_id=moodboard_id)

        union_query, union_params = self._build_moodboard_note_union_query(
            moodboard_id=moodboard_id,
            smart_rule=moodboard.get("smart_rule"),
            owner_user_id=str(moodboard.get("owner_user_id") or self.client_id),
            dataset_id=(
                None
                if moodboard.get("dataset_id") is None
                else str(moodboard["dataset_id"])
            ),
        )
        count_query = (
            f"WITH combined AS ({union_query}) "  # nosec B608
            "SELECT COUNT(DISTINCT id) AS total FROM combined"
        )
        if self.supports_notes_moodboard_studio_v61():
            with self.transaction() as conn:
                dataset = moodboard.get("dataset_id")
                if dataset is not None:
                    self._set_notes_moodboard_studio_v61_dataset_scope(
                        conn,
                        str(dataset),
                    )
                cursor = conn.execute(count_query, union_params)
                row = cursor.fetchone()
                return int(row["total"]) if row and row["total"] is not None else 0
        cursor = self.execute_query(count_query, union_params)
        row = cursor.fetchone()
        return int(row["total"]) if row and row["total"] is not None else 0

    def list_moodboard_notes(self, moodboard_id: int, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        if limit <= 0:
            return []

        moodboard = self.get_moodboard_by_id(moodboard_id)
        if not moodboard:
            raise ConflictError("Moodboard not found.", entity="moodboards", entity_id=moodboard_id)

        union_query, union_params = self._build_moodboard_note_union_query(
            moodboard_id=moodboard_id,
            smart_rule=moodboard.get("smart_rule"),
            owner_user_id=str(moodboard.get("owner_user_id") or self.client_id),
            dataset_id=(
                None
                if moodboard.get("dataset_id") is None
                else str(moodboard["dataset_id"])
            ),
        )
        page_query = (
            f"WITH combined AS ({union_query}), "  # nosec B608
            "collapsed AS ("
            "    SELECT "
            "      id, "
            "      MAX(title) AS title, "
            "      MAX(last_modified) AS last_modified, "
            "      MAX(content_preview) AS content_preview, "
            "      MAX(manual_hit) AS manual_hit, "
            "      MAX(smart_hit) AS smart_hit "
            "    FROM combined "
            "    GROUP BY id"
            ") "
            "SELECT "
            "  id, "
            "  title, "
            "  content_preview, "
            "  last_modified, "
            "  CASE "
            "    WHEN manual_hit = 1 AND smart_hit = 1 THEN 'both' "
            "    WHEN smart_hit = 1 THEN 'smart' "
            "    ELSE 'manual' "
            "  END AS membership_source "
            "FROM collapsed "
            f"ORDER BY {_utc_timestamp_expr(self.backend_type, 'last_modified')} DESC, id DESC "
            "LIMIT ? OFFSET ?"
        )
        page_params = (*union_params, limit, offset)
        if self.supports_notes_moodboard_studio_v61():
            with self.transaction() as conn:
                dataset = moodboard.get("dataset_id")
                if dataset is not None:
                    self._set_notes_moodboard_studio_v61_dataset_scope(
                        conn,
                        str(dataset),
                    )
                cursor = conn.execute(page_query, page_params)
                paged = [dict(row) for row in cursor.fetchall()]
        else:
            cursor = self.execute_query(page_query, page_params)
            paged = [dict(row) for row in cursor.fetchall()]

        note_ids = [str(item.get("id")) for item in paged if item.get("id") is not None]
        keywords_by_note = self.get_keywords_for_notes(note_ids) if note_ids else {}
        for row in paged:
            note_id = str(row.get("id"))
            keywords = keywords_by_note.get(note_id, [])
            row["keywords"] = [str(item.get("keyword")) for item in keywords if item.get("keyword")]
            preview = row.get("content_preview")
            row["content_preview"] = preview if isinstance(preview, str) and preview else None
            row["updated_at"] = row.get("last_modified")
            row["cover_image_url"] = None
        return paged

    # --- Linking Table Methods (with manual sync_log entries) ---
    def manage_link(self, link_table: str, col1_name: str, col1_val: Any, col2_name: str, col2_val: Any,
                     operation: str, *, owner_client_id: str | OwnerScope | None = None) -> bool:
        """Helper to add ('link') or remove ('unlink') entries from a linking table."""
        now_iso = self._get_current_utc_timestamp_iso()
        sync_payload_dict: dict[str, Any] = {}
        log_sync_entry = False
        rows_affected = 0

        keyword_parents = {
            "note_keywords": ("notes", "note_id"),
            "conversation_keywords": ("conversations", "conversation_id"),
            "collection_keywords": ("keyword_collections", "collection_id"),
        }
        keyword_parent = keyword_parents.get(link_table)
        scoped = _owner_is_scoped(self.backend_type, owner_client_id, "manage_link", link_table)
        if keyword_parent is not None:
            parent, subject_column = keyword_parent
            if col1_name != subject_column or col2_name != "keyword_id" or operation not in {"link", "unlink"}:
                raise InputError("Unsupported keyword link operation")  # noqa: TRY003
            if self.backend_type == BackendType.POSTGRESQL and not scoped:
                raise InputError("Keyword link requires a selected owner")  # noqa: TRY003
            scope = self._keyword_publication(owner_client_ids=(owner_client_id,) if scoped and isinstance(owner_client_id, str) else None)
        else:
            if scoped:
                raise InputError("Unsupported scoped keyword link")  # noqa: TRY003
            scope = self.transaction()
        try:
            with scope as conn:
                if keyword_parent is not None:
                    self._require_keyword_publication(conn, owner_client_id=owner_client_id if isinstance(owner_client_id, str) else None)
                    self._require_selected_owner_row(conn, parent, col1_val, owner_client_id)
                    subject_active = True
                    if self.backend_type == BackendType.SQLITE and operation == "link":
                        subject_active = conn.execute(
                            f"SELECT 1 FROM {parent} WHERE id = ? AND deleted = 0",  # nosec B608
                            (col1_val,),
                        ).fetchone() is not None
                    col2_val = self.keyword_store.resolve_keyword_link_id(conn, col2_val, operation=operation)
                    present = conn.execute(
                        f"SELECT 1 FROM {link_table} WHERE {col1_name} = ? AND {col2_name} = ?",  # nosec B608
                        (col1_val, col2_val),
                    ).fetchone() is not None
                    if present == (operation == "link"):
                        return False
                    if not subject_active:
                        raise ConflictError("Referenced record not found", entity=parent, entity_id=col1_val)  # noqa: TRY003
                if operation == "link":
                    if self.backend_type == BackendType.POSTGRESQL:
                        query = (
                            f"INSERT INTO {link_table} ({col1_name}, {col2_name}, created_at) "  # nosec B608
                            f"VALUES (?, ?, ?) ON CONFLICT ({col1_name}, {col2_name}) DO NOTHING"
                        )
                    else:
                        query = (
                            f"INSERT OR IGNORE INTO {link_table} ({col1_name}, {col2_name}, created_at) "
                            "VALUES (?, ?, ?)"
                        )
                    link_params = (col1_val, col2_val, now_iso)
                    cursor = conn.execute(query, link_params)
                    rows_affected = cursor.rowcount
                    if rows_affected > 0:  # Link was actually created
                        log_sync_entry = True
                        sync_payload_dict = {col1_name: col1_val, col2_name: col2_val, 'created_at': now_iso}
                elif operation == "unlink":
                    query = f"DELETE FROM {link_table} WHERE {col1_name} = ? AND {col2_name} = ?"  # nosec B608
                    unlink_params = (col1_val, col2_val)
                    cursor = conn.execute(query, unlink_params)
                    rows_affected = cursor.rowcount
                    if rows_affected > 0:  # Link was actually deleted
                        log_sync_entry = True
                        sync_payload_dict = {col1_name: col1_val, col2_name: col2_val}
                else:
                    raise InputError("Invalid operation for link management.")

                if keyword_parent is not None and rows_affected != 1:
                    raise CharactersRAGDBError("Keyword relationship write affected no row")  # noqa: TRY003
                if log_sync_entry:
                    sync_entity_id = f"{col1_val}_{col2_val}"
                    sync_op = 'create' if operation == 'link' else 'delete'
                    sync_timestamp = now_iso # Use now_iso for create, and also for delete event time

                    entity_col = 'entity_id'
                    if self.backend_type == BackendType.POSTGRESQL:
                        try:
                            cols = {c.get('name') for c in self.backend.get_table_info('sync_log', connection=conn)}
                            if 'entity_uuid' in cols and 'entity_id' not in cols:
                                entity_col = 'entity_uuid'
                        except _CHACHA_NONCRITICAL_EXCEPTIONS as e:
                            if keyword_parent is not None:
                                raise
                            logger.debug("sync_log column introspection failed on {}: {}", self.backend_type.value, e)
                    if entity_col not in ("entity_id", "entity_uuid"):
                        raise CharactersRAGDBError(
                            f"Unexpected sync_log id column: {entity_col}"
                        )

                    sync_log_query = (
                        f"INSERT INTO sync_log (entity, {entity_col}, operation, timestamp, client_id, version, payload) "  # nosec B608
                        f"VALUES (?, ?, ?, ?, ?, ?, ?)"
                    )
                    sync_log_params = (
                        link_table, sync_entity_id, sync_op, sync_timestamp,
                        self.client_id, 1, # Link table entries don't have their own version, use 1 for sync log
                        json.dumps(sync_payload_dict)
                    )
                    change = conn.execute(sync_log_query, sync_log_params)
                    if keyword_parent is not None and change.rowcount != 1:
                        raise CharactersRAGDBError("Keyword relationship change log write failed")  # noqa: TRY003
                    logger.debug(f"Logged sync event for {link_table}: {sync_op} on {sync_entity_id}")

            logger.info(
                f"{operation.capitalize()}ed {link_table}: {col1_name}={col1_val}, {col2_name}={col2_val}. Rows affected: {rows_affected}")
            return bool(rows_affected > 0)
        except sqlite3.Error as e:  # Catch SQLite specific errors from conn.execute
            logger.error(
                f"SQLite error during {operation} for {link_table} ({col1_name}={col1_val}, {col2_name}={col2_val}): {e}",
                exc_info=True,
            )
            raise CharactersRAGDBError(f"Database error during {operation} for {link_table}: {e}") from e
        except BackendDatabaseError as exc:
            logger.error(
                'Backend error during {} for {} ({}={}, {}={}): {}',
                operation,
                link_table,
                col1_name,
                col1_val,
                col2_name,
                col2_val,
                exc,
                exc_info=True,
            )
            raise CharactersRAGDBError(f"Database error during {operation} for {link_table}: {exc}") from exc
        except CharactersRAGDBError as e:  # Catch custom errors like InputError
            logger.error(f"Application error during {operation} for {link_table}: {e}", exc_info=True)
            raise

    # Conversation <-> Keyword
    # Keyword/note link helper methods are delegated to extracted stores at module bottom.

    @staticmethod
    def coerce_mapping_row(row: Any) -> dict[str, Any] | None:
        if row is None:
            return None
        if isinstance(row, dict):
            return row
        try:
            return dict(row)
        except (TypeError, ValueError):
            if hasattr(row, "keys"):
                keys = row.keys()
                return {key: row[key] for key in keys}
        return None

    def _normalize_note_folder_path(self, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip().replace("\\", "/").strip("/")
        if not text:
            return None
        parts: list[str] = []
        for raw_part in text.split("/"):
            part = raw_part.strip()
            if not part or part == ".":
                continue
            if part == "..":
                raise InputError("Folder paths cannot contain parent traversal segments.")
            parts.append(part)
        normalized = "/".join(parts)
        return normalized or None

    def note_folder_path_key(self, value: Any) -> str | None:
        normalized = self._normalize_note_folder_path(value)
        if not normalized:
            return None
        return normalized.lower()

    def expand_note_folder_paths(self, folder_paths: list[str] | tuple[str, ...]) -> list[str]:
        expanded: list[str] = []
        seen: set[str] = set()
        for raw_path in folder_paths:
            normalized = self._normalize_note_folder_path(raw_path)
            if not normalized:
                continue
            segments = normalized.split("/")
            for index in range(1, len(segments) + 1):
                candidate = "/".join(segments[:index])
                key = self.note_folder_path_key(candidate)
                if key is None:
                    continue
                if key in seen:
                    continue
                seen.add(key)
                expanded.append(candidate)
        return expanded

    def ensure_note_exists_for_folder_sync(self, conn: Any, note_id: str) -> None:
        self._require_selected_owner_row(conn, "notes", note_id, self.client_id, include_deleted=True)
        row = conn.execute("SELECT id FROM notes WHERE id = ?", (note_id,)).fetchone()
        if row is None:
            raise ConflictError("Note not found.", entity="notes", entity_id=note_id)

    def _lookup_note_folder_row_locked(self, conn: Any, folder_path: str) -> dict[str, Any] | None:
        normalized_path = self._normalize_note_folder_path(folder_path)
        if not normalized_path:
            return None
        owner_clause, owner_params = self._selected_owner_filter(self.client_id)
        lock_clause = " FOR UPDATE" if owner_params else ""
        return self.coerce_mapping_row(
            conn.execute(
                f"""
                SELECT id, path, deleted, version
                  FROM note_folders
                 WHERE LOWER(path) = LOWER(?){owner_clause}
                 ORDER BY deleted ASC, id ASC
                 LIMIT 1{lock_clause}
                """,  # nosec B608 - fixed owner SQL fragments; values stay bound.
                (normalized_path,) + owner_params,
            ).fetchone()
        )

    def ensure_note_folder_path_locked(self, conn: Any, folder_path: str) -> int:
        normalized_path = self._normalize_note_folder_path(folder_path)
        if not normalized_path:
            raise InputError("Folder path cannot be empty.")

        owner_clause, owner_params = self._selected_owner_filter(self.client_id)
        existing_row = self._lookup_note_folder_row_locked(conn, normalized_path)
        if existing_row:
            folder_id = int(existing_row["id"])
            if bool(existing_row.get("deleted", False)):
                now = self._get_current_utc_timestamp_iso()
                deleted_value = False if self.backend_type == BackendType.POSTGRESQL else 0
                conn.execute(
                    f"UPDATE note_folders SET deleted = ?, last_modified = ?, version = ?, client_id = ? WHERE id = ?{owner_clause}",  # nosec B608
                    (
                        deleted_value,
                        now,
                        int(existing_row.get("version") or 1) + 1,
                        self.client_id,
                        folder_id,
                    ) + owner_params,
                )
            return folder_id

        parent_path = normalized_path.rsplit("/", 1)[0] if "/" in normalized_path else None
        parent_id = self.ensure_note_folder_path_locked(conn, parent_path) if parent_path else None
        stored_path = normalized_path
        if parent_id is not None:
            parent_row = self.coerce_mapping_row(
                conn.execute(
                    f"SELECT path FROM note_folders WHERE id = ?{owner_clause}",  # nosec B608
                    (parent_id,) + owner_params,
                ).fetchone()
            ) or {}
            parent_display_path = self._normalize_note_folder_path(parent_row.get("path")) or parent_path
            stored_path = f"{parent_display_path}/{normalized_path.rsplit('/', 1)[-1]}"
        now = self._get_current_utc_timestamp_iso()
        deleted_value = False if self.backend_type == BackendType.POSTGRESQL else 0
        conn.execute(
            """
            INSERT INTO note_folders(
              sync_id, name, path, parent_id, created_at, last_modified, deleted, client_id, version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self._generate_uuid(),
                stored_path.rsplit("/", 1)[-1],
                stored_path,
                parent_id,
                now,
                now,
                deleted_value,
                self.client_id,
                1,
            ),
        )
        created_row = self._lookup_note_folder_row_locked(conn, stored_path)
        if not created_row:
            raise CharactersRAGDBError(f"Failed to create note folder path '{normalized_path}'.")
        return int(created_row["id"])

    def _active_note_folder_deleted_value(self) -> bool | int:
        return False if self.backend_type == BackendType.POSTGRESQL else 0

    def create_note_folder_path(self, folder_path: str) -> dict[str, Any]:
        """Create or reuse a note folder path and return the active folder row."""
        owner_clause, owner_params = self._selected_owner_filter(self.client_id)
        try:
            with self.transaction() as conn:
                folder_id = self.ensure_note_folder_path_locked(conn, folder_path)
                folder_row = self.coerce_mapping_row(
                    conn.execute(
                        f"""
                        SELECT id, sync_id, name, path, parent_id
                          FROM note_folders
                         WHERE id = ? AND deleted = ?{owner_clause}
                        """,  # nosec B608 - fixed owner SQL fragments; values stay bound.
                        (folder_id, self._active_note_folder_deleted_value()) + owner_params,
                    ).fetchone()
                )
                if folder_row is None:
                    raise CharactersRAGDBError(f"Failed to reload note folder '{folder_path}'.")
                return folder_row
        except CharactersRAGDBError:
            raise
        except (sqlite3.Error, BackendDatabaseError) as exc:
            raise CharactersRAGDBError(f"Failed creating note folder path: {exc}") from exc

    def get_note_folder_by_path(self, folder_path: str) -> dict[str, Any] | None:
        """Return an active note folder row by case-insensitive normalized path."""
        normalized_path = self._normalize_note_folder_path(folder_path)
        if not normalized_path:
            return None
        owner_clause, owner_params = self._selected_owner_filter(self.client_id)
        cursor = self.execute_query(
            f"""
            SELECT id, sync_id, name, path, parent_id
              FROM note_folders
             WHERE LOWER(path) = LOWER(?) AND deleted = ?{owner_clause}
            """,  # nosec B608 - fixed owner SQL fragments; values stay bound.
            (normalized_path, self._active_note_folder_deleted_value()) + owner_params,
            read_only=True,
        )
        row = cursor.fetchone()
        return dict(row) if row else None

    def list_note_folders(self, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
        """Return active note folders ordered by path for picker UIs."""
        if limit <= 0:
            return []
        path_order_expr = self._case_insensitive_order_expression("path")
        owner_clause, owner_params = self._selected_owner_filter(self.client_id)
        query = (
            "SELECT id, sync_id, name, path, parent_id "
            "FROM note_folders "
            f"WHERE deleted = ?{owner_clause} "
            f"ORDER BY {path_order_expr} "  # nosec B608
            "LIMIT ? OFFSET ?"
        )
        cursor = self.execute_query(
            query,
            (self._active_note_folder_deleted_value(),) + owner_params + (limit, max(0, offset)),
            read_only=True,
        )
        return [dict(row) for row in cursor.fetchall()]

    def sync_note_folders(self, note_id: str, folder_paths: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
        desired_paths = self.expand_note_folder_paths(list(folder_paths or []))
        folder_scope = ""
        folder_params: tuple[str, ...] = ()
        if self.backend_type == BackendType.POSTGRESQL:
            folder_scope = " AND EXISTS (SELECT 1 FROM note_folders owner_folder WHERE owner_folder.id = note_folder_memberships.folder_id AND owner_folder.client_id = ?)"
            folder_params = (self.client_id,)
        try:
            with self.transaction() as conn:
                self.ensure_note_exists_for_folder_sync(conn, note_id)
                desired_ids = {
                    self.ensure_note_folder_path_locked(conn, folder_path)
                    for folder_path in desired_paths
                }
                existing_rows = conn.execute(
                    f"SELECT folder_id FROM note_folder_memberships WHERE note_id = ?{folder_scope}",  # nosec B608
                    (note_id,) + folder_params,
                ).fetchall()
                existing_ids: set[int] = set()
                for row in existing_rows:
                    record = self.coerce_mapping_row(row) or {}
                    folder_id = record.get("folder_id")
                    if folder_id is None:
                        continue
                    existing_ids.add(int(folder_id))

                for folder_id in existing_ids - desired_ids:
                    conn.execute(
                        "DELETE FROM note_folder_memberships WHERE note_id = ? AND folder_id = ?",
                        (note_id, folder_id),
                    )

                now = self._get_current_utc_timestamp_iso()
                for folder_id in desired_ids - existing_ids:
                    conn.execute(
                        """
                        INSERT INTO note_folder_memberships(note_id, folder_id, created_at)
                        VALUES (?, ?, ?)
                        """,
                        (note_id, folder_id, now),
                    )
        except CharactersRAGDBError:
            raise
        except (sqlite3.Error, BackendDatabaseError) as exc:
            raise CharactersRAGDBError(f"Failed syncing manual note folders: {exc}") from exc
        return self.get_note_folders_for_note(note_id)

    def get_note_folders_for_note(self, note_id: str) -> list[dict[str, Any]]:
        order_clause = self._case_insensitive_order_clause("f.path")
        owner_clause, owner_params = self._selected_owner_filter(self.client_id, "f")
        if owner_params:
            owner_clause += " AND EXISTS (SELECT 1 FROM notes owner_note WHERE owner_note.id = ? AND owner_note.client_id = ?)"
            owner_params += (note_id, self.client_id)
        query = """
                SELECT f.id, f.sync_id, f.name, f.path, f.parent_id
                  FROM note_folders f
                  JOIN (
                        SELECT folder_id
                          FROM note_folder_memberships
                         WHERE note_id = ?
                        UNION
                        SELECT folder_id
                          FROM note_folder_source_memberships
                         WHERE note_id = ?
                  ) memberships
                    ON memberships.folder_id = f.id
                 WHERE f.deleted = 0
                   AND NOT EXISTS (
                         SELECT 1
                           FROM note_folder_sync_suppressions suppression
                          WHERE suppression.note_id = ?
                            AND suppression.folder_id = memberships.folder_id
                   )
                {owner_clause}
                {order_clause}
                """.format_map(locals())  # nosec B608
        cursor = self.execute_query(query, (note_id, note_id, note_id) + owner_params, read_only=True)
        return [dict(row) for row in cursor.fetchall()]

    def get_note_folders_for_notes(self, note_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        if not note_ids:
            return {}
        out: dict[str, list[dict[str, Any]]] = {note_id: [] for note_id in note_ids}
        max_vars = 450
        path_order_expr = self._case_insensitive_order_expression("f.path")
        owner_clause, owner_params = self._selected_owner_filter(self.client_id, "f")
        if owner_params:
            owner_clause += " AND EXISTS (SELECT 1 FROM notes owner_note WHERE owner_note.id = memberships.note_id AND owner_note.client_id = ?)"
            owner_params += (self.client_id,)
        for start in range(0, len(note_ids), max_vars):
            batch = note_ids[start:start + max_vars]
            placeholders = ",".join(["?"] * len(batch))
            query = """
                    SELECT memberships.note_id AS note_id, f.id, f.sync_id, f.name, f.path, f.parent_id
                      FROM note_folders f
                      JOIN (
                            SELECT note_id, folder_id
                              FROM note_folder_memberships
                             WHERE note_id IN ({placeholders})
                            UNION
                            SELECT note_id, folder_id
                              FROM note_folder_source_memberships
                             WHERE note_id IN ({placeholders})
                      ) memberships
                        ON memberships.folder_id = f.id
                     WHERE f.deleted = 0
                       AND NOT EXISTS (
                             SELECT 1
                               FROM note_folder_sync_suppressions suppression
                              WHERE suppression.note_id = memberships.note_id
                                AND suppression.folder_id = memberships.folder_id
                       )
                     {owner_clause}
                     ORDER BY memberships.note_id, {path_order_expr}
                    """.format_map(locals())  # nosec B608
            cursor = self.execute_query(query, tuple(batch + batch) + owner_params, read_only=True)
            for row in cursor.fetchall():
                record = dict(row)
                current_note_id = str(record.pop("note_id"))
                out.setdefault(current_note_id, []).append(record)
        return out

    # get_notes_for_keyword is delegated to KeywordStore at module bottom.

    def get_next_review_card(
        self,
        deck_id: int | None = None,
        workspace_id: str | None = None,
        include_workspace_items: bool = False,
    ) -> tuple[dict[str, Any] | None, str]:
        """Return the next reviewable card using backend queue priority."""
        deleted_value = False if self.backend_type == BackendType.POSTGRESQL else 0
        now_iso = self._get_current_utc_timestamp_iso()
        visibility_clause, visibility_params, needs_deck_join = self.flashcard_store._flashcard_visibility_filter(
            deck_id=deck_id,
            workspace_id=workspace_id,
            include_workspace_items=include_workspace_items,
        )
        deck_owner_join = " AND d.client_id = f.client_id" if self.backend_type == BackendType.POSTGRESQL else ""
        visibility_join = f" LEFT JOIN decks d ON d.id = f.deck_id{deck_owner_join}" if needs_deck_join else ""
        visibility_suffix = f" AND {visibility_clause}" if visibility_clause else ""
        owner_filter, owner_params = self.flashcard_store._flashcard_owner_filter("f")
        visibility_suffix += owner_filter
        visibility_params = (*visibility_params, *owner_params)
        if deck_id is None:
            selections: tuple[tuple[str, str, tuple[Any, ...]], ...] = (
                (
                    "learning_due",
                    (
                        f"SELECT uuid FROM flashcards f{visibility_join} "  # nosec B608
                        "WHERE f.deleted = ? AND f.queue_state IN ('learning', 'relearning') "
                        f"AND f.due_at IS NOT NULL AND f.due_at <= ?{visibility_suffix} "
                        "ORDER BY f.due_at ASC, f.created_at ASC LIMIT 1"
                    ),
                    (deleted_value, now_iso, *visibility_params),
                ),
                (
                    "review_due",
                    (
                        f"SELECT uuid FROM flashcards f{visibility_join} "  # nosec B608
                        "WHERE f.deleted = ? AND f.queue_state = 'review' "
                        f"AND f.due_at IS NOT NULL AND f.due_at <= ?{visibility_suffix} "
                        "ORDER BY f.due_at ASC, f.created_at ASC LIMIT 1"
                    ),
                    (deleted_value, now_iso, *visibility_params),
                ),
                (
                    "new",
                    (
                        f"SELECT uuid FROM flashcards f{visibility_join} "  # nosec B608
                        f"WHERE f.deleted = ? AND f.queue_state = 'new' AND (f.due_at IS NULL OR f.due_at <= ?){visibility_suffix} "
                        "ORDER BY f.created_at ASC, f.id ASC LIMIT 1"
                    ),
                    (deleted_value, now_iso, *visibility_params),
                ),
            )
        else:
            selections = (
                (
                    "learning_due",
                    (
                        "SELECT uuid FROM flashcards f "
                        "WHERE f.deleted = ? AND f.queue_state IN ('learning', 'relearning') "
                        f"AND f.due_at IS NOT NULL AND f.due_at <= ? AND f.deck_id = ?{owner_filter} "
                        "ORDER BY f.due_at ASC, f.created_at ASC LIMIT 1"  # nosec B608 -- Fixed owner clause; all data values are bound.
                    ),
                    (deleted_value, now_iso, deck_id, *owner_params),
                ),
                (
                    "review_due",
                    (
                        "SELECT uuid FROM flashcards f "
                        "WHERE f.deleted = ? AND f.queue_state = 'review' "
                        f"AND f.due_at IS NOT NULL AND f.due_at <= ? AND f.deck_id = ?{owner_filter} "
                        "ORDER BY f.due_at ASC, f.created_at ASC LIMIT 1"  # nosec B608 -- Fixed owner clause; all data values are bound.
                    ),
                    (deleted_value, now_iso, deck_id, *owner_params),
                ),
                (
                    "new",
                    (
                        "SELECT uuid FROM flashcards f "
                        f"WHERE f.deleted = ? AND f.queue_state = 'new' AND (f.due_at IS NULL OR f.due_at <= ?) AND f.deck_id = ?{owner_filter} "
                        "ORDER BY f.created_at ASC, f.id ASC LIMIT 1"  # nosec B608 -- Fixed owner clause; all data values are bound.
                    ),
                    (deleted_value, now_iso, deck_id, *owner_params),
                ),
            )
        try:
            for reason, query, params in selections:
                cursor = self.execute_query(query, tuple(params), read_only=True)
                row = cursor.fetchone()
                if not row:
                    continue
                card = self.flashcard_store.get_flashcard(str(row["uuid"]))
                if card:
                    return card, reason
            return None, "none"
        except CharactersRAGDBError:  # noqa: TRY203
            raise

    # ==========================
    # Quizzes (V12)
    # ==========================
    def _normalize_multi_select_indices(self, answer: Any) -> list[int]:
        """Normalize multi-select answers into sorted unique option indices."""
        values: list[Any]
        if isinstance(answer, list | tuple | set):
            values = list(answer)
        elif isinstance(answer, str):
            raw = answer.strip()
            if not raw:
                return []
            parsed: Any = None
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(raw)
            if isinstance(parsed, list):
                values = list(parsed)
            else:
                values = [part.strip() for part in raw.split(",")]
        else:
            values = [answer]

        indices: list[int] = []
        for value in values:
            try:
                index = int(value)
            except (TypeError, ValueError):
                continue
            if index < 0:
                continue
            indices.append(index)

        return sorted(set(indices))

    def _normalize_matching_map(self, answer: Any) -> dict[str, str]:
        """Normalize matching answers into a clean left->right map."""
        pairs: list[tuple[str, str]] = []

        if isinstance(answer, dict):
            pairs = [(str(left), str(right)) for left, right in answer.items()]
        elif isinstance(answer, list | tuple | set):
            for item in answer:
                if isinstance(item, dict):
                    left = item.get("left")
                    right = item.get("right")
                    if left is not None and right is not None:
                        pairs.append((str(left), str(right)))
                    continue
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    pairs.append((str(item[0]), str(item[1])))
                    continue
                if isinstance(item, str):
                    token = item.strip()
                    delimiter = "=>" if "=>" in token else ("::" if "::" in token else None)
                    if not delimiter:
                        continue
                    left, right = token.split(delimiter, 1)
                    pairs.append((left, right))
        elif isinstance(answer, str):
            raw = answer.strip()
            if not raw:
                return {}
            parsed: Any = None
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(raw)
            if parsed is not None and parsed is not answer:
                return self._normalize_matching_map(parsed)
            for token in re.split(r"(?:\r?\n)|(?:\|\|)", raw):
                trimmed = token.strip()
                if not trimmed:
                    continue
                delimiter = "=>" if "=>" in trimmed else ("::" if "::" in trimmed else None)
                if not delimiter:
                    continue
                left, right = trimmed.split(delimiter, 1)
                pairs.append((left, right))

        normalized: dict[str, str] = {}
        for left, right in pairs:
            left_text = str(left).strip()
            right_text = str(right).strip()
            if not left_text or not right_text:
                continue
            normalized[left_text] = right_text
        return normalized

    def _normalize_matching_compare_map(self, answer: Any) -> dict[str, str]:
        """Normalize matching maps for case-insensitive comparison."""
        normalized = self._normalize_matching_map(answer)
        return {
            self._normalize_fill_blank_text(left): self._normalize_fill_blank_text(right)
            for left, right in normalized.items()
            if self._normalize_fill_blank_text(left) and self._normalize_fill_blank_text(right)
        }

    def _normalize_quiz_correct_answer(self, question_type: str, correct_answer: Any) -> str:
        """Normalize correct_answer into a consistent stored string."""
        if question_type == "multiple_choice":
            try:
                return str(int(correct_answer))
            except (TypeError, ValueError):
                return "0"
        if question_type == "multi_select":
            normalized_indices = self._normalize_multi_select_indices(correct_answer)
            return json.dumps(normalized_indices, ensure_ascii=True)
        if question_type == "matching":
            normalized_matching = self._normalize_matching_map(correct_answer)
            return json.dumps(normalized_matching, ensure_ascii=True, sort_keys=True)
        if question_type == "true_false":
            val = str(correct_answer).strip().lower()
            return "true" if val in {"true", "1", "yes", "y"} else "false"
        return str(correct_answer or "").strip()

    def _deserialize_quiz_question(self, row: Any) -> dict[str, Any] | None:
        item = self._deserialize_row_fields(row, ["options", "tags_json", "source_citations_json"])
        if not item:
            return None
        tags = item.pop("tags_json", None)
        if tags is not None:
            item["tags"] = tags
        source_citations = item.pop("source_citations_json", None)
        if isinstance(source_citations, list):
            item["source_citations"] = source_citations
        elif isinstance(source_citations, dict):
            item["source_citations"] = [source_citations]
        else:
            item["source_citations"] = None
        hint_value = item.get("hint")
        if isinstance(hint_value, str):
            item["hint"] = hint_value.strip() or None
        elif hint_value is None:
            item["hint"] = None
        else:
            item["hint"] = str(hint_value).strip() or None
        try:
            item["hint_penalty_points"] = max(0, int(item.get("hint_penalty_points") or 0))
        except (TypeError, ValueError):
            item["hint_penalty_points"] = 0
        if item.get("question_type") == "multiple_choice" and item.get("correct_answer") is not None:
            with contextlib.suppress(TypeError, ValueError):
                item["correct_answer"] = int(item["correct_answer"])
        if item.get("question_type") == "multi_select" and item.get("correct_answer") is not None:
            item["correct_answer"] = self._normalize_multi_select_indices(item["correct_answer"])
        if item.get("question_type") == "matching" and item.get("correct_answer") is not None:
            item["correct_answer"] = self._normalize_matching_map(item["correct_answer"])
        for field in ("created_at", "last_modified"):
            item[field] = self._osce_timestamp(item.get(field))
        return item

    def _deserialize_quiz_row(self, row: Any) -> dict[str, Any] | None:
        item = self._deserialize_row_fields(row, ["source_bundle_json"])
        if not item:
            return None
        source_bundle = item.get("source_bundle_json")
        if isinstance(source_bundle, list):
            item["source_bundle_json"] = source_bundle
        elif isinstance(source_bundle, dict):
            item["source_bundle_json"] = [source_bundle]
        else:
            item["source_bundle_json"] = None
        activity_type = self._normalize_quiz_activity(item.get("activity_type"))
        item["activity_type"] = activity_type
        item["generation_profile"] = item.get("generation_profile") or None
        item["total_questions"] = max(0, int(item.get("total_questions") or 0))
        item["total_stations"] = max(0, int(item.get("total_stations") or 0))
        if activity_type == "osce":
            item["total_questions"] = 0
        else:
            item["total_stations"] = 0
        for field in ("created_at", "last_modified"):
            item[field] = self._osce_timestamp(item.get(field))
        return item

    @staticmethod
    def _normalize_quiz_activity(activity_type: Any) -> str:
        value = getattr(activity_type, "value", activity_type)
        normalized = str(value or "questions").strip().lower()
        if normalized not in {"questions", "osce"}:
            raise InputError("activity_type must be 'questions' or 'osce'")
        return normalized

    @staticmethod
    def _normalize_quiz_generation_profile(generation_profile: Any) -> str | None:
        if generation_profile is None:
            return None
        value = getattr(generation_profile, "value", generation_profile)
        normalized = str(value).strip()
        return normalized or None

    @staticmethod
    def _quiz_not_found(quiz_id: int) -> ConflictError:
        return ConflictError("Quiz not found", entity="quizzes", identifier=quiz_id)

    def _get_quiz_row_for_mutation(self, conn: Any, quiz_id: int) -> Any:
        """Read an active quiz, locking it on PostgreSQL for content mutations."""
        deleted_clause = "deleted = FALSE" if self.backend_type == BackendType.POSTGRESQL else "deleted = 0"
        lock_clause = " FOR UPDATE" if self.backend_type == BackendType.POSTGRESQL else ""
        owner_clause = " AND client_id = ?" if self.backend_type == BackendType.POSTGRESQL else ""
        params = (quiz_id, self.client_id) if owner_clause else (quiz_id,)
        return conn.execute(
            "SELECT id, version, activity_type, total_questions, total_stations, "
            "time_limit_seconds, passing_score FROM quizzes "
            f"WHERE id = ? AND {deleted_clause}{owner_clause}{lock_clause}",  # nosec B608
            params,
        ).fetchone()

    def _require_quiz_activity(self, quiz_id: int, activity_type: str) -> dict[str, Any]:
        quiz = self.get_quiz(quiz_id)
        if quiz is None or quiz["activity_type"] != activity_type:
            raise self._quiz_not_found(quiz_id)
        return quiz

    def _reject_question_for_osce_quiz(
        self,
        question_id: int,
        quiz_id: int | None = None,
    ) -> None:
        owner_clause = " AND q.client_id = ?" if self.backend_type == BackendType.POSTGRESQL else ""
        parent_clause = " AND qq.quiz_id = ?" if quiz_id is not None else ""
        params: list[Any] = [question_id]
        if quiz_id is not None:
            params.append(quiz_id)
        if owner_clause:
            params.append(self.client_id)
        row = self.execute_query(
            "SELECT q.id AS quiz_id, q.activity_type "
            "FROM quiz_questions AS qq JOIN quizzes AS q ON q.id = qq.quiz_id "
            f"WHERE qq.id = ?{parent_clause}{owner_clause}",  # nosec B608
            tuple(params),
        ).fetchone()
        if row and str(row["activity_type"]) != "questions":
            raise self._quiz_not_found(int(row["quiz_id"]))

    def _get_question_row_for_mutation(
        self,
        conn: Any,
        question_id: int,
        quiz_id: int | None = None,
        *,
        include_deleted: bool = False,
    ) -> Any:
        owner_clause = " AND q.client_id = ?" if self.backend_type == BackendType.POSTGRESQL else ""
        parent_clause = " AND qq.quiz_id = ?" if quiz_id is not None else ""
        deleted_clause = "1=1" if include_deleted else (
            "qq.deleted = FALSE" if self.backend_type == BackendType.POSTGRESQL else "qq.deleted = 0"
        )
        lock_clause = " FOR UPDATE" if self.backend_type == BackendType.POSTGRESQL else ""
        params: list[Any] = [question_id]
        if quiz_id is not None:
            params.append(quiz_id)
        if owner_clause:
            params.append(self.client_id)
        return conn.execute(
            "SELECT qq.id, qq.quiz_id, qq.version, qq.deleted, qq.question_type, q.activity_type "
            "FROM quiz_questions AS qq JOIN quizzes AS q ON q.id = qq.quiz_id "
            f"WHERE qq.id = ? AND {deleted_clause}{parent_clause}{owner_clause}{lock_clause}",  # nosec B608
            tuple(params),
        ).fetchone()

    def _deserialize_quiz_remediation_conversion_row(self, row: Any) -> dict[str, Any] | None:
        item = self._deserialize_row_fields(row, ["flashcard_uuids_json"])
        if not item:
            return None
        flashcard_uuids = item.get("flashcard_uuids_json")
        if isinstance(flashcard_uuids, list):
            item["flashcard_uuids_json"] = flashcard_uuids
        else:
            item["flashcard_uuids_json"] = []
        item["superseded_count"] = int(item.get("superseded_count") or 0)
        for field in ("created_at", "last_modified"):
            item[field] = self._osce_timestamp(item.get(field))
        return item

    def _public_quiz_question(self, question: dict[str, Any]) -> dict[str, Any]:
        payload = dict(question)
        payload.pop("correct_answer", None)
        payload.pop("explanation", None)
        return payload

    def _recount_quiz_questions(self, conn: Any, quiz_id: int, *, version_increment: int = 1) -> int:
        deleted_clause = "deleted = FALSE" if self.backend_type == BackendType.POSTGRESQL else "deleted = 0"
        if self.backend_type == BackendType.POSTGRESQL:
            row = conn.execute(
                "SELECT COUNT(*) AS count FROM quiz_questions AS qq "
                "JOIN quizzes AS q ON q.id = qq.quiz_id "
                "WHERE qq.quiz_id = ? AND qq.deleted = FALSE AND q.client_id = ?",
                (quiz_id, self.client_id),
            ).fetchone()
            total = int(row["count"]) if row else 0
            conn.execute(
                "UPDATE quizzes SET total_questions = ?, total_stations = 0, last_modified = ?, "
                "version = version + ? WHERE id = ? AND client_id = ?",
                (total, self._get_current_utc_timestamp_iso(), version_increment, quiz_id, self.client_id),
            )
            return total
        row = conn.execute(
            f"SELECT COUNT(*) AS count FROM quiz_questions WHERE quiz_id = ? AND {deleted_clause}",  # nosec B608
            (quiz_id,),
        ).fetchone()
        total = int(row["count"]) if row else 0
        now = self._get_current_utc_timestamp_iso()
        conn.execute(
            "UPDATE quizzes SET total_questions = ?, total_stations = 0, last_modified = ?, "
            "version = version + ?, client_id = ? WHERE id = ?",
            (total, now, version_increment, self.client_id, quiz_id),
        )
        return total

    @staticmethod
    def _normalize_osce_station_content(content: Any) -> dict[str, Any]:
        if hasattr(content, "model_dump"):
            payload: dict[str, Any] = content.model_dump(mode="json")
        elif isinstance(content, Mapping):
            payload = dict(content)
        else:
            raise InputError("OSCE station content must be a validated mapping")
        if payload.get("schema_version") != "osce.station.v1":
            raise InputError("Unsupported OSCE station schema_version")
        return payload

    @staticmethod
    def _normalize_osce_station_origin(origin: Any) -> str:
        value = getattr(origin, "value", origin)
        normalized = str(value or "").strip().lower()
        if normalized not in {"generated", "manual"}:
            raise InputError("OSCE station origin must be 'generated' or 'manual'")
        return normalized

    @staticmethod
    def _normalize_osce_verification_state(state: Any, *, origin: str) -> str:
        value = getattr(state, "value", state)
        normalized = str(
            value or ("manually_authored" if origin == "manual" else "source_verified")
        ).strip().lower()
        allowed = {"source_verified", "modified_after_verification", "manually_authored"}
        if normalized not in allowed:
            raise InputError("Invalid OSCE station verification_state")
        return normalized

    @staticmethod
    def _osce_json_string(value: Any) -> str | None:
        if value is None:
            return None
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        if isinstance(value, str):
            try:
                json.loads(value)
            except json.JSONDecodeError as exc:
                raise InputError("OSCE structured metadata must contain valid JSON") from exc
            return value
        return json.dumps(value, ensure_ascii=True, default=str)

    @staticmethod
    def _osce_timestamp(value: Any) -> Any:
        if isinstance(value, datetime):
            return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        return value

    def _deserialize_osce_station_row(self, row: Any) -> dict[str, Any] | None:
        item = self._deserialize_row_fields(
            row,
            ["content_json", "provenance_json", "source_bundle_json"],
        )
        if not item:
            return None
        item["content"] = item.pop("content_json")
        item["provenance"] = item.pop("provenance_json", None)
        source_bundle = item.pop("source_bundle_json", None)
        item["source_bundle"] = source_bundle if isinstance(source_bundle, list) else []
        item["deleted"] = bool(item.get("deleted"))
        for field in ("verification_timestamp", "created_at", "updated_at"):
            item[field] = self._osce_timestamp(item.get(field))
        return item

    @staticmethod
    def _osce_station_columns(table_alias: str | None = None) -> str:
        prefix = f"{table_alias}." if table_alias else ""
        columns = (
            "id",
            "quiz_id",
            "schema_version",
            "content_json",
            "order_index",
            "version",
            "origin",
            "provenance_json",
            "source_bundle_json",
            "verification_state",
            "verification_timestamp",
            "verification_summary",
            "deleted",
            "created_at",
            "updated_at",
        )
        return ", ".join(f"{prefix}{column}" for column in columns)

    def _get_osce_station_row(
        self,
        conn: Any,
        quiz_id: int,
        station_id: int,
        *,
        include_deleted: bool = False,
        lock: bool = False,
    ) -> Any:
        deleted_clause = "" if include_deleted else (
            "AND deleted = FALSE" if self.backend_type == BackendType.POSTGRESQL else "AND deleted = 0"
        )
        lock_clause = " FOR UPDATE" if lock and self.backend_type == BackendType.POSTGRESQL else ""
        if self.backend_type == BackendType.POSTGRESQL:
            station_deleted_clause = "" if include_deleted else "AND s.deleted = FALSE"
            return conn.execute(
                f"SELECT {self._osce_station_columns('s')} "  # nosec B608
                "FROM osce_stations AS s JOIN quizzes AS q ON q.id = s.quiz_id "
                f"WHERE s.id = ? AND s.quiz_id = ? {station_deleted_clause} "  # nosec B608
                f"AND q.client_id = ?{lock_clause}",  # nosec B608
                (station_id, quiz_id, self.client_id),
            ).fetchone()
        return conn.execute(
            f"SELECT {self._osce_station_columns()} FROM osce_stations "  # nosec B608
            f"WHERE id = ? AND quiz_id = ? {deleted_clause}{lock_clause}",  # nosec B608
            (station_id, quiz_id),
        ).fetchone()

    def _insert_osce_station_row(
        self,
        conn: Any,
        quiz_id: int,
        station_data: Mapping[str, Any],
        *,
        now: str,
    ) -> int:
        content = self._normalize_osce_station_content(station_data["content"])
        origin = self._normalize_osce_station_origin(station_data.get("origin"))
        verification_state = self._normalize_osce_verification_state(
            station_data.get("verification_state"),
            origin=origin,
        )
        order_index = int(station_data.get("order_index", 0))
        if order_index < 0:
            raise InputError("OSCE station order_index must be non-negative")
        verification_summary = station_data.get("verification_summary")
        if verification_summary is not None and len(str(verification_summary)) > 2000:
            raise InputError("OSCE verification_summary exceeds 2000 characters")
        insert_sql = (
            "INSERT INTO osce_stations(quiz_id, schema_version, content_json, order_index, version, "
            "origin, provenance_json, source_bundle_json, verification_state, verification_timestamp, "
            "verification_summary, deleted, created_at, updated_at) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            quiz_id,
            content["schema_version"],
            self._osce_json_string(content),
            order_index,
            1,
            origin,
            self._osce_json_string(station_data.get("provenance")),
            self._osce_json_string(
                station_data.get("source_bundle", station_data.get("source_bundle_json"))
            ),
            verification_state,
            station_data.get("verification_timestamp"),
            verification_summary,
            False,
            now,
            now,
        )
        if self.backend_type == BackendType.POSTGRESQL:
            row = conn.execute(insert_sql + " RETURNING id", params).fetchone()
            station_id = int(row["id"]) if row else None
        else:
            station_id = int(conn.execute(insert_sql, params).lastrowid)
        if station_id is None:
            raise CharactersRAGDBError("Failed to determine OSCE station ID after insert")  # noqa: TRY003
        return station_id

    def _recount_quiz_stations(self, conn: Any, quiz_id: int) -> int:
        deleted_clause = "deleted = FALSE" if self.backend_type == BackendType.POSTGRESQL else "deleted = 0"
        if self.backend_type == BackendType.POSTGRESQL:
            row = conn.execute(
                "SELECT COUNT(*) AS count FROM osce_stations AS s "
                "JOIN quizzes AS q ON q.id = s.quiz_id "
                "WHERE s.quiz_id = ? AND s.deleted = FALSE AND q.client_id = ?",
                (quiz_id, self.client_id),
            ).fetchone()
            total = int(row["count"]) if row else 0
            conn.execute(
                "UPDATE quizzes SET total_questions = 0, total_stations = ?, last_modified = ?, "
                "version = version + 1 WHERE id = ? AND client_id = ?",
                (total, self._get_current_utc_timestamp_iso(), quiz_id, self.client_id),
            )
            return total
        row = conn.execute(
            f"SELECT COUNT(*) AS count FROM osce_stations WHERE quiz_id = ? AND {deleted_clause}",  # nosec B608
            (quiz_id,),
        ).fetchone()
        total = int(row["count"]) if row else 0
        conn.execute(
            "UPDATE quizzes SET total_questions = 0, total_stations = ?, last_modified = ?, "
            "version = version + 1, client_id = ? WHERE id = ?",
            (total, self._get_current_utc_timestamp_iso(), self.client_id, quiz_id),
        )
        return total

    def _osce_station_owner_update_clause(self) -> tuple[str, tuple[Any, ...]]:
        if self.backend_type != BackendType.POSTGRESQL:
            return "", ()
        return (
            " AND EXISTS (SELECT 1 FROM quizzes AS q "
            "WHERE q.id = osce_stations.quiz_id AND q.client_id = ?)",
            (self.client_id,),
        )

    def create_osce_station(
        self,
        quiz_id: int,
        content: Any,
        *,
        order_index: int = 0,
        origin: Any,
        provenance: Any = None,
        source_bundle: Any = None,
        verification_state: Any = None,
        verification_timestamp: str | None = None,
        verification_summary: str | None = None,
    ) -> dict[str, Any]:
        """Create one station and update the owning quiz count atomically."""
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                quiz_row = self._get_quiz_row_for_mutation(conn, quiz_id)
                if not quiz_row or str(quiz_row["activity_type"]) != "osce":
                    raise self._quiz_not_found(quiz_id)
                station_id = self._insert_osce_station_row(
                    conn,
                    quiz_id,
                    {
                        "content": content,
                        "order_index": order_index,
                        "origin": origin,
                        "provenance": provenance,
                        "source_bundle": source_bundle,
                        "verification_state": verification_state,
                        "verification_timestamp": verification_timestamp,
                        "verification_summary": verification_summary,
                    },
                    now=now,
                )
                self._recount_quiz_stations(conn, quiz_id)
                row = self._get_osce_station_row(conn, quiz_id, station_id)
                station = self._deserialize_osce_station_row(row)
                if station is None:
                    raise CharactersRAGDBError("Failed to read created OSCE station")  # noqa: TRY003
                return station
        except sqlite3.Error as exc:
            raise CharactersRAGDBError(f"Failed to create OSCE station: {exc}") from exc  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to create OSCE station: {exc}") from exc  # noqa: TRY003

    def get_osce_station(
        self,
        quiz_id: int,
        station_id: int,
        *,
        include_deleted: bool = False,
    ) -> dict[str, Any] | None:
        """Return one station only when it belongs to the supplied OSCE quiz."""
        self._require_quiz_activity(quiz_id, "osce")
        row = self._get_osce_station_row(
            self.get_connection(),
            quiz_id,
            station_id,
            include_deleted=include_deleted,
        )
        return self._deserialize_osce_station_row(row)

    def list_osce_stations(
        self,
        quiz_id: int,
        *,
        limit: int = 50,
        offset: int = 0,
        include_deleted: bool = False,
    ) -> dict[str, Any]:
        """List stations in deterministic authoring order."""
        self._require_quiz_activity(quiz_id, "osce")
        if limit < 1 or offset < 0:
            raise InputError("OSCE station pagination values are invalid")
        deleted_clause = "" if include_deleted else (
            "AND deleted = FALSE" if self.backend_type == BackendType.POSTGRESQL else "AND deleted = 0"
        )
        if self.backend_type == BackendType.POSTGRESQL:
            station_deleted_clause = "" if include_deleted else "AND s.deleted = FALSE"
            query = (
                f"SELECT {self._osce_station_columns('s')} "  # nosec B608
                "FROM osce_stations AS s JOIN quizzes AS q ON q.id = s.quiz_id "
                f"WHERE s.quiz_id = ? {station_deleted_clause} AND q.client_id = ? "  # nosec B608
                "ORDER BY s.order_index ASC, s.id ASC LIMIT ? OFFSET ?"
            )
            count_query = (
                "SELECT COUNT(*) AS count FROM osce_stations AS s "
                "JOIN quizzes AS q ON q.id = s.quiz_id "
                f"WHERE s.quiz_id = ? {station_deleted_clause} AND q.client_id = ?"  # nosec B608
            )
            params = (quiz_id, self.client_id)
            rows = self.execute_query(query, (*params, limit, offset)).fetchall()
            items = [self._deserialize_osce_station_row(row) for row in rows]
            count_row = self.execute_query(count_query, params).fetchone()
            return {
                "items": [item for item in items if item is not None],
                "count": int(count_row["count"]) if count_row else 0,
            }
        query = (
            f"SELECT {self._osce_station_columns()} FROM osce_stations "  # nosec B608
            f"WHERE quiz_id = ? {deleted_clause} ORDER BY order_index ASC, id ASC LIMIT ? OFFSET ?"  # nosec B608
        )
        count_query = f"SELECT COUNT(*) AS count FROM osce_stations WHERE quiz_id = ? {deleted_clause}"  # nosec B608
        rows = self.execute_query(query, (quiz_id, limit, offset)).fetchall()
        items = [self._deserialize_osce_station_row(row) for row in rows]
        count_row = self.execute_query(count_query, (quiz_id,)).fetchone()
        return {
            "items": [item for item in items if item is not None],
            "count": int(count_row["count"]) if count_row else 0,
        }

    def update_osce_station(
        self,
        quiz_id: int,
        station_id: int,
        content: Any,
        *,
        expected_version: int,
        order_index: int | None = None,
        verification_state: Any = None,
        verification_timestamp: str | None = None,
        verification_summary: str | None = None,
    ) -> dict[str, Any] | None:
        """Replace validated station content using optimistic locking."""
        content_payload = self._normalize_osce_station_content(content)
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                quiz_row = self._get_quiz_row_for_mutation(conn, quiz_id)
                if not quiz_row or str(quiz_row["activity_type"]) != "osce":
                    raise self._quiz_not_found(quiz_id)
                row = self._get_osce_station_row(conn, quiz_id, station_id, lock=True)
                if not row:
                    return None
                current = self._deserialize_osce_station_row(row)
                if current is None:
                    return None
                if int(current["version"]) != expected_version:
                    raise ConflictError(
                        "Version mismatch updating OSCE station",
                        entity="osce_stations",
                        identifier=station_id,
                    )
                next_order = int(current["order_index"] if order_index is None else order_index)
                if next_order < 0:
                    raise InputError("OSCE station order_index must be non-negative")
                next_state = self._normalize_osce_verification_state(
                    verification_state or current["verification_state"],
                    origin=current["origin"],
                )
                next_timestamp = (
                    current["verification_timestamp"]
                    if verification_timestamp is None
                    else verification_timestamp
                )
                next_summary = (
                    current["verification_summary"]
                    if verification_summary is None
                    else verification_summary
                )
                if next_summary is not None and len(str(next_summary)) > 2000:
                    raise InputError("OSCE verification_summary exceeds 2000 characters")
                deleted_clause = (
                    "deleted = FALSE"
                    if self.backend_type == BackendType.POSTGRESQL
                    else "deleted = 0"
                )
                owner_clause, owner_params = self._osce_station_owner_update_clause()
                conn.execute(
                    "UPDATE osce_stations SET schema_version = ?, content_json = ?, order_index = ?, "
                    "verification_state = ?, verification_timestamp = ?, verification_summary = ?, "
                    "version = version + 1, updated_at = ? WHERE id = ? AND quiz_id = ? "
                    f"AND {deleted_clause}{owner_clause}",  # nosec B608
                    (
                        content_payload["schema_version"],
                        self._osce_json_string(content_payload),
                        next_order,
                        next_state,
                        next_timestamp,
                        next_summary,
                        now,
                        station_id,
                        quiz_id,
                        *owner_params,
                    ),
                )
                updated_row = self._get_osce_station_row(conn, quiz_id, station_id)
                return self._deserialize_osce_station_row(updated_row)
        except sqlite3.Error as exc:
            raise CharactersRAGDBError(f"Failed to update OSCE station: {exc}") from exc  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to update OSCE station: {exc}") from exc  # noqa: TRY003

    def delete_osce_station(
        self,
        quiz_id: int,
        station_id: int,
        *,
        expected_version: int | None = None,
    ) -> bool:
        """Soft-delete one station and update the owning quiz count atomically."""
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                quiz_row = self._get_quiz_row_for_mutation(conn, quiz_id)
                if not quiz_row or str(quiz_row["activity_type"]) != "osce":
                    raise self._quiz_not_found(quiz_id)
                row = self._get_osce_station_row(
                    conn,
                    quiz_id,
                    station_id,
                    include_deleted=True,
                    lock=True,
                )
                if not row:
                    return False
                if bool(row["deleted"]):
                    return True
                current_version = int(row["version"])
                if expected_version is not None and current_version != expected_version:
                    raise ConflictError(
                        "Version mismatch deleting OSCE station",
                        entity="osce_stations",
                        identifier=station_id,
                    )
                deleted_clause = "deleted = FALSE" if self.backend_type == BackendType.POSTGRESQL else "deleted = 0"
                owner_clause, owner_params = self._osce_station_owner_update_clause()
                result = conn.execute(
                    "UPDATE osce_stations SET deleted = ?, version = version + 1, updated_at = ? "
                    f"WHERE id = ? AND quiz_id = ? AND {deleted_clause}{owner_clause}",  # nosec B608
                    (
                        True,
                        now,
                        station_id,
                        quiz_id,
                        *owner_params,
                    ),
                )
                if result.rowcount:
                    self._recount_quiz_stations(conn, quiz_id)
                return result.rowcount > 0
        except sqlite3.Error as exc:
            raise CharactersRAGDBError(f"Failed to delete OSCE station: {exc}") from exc  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to delete OSCE station: {exc}") from exc  # noqa: TRY003

    @staticmethod
    def _normalize_osce_attempt_state(state: Any) -> str:
        value = getattr(state, "value", state)
        normalized = str(value or "").strip().lower()
        if normalized not in {"in_progress", "self_assessment", "completed"}:
            raise InputError("Invalid OSCE attempt state")
        return normalized

    @staticmethod
    def _normalize_osce_client_attempt_id(client_attempt_id: Any) -> str:
        try:
            return str(uuid.UUID(str(client_attempt_id)))
        except (AttributeError, TypeError, ValueError) as exc:
            raise InputError("client_attempt_id must be a UUID") from exc

    @staticmethod
    def _osce_attempt_snapshot(station: Mapping[str, Any]) -> dict[str, Any]:
        content = dict(station["content"])
        return {
            "title": content["title"],
            "content": content,
            "origin": station["origin"],
            "provenance": station.get("provenance"),
            "source_bundle": list(station.get("source_bundle") or []),
            "verification_state": station["verification_state"],
            "verification_timestamp": station.get("verification_timestamp"),
            "verification_summary": station.get("verification_summary"),
        }

    @staticmethod
    def _osce_attempt_columns(table_alias: str | None = None) -> str:
        prefix = f"{table_alias}." if table_alias else ""
        columns = (
            "id",
            "station_id",
            "quiz_id",
            "client_attempt_id",
            "station_snapshot_json",
            "state",
            "candidate_notes",
            "checklist_selections_json",
            "rubric_selections_json",
            "started_at",
            "self_assessment_started_at",
            "completed_at",
            "frozen_elapsed_seconds",
            "version",
            "last_modified_at",
        )
        return ", ".join(f"{prefix}{column}" for column in columns)

    def _deserialize_osce_attempt_row(self, row: Any) -> dict[str, Any] | None:
        item = self._deserialize_row_fields(
            row,
            [
                "station_snapshot_json",
                "checklist_selections_json",
                "rubric_selections_json",
            ],
        )
        if not item:
            return None
        item["station_snapshot"] = item.pop("station_snapshot_json")
        checklist = item.pop("checklist_selections_json", None)
        rubric = item.pop("rubric_selections_json", None)
        item["checklist_selections"] = checklist if isinstance(checklist, dict) else {}
        item["rubric_selections"] = rubric if isinstance(rubric, dict) else {}
        for field in (
            "started_at",
            "self_assessment_started_at",
            "completed_at",
            "last_modified_at",
        ):
            item[field] = self._osce_timestamp(item.get(field))
        item["elapsed_seconds"] = item.get("frozen_elapsed_seconds")
        return item

    def _get_osce_attempt_row(
        self,
        conn: Any,
        attempt_id: int,
        *,
        lock: bool = False,
    ) -> Any:
        lock_clause = " FOR UPDATE" if lock and self.backend_type == BackendType.POSTGRESQL else ""
        if self.backend_type == BackendType.POSTGRESQL:
            return conn.execute(
                f"SELECT {self._osce_attempt_columns('a')} "  # nosec B608
                "FROM osce_practice_attempts AS a "
                "JOIN quizzes AS q ON q.id = a.quiz_id "
                f"WHERE a.id = ? AND q.client_id = ?{lock_clause}",  # nosec B608
                (attempt_id, self.client_id),
            ).fetchone()
        return conn.execute(
            f"SELECT {self._osce_attempt_columns()} FROM osce_practice_attempts "  # nosec B608
            f"WHERE id = ?{lock_clause}",  # nosec B608
            (attempt_id,),
        ).fetchone()

    def _get_osce_attempt_by_retry_key(
        self,
        conn: Any,
        station_id: int,
        client_attempt_id: str,
    ) -> Any:
        if self.backend_type == BackendType.POSTGRESQL:
            return conn.execute(
                f"SELECT {self._osce_attempt_columns('a')} "  # nosec B608
                "FROM osce_practice_attempts AS a "
                "JOIN quizzes AS q ON q.id = a.quiz_id "
                "WHERE a.station_id = ? AND a.client_attempt_id = ? AND q.client_id = ?",
                (station_id, client_attempt_id, self.client_id),
            ).fetchone()
        return conn.execute(
            f"SELECT {self._osce_attempt_columns()} FROM osce_practice_attempts "  # nosec B608
            "WHERE station_id = ? AND client_attempt_id = ?",
            (station_id, client_attempt_id),
        ).fetchone()

    def _get_active_osce_station_for_attempt(self, conn: Any, station_id: int) -> Any:
        station_deleted = "s.deleted = FALSE" if self.backend_type == BackendType.POSTGRESQL else "s.deleted = 0"
        quiz_deleted = "q.deleted = FALSE" if self.backend_type == BackendType.POSTGRESQL else "q.deleted = 0"
        lock_clause = " FOR UPDATE" if self.backend_type == BackendType.POSTGRESQL else ""
        owner_clause = " AND q.client_id = ?" if self.backend_type == BackendType.POSTGRESQL else ""
        params = (station_id, self.client_id) if owner_clause else (station_id,)
        return conn.execute(
            "SELECT s.id, s.quiz_id, s.schema_version, s.content_json, s.order_index, s.version, "
            "s.origin, s.provenance_json, s.source_bundle_json, s.verification_state, "
            "s.verification_timestamp, s.verification_summary, s.deleted, s.created_at, s.updated_at "
            "FROM osce_stations AS s JOIN quizzes AS q ON q.id = s.quiz_id "
            f"WHERE s.id = ? AND {station_deleted} AND {quiz_deleted} "  # nosec B608
            f"AND q.activity_type = 'osce'{owner_clause}{lock_clause}",  # nosec B608
            params,
        ).fetchone()

    def _osce_attempt_owner_update_clause(self) -> tuple[str, tuple[Any, ...]]:
        if self.backend_type != BackendType.POSTGRESQL:
            return "", ()
        return (
            " AND EXISTS (SELECT 1 FROM quizzes AS q "
            "WHERE q.id = osce_practice_attempts.quiz_id AND q.client_id = ?)",
            (self.client_id,),
        )

    @staticmethod
    def _parse_osce_attempt_timestamp(value: Any) -> datetime:
        if isinstance(value, datetime):
            parsed = value
        else:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _validate_osce_attempt_selections(
        attempt: Mapping[str, Any],
        checklist_selections: Mapping[Any, Any],
        rubric_selections: Mapping[Any, Any],
        *,
        require_complete: bool,
    ) -> tuple[dict[str, str], dict[str, str]]:
        from tldw_Server_API.app.services.osce_practice import validate_assessment_selections

        snapshot = attempt["station_snapshot"]
        content = snapshot.get("content", snapshot)
        try:
            return validate_assessment_selections(
                content,
                checklist_selections,
                rubric_selections,
                require_complete=require_complete,
            )
        except ValueError as exc:
            raise InputError(str(exc)) from exc

    def start_osce_attempt(
        self,
        station_id: int,
        client_attempt_id: Any,
    ) -> dict[str, Any] | None:
        """Create one immutable attempt snapshot or return the matching retry."""
        normalized_client_id = self._normalize_osce_client_attempt_id(client_attempt_id)
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                existing_row = self._get_osce_attempt_by_retry_key(
                    conn, station_id, normalized_client_id
                )
                if existing_row:
                    return self._deserialize_osce_attempt_row(existing_row)

                station_row = self._get_active_osce_station_for_attempt(conn, station_id)
                station = self._deserialize_osce_station_row(station_row)
                if station is None:
                    return None
                snapshot_json = self._osce_json_string(self._osce_attempt_snapshot(station))
                conn.execute(
                    "INSERT INTO osce_practice_attempts("
                    "station_id, quiz_id, client_attempt_id, station_snapshot_json, state, "
                    "candidate_notes, checklist_selections_json, rubric_selections_json, "
                    "started_at, self_assessment_started_at, completed_at, "
                    "frozen_elapsed_seconds, version, last_modified_at) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(station_id, client_attempt_id) DO NOTHING",
                    (
                        station_id,
                        station["quiz_id"],
                        normalized_client_id,
                        snapshot_json,
                        "in_progress",
                        "",
                        "{}",
                        "{}",
                        now,
                        None,
                        None,
                        None,
                        1,
                        now,
                    ),
                )
                row = self._get_osce_attempt_by_retry_key(
                    conn, station_id, normalized_client_id
                )
                attempt = self._deserialize_osce_attempt_row(row)
                if attempt is None:
                    raise CharactersRAGDBError("Failed to read created OSCE attempt")  # noqa: TRY003
                return attempt
        except sqlite3.Error as exc:
            raise CharactersRAGDBError(f"Failed to start OSCE attempt: {exc}") from exc  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to start OSCE attempt: {exc}") from exc  # noqa: TRY003

    def get_osce_attempt(self, attempt_id: int) -> dict[str, Any] | None:
        """Load an attempt solely from its immutable snapshot."""
        row = self._get_osce_attempt_row(self.get_connection(), attempt_id)
        return self._deserialize_osce_attempt_row(row)

    def list_osce_attempts(
        self,
        *,
        quiz_id: int | None = None,
        station_id: int | None = None,
        states: Sequence[Any] | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List compact snapshot-based attempt summaries by recent activity."""
        if limit < 1 or offset < 0:
            raise InputError("OSCE attempt pagination values are invalid")
        normalized_states = [self._normalize_osce_attempt_state(state) for state in states or ()]
        if len(normalized_states) != len(set(normalized_states)):
            normalized_states = list(dict.fromkeys(normalized_states))

        clauses: list[str] = []
        params: list[Any] = []
        join_clause = ""
        if self.backend_type == BackendType.POSTGRESQL:
            join_clause = " JOIN quizzes AS q ON q.id = a.quiz_id"
            clauses.append("q.client_id = ?")
            params.append(self.client_id)
        if quiz_id is not None:
            clauses.append("a.quiz_id = ?")
            params.append(quiz_id)
        if station_id is not None:
            clauses.append("a.station_id = ?")
            params.append(station_id)
        if normalized_states:
            clauses.append(f"a.state IN ({', '.join('?' for _ in normalized_states)})")
            params.extend(normalized_states)
        where_clause = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.execute_query(
            f"SELECT {self._osce_attempt_columns('a')} FROM osce_practice_attempts AS a"  # nosec B608
            f"{join_clause}{where_clause} "  # nosec B608
            "ORDER BY a.last_modified_at DESC, a.id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
        count_row = self.execute_query(
            f"SELECT COUNT(*) AS count FROM osce_practice_attempts AS a"  # nosec B608
            f"{join_clause}{where_clause}",  # nosec B608
            tuple(params),
        ).fetchone()

        from tldw_Server_API.app.services.osce_practice import summarize_osce_attempt

        summaries = []
        for row in rows:
            attempt = self._deserialize_osce_attempt_row(row)
            if attempt is not None:
                summaries.append(summarize_osce_attempt(attempt).model_dump(mode="json"))
        return {
            "items": summaries,
            "count": int(count_row["count"]) if count_row else 0,
        }

    def patch_osce_attempt(
        self,
        attempt_id: int,
        *,
        expected_version: int,
        notes: str | None = None,
        checklist_selections: Mapping[Any, Any] | None = None,
        rubric_selections: Mapping[Any, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Update phase-appropriate fields under strict optimistic locking."""
        if notes is None and checklist_selections is None and rubric_selections is None:
            raise InputError("OSCE attempt patch contains no updates")
        if notes is not None and (not isinstance(notes, str) or len(notes) > 10000):
            raise InputError("OSCE candidate notes must be a string of at most 10000 characters")
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                row = self._get_osce_attempt_row(conn, attempt_id, lock=True)
                attempt = self._deserialize_osce_attempt_row(row)
                if attempt is None:
                    return None
                if attempt["state"] == "completed":
                    raise ConflictError(
                        "Completed OSCE attempts are immutable",
                        entity="osce_practice_attempts",
                        identifier=attempt_id,
                    )
                if int(attempt["version"]) != expected_version:
                    raise ConflictError(
                        "Version mismatch updating OSCE attempt",
                        entity="osce_practice_attempts",
                        identifier=attempt_id,
                    )
                if attempt["state"] == "in_progress" and (
                    checklist_selections is not None or rubric_selections is not None
                ):
                    raise InputError("Assessment selections require self-assessment state")

                next_checklist = (
                    attempt["checklist_selections"]
                    if checklist_selections is None
                    else checklist_selections
                )
                next_rubric = (
                    attempt["rubric_selections"]
                    if rubric_selections is None
                    else rubric_selections
                )
                normalized_checklist, normalized_rubric = self._validate_osce_attempt_selections(
                    attempt,
                    next_checklist,
                    next_rubric,
                    require_complete=False,
                )
                allowed_state = attempt["state"]
                owner_clause, owner_params = self._osce_attempt_owner_update_clause()
                result = conn.execute(
                    "UPDATE osce_practice_attempts SET candidate_notes = ?, "
                    "checklist_selections_json = ?, rubric_selections_json = ?, "
                    "version = version + 1, last_modified_at = ? "
                    f"WHERE id = ? AND version = ? AND state = ?{owner_clause}",  # nosec B608
                    (
                        attempt["candidate_notes"] if notes is None else notes,
                        json.dumps(normalized_checklist, ensure_ascii=True, sort_keys=True),
                        json.dumps(normalized_rubric, ensure_ascii=True, sort_keys=True),
                        now,
                        attempt_id,
                        expected_version,
                        allowed_state,
                        *owner_params,
                    ),
                )
                if result.rowcount != 1:
                    raise ConflictError(
                        "Version mismatch updating OSCE attempt",
                        entity="osce_practice_attempts",
                        identifier=attempt_id,
                    )
                return self._deserialize_osce_attempt_row(
                    self._get_osce_attempt_row(conn, attempt_id)
                )
        except sqlite3.Error as exc:
            raise CharactersRAGDBError(f"Failed to update OSCE attempt: {exc}") from exc  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to update OSCE attempt: {exc}") from exc  # noqa: TRY003

    def transition_osce_attempt(
        self,
        attempt_id: int,
        target_state: Any,
        *,
        expected_version: int,
    ) -> dict[str, Any] | None:
        """Advance an attempt monotonically or return its already-achieved state."""
        normalized_target = self._normalize_osce_attempt_state(target_state)
        if normalized_target == "in_progress":
            raise InputError("OSCE attempts cannot transition to in_progress")
        ranks = {"in_progress": 0, "self_assessment": 1, "completed": 2}
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                row = self._get_osce_attempt_row(conn, attempt_id, lock=True)
                attempt = self._deserialize_osce_attempt_row(row)
                if attempt is None:
                    return None
                current_state = attempt["state"]
                if ranks[current_state] >= ranks[normalized_target]:
                    return attempt
                if int(attempt["version"]) != expected_version:
                    raise ConflictError(
                        "Version mismatch transitioning OSCE attempt",
                        entity="osce_practice_attempts",
                        identifier=attempt_id,
                    )
                if ranks[normalized_target] != ranks[current_state] + 1:
                    raise ConflictError(
                        "Invalid OSCE attempt transition",
                        entity="osce_practice_attempts",
                        identifier=attempt_id,
                    )

                owner_clause, owner_params = self._osce_attempt_owner_update_clause()
                if normalized_target == "self_assessment":
                    started_at = self._parse_osce_attempt_timestamp(attempt["started_at"])
                    transition_time = self._parse_osce_attempt_timestamp(now)
                    elapsed_seconds = max(0, int((transition_time - started_at).total_seconds()))
                    result = conn.execute(
                        "UPDATE osce_practice_attempts SET state = ?, "
                        "self_assessment_started_at = ?, frozen_elapsed_seconds = ?, "
                        "version = version + 1, last_modified_at = ? "
                        f"WHERE id = ? AND version = ? AND state = ?{owner_clause}",  # nosec B608
                        (
                            normalized_target,
                            now,
                            elapsed_seconds,
                            now,
                            attempt_id,
                            expected_version,
                            current_state,
                            *owner_params,
                        ),
                    )
                else:
                    self._validate_osce_attempt_selections(
                        attempt,
                        attempt["checklist_selections"],
                        attempt["rubric_selections"],
                        require_complete=True,
                    )
                    result = conn.execute(
                        "UPDATE osce_practice_attempts SET state = ?, completed_at = ?, "
                        "version = version + 1, last_modified_at = ? "
                        f"WHERE id = ? AND version = ? AND state = ?{owner_clause}",  # nosec B608
                        (
                            normalized_target,
                            now,
                            now,
                            attempt_id,
                            expected_version,
                            current_state,
                            *owner_params,
                        ),
                    )
                if result.rowcount != 1:
                    latest = self._deserialize_osce_attempt_row(
                        self._get_osce_attempt_row(conn, attempt_id)
                    )
                    if latest is not None and ranks[latest["state"]] >= ranks[normalized_target]:
                        return latest
                    raise ConflictError(
                        "Version mismatch transitioning OSCE attempt",
                        entity="osce_practice_attempts",
                        identifier=attempt_id,
                    )
                return self._deserialize_osce_attempt_row(
                    self._get_osce_attempt_row(conn, attempt_id)
                )
        except sqlite3.Error as exc:
            raise CharactersRAGDBError(f"Failed to transition OSCE attempt: {exc}") from exc  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to transition OSCE attempt: {exc}") from exc  # noqa: TRY003

    def create_quiz_with_osce_stations_atomic(
        self,
        quiz_data: dict[str, Any],
        stations: Sequence[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Persist one OSCE quiz and all validated stations atomically."""
        data = dict(quiz_data)
        activity_type = self._normalize_quiz_activity(data.get("activity_type", "osce"))
        if activity_type != "osce":
            raise InputError("Atomic OSCE persistence requires activity_type 'osce'")
        if data.get("passing_score") is not None or data.get("time_limit_seconds") is not None:
            raise InputError("Question-only settings are not supported for OSCE quizzes")
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                insert_quiz_sql = (
                    "INSERT INTO quizzes(name, description, workspace_tag, workspace_id, media_id, source_bundle_json, "
                    "activity_type, generation_profile, total_questions, total_stations, time_limit_seconds, passing_score, "
                    "deleted, client_id, version, created_at, last_modified) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                )
                quiz_params = (
                    data["name"],
                    data.get("description"),
                    data.get("workspace_tag"),
                    data.get("workspace_id"),
                    data.get("media_id"),
                    self._osce_json_string(data.get("source_bundle_json")),
                    "osce",
                    self._normalize_quiz_generation_profile(data.get("generation_profile")),
                    0,
                    0,
                    None,
                    None,
                    False,
                    self.client_id
                    if self.backend_type == BackendType.POSTGRESQL
                    else data.get("client_id") or self.client_id,
                    1,
                    now,
                    now,
                )
                if self.backend_type == BackendType.POSTGRESQL:
                    quiz_row = conn.execute(insert_quiz_sql + " RETURNING id", quiz_params).fetchone()
                    quiz_id = int(quiz_row["id"]) if quiz_row else None
                else:
                    quiz_id = conn.execute(insert_quiz_sql, quiz_params).lastrowid
                if quiz_id is None:
                    raise CharactersRAGDBError("Failed to determine quiz ID after insert")  # noqa: TRY003
                quiz_id = int(quiz_id)

                station_ids = [
                    self._insert_osce_station_row(conn, quiz_id, station, now=now)
                    for station in stations
                ]
                self._recount_quiz_stations(conn, quiz_id)
                persisted_quiz_row = conn.execute(
                    "SELECT id, name, description, workspace_tag, workspace_id, media_id, source_bundle_json, "  # nosec B608
                    "activity_type, generation_profile, total_questions, total_stations, time_limit_seconds, "
                    "passing_score, deleted, client_id, version, created_at, last_modified "
                    "FROM quizzes WHERE id = ?"
                    + (
                        " AND client_id = ?"
                        if self.backend_type == BackendType.POSTGRESQL
                        else ""
                    ),
                    (
                        quiz_id,
                        *(
                            (self.client_id,)
                            if self.backend_type == BackendType.POSTGRESQL
                            else ()
                        ),
                    ),
                ).fetchone()
                quiz = self._deserialize_quiz_row(persisted_quiz_row)
                if quiz is None:
                    raise CharactersRAGDBError("Failed to read created OSCE quiz")  # noqa: TRY003
                persisted_stations: list[dict[str, Any]] = []
                for station_id in station_ids:
                    row = self._get_osce_station_row(conn, quiz_id, station_id)
                    station = self._deserialize_osce_station_row(row)
                    if station is None:
                        raise CharactersRAGDBError("Failed to read created OSCE station")  # noqa: TRY003
                    persisted_stations.append(station)
                return quiz, persisted_stations
        except sqlite3.Error as exc:
            raise CharactersRAGDBError(f"Failed to create OSCE quiz bundle: {exc}") from exc  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to create OSCE quiz bundle: {exc}") from exc  # noqa: TRY003

    def import_osce_quiz_entry_atomic(
        self,
        entry: OsceQuizExportV2,
    ) -> dict[str, Any]:
        """Rekey, downgrade, and atomically persist one portable OSCE entry the caller validated."""
        from tldw_Server_API.app.services.osce_practice import materialize_station_content

        validated = entry
        stations: list[dict[str, object]] = [
            {
                "content": materialize_station_content(station.content),
                "order_index": station.order_index,
                "origin": "manual",
                "provenance": None,
                "source_bundle": [],
                "verification_state": "manually_authored",
                "verification_timestamp": None,
                "verification_summary": None,
            }
            for station in sorted(validated.stations, key=lambda item: item.order_index)
        ]
        quiz, persisted_stations = self.create_quiz_with_osce_stations_atomic(
            {
                "name": validated.quiz.name,
                "description": validated.quiz.description,
                "workspace_tag": validated.quiz.workspace_tag,
                "workspace_id": validated.quiz.workspace_id,
                "media_id": validated.quiz.media_id,
                "source_bundle_json": None,
                "activity_type": "osce",
                "generation_profile": None,
            },
            stations,
        )
        return {
            "quiz": quiz,
            "stations": persisted_stations,
            "station_ids": [int(station["id"]) for station in persisted_stations],
        }

    def create_quiz(
        self,
        name: str,
        description: str | None = None,
        workspace_tag: str | None = None,
        workspace_id: str | None = None,
        media_id: int | None = None,
        source_bundle_json: list[dict[str, Any]] | None = None,
        time_limit_seconds: int | None = None,
        passing_score: int | None = None,
        activity_type: Any = "questions",
        generation_profile: Any = None,
        client_id: str | None = None,
    ) -> int:
        """Create a new quiz and return its ID."""
        now = self._get_current_utc_timestamp_iso()
        source_bundle_payload = self._ensure_json_string(source_bundle_json)
        normalized_activity = self._normalize_quiz_activity(activity_type)
        normalized_profile = self._normalize_quiz_generation_profile(generation_profile)
        if normalized_activity == "osce":
            if passing_score is not None:
                raise InputError("passing_score is not supported for OSCE quizzes")
            if time_limit_seconds is not None:
                raise InputError("time_limit_seconds is not supported for OSCE quizzes")
        try:
            with self.transaction() as conn:
                insert_sql = (
                    "INSERT INTO quizzes(name, description, workspace_tag, workspace_id, media_id, source_bundle_json, "
                    "activity_type, generation_profile, total_questions, total_stations, time_limit_seconds, passing_score, "
                    "deleted, client_id, version, created_at, last_modified) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                )
                params = (
                    name,
                    description,
                    workspace_tag,
                    workspace_id,
                    media_id,
                    source_bundle_payload,
                    normalized_activity,
                    normalized_profile,
                    0,
                    0,
                    time_limit_seconds,
                    passing_score,
                    False,
                    self.client_id
                    if self.backend_type == BackendType.POSTGRESQL
                    else client_id or self.client_id,
                    1,
                    now,
                    now,
                )
                if self.backend_type == BackendType.POSTGRESQL:
                    cursor = conn.execute(insert_sql + " RETURNING id", params)
                    row = cursor.fetchone()
                    quiz_id = int(row["id"]) if row else None
                else:
                    cursor = conn.execute(insert_sql, params)
                    quiz_id = cursor.lastrowid
                if quiz_id is None:
                    raise CharactersRAGDBError("Failed to determine quiz ID after insert")  # noqa: TRY003
                quiz_id = int(quiz_id)
                return quiz_id
        except sqlite3.Error as e:
            raise CharactersRAGDBError(f"Failed to create quiz: {e}") from e  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to create quiz: {exc}") from exc  # noqa: TRY003

    def get_quiz(self, quiz_id: int, include_deleted: bool = False) -> dict[str, Any] | None:
        """Get quiz by ID, returns None if not found or deleted (unless include_deleted)."""
        deleted_clause = "" if include_deleted else (
            "AND deleted = FALSE" if self.backend_type == BackendType.POSTGRESQL else "AND deleted = 0"
        )
        owner_clause = " AND client_id = ?" if self.backend_type == BackendType.POSTGRESQL else ""
        query = (
            "SELECT id, name, description, workspace_tag, workspace_id, media_id, source_bundle_json, activity_type, "  # nosec B608
            "generation_profile, total_questions, total_stations, time_limit_seconds, passing_score, "
            "deleted, client_id, version, created_at, last_modified "
            f"FROM quizzes WHERE id = ? {deleted_clause}{owner_clause}"  # nosec B608
        )
        try:
            params = (
                (quiz_id, self.client_id)
                if self.backend_type == BackendType.POSTGRESQL
                else (quiz_id,)
            )
            cursor = self.execute_query(query, params, read_only=True)
            row = cursor.fetchone()
            return self._deserialize_quiz_row(row) if row else None
        except CharactersRAGDBError:  # noqa: TRY203
            raise

    def list_quizzes(
        self,
        q: str | None = None,
        media_id: int | None = None,
        workspace_id: str | None = None,
        activity_type: Any = "questions",
        include_workspace_items: bool = False,
        include_deleted: bool = False,
        sort_by: str = "last_modified",
        sort_order: str = "desc",
        limit: int = 50,
        offset: int = 0,
        workspace_tag: str | None = None,
    ) -> dict[str, Any]:
        """List quizzes with pagination and optional filters."""
        where_clauses = ["1=1"]
        params: list[Any] = []
        if self.backend_type == BackendType.POSTGRESQL:
            where_clauses.append("client_id = ?")
            params.append(self.client_id)
        if not include_deleted:
            where_clauses.append("deleted = FALSE" if self.backend_type == BackendType.POSTGRESQL else "deleted = 0")
        if media_id is not None:
            where_clauses.append("media_id = ?")
            params.append(media_id)
        if workspace_id is not None:
            where_clauses.append("workspace_id = ?")
            params.append(workspace_id)
        elif not include_workspace_items:
            where_clauses.append("workspace_id IS NULL")
        if workspace_tag is not None:
            where_clauses.append("workspace_tag = ?")
            params.append(workspace_tag)
        if activity_type not in {None, "all"}:
            where_clauses.append("activity_type = ?")
            params.append(self._normalize_quiz_activity(activity_type))
        if q:
            where_clauses.append("(LOWER(name) LIKE ? OR LOWER(description) LIKE ?)")
            q_like = f"%{q.lower()}%"
            params.extend([q_like, q_like])

        where_sql = " AND ".join(where_clauses)
        normalized_sort = str(sort_by or "last_modified").strip().lower()
        normalized_order = str(sort_order or "desc").strip().lower()
        if normalized_sort not in {"last_modified", "name", "size"}:
            raise InputError("sort_by must be 'last_modified', 'name', or 'size'")
        if normalized_order not in {"asc", "desc"}:
            raise InputError("sort_order must be 'asc' or 'desc'")
        sort_expression = {
            "last_modified": "last_modified",
            "name": "LOWER(name)",
            "size": "CASE WHEN activity_type = 'osce' THEN total_stations ELSE total_questions END",
        }[normalized_sort]
        order_sql = f"{sort_expression} {normalized_order.upper()}, id {normalized_order.upper()}"
        query = (
            "SELECT id, name, description, workspace_tag, workspace_id, media_id, source_bundle_json, activity_type, "  # nosec B608
            "generation_profile, total_questions, total_stations, time_limit_seconds, passing_score, "
            "deleted, client_id, version, created_at, last_modified "
            f"FROM quizzes WHERE {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?"
        )
        count_query = f"SELECT COUNT(*) AS count FROM quizzes WHERE {where_sql}"  # nosec B608
        try:
            cursor = self.execute_query(query, tuple(params + [limit, offset]))
            items = [self._deserialize_quiz_row(row) for row in cursor.fetchall()]
            items = [item for item in items if item is not None]
            count_cursor = self.execute_query(count_query, tuple(params))
            count_row = count_cursor.fetchone()
            total = int(count_row["count"]) if count_row else 0
            return {"items": items, "count": total}  # noqa: TRY300
        except CharactersRAGDBError:  # noqa: TRY203
            raise

    def update_quiz(
        self,
        quiz_id: int,
        updates: dict[str, Any],
        client_id: str | None = None,
    ) -> bool:
        """Update quiz fields, returns True if successful."""
        updates = dict(updates)
        expected_version = updates.pop("expected_version", None)
        allowed = {
            "name",
            "description",
            "workspace_id",
            "workspace_tag",
            "media_id",
            "source_bundle_json",
            "time_limit_seconds",
            "passing_score",
            "activity_type",
            "generation_profile",
        }
        requested_updates = {key: value for key, value in updates.items() if key in allowed}
        if not requested_updates:
            if expected_version is None:
                if self.backend_type != BackendType.POSTGRESQL:
                    return True
                try:
                    with self.transaction() as conn:
                        return self._get_quiz_row_for_mutation(conn, quiz_id) is not None
                except sqlite3.Error as e:
                    raise CharactersRAGDBError(f"Failed to update quiz: {e}") from e  # noqa: TRY003
            try:
                with self.transaction() as conn:
                    row = self._get_quiz_row_for_mutation(conn, quiz_id)
                    if not row:
                        return False
                    if int(row["version"]) != expected_version:
                        raise ConflictError("Version mismatch updating quiz", entity="quizzes", identifier=quiz_id)  # noqa: TRY003
                return True  # noqa: TRY300
            except sqlite3.Error as e:
                raise CharactersRAGDBError(f"Failed to update quiz: {e}") from e  # noqa: TRY003
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                row = self._get_quiz_row_for_mutation(conn, quiz_id)
                if not row:
                    return False
                current_version = int(row["version"])
                if expected_version is not None and current_version != expected_version:
                    raise ConflictError("Version mismatch updating quiz", entity="quizzes", identifier=quiz_id)  # noqa: TRY003

                current_activity = self._normalize_quiz_activity(row["activity_type"])
                desired_activity = self._normalize_quiz_activity(
                    requested_updates.get("activity_type", current_activity)
                )
                if desired_activity != current_activity and (
                    int(row["total_questions"] or 0) > 0 or int(row["total_stations"] or 0) > 0
                ):
                    raise ConflictError(  # noqa: TRY003
                        "Quiz activity type cannot change after content is added",
                        entity="quizzes",
                        identifier=quiz_id,
                    )

                future_passing_score = requested_updates.get("passing_score", row["passing_score"])
                future_time_limit = requested_updates.get("time_limit_seconds", row["time_limit_seconds"])
                if desired_activity == "osce":
                    if future_passing_score is not None:
                        raise InputError("passing_score is not supported for OSCE quizzes")
                    if future_time_limit is not None:
                        raise InputError("time_limit_seconds is not supported for OSCE quizzes")

                normalized_updates = dict(requested_updates)
                if "activity_type" in normalized_updates:
                    normalized_updates["activity_type"] = desired_activity
                if "generation_profile" in normalized_updates:
                    normalized_updates["generation_profile"] = self._normalize_quiz_generation_profile(
                        normalized_updates["generation_profile"]
                    )
                normalized_updates["total_questions" if desired_activity == "osce" else "total_stations"] = 0

                set_parts: list[str] = []
                params: list[Any] = []
                for key, value in normalized_updates.items():
                    if key == "source_bundle_json":
                        value = self.ensure_json_string_from_mixed(value)
                    set_parts.append(f"{key} = ?")
                    params.append(value)
                set_parts.extend(["last_modified = ?", "version = version + 1"])
                params.append(now)
                if self.backend_type == BackendType.POSTGRESQL:
                    params_final = params + [quiz_id, self.client_id]
                    query = (
                        f"UPDATE quizzes SET {', '.join(set_parts)} "  # nosec B608
                        "WHERE id = ? AND deleted = FALSE AND client_id = ?"
                    )
                else:
                    set_parts.append("client_id = ?")
                    params.append(client_id or self.client_id)
                    params_final = params + [quiz_id]
                    query = (
                        f"UPDATE quizzes SET {', '.join(set_parts)} "  # nosec B608
                        "WHERE id = ? AND deleted = 0"
                    )
                rc = conn.execute(query, tuple(params_final)).rowcount
                return rc > 0
        except sqlite3.Error as e:
            raise CharactersRAGDBError(f"Failed to update quiz: {e}") from e  # noqa: TRY003

    def delete_quiz(self, quiz_id: int, expected_version: int | None = None, hard_delete: bool = False) -> bool:
        """Soft or hard delete a quiz."""
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                if self.backend_type == BackendType.POSTGRESQL:
                    row = conn.execute(
                        "SELECT id, version, deleted FROM quizzes "
                        "WHERE id = ? AND client_id = ? FOR UPDATE",
                        (quiz_id, self.client_id),
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT id, version, deleted FROM quizzes WHERE id = ?",
                        (quiz_id,),
                    ).fetchone()
                if not row:
                    return False
                cur_ver = int(row["version"])
                deleted = int(row["deleted"])
                if hard_delete:
                    if self.backend_type == BackendType.POSTGRESQL:
                        rc = conn.execute(
                            "DELETE FROM quizzes WHERE id = ? AND client_id = ?",
                            (quiz_id, self.client_id),
                        ).rowcount
                    else:
                        rc = conn.execute("DELETE FROM quizzes WHERE id = ?", (quiz_id,)).rowcount
                    return rc > 0
                if deleted:
                    return True
                if expected_version is not None and cur_ver != expected_version:
                    raise ConflictError("Version mismatch deleting quiz", entity="quizzes", identifier=quiz_id)  # noqa: TRY003
                if self.backend_type == BackendType.POSTGRESQL:
                    rc = conn.execute(
                        "UPDATE quizzes SET deleted = TRUE, last_modified = ?, version = ? "
                        "WHERE id = ? AND deleted = FALSE AND client_id = ?",
                        (now, cur_ver + 1, quiz_id, self.client_id),
                    ).rowcount
                else:
                    rc = conn.execute(
                        "UPDATE quizzes SET deleted = 1, last_modified = ?, version = ?, "
                        "client_id = ? WHERE id = ? AND deleted = 0",
                        (now, cur_ver + 1, self.client_id, quiz_id),
                    ).rowcount
                if rc:
                    if self.backend_type == BackendType.POSTGRESQL:
                        conn.execute(
                            "UPDATE quiz_questions SET deleted = TRUE, last_modified = ?, "
                            "version = version + 1, client_id = ? "
                            "WHERE quiz_id = ? AND deleted = FALSE "
                            "AND EXISTS (SELECT 1 FROM quizzes AS q "
                            "WHERE q.id = quiz_questions.quiz_id AND q.client_id = ?)",
                            (now, self.client_id, quiz_id, self.client_id),
                        )
                        conn.execute(
                            "UPDATE osce_stations SET deleted = TRUE, updated_at = ?, "
                            "version = version + 1 WHERE quiz_id = ? AND deleted = FALSE "
                            "AND EXISTS (SELECT 1 FROM quizzes AS q "
                            "WHERE q.id = osce_stations.quiz_id AND q.client_id = ?)",
                            (now, quiz_id, self.client_id),
                        )
                    else:
                        conn.execute(
                            "UPDATE quiz_questions SET deleted = 1, last_modified = ?, "
                            "version = version + 1, client_id = ? "
                            "WHERE quiz_id = ? AND deleted = 0",
                            (now, self.client_id, quiz_id),
                        )
                        conn.execute(
                            "UPDATE osce_stations SET deleted = 1, updated_at = ?, "
                            "version = version + 1 WHERE quiz_id = ? AND deleted = 0",
                            (now, quiz_id),
                        )
                return rc > 0
        except sqlite3.Error as e:
            raise CharactersRAGDBError(f"Failed to delete quiz: {e}") from e  # noqa: TRY003

    def create_question(
        self,
        quiz_id: int,
        question_type: str,
        question_text: str,
        correct_answer: int | str | list[int] | dict[str, str],
        options: list[str] | None = None,
        explanation: str | None = None,
        hint: str | None = None,
        hint_penalty_points: int = 0,
        source_citations: list[dict[str, Any]] | None = None,
        points: int = 1,
        order_index: int = 0,
        tags: list[str] | None = None,
        client_id: str = "unknown",
        group_id: str | None = None,
        group_prompt: str | None = None,
    ) -> int:
        """Create a question for a quiz and increment total_questions."""
        try:
            with self.transaction() as conn:
                quiz_row = self._get_quiz_row_for_mutation(conn, quiz_id)
                if not quiz_row or str(quiz_row["activity_type"]) != "questions":
                    raise self._quiz_not_found(quiz_id)
                question_id = self.quiz_store.insert_question_row(
                    conn, quiz_id=quiz_id, question_type=question_type, question_text=question_text,
                    correct_answer=correct_answer, options=options, explanation=explanation,
                    hint=hint, hint_penalty_points=hint_penalty_points, source_citations=source_citations,
                    points=points, order_index=order_index, tags=tags, client_id=client_id,
                    group_id=group_id, group_prompt=group_prompt,
                )
                self._recount_quiz_questions(conn, quiz_id)
                return question_id
        except sqlite3.Error as e:
            raise CharactersRAGDBError(f"Failed to create question: {e}") from e  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to create question: {exc}") from exc  # noqa: TRY003

    def get_question(
        self,
        question_id: int,
        include_deleted: bool = False,
        quiz_id: int | None = None,
    ) -> dict[str, Any] | None:
        """Get question by ID."""
        self._reject_question_for_osce_quiz(question_id, quiz_id)
        params: tuple[int | str, ...]
        if self.backend_type == BackendType.POSTGRESQL:
            deleted_clause = "" if include_deleted else "AND qq.deleted = FALSE"
            parent_clause = " AND qq.quiz_id = ?" if quiz_id is not None else ""
            query = (
                "SELECT qq.id, qq.quiz_id, qq.question_type, qq.question_text, qq.group_id, "
                "qq.group_prompt, qq.options, qq.correct_answer, qq.explanation, qq.hint, "
                "qq.hint_penalty_points, qq.source_citations_json, qq.points, qq.order_index, "
                "qq.tags_json, qq.deleted, qq.client_id, qq.version, qq.created_at, qq.last_modified "
                "FROM quiz_questions AS qq JOIN quizzes AS q ON q.id = qq.quiz_id "
                f"WHERE qq.id = ?{parent_clause} {deleted_clause} AND q.client_id = ?"  # nosec B608
            )
            params = (
                (question_id, quiz_id, self.client_id)
                if quiz_id is not None
                else (question_id, self.client_id)
            )
        else:
            deleted_clause = "" if include_deleted else "AND deleted = 0"
            parent_clause = " AND quiz_id = ?" if quiz_id is not None else ""
            query = (
                "SELECT id, quiz_id, question_type, question_text, group_id, group_prompt, "
                "options, correct_answer, explanation, hint, hint_penalty_points, "
                "source_citations_json, points, order_index, tags_json, deleted, client_id, "
                "version, created_at, last_modified FROM quiz_questions "
                f"WHERE id = ?{parent_clause} {deleted_clause}"  # nosec B608
            )
            params = (question_id, quiz_id) if quiz_id is not None else (question_id,)
        try:
            cursor = self.execute_query(query, params)
            row = cursor.fetchone()
            return self._deserialize_quiz_question(row) if row else None
        except CharactersRAGDBError:  # noqa: TRY203
            raise

    def list_questions(
        self,
        quiz_id: int,
        q: str | None = None,
        include_answers: bool = False,
        limit: int | None = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List questions for a quiz with pagination."""
        self._require_quiz_activity(quiz_id, "questions")
        where_clauses = ["quiz_id = ?"]
        params: list[Any] = [quiz_id]
        where_clauses.append("deleted = FALSE" if self.backend_type == BackendType.POSTGRESQL else "deleted = 0")
        if self.backend_type == BackendType.POSTGRESQL:
            where_clauses.append(
                "EXISTS (SELECT 1 FROM quizzes AS q "
                "WHERE q.id = quiz_questions.quiz_id AND q.client_id = ?)"
            )
            params.append(self.client_id)

        fts_filter = ""
        if q:
            if self.backend_type == BackendType.POSTGRESQL:
                tsquery = FTSQueryTranslator.normalize_query(q, 'postgresql')
                if not tsquery:
                    return {"items": [], "count": 0}
                fts_filter = "AND quiz_questions_fts_tsv @@ to_tsquery('english', ?)"
                params.append(tsquery)
            else:
                norm_q = FTSQueryTranslator.normalize_query(q, 'sqlite')
                fts_filter = "AND id IN (SELECT rowid FROM quiz_questions_fts WHERE quiz_questions_fts MATCH ?)"
                params.append(norm_q)

        where_sql = " AND ".join(where_clauses)
        order_clause = "ORDER BY order_index ASC, id ASC"
        limit_clause = ""
        query_params = list(params)
        if limit is not None:
            limit_clause = "LIMIT ? OFFSET ?"
            query_params.extend([int(limit), int(offset)])

        query = (
            "SELECT id, quiz_id, question_type, question_text, group_id, group_prompt, options, correct_answer, explanation, hint, "  # nosec B608
            "hint_penalty_points, source_citations_json, points, "
            "order_index, tags_json, deleted, client_id, version, created_at, last_modified "
            f"FROM quiz_questions WHERE {where_sql} {fts_filter} "
            f"{order_clause} {limit_clause}"
        )
        count_query = f"SELECT COUNT(*) AS count FROM quiz_questions WHERE {where_sql} {fts_filter}"  # nosec B608
        try:
            cursor = self.execute_query(query, tuple(query_params))
            items: list[dict[str, Any]] = []
            for row in cursor.fetchall():
                question = self._deserialize_quiz_question(row)
                if not question:
                    continue
                if not include_answers:
                    question = self._public_quiz_question(question)
                items.append(question)
            count_cursor = self.execute_query(count_query, tuple(params))
            count_row = count_cursor.fetchone()
            total = int(count_row["count"]) if count_row else 0
            return {"items": items, "count": total}  # noqa: TRY300
        except CharactersRAGDBError:  # noqa: TRY203
            raise

    def update_question(
        self,
        question_id: int,
        updates: dict[str, Any],
        client_id: str = "unknown",
        quiz_id: int | None = None,
    ) -> bool:
        """Update question fields."""
        self._reject_question_for_osce_quiz(question_id, quiz_id)
        updates = dict(updates)
        expected_version = updates.pop("expected_version", None)
        allowed = {
            "question_type",
            "question_text",
            "group_id",
            "group_prompt",
            "options",
            "correct_answer",
            "explanation",
            "hint",
            "hint_penalty_points",
            "source_citations",
            "points",
            "order_index",
            "tags",
        }
        set_parts = []
        params: list[Any] = []
        for k, v in updates.items():
            if k not in allowed:
                continue
            if k == "options":
                set_parts.append("options = ?")
                params.append(self._ensure_json_string(v))
            elif k == "tags":
                set_parts.append("tags_json = ?")
                params.append(self._ensure_json_string(v))
            elif k == "correct_answer":
                question_type = updates.get("question_type")
                if not question_type:
                    row = self.get_question(question_id, quiz_id=quiz_id)
                    question_type = row["question_type"] if row else None
                set_parts.append("correct_answer = ?")
                params.append(self._normalize_quiz_correct_answer(str(question_type or "fill_blank"), v))
            elif k == "hint":
                normalized_hint = str(v or "").strip()
                set_parts.append("hint = ?")
                params.append(normalized_hint or None)
            elif k == "hint_penalty_points":
                try:
                    normalized_penalty = max(0, int(v or 0))
                except (TypeError, ValueError):
                    normalized_penalty = 0
                set_parts.append("hint_penalty_points = ?")
                params.append(normalized_penalty)
            elif k == "source_citations":
                set_parts.append("source_citations_json = ?")
                params.append(self._ensure_json_string(v))
            else:
                set_parts.append(f"{k} = ?")
                params.append(v)

        if not set_parts:
            if (
                expected_version is None
                and self.backend_type != BackendType.POSTGRESQL
                and quiz_id is None
            ):
                return True
            try:
                with self.transaction() as conn:
                    row = self._get_question_row_for_mutation(conn, question_id, quiz_id)
                    if not row:
                        return False
                    if expected_version is not None and int(row["version"]) != expected_version:
                        raise ConflictError("Version mismatch updating question", entity="quiz_questions", identifier=question_id)  # noqa: TRY003
                return True  # noqa: TRY300
            except sqlite3.Error as e:
                raise CharactersRAGDBError(f"Failed to update question: {e}") from e  # noqa: TRY003

        now = self._get_current_utc_timestamp_iso()
        set_parts.extend(["last_modified = ?", "version = version + 1"])
        params.append(now)
        if self.backend_type != BackendType.POSTGRESQL:
            set_parts.append("client_id = ?")
            params.append(client_id or self.client_id)

        try:
            with self.transaction() as conn:
                row = self._get_question_row_for_mutation(conn, question_id, quiz_id)
                if not row:
                    return False
                current_version = int(row["version"])
                if expected_version is not None and current_version != expected_version:
                    raise ConflictError("Version mismatch updating question", entity="quiz_questions", identifier=question_id)  # noqa: TRY003
                if self.backend_type == BackendType.POSTGRESQL:
                    parent_clause = " AND quiz_id = ?" if quiz_id is not None else ""
                    params_final = params + [question_id]
                    if quiz_id is not None:
                        params_final.append(quiz_id)
                    params_final.append(self.client_id)
                    query = (
                        f"UPDATE quiz_questions SET {', '.join(set_parts)} "  # nosec B608
                        f"WHERE id = ? AND deleted = FALSE{parent_clause} "  # nosec B608
                        "AND EXISTS (SELECT 1 FROM quizzes AS q "
                        "WHERE q.id = quiz_questions.quiz_id AND q.client_id = ?)"
                    )
                else:
                    parent_clause = " AND quiz_id = ?" if quiz_id is not None else ""
                    params_final = params + [question_id]
                    if quiz_id is not None:
                        params_final.append(quiz_id)
                    query = (
                        f"UPDATE quiz_questions SET {', '.join(set_parts)} "  # nosec B608
                        f"WHERE id = ? AND deleted = 0{parent_clause}"
                    )
                rc = conn.execute(query, tuple(params_final)).rowcount
                return rc > 0
        except sqlite3.Error as e:
            raise CharactersRAGDBError(f"Failed to update question: {e}") from e  # noqa: TRY003

    def delete_question(
        self,
        question_id: int,
        expected_version: int | None = None,
        hard_delete: bool = False,
        quiz_id: int | None = None,
    ) -> bool:
        """Delete a question and decrement total_questions (or recompute)."""
        self._reject_question_for_osce_quiz(question_id, quiz_id)
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                row = self._get_question_row_for_mutation(
                    conn,
                    question_id,
                    quiz_id,
                    include_deleted=True,
                )
                if not row:
                    return False
                parent_quiz_id = int(row["quiz_id"])
                if str(row["activity_type"]) != "questions":
                    raise self._quiz_not_found(parent_quiz_id)
                cur_ver = int(row["version"])
                deleted = int(row["deleted"])
                if hard_delete:
                    if self.backend_type == BackendType.POSTGRESQL:
                        rc = conn.execute(
                            "DELETE FROM quiz_questions WHERE id = ? AND quiz_id = ? "
                            "AND EXISTS (SELECT 1 FROM quizzes AS q "
                            "WHERE q.id = quiz_questions.quiz_id AND q.client_id = ?)",
                            (question_id, parent_quiz_id, self.client_id),
                        ).rowcount
                    else:
                        rc = conn.execute(
                            "DELETE FROM quiz_questions WHERE id = ? AND quiz_id = ?",
                            (question_id, parent_quiz_id),
                        ).rowcount
                    if rc:
                        self._recount_quiz_questions(conn, parent_quiz_id)
                    return rc > 0
                if deleted:
                    return True
                if expected_version is not None and cur_ver != expected_version:
                    raise ConflictError("Version mismatch deleting question", entity="quiz_questions", identifier=question_id)  # noqa: TRY003
                if self.backend_type == BackendType.POSTGRESQL:
                    rc = conn.execute(
                        "UPDATE quiz_questions SET deleted = TRUE, last_modified = ?, version = ? "
                        "WHERE id = ? AND quiz_id = ? AND deleted = FALSE "
                        "AND EXISTS (SELECT 1 FROM quizzes AS q "
                        "WHERE q.id = quiz_questions.quiz_id AND q.client_id = ?)",
                        (now, cur_ver + 1, question_id, parent_quiz_id, self.client_id),
                    ).rowcount
                else:
                    rc = conn.execute(
                        "UPDATE quiz_questions SET deleted = 1, last_modified = ?, version = ?, "
                        "client_id = ? WHERE id = ? AND quiz_id = ? AND deleted = 0",
                        (now, cur_ver + 1, self.client_id, question_id, parent_quiz_id),
                    ).rowcount
                if rc:
                    self._recount_quiz_questions(conn, parent_quiz_id)
                return rc > 0
        except sqlite3.Error as e:
            raise CharactersRAGDBError(f"Failed to delete question: {e}") from e  # noqa: TRY003

    def start_attempt(self, quiz_id: int, client_id: str = "unknown") -> dict[str, Any]:
        """Start a new quiz attempt, snapshot questions, returns attempt dict."""
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                quiz_row = self._get_quiz_row_for_mutation(conn, quiz_id)
                if not quiz_row or str(quiz_row["activity_type"]) != "questions":
                    raise self._quiz_not_found(quiz_id)
                questions_payload = self.list_questions(quiz_id, include_answers=True, limit=None, offset=0)
                questions = questions_payload.get("items", [])
                total_possible = sum(_quiz_question_points(q) for q in questions)
                questions_snapshot = json.dumps(questions)
                insert_sql = (
                    "INSERT INTO quiz_attempts(quiz_id, started_at, total_possible, questions_snapshot, answers, client_id) "
                    "VALUES(?, ?, ?, ?, ?, ?)"
                )
                params = (
                    quiz_id,
                    now,
                    total_possible,
                    questions_snapshot,
                    json.dumps([]),
                    self.client_id
                    if self.backend_type == BackendType.POSTGRESQL
                    else client_id or self.client_id,
                )
                if self.backend_type == BackendType.POSTGRESQL:
                    cursor = conn.execute(insert_sql + " RETURNING id", params)
                    row = cursor.fetchone()
                    attempt_id = int(row["id"]) if row else None
                else:
                    cursor = conn.execute(insert_sql, params)
                    attempt_id = cursor.lastrowid
                if attempt_id is None:
                    raise CharactersRAGDBError("Failed to determine attempt ID after insert")  # noqa: TRY003
                attempt_id = int(attempt_id)
                return {
                    "id": attempt_id,
                    "quiz_id": quiz_id,
                    "started_at": now,
                    "completed_at": None,
                    "score": None,
                    "total_possible": total_possible,
                    "time_spent_seconds": None,
                    "answers": [],
                    "questions": [self._public_quiz_question(q) for q in questions],
                }
        except sqlite3.Error as e:
            raise CharactersRAGDBError(f"Failed to start attempt: {e}") from e  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to start attempt: {exc}") from exc  # noqa: TRY003

    def submit_attempt(self, attempt_id: int, answers: list[dict]) -> dict[str, Any]:
        """Submit answers for an attempt, grade and return results."""
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                owner_clause = (
                    " AND q.client_id = ?" if self.backend_type == BackendType.POSTGRESQL else ""
                )
                lock_clause = " FOR UPDATE" if self.backend_type == BackendType.POSTGRESQL else ""
                params = (
                    (attempt_id, self.client_id)
                    if self.backend_type == BackendType.POSTGRESQL
                    else (attempt_id,)
                )
                row = conn.execute(
                    "SELECT qa.quiz_id, qa.started_at, qa.total_possible, qa.questions_snapshot, "
                    "qa.answers, q.activity_type FROM quiz_attempts AS qa "
                    "JOIN quizzes AS q ON q.id = qa.quiz_id "
                    f"WHERE qa.id = ?{owner_clause}{lock_clause}",  # nosec B608
                    params,
                ).fetchone()
                if not row:
                    raise ConflictError("Attempt not found", entity="quiz_attempts", identifier=attempt_id)  # noqa: TRY003
                row_data = dict(row)
                quiz_id = int(row_data["quiz_id"])
                if str(row_data["activity_type"]) != "questions":
                    raise self._quiz_not_found(quiz_id)
                questions_snapshot = row_data.get("questions_snapshot") or "[]"
                try:
                    questions = json.loads(questions_snapshot)
                except json.JSONDecodeError:
                    questions = []
                remaining_questions = {int(q["id"]): q for q in questions if q.get("id") is not None}

                graded_answers = []
                total_possible = sum(_quiz_question_points(q) for q in questions)
                score = 0
                total_time_ms = 0
                for ans in answers:
                    question_id = ans.get("question_id")
                    try:
                        if isinstance(question_id, str):
                            question_id = int(question_id)
                        question = remaining_questions.pop(question_id)
                    except (KeyError, TypeError, ValueError) as exc:
                        raise InputError("Each answer must refer to a distinct question in this attempt.") from exc
                    user_answer = ans.get("user_answer")
                    is_correct = self._check_answer(question, user_answer)
                    points_awarded = 0
                    hint_used = bool(ans.get("hint_used"))
                    hint_penalty_points = 0
                    if is_correct:
                        points_val = _quiz_question_points(question)
                        configured_hint_penalty = max(0, int(question.get("hint_penalty_points") or 0))
                        hint_penalty_points = min(points_val, configured_hint_penalty) if hint_used else 0
                        points_awarded = points_val - hint_penalty_points
                        score += points_awarded
                    time_spent_ms = ans.get("time_spent_ms")
                    if isinstance(time_spent_ms, (int, float)):
                        total_time_ms += int(time_spent_ms)
                    graded_answers.append({
                        "question_id": int(question["id"]),
                        "user_answer": user_answer,
                        "is_correct": is_correct,
                        "correct_answer": question.get("correct_answer"),
                        "explanation": question.get("explanation"),
                        "hint_used": hint_used,
                        "hint_penalty_points": hint_penalty_points,
                        "source_citations": question.get("source_citations"),
                        "points_awarded": points_awarded,
                        "time_spent_ms": time_spent_ms,
                    })

                time_spent_seconds = int(total_time_ms / 1000) if total_time_ms else None
                if self.backend_type == BackendType.POSTGRESQL:
                    rc = conn.execute(
                        "UPDATE quiz_attempts SET completed_at = ?, score = ?, total_possible = ?, "
                        "time_spent_seconds = ?, answers = ? WHERE id = ? "
                        "AND EXISTS (SELECT 1 FROM quizzes AS q "
                        "WHERE q.id = quiz_attempts.quiz_id AND q.client_id = ?)",
                        (
                            now,
                            score,
                            total_possible,
                            time_spent_seconds,
                            json.dumps(graded_answers),
                            attempt_id,
                            self.client_id,
                        ),
                    ).rowcount
                    if not rc:
                        raise ConflictError(  # noqa: TRY003
                            "Attempt not found",
                            entity="quiz_attempts",
                            identifier=attempt_id,
                        )
                else:
                    conn.execute(
                        "UPDATE quiz_attempts SET completed_at = ?, score = ?, total_possible = ?, "
                        "time_spent_seconds = ?, answers = ? WHERE id = ?",
                        (
                            now,
                            score,
                            total_possible,
                            time_spent_seconds,
                            json.dumps(graded_answers),
                            attempt_id,
                        ),
                    )

                return {
                    "id": attempt_id,
                    "quiz_id": quiz_id,
                    "started_at": self._osce_timestamp(row_data.get("started_at")),
                    "completed_at": now,
                    "score": score,
                    "total_possible": total_possible,
                    "time_spent_seconds": time_spent_seconds,
                    "answers": graded_answers,
                }
        except sqlite3.Error as e:
            raise CharactersRAGDBError(f"Failed to submit attempt: {e}") from e  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to submit attempt: {exc}") from exc  # noqa: TRY003

    def get_attempt(
        self,
        attempt_id: int,
        include_questions: bool = False,
        include_answers: bool = False,
    ) -> dict[str, Any] | None:
        """Get attempt with full answer breakdown."""
        params: tuple[int | str, ...]
        if self.backend_type == BackendType.POSTGRESQL:
            query = (
                "SELECT qa.id, qa.quiz_id, qa.started_at, qa.completed_at, qa.score, "
                "qa.total_possible, qa.time_spent_seconds, qa.questions_snapshot, qa.answers "
                "FROM quiz_attempts AS qa JOIN quizzes AS q ON q.id = qa.quiz_id "
                "WHERE qa.id = ? AND q.client_id = ?"
            )
            params = (attempt_id, self.client_id)
        else:
            query = (
                "SELECT id, quiz_id, started_at, completed_at, score, total_possible, "
                "time_spent_seconds, questions_snapshot, answers "
                "FROM quiz_attempts WHERE id = ?"
            )
            params = (attempt_id,)
        try:
            cursor = self.execute_query(query, params, read_only=True)
            row = cursor.fetchone()
            if not row:
                return None
            item = self._deserialize_row_fields(row, ["questions_snapshot", "answers"])
            if not item:
                return None
            item["started_at"] = self._osce_timestamp(item.get("started_at"))
            item["completed_at"] = self._osce_timestamp(item.get("completed_at"))
            questions = item.pop("questions_snapshot", None)
            if include_questions and isinstance(questions, list):
                if include_answers and item["completed_at"] is not None:
                    item["questions"] = questions
                else:
                    item["questions"] = [self._public_quiz_question(q) for q in questions]
            return item  # noqa: TRY300
        except CharactersRAGDBError:  # noqa: TRY203
            raise

    def list_attempts(
        self,
        quiz_id: int | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List attempts with optional quiz filter."""
        if self.backend_type == BackendType.POSTGRESQL:
            from_clause = "quiz_attempts AS qa JOIN quizzes AS q ON q.id = qa.quiz_id"
            field_prefix = "qa."
            where_clauses = ["q.client_id = ?"]
            params: list[Any] = [self.client_id]
        else:
            from_clause = "quiz_attempts"
            field_prefix = ""
            where_clauses = ["1=1"]
            params = []
        if quiz_id is not None:
            where_clauses.append(f"{field_prefix}quiz_id = ?")
            params.append(quiz_id)
        where_sql = " AND ".join(where_clauses)
        query = (
            f"SELECT {field_prefix}id, {field_prefix}quiz_id, {field_prefix}started_at, "  # nosec B608
            f"{field_prefix}completed_at, {field_prefix}score, {field_prefix}total_possible, "
            f"{field_prefix}time_spent_seconds FROM {from_clause} WHERE {where_sql} "
            f"ORDER BY {field_prefix}started_at DESC LIMIT ? OFFSET ?"
        )
        count_query = f"SELECT COUNT(*) AS count FROM {from_clause} WHERE {where_sql}"  # nosec B608
        try:
            cursor = self.execute_query(query, tuple(params + [limit, offset]))
            items = [dict(row) for row in cursor.fetchall()]
            for item in items:
                item["started_at"] = self._osce_timestamp(item.get("started_at"))
                item["completed_at"] = self._osce_timestamp(item.get("completed_at"))
            count_cursor = self.execute_query(count_query, tuple(params))
            count_row = count_cursor.fetchone()
            total = int(count_row["count"]) if count_row else 0
            return {"items": items, "count": total}  # noqa: TRY300
        except CharactersRAGDBError:  # noqa: TRY203
            raise

    def _format_quiz_answer_value_for_remediation(
        self,
        value: Any,
        question: dict[str, Any] | None,
    ) -> str:
        """Format a graded quiz answer into stable remediation text."""
        if value is None:
            return "No answer"

        question_type = str((question or {}).get("question_type") or "").strip().lower()
        options = (question or {}).get("options") or []

        if question_type == "fill_blank":
            if isinstance(value, str):
                parsed_rules = self._parse_fill_blank_json_rules(value)
                if parsed_rules:
                    accepted = [entry for entry, _fuzzy, _threshold in parsed_rules if entry]
                    if accepted:
                        return " / ".join(accepted)
            if isinstance(value, list):
                return " / ".join(str(item) for item in value if str(item).strip())
            return str(value)

        if question_type == "multi_select":
            indices = self._normalize_multi_select_indices(value)
            if not indices:
                return str(value)
            labels = [options[index] if 0 <= index < len(options) else str(index) for index in indices]
            return " / ".join(str(label) for label in labels)

        if question_type == "multiple_choice":
            try:
                index = int(value)
            except (TypeError, ValueError):
                return str(value)
            if 0 <= index < len(options):
                return str(options[index])
            return str(value)

        if question_type == "matching":
            pairs = self._normalize_matching_map(value)
            if not pairs:
                return str(value)
            return " / ".join(f"{left} -> {right}" for left, right in pairs.items())

        if question_type == "true_false":
            normalized = str(value).strip().lower()
            if normalized == "true":
                return "True"
            if normalized == "false":
                return "False"

        if isinstance(value, list):
            return " / ".join(str(item) for item in value)

        return str(value)

    def _build_quiz_remediation_entries(
        self,
        *,
        attempt_id: int,
        question_ids: list[int],
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        """Load and validate missed question entries for remediation conversion."""
        attempt = self.get_attempt(attempt_id, include_questions=True, include_answers=True)
        if not attempt:
            raise ConflictError("Attempt not found", entity="quiz_attempts", identifier=attempt_id)  # noqa: TRY003
        if not attempt.get("completed_at"):
            raise InputError("Quiz attempt must be completed before remediation flashcards can be created.")  # noqa: TRY003

        normalized_question_ids: list[int] = []
        seen_question_ids: set[int] = set()
        for question_id in question_ids:
            try:
                normalized_question_id = int(question_id)
            except (TypeError, ValueError) as exc:
                raise InputError("question_ids must contain integers.") from exc  # noqa: TRY003
            if normalized_question_id in seen_question_ids:
                continue
            normalized_question_ids.append(normalized_question_id)
            seen_question_ids.add(normalized_question_id)

        if not normalized_question_ids:
            raise InputError("Select at least one missed question to convert.")  # noqa: TRY003

        questions = attempt.get("questions") or []
        answers = attempt.get("answers") or []
        questions_by_id = {int(question["id"]): question for question in questions if question.get("id") is not None}
        answers_by_id = {
            int(answer["question_id"]): answer
            for answer in answers
            if answer.get("question_id") is not None
        }

        invalid_ids = [question_id for question_id in normalized_question_ids if question_id not in questions_by_id]
        if invalid_ids:
            raise InputError(f"Question IDs not found in quiz attempt: {invalid_ids}")  # noqa: TRY003

        quiz = self.get_quiz(int(attempt["quiz_id"]))
        if not quiz:
            raise ConflictError("Quiz not found", entity="quizzes", identifier=attempt["quiz_id"])  # noqa: TRY003
        quiz_name = str(quiz.get("name") or f"Quiz #{attempt['quiz_id']}")

        entries: list[dict[str, Any]] = []
        for question_id in normalized_question_ids:
            question = questions_by_id[question_id]
            answer = answers_by_id.get(question_id)
            if not answer or answer.get("is_correct") is not False:
                raise InputError(f"Question {question_id} was not missed in this completed attempt.")  # noqa: TRY003

            question_text = str(
                question.get("question_text") or f"Question #{question_id}"
            ).strip() or f"Question #{question_id}"
            correct_answer_text = self._format_quiz_answer_value_for_remediation(
                answer.get("correct_answer"),
                question,
            )
            user_answer_text = self._format_quiz_answer_value_for_remediation(
                answer.get("user_answer"),
                question,
            )
            explanation = answer.get("explanation")
            explanation_suffix = f"\n\nExplanation: {explanation}" if explanation else ""
            dedupe_key = f"{question_text.strip().lower()}::{correct_answer_text.strip().lower()}"
            entries.append(
                {
                    "question_id": question_id,
                    "question_text": question_text,
                    "correct_answer_text": correct_answer_text,
                    "user_answer_text": user_answer_text,
                    "explanation": explanation,
                    "dedupe_key": dedupe_key,
                    "source_ref_id": f"quiz-attempt:{attempt_id}:question:{question_id}",
                    "flashcard_payload": {
                        "front": question_text,
                        "back": f"Correct answer: {correct_answer_text}{explanation_suffix}",
                        "notes": (
                            f'Created from quiz "{quiz_name}" (attempt #{attempt_id}). '
                            f"Your answer: {user_answer_text}"
                        ),
                        "tags_json": self._ensure_json_string(["quiz-missed", "quiz-review"]) or "[]",
                        "source_ref_type": "manual",
                        "source_ref_id": f"quiz-attempt:{attempt_id}:question:{question_id}",
                    },
                }
            )

        return attempt, quiz, entries

    def convert_quiz_remediation_questions(
        self,
        *,
        attempt_id: int,
        question_ids: list[int],
        target_deck_id: int | None = None,
        create_deck_name: str | None = None,
        create_deck_review_prompt_side: str | None = None,
        create_deck_scheduler_type: str | None = None,
        create_deck_scheduler_settings: Mapping[str, Any] | str | None = None,
        replace_active: bool = False,
    ) -> dict[str, Any]:
        """Convert missed attempt questions into flashcards plus remediation conversion rows."""
        normalized_create_deck_name = (create_deck_name or "").strip() or None
        if target_deck_id is not None and normalized_create_deck_name is not None:
            raise InputError("Specify either target_deck_id or create_deck_name, not both.")  # noqa: TRY003
        if target_deck_id is None and normalized_create_deck_name is None:
            raise InputError("Provide target_deck_id or create_deck_name for remediation conversion.")  # noqa: TRY003

        attempt, quiz, entries = self._build_quiz_remediation_entries(
            attempt_id=int(attempt_id),
            question_ids=question_ids,
        )
        ordered_question_ids = [int(entry["question_id"]) for entry in entries]
        target_deck: dict[str, Any] | None = None

        if target_deck_id is not None:
            deck = self.flashcard_store.get_deck(int(target_deck_id))
            if not deck or bool(deck.get("deleted")):
                raise InputError(f"Deck {target_deck_id} does not exist or is deleted.")  # noqa: TRY003
            target_deck = {"id": int(deck["id"]), "name": str(deck.get("name") or f"Deck #{deck['id']}")}

        result = None
        try:
            # Remediation cards always publish quiz tags, even for an existing deck.
            with self._keyword_publication() as conn:
                active_rows = conn.execute(
                    "SELECT qrc.id, qrc.attempt_id, qrc.quiz_id, qrc.question_id, qrc.status, "
                    "qrc.superseded_by_id, qrc.target_deck_id, qrc.target_deck_name_snapshot, "
                    "qrc.flashcard_count, qrc.flashcard_uuids_json, qrc.source_ref_id, qrc.created_at, "
                    "qrc.last_modified, qrc.client_id, qrc.version, "
                    "(SELECT COUNT(*) FROM quiz_remediation_conversions history "
                    " WHERE history.attempt_id = qrc.attempt_id AND history.question_id = qrc.question_id "
                    "   AND history.status = ?) AS superseded_count "
                    "FROM quiz_remediation_conversions qrc WHERE qrc.attempt_id = ? AND qrc.status = ?",
                    ("superseded", int(attempt_id), "active"),
                ).fetchall()
                existing_by_question = {
                    int(item["question_id"]): item
                    for item in (
                        self._deserialize_quiz_remediation_conversion_row(row)
                        for row in active_rows
                    )
                    if item is not None and int(item["question_id"]) in ordered_question_ids
                }

                pending_entries: list[dict[str, Any]] = []
                results_by_question: dict[int, dict[str, Any]] = {}
                for entry in entries:
                    existing = existing_by_question.get(int(entry["question_id"]))
                    if existing and not replace_active:
                        results_by_question[int(entry["question_id"])] = {
                            "question_id": int(entry["question_id"]),
                            "status": "already_exists",
                            "conversion": existing,
                            "flashcard_uuids": list(existing.get("flashcard_uuids_json") or []),
                        }
                        continue
                    pending_entries.append(entry)

                if pending_entries and normalized_create_deck_name is not None and target_deck is None:
                    created_deck_id = self.flashcard_store.add_deck(
                        normalized_create_deck_name,
                        description=None,
                        scheduler_type=_coerce_scheduler_type(create_deck_scheduler_type),
                        scheduler_settings=create_deck_scheduler_settings,
                        review_prompt_side=create_deck_review_prompt_side,
                    )
                    deck = self.flashcard_store.get_deck(int(created_deck_id))
                    target_deck = {
                        "id": int(created_deck_id),
                        "name": str((deck or {}).get("name") or normalized_create_deck_name),
                    }

                deduped_entries: dict[str, dict[str, Any]] = {}
                for entry in pending_entries:
                    deduped_entries.setdefault(str(entry["dedupe_key"]), entry)

                dedupe_uuid_map: dict[str, list[str]] = {}
                created_flashcard_uuids: list[str] = []
                if pending_entries:
                    if target_deck is None:
                        raise InputError("Target deck resolution failed for remediation conversion.")  # noqa: TRY003
                    flashcard_payloads = []
                    for dedupe_entry in deduped_entries.values():
                        payload = dict(dedupe_entry["flashcard_payload"])
                        payload["deck_id"] = int(target_deck["id"])
                        flashcard_payloads.append(payload)
                    created_flashcard_uuids = self.flashcard_store.add_flashcards_bulk(flashcard_payloads)
                    for dedupe_entry, flashcard_uuid in zip(deduped_entries.values(), created_flashcard_uuids, strict=True):
                        dedupe_uuid_map[str(dedupe_entry["dedupe_key"])] = [flashcard_uuid]

                for entry in pending_entries:
                    question_id = int(entry["question_id"])
                    previous_active = existing_by_question.get(question_id)
                    now = self._get_current_utc_timestamp_iso()
                    if previous_active and replace_active:
                        conn.execute(
                            "UPDATE quiz_remediation_conversions "
                            "SET status = ?, superseded_by_id = NULL, last_modified = ?, client_id = ?, version = version + 1 "
                            "WHERE id = ?",
                            ("superseded", now, self.client_id, int(previous_active["id"])),
                        )

                    flashcard_uuids = list(dedupe_uuid_map.get(str(entry["dedupe_key"])) or [])
                    insert_sql = (
                        "INSERT INTO quiz_remediation_conversions("
                        "attempt_id, quiz_id, question_id, status, superseded_by_id, target_deck_id, "
                        "target_deck_name_snapshot, flashcard_count, flashcard_uuids_json, source_ref_id, "
                        "created_at, last_modified, client_id, version"
                        ") VALUES(?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                    )
                    insert_params = (
                        int(attempt_id),
                        int(quiz["id"]),
                        question_id,
                        "active",
                        int(target_deck["id"]) if target_deck is not None else None,
                        str((target_deck or {}).get("name") or ""),
                        len(flashcard_uuids),
                        self._ensure_json_string(flashcard_uuids) or "[]",
                        str(entry["source_ref_id"]),
                        now,
                        now,
                        self.client_id,
                        1,
                    )
                    if self.backend_type == BackendType.POSTGRESQL:
                        cursor = conn.execute(insert_sql + " RETURNING id", insert_params)
                        row = cursor.fetchone()
                        conversion_id = int(row["id"]) if row else None
                    else:
                        cursor = conn.execute(insert_sql, insert_params)
                        conversion_id = cursor.lastrowid
                    if conversion_id is None:
                        raise CharactersRAGDBError("Failed to determine remediation conversion ID after insert")  # noqa: TRY003
                    conversion_id = int(conversion_id)

                    if previous_active and replace_active:
                        conn.execute(
                            "UPDATE quiz_remediation_conversions "
                            "SET superseded_by_id = ?, last_modified = ?, client_id = ?, version = version + 1 "
                            "WHERE id = ?",
                            (conversion_id, now, self.client_id, int(previous_active["id"])),
                        )

                    conversion_row = conn.execute(
                        "SELECT id, attempt_id, quiz_id, question_id, status, superseded_by_id, "
                        "target_deck_id, target_deck_name_snapshot, flashcard_count, flashcard_uuids_json, "
                        "source_ref_id, created_at, last_modified, client_id, version "
                        "FROM quiz_remediation_conversions WHERE id = ?",
                        (conversion_id,),
                    ).fetchone()
                    conversion = self._deserialize_quiz_remediation_conversion_row(conversion_row)
                    if not conversion:
                        raise CharactersRAGDBError("Failed to load remediation conversion after insert")  # noqa: TRY003
                    prior_superseded_count = int(previous_active.get("superseded_count") or 0) if previous_active else 0
                    conversion["superseded_count"] = prior_superseded_count + (
                        1 if previous_active and replace_active else 0
                    )

                    results_by_question[question_id] = {
                        "question_id": question_id,
                        "status": "superseded_and_created" if previous_active and replace_active else "created",
                        "conversion": conversion,
                        "flashcard_uuids": flashcard_uuids,
                    }

                ordered_results = [results_by_question[question_id] for question_id in ordered_question_ids]
                result = {
                    "attempt_id": int(attempt_id),
                    "quiz_id": int(quiz["id"]),
                    "target_deck": target_deck,
                    "results": ordered_results,
                    "created_flashcard_uuids": created_flashcard_uuids,
                }
            return result
        except KeywordPublicationCommittedCleanupError:
            if result is None:
                raise
            logger.warning("Quiz remediation committed but keyword publication cleanup failed")
            return result
        except sqlite3.IntegrityError as exc:
            if self._is_unique_violation(exc):
                raise ConflictError(
                    f"Active remediation conversion already exists for attempt {attempt_id}.",
                    entity="quiz_remediation_conversions",
                    entity_id=str(attempt_id),
                ) from exc  # noqa: TRY003
            raise CharactersRAGDBError(f"Failed to convert remediation questions: {exc}") from exc  # noqa: TRY003
        except BackendDatabaseError as exc:
            if self._is_unique_violation(exc):
                raise ConflictError(
                    f"Active remediation conversion already exists for attempt {attempt_id}.",
                    entity="quiz_remediation_conversions",
                    entity_id=str(attempt_id),
                ) from exc  # noqa: TRY003
            raise CharactersRAGDBError(f"Failed to convert remediation questions: {exc}") from exc  # noqa: TRY003
        except CharactersRAGDBError:  # noqa: TRY203
            raise
        except sqlite3.Error as exc:
            raise CharactersRAGDBError(f"Failed to convert remediation questions: {exc}") from exc  # noqa: TRY003

    def create_quiz_remediation_conversion(
        self,
        *,
        attempt_id: int,
        quiz_id: int,
        question_id: int,
        target_deck_id: int | None,
        target_deck_name_snapshot: str | None,
        flashcard_uuids: list[str] | None,
        source_ref_id: str | None,
    ) -> dict[str, Any]:
        """Create an active remediation conversion row for a quiz attempt question."""
        now = self._get_current_utc_timestamp_iso()
        normalized_flashcard_uuids = [str(uuid) for uuid in (flashcard_uuids or []) if str(uuid).strip()]
        flashcard_uuids_json = self._ensure_json_string(normalized_flashcard_uuids) or "[]"
        normalized_deck_name = (target_deck_name_snapshot or "").strip() or None
        normalized_source_ref = (source_ref_id or "").strip() or None
        params = (
            int(attempt_id),
            int(quiz_id),
            int(question_id),
            "active",
            target_deck_id,
            normalized_deck_name,
            len(normalized_flashcard_uuids),
            flashcard_uuids_json,
            normalized_source_ref,
            now,
            now,
            self.client_id,
            1,
        )
        insert_sql = (
            "INSERT INTO quiz_remediation_conversions("
            "attempt_id, quiz_id, question_id, status, superseded_by_id, target_deck_id, "
            "target_deck_name_snapshot, flashcard_count, flashcard_uuids_json, source_ref_id, "
            "created_at, last_modified, client_id, version"
            ") VALUES(?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        try:
            with self.transaction() as conn:
                if self.backend_type == BackendType.POSTGRESQL:
                    cursor = conn.execute(insert_sql + " RETURNING id", params)
                    row = cursor.fetchone()
                    conversion_id = int(row["id"]) if row else None
                else:
                    cursor = conn.execute(insert_sql, params)
                    conversion_id = cursor.lastrowid
                if conversion_id is None:
                    raise CharactersRAGDBError("Failed to determine remediation conversion ID after insert")  # noqa: TRY003
                conversion_id = int(conversion_id)
            created = self.execute_query(
                "SELECT id, attempt_id, quiz_id, question_id, status, superseded_by_id, "
                "target_deck_id, target_deck_name_snapshot, flashcard_count, flashcard_uuids_json, "
                "source_ref_id, created_at, last_modified, client_id, version "
                "FROM quiz_remediation_conversions WHERE id = ?",
                (conversion_id,),
            ).fetchone()
            payload = self._deserialize_quiz_remediation_conversion_row(created)
            if not payload:
                raise CharactersRAGDBError("Failed to load remediation conversion after insert")  # noqa: TRY003
            return payload
        except sqlite3.IntegrityError as exc:
            if self._is_unique_violation(exc):
                raise ConflictError(
                    "Active remediation conversion already exists for this attempt question.",
                    entity="quiz_remediation_conversions",
                    entity_id=f"{attempt_id}:{question_id}",
                ) from exc
            raise CharactersRAGDBError(f"Failed to create remediation conversion: {exc}") from exc  # noqa: TRY003
        except BackendDatabaseError as exc:
            if self._is_unique_violation(exc):
                raise ConflictError(
                    "Active remediation conversion already exists for this attempt question.",
                    entity="quiz_remediation_conversions",
                    entity_id=f"{attempt_id}:{question_id}",
                ) from exc
            raise CharactersRAGDBError(f"Failed to create remediation conversion: {exc}") from exc  # noqa: TRY003
        except CharactersRAGDBError:  # noqa: TRY203
            raise

    def supersede_quiz_remediation_conversion(
        self,
        *,
        attempt_id: int,
        question_id: int,
        superseded_by_id: int | None,
    ) -> dict[str, Any] | None:
        """Mark the active remediation conversion for an attempt question as superseded."""
        now = self._get_current_utc_timestamp_iso()
        try:
            with self.transaction() as conn:
                existing = conn.execute(
                    "SELECT id FROM quiz_remediation_conversions "
                    "WHERE attempt_id = ? AND question_id = ? AND status = ?",
                    (int(attempt_id), int(question_id), "active"),
                ).fetchone()
                if not existing:
                    return None
                conversion_id = int(existing["id"])
                conn.execute(
                    "UPDATE quiz_remediation_conversions "
                    "SET status = ?, superseded_by_id = ?, last_modified = ?, client_id = ?, version = version + 1 "
                    "WHERE id = ?",
                    ("superseded", superseded_by_id, now, self.client_id, conversion_id),
                )
            row = self.execute_query(
                "SELECT id, attempt_id, quiz_id, question_id, status, superseded_by_id, "
                "target_deck_id, target_deck_name_snapshot, flashcard_count, flashcard_uuids_json, "
                "source_ref_id, created_at, last_modified, client_id, version "
                "FROM quiz_remediation_conversions WHERE id = ?",
                (conversion_id,),
            ).fetchone()
            return self._deserialize_quiz_remediation_conversion_row(row)
        except sqlite3.Error as exc:
            raise CharactersRAGDBError(f"Failed to supersede remediation conversion: {exc}") from exc  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to supersede remediation conversion: {exc}") from exc  # noqa: TRY003

    def list_attempt_remediation_conversions(self, attempt_id: int) -> dict[str, Any]:
        """List active remediation conversions for an attempt with superseded history count."""
        try:
            active_cursor = self.execute_query(
                "SELECT qrc.id, qrc.attempt_id, qrc.quiz_id, qrc.question_id, qrc.status, "
                "qrc.superseded_by_id, qrc.target_deck_id, qrc.target_deck_name_snapshot, "
                "qrc.flashcard_count, qrc.flashcard_uuids_json, qrc.source_ref_id, qrc.created_at, "
                "qrc.last_modified, qrc.client_id, qrc.version, "
                "(SELECT COUNT(*) FROM quiz_remediation_conversions history "
                " WHERE history.attempt_id = qrc.attempt_id AND history.question_id = qrc.question_id "
                "   AND history.status = ?) AS superseded_count "
                "FROM quiz_remediation_conversions qrc WHERE qrc.attempt_id = ? AND qrc.status = ? "
                "ORDER BY qrc.question_id ASC, qrc.created_at DESC, qrc.id DESC",
                ("superseded", int(attempt_id), "active"),
            )
            items = [
                item
                for item in (
                    self._deserialize_quiz_remediation_conversion_row(row)
                    for row in active_cursor.fetchall()
                )
                if item is not None
            ]
            count_row = self.execute_query(
                "SELECT COUNT(*) AS count FROM quiz_remediation_conversions "
                "WHERE attempt_id = ? AND status = ?",
                (int(attempt_id), "superseded"),
            ).fetchone()
            superseded_count = int(count_row["count"]) if count_row else 0
            return {
                "attempt_id": int(attempt_id),
                "items": items,
                "count": len(items),
                "superseded_count": superseded_count,
            }
        except CharactersRAGDBError:  # noqa: TRY203
            raise

    def get_or_create_study_assistant_thread(
        self,
        *,
        context_type: str,
        flashcard_uuid: str | None = None,
        quiz_attempt_id: int | None = None,
        question_id: int | None = None,
    ) -> dict[str, Any]:
        """Return an active study-assistant thread for the provided context, creating one if needed."""
        normalized_context = str(context_type or "").strip().lower()
        if normalized_context == "flashcard":
            if not flashcard_uuid:
                raise InputError("flashcard_uuid is required for flashcard study assistant threads.")  # noqa: TRY003
            select_sql = (
                "SELECT id, context_type, flashcard_uuid, quiz_attempt_id, question_id, last_message_at, message_count, "
                "created_at, last_modified, deleted, client_id, version "
                "FROM study_assistant_threads WHERE context_type = ? AND flashcard_uuid = ? AND deleted = 0"
            )
            where_params: tuple[Any, ...] = (normalized_context, flashcard_uuid)
            insert_params: tuple[Any, ...] = (
                normalized_context,
                flashcard_uuid,
                None,
                None,
            )
        elif normalized_context == "quiz_attempt_question":
            if quiz_attempt_id is None or question_id is None:
                raise InputError(  # noqa: TRY003
                    "quiz_attempt_id and question_id are required for quiz attempt study assistant threads."
                )
            select_sql = (
                "SELECT id, context_type, flashcard_uuid, quiz_attempt_id, question_id, last_message_at, message_count, "
                "created_at, last_modified, deleted, client_id, version "
                "FROM study_assistant_threads WHERE context_type = ? AND quiz_attempt_id = ? AND question_id = ? AND deleted = 0"
            )
            where_params = (normalized_context, int(quiz_attempt_id), int(question_id))
            insert_params = (
                normalized_context,
                None,
                int(quiz_attempt_id),
                int(question_id),
            )
        else:
            raise InputError("context_type must be 'flashcard' or 'quiz_attempt_question'.")  # noqa: TRY003

        existing = self.execute_query(select_sql, where_params, read_only=True).fetchone()
        if existing:
            item = dict(existing)
            item["deleted"] = bool(item.get("deleted"))
            return item

        now = self._get_current_utc_timestamp_iso()
        insert_sql = (
            "INSERT INTO study_assistant_threads("
            "context_type, flashcard_uuid, quiz_attempt_id, question_id, last_message_at, message_count, "
            "created_at, last_modified, deleted, client_id, version"
            ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = insert_params + (
            None,
            0,
            now,
            now,
            False,
            self.client_id,
            1,
        )

        try:
            with self.transaction() as conn:
                if self.backend_type == BackendType.POSTGRESQL:
                    cursor = conn.execute(insert_sql + " RETURNING id", params)
                    row = cursor.fetchone()
                    thread_id = int(row["id"]) if row else None
                else:
                    cursor = conn.execute(insert_sql, params)
                    thread_id = cursor.lastrowid
                if thread_id is None:
                    raise CharactersRAGDBError("Failed to determine study assistant thread ID after insert")  # noqa: TRY003
                thread_id = int(thread_id)
        except sqlite3.IntegrityError as exc:
            if not self._is_unique_violation(exc):
                raise CharactersRAGDBError(f"Failed to create study assistant thread: {exc}") from exc  # noqa: TRY003
        except BackendDatabaseError as exc:
            if not self._is_unique_violation(exc):
                raise CharactersRAGDBError(f"Failed to create study assistant thread: {exc}") from exc  # noqa: TRY003
        except sqlite3.Error as exc:
            raise CharactersRAGDBError(f"Failed to create study assistant thread: {exc}") from exc  # noqa: TRY003

        created = self.execute_query(select_sql, where_params, read_only=True).fetchone()
        if not created:
            raise CharactersRAGDBError("Study assistant thread was not readable after create")  # noqa: TRY003
        item = dict(created)
        item["deleted"] = bool(item.get("deleted"))
        return item

    def get_study_assistant_thread(self, thread_id: int) -> dict[str, Any] | None:
        """Fetch an active study-assistant thread by ID."""
        query = (
            "SELECT id, context_type, flashcard_uuid, quiz_attempt_id, question_id, last_message_at, message_count, "
            "created_at, last_modified, deleted, client_id, version "
            "FROM study_assistant_threads WHERE id = ? AND deleted = 0"
        )
        row = self.execute_query(query, (thread_id,), read_only=True).fetchone()
        if not row:
            return None
        item = dict(row)
        item["deleted"] = bool(item.get("deleted"))
        return item

    def list_study_assistant_messages(
        self,
        thread_id: int,
        *,
        limit: int = 100,
        offset: int = 0,
        latest: bool = False,
    ) -> list[dict[str, Any]]:
        """Return a chronological page, optionally counting limit and offset from the newest message.

        Zero returns no rows. A negative limit returns all remaining messages.
        """
        limit = int(limit)
        if limit == 0:
            return []
        query = (
            "SELECT id, thread_id, role, action_type, input_modality, content, structured_payload_json, "
            "context_snapshot_json, provider, model, created_at, client_id "
            "FROM study_assistant_messages WHERE thread_id = ?"
        )
        query += " ORDER BY id DESC LIMIT ? OFFSET ?" if latest else " ORDER BY id ASC LIMIT ? OFFSET ?"
        # SQLite uses a negative LIMIT for an unbounded page; PostgreSQL uses NULL.
        sql_limit = None if limit < 0 and self.backend_type == BackendType.POSTGRESQL else limit
        cursor = self.execute_query(query, (thread_id, sql_limit, int(offset)), read_only=True)
        items: list[dict[str, Any]] = []
        for row in cursor.fetchall():
            item = self._deserialize_row_fields(row, ["structured_payload_json", "context_snapshot_json"])
            if not item:
                continue
            item["structured_payload"] = item.pop("structured_payload_json", {}) or {}
            item["context_snapshot"] = item.pop("context_snapshot_json", {}) or {}
            items.append(item)
        if latest:
            items.reverse()
        return items

    def append_study_assistant_message(
        self,
        *,
        thread_id: int,
        role: str,
        action_type: str,
        input_modality: str,
        content: str,
        structured_payload: dict[str, Any] | None = None,
        context_snapshot: dict[str, Any] | None = None,
        provider: str | None = None,
        model: str | None = None,
        expected_thread_version: int | None = None,
    ) -> dict[str, Any]:
        """Append a study-assistant message and update thread counters/versioning."""
        normalized_role = str(role or "").strip().lower()
        if normalized_role not in {"user", "assistant"}:
            raise InputError("role must be 'user' or 'assistant'.")  # noqa: TRY003

        normalized_action = str(action_type or "").strip().lower()
        if normalized_action not in {"explain", "mnemonic", "follow_up", "fact_check", "freeform"}:
            raise InputError(  # noqa: TRY003
                "action_type must be one of explain, mnemonic, follow_up, fact_check, or freeform."
            )

        normalized_modality = str(input_modality or "").strip().lower()
        if normalized_modality not in {"text", "voice_transcript"}:
            raise InputError("input_modality must be 'text' or 'voice_transcript'.")  # noqa: TRY003

        normalized_content = str(content or "").strip()
        if not normalized_content:
            raise InputError("content is required for study assistant messages.")  # noqa: TRY003

        structured_payload_json = self._ensure_json_string(structured_payload or {})
        context_snapshot_json = self._ensure_json_string(context_snapshot or {})
        insert_sql = (
            "INSERT INTO study_assistant_messages("
            "thread_id, role, action_type, input_modality, content, structured_payload_json, context_snapshot_json, "
            "provider, model, created_at, client_id"
            ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )

        try:
            with self.transaction() as conn:
                # SQLite already holds BEGIN IMMEDIATE. PostgreSQL writers lock the thread
                # before assigning message IDs so one turn keeps its chronological position.
                thread_query = "SELECT version FROM study_assistant_threads WHERE id = ? AND deleted = 0"
                if self.backend_type == BackendType.POSTGRESQL:
                    thread_query += " FOR UPDATE"
                thread_row = conn.execute(thread_query, (int(thread_id),)).fetchone()
                if not thread_row:
                    raise ConflictError(  # noqa: TRY003
                        "Study assistant thread not found",
                        entity="study_assistant_threads",
                        identifier=thread_id,
                    )

                if expected_thread_version is not None and int(thread_row["version"]) != int(expected_thread_version):
                    raise ConflictError(
                        "Version mismatch updating study assistant thread",
                        entity="study_assistant_threads",
                        identifier=thread_id,
                    )

                now = self._get_current_utc_timestamp_iso()
                insert_params = (
                    int(thread_id),
                    normalized_role,
                    normalized_action,
                    normalized_modality,
                    normalized_content,
                    structured_payload_json,
                    context_snapshot_json,
                    provider,
                    model,
                    now,
                    self.client_id,
                )
                if self.backend_type == BackendType.POSTGRESQL:
                    cursor = conn.execute(insert_sql + " RETURNING id", insert_params)
                    row = cursor.fetchone()
                    message_id = int(row["id"]) if row else None
                else:
                    cursor = conn.execute(insert_sql, insert_params)
                    message_id = cursor.lastrowid

                if message_id is None:
                    raise CharactersRAGDBError("Failed to determine study assistant message ID after insert")  # noqa: TRY003
                message_id = int(message_id)

                updated = conn.execute(
                    "UPDATE study_assistant_threads "
                    "SET last_message_at = ?, message_count = message_count + 1, last_modified = ?, "
                    "version = version + 1, client_id = ? WHERE id = ? AND deleted = 0 AND version = ?",
                    (now, now, self.client_id, int(thread_id), thread_row["version"]),
                )
                if updated.rowcount == 0:
                    raise ConflictError(
                        "Version mismatch updating study assistant thread",
                        entity="study_assistant_threads",
                        identifier=thread_id,
                    )

                message_row = conn.execute(
                    "SELECT id, thread_id, role, action_type, input_modality, content, structured_payload_json, "
                    "context_snapshot_json, provider, model, created_at, client_id "
                    "FROM study_assistant_messages WHERE id = ?",
                    (message_id,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise CharactersRAGDBError(f"Failed to append study assistant message: {exc}") from exc  # noqa: TRY003
        except BackendDatabaseError as exc:
            raise CharactersRAGDBError(f"Failed to append study assistant message: {exc}") from exc  # noqa: TRY003

        item = self._deserialize_row_fields(message_row, ["structured_payload_json", "context_snapshot_json"])
        if not item:
            raise CharactersRAGDBError("Study assistant message was not readable after insert")  # noqa: TRY003
        item["structured_payload"] = item.pop("structured_payload_json", {}) or {}
        item["context_snapshot"] = item.pop("context_snapshot_json", {}) or {}
        return item

    def _check_answer(self, question: dict[str, Any], user_answer: Any) -> bool:
        """Grade a single answer based on question type."""
        q_type = question.get("question_type")
        correct = question.get("correct_answer")
        if q_type == "multiple_choice":
            try:
                user_index = int(user_answer)
                if correct is None:
                    return False
                return user_index == int(correct)
            except (TypeError, ValueError):
                return False
        if q_type == "multi_select":
            if user_answer is None or correct is None:
                return False
            user_indices = self._normalize_multi_select_indices(user_answer)
            correct_indices = self._normalize_multi_select_indices(correct)
            if not correct_indices:
                return False
            return user_indices == correct_indices
        if q_type == "matching":
            if user_answer is None or correct is None:
                return False
            user_map = self._normalize_matching_compare_map(user_answer)
            correct_map = self._normalize_matching_compare_map(correct)
            if not correct_map:
                return False
            return user_map == correct_map
        if q_type == "true_false":
            if user_answer is None or correct is None:
                return False
            return str(user_answer).strip().lower() == str(correct).strip().lower()
        if q_type == "fill_blank":
            return self._check_fill_blank_answer(user_answer, correct)
        return False

    def _normalize_fill_blank_text(self, value: Any) -> str:
        """Normalize a fill-blank answer for stable comparison."""
        return re.sub(r"\s+", " ", str(value or "").strip().lower())

    def _clamp_fill_blank_threshold(self, value: Any) -> float:
        """Clamp fuzzy threshold to a sensible range."""
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return 0.88
        return min(1.0, max(0.5, parsed))

    def _parse_fill_blank_json_rules(self, raw: str) -> list[tuple[str, bool, float]] | None:
        """Parse JSON encoded fill-blank rules."""
        if not (raw.startswith("{") or raw.startswith("[")):
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None

        if isinstance(parsed, list):
            accepted = [str(entry).strip() for entry in parsed if str(entry or "").strip()]
            if not accepted:
                return None
            return [(entry, False, 0.88) for entry in accepted]

        if not isinstance(parsed, dict):
            return None

        accepted_raw = parsed.get("accepted_answers")
        if not isinstance(accepted_raw, list):
            return None
        accepted = [str(entry).strip() for entry in accepted_raw if str(entry or "").strip()]
        if not accepted:
            return None

        fuzzy = bool(parsed.get("fuzzy"))
        threshold = self._clamp_fill_blank_threshold(parsed.get("fuzzy_threshold"))
        return [(entry, fuzzy, threshold) for entry in accepted]

    def _parse_fill_blank_token_rule(self, token: str) -> tuple[str, bool, float] | None:
        """Parse a single delimited fill-blank token."""
        trimmed = token.strip()
        if not trimmed:
            return None
        if not trimmed.startswith("~"):
            return (trimmed, False, 0.88)

        body = trimmed[1:].strip()
        if not body:
            return None
        threshold_match = re.match(r"^(\d(?:\.\d+)?)\s*:\s*(.+)$", body)
        if threshold_match:
            return (
                threshold_match.group(2).strip(),
                True,
                self._clamp_fill_blank_threshold(threshold_match.group(1)),
            )
        return (body, True, 0.88)

    def _parse_fill_blank_answer_rules(self, correct_answer: Any) -> list[tuple[str, bool, float]]:
        """Parse supported fill-blank answer syntaxes into match rules."""
        raw = str(correct_answer or "").strip()
        if not raw:
            return []

        json_rules = self._parse_fill_blank_json_rules(raw)
        if json_rules:
            return json_rules

        delimited_rules = []
        for part in raw.split("||"):
            parsed_rule = self._parse_fill_blank_token_rule(part)
            if parsed_rule:
                delimited_rules.append(parsed_rule)
        if delimited_rules:
            return delimited_rules

        return [(raw, False, 0.88)]

    def _levenshtein_distance(self, left: str, right: str) -> int:
        """Compute Levenshtein distance for fuzzy fill-blank matching."""
        if left == right:
            return 0
        if not left:
            return len(right)
        if not right:
            return len(left)

        previous = list(range(len(right) + 1))
        current = [0] * (len(right) + 1)
        for left_index, left_char in enumerate(left, start=1):
            current[0] = left_index
            for right_index, right_char in enumerate(right, start=1):
                cost = 0 if left_char == right_char else 1
                current[right_index] = min(
                    previous[right_index] + 1,
                    current[right_index - 1] + 1,
                    previous[right_index - 1] + cost,
                )
            previous, current = current, previous
        return previous[-1]

    def _fill_blank_similarity_ratio(self, left: str, right: str) -> float:
        """Compute normalized similarity in [0, 1]."""
        max_len = max(len(left), len(right))
        if max_len == 0:
            return 1.0
        return 1.0 - (self._levenshtein_distance(left, right) / max_len)

    def _check_fill_blank_answer(self, user_answer: Any, correct_answer: Any) -> bool:
        """Grade fill-blank answers using exact, alternates, and fuzzy rules."""
        normalized_user = self._normalize_fill_blank_text(user_answer)
        if not normalized_user:
            return False

        rules = self._parse_fill_blank_answer_rules(correct_answer)
        for value, fuzzy, threshold in rules:
            normalized_value = self._normalize_fill_blank_text(value)
            if not normalized_value:
                continue
            if normalized_value == normalized_user:
                return True
            if fuzzy and self._fill_blank_similarity_ratio(normalized_user, normalized_value) >= threshold:
                return True
        return False

    # --- Writing Playground Methods ---
    def _normalize_writing_name(self, name: str, entity_label: str) -> str:
        """
        Normalize and validate a writing entity name.

        Args:
            name: Raw name value supplied by the caller.
            entity_label: Label used in error messages (e.g., "Session", "Template").

        Returns:
            The normalized name string.

        Raises:
            InputError: If the name is empty or whitespace-only.
        """
        if not name or not str(name).strip():
            raise InputError(f"{entity_label} name cannot be empty.")  # noqa: TRY003
        return str(name).strip()

    def _serialize_writing_payload(self, payload: dict[str, Any], entity_label: str) -> str:
        """
        Serialize a writing payload to JSON for storage.

        Args:
            payload: Payload dictionary to serialize.
            entity_label: Label used in error messages (e.g., "Session", "Template").

        Returns:
            JSON-serialized payload string.

        Raises:
            InputError: If the payload is None or not JSON-serializable.
        """
        if payload is None:
            raise InputError(f"{entity_label} payload cannot be None.")  # noqa: TRY003
        try:
            return json.dumps(payload, ensure_ascii=True)
        except (TypeError, ValueError) as exc:
            raise InputError(f"{entity_label} payload must be JSON-serializable.") from exc  # noqa: TRY003

    def _serialize_json_payload(self, payload: Any, entity_label: str) -> str:
        """
        Serialize an arbitrary payload to JSON for storage.

        Args:
            payload: JSON-serializable payload.
            entity_label: Label used in error messages.

        Returns:
            JSON-serialized payload string.

        Raises:
            InputError: If the payload is None or not JSON-serializable.
        """
        if payload is None:
            raise InputError(f"{entity_label} payload cannot be None.")  # noqa: TRY003
        try:
            return json.dumps(payload, ensure_ascii=True)
        except (TypeError, ValueError) as exc:
            raise InputError(f"{entity_label} payload must be JSON-serializable.") from exc  # noqa: TRY003

    def add_writing_session(
        self,
        name: str,
        payload: dict[str, Any],
        *,
        schema_version: int = 1,
        session_id: str | None = None,
        version_parent_id: str | None = None,
    ) -> str:
        """
        Create a writing session for the Writing Playground.

        Args:
            name: User-facing session name.
            payload: Session payload to store; will be JSON-serialized.
            schema_version: Payload schema version (must be >= 1).
            session_id: Optional explicit session UUID to store.
            version_parent_id: Optional parent session ID for versioning.

        Returns:
            The session ID for the newly created record.

        Raises:
            InputError: If inputs are invalid or payload cannot be serialized.
            ConflictError: If the session ID already exists.
            CharactersRAGDBError: For database errors.
        """
        if not isinstance(schema_version, int) or schema_version < 1:
            raise InputError("Session schema_version must be an integer >= 1.")  # noqa: TRY003
        session_name = self._normalize_writing_name(name, "Session")
        payload_json = self._serialize_writing_payload(payload, "Session")
        final_id = session_id or self._generate_uuid()
        now = self._get_current_utc_timestamp_iso()
        query = (
            "INSERT INTO writing_sessions "
            "(id, name, payload_json, schema_version, version_parent_id, created_at, last_modified, deleted, client_id, version) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        version_parent_id = self._normalize_nullable_text(version_parent_id)
        params: tuple[str, str, str, int, str | None, str, str, bool | int, str, int]
        if self.backend_type == BackendType.POSTGRESQL:
            params = (
                final_id,
                session_name,
                payload_json,
                schema_version,
                version_parent_id,
                now,
                now,
                False,
                self.client_id,
                1,
            )
        else:
            params = (
                final_id,
                session_name,
                payload_json,
                schema_version,
                version_parent_id,
                now,
                now,
                0,
                self.client_id,
                1,
            )
        try:
            with self.transaction() as conn:
                conn.execute(query, params)
                logger.info("Added writing session '{}' with ID: {}.", session_name, final_id)
                return final_id
        except sqlite3.IntegrityError as e:
            msg = str(e).lower()
            if "unique constraint failed: writing_sessions.id" in msg:
                raise ConflictError(  # noqa: TRY003
                    f"Session with ID '{final_id}' already exists.",
                    entity="writing_sessions",
                    entity_id=final_id,
                ) from e
            raise CharactersRAGDBError(f"Database integrity error adding writing session: {e}") from e  # noqa: TRY003
        except BackendDatabaseError as exc:
            msg = str(exc).lower()
            if "duplicate key" in msg or "unique constraint" in msg:
                raise ConflictError(  # noqa: TRY003
                    f"Session with ID '{final_id}' already exists.",
                    entity="writing_sessions",
                    entity_id=final_id,
                ) from exc
            raise CharactersRAGDBError(f"Backend error adding writing session: {exc}") from exc  # noqa: TRY003

    def get_writing_session(self, session_id: str, include_deleted: bool = False) -> dict[str, Any] | None:
        """
        Fetch a writing session by ID.

        Args:
            session_id: The session UUID.
            include_deleted: Whether to include soft-deleted records.

        Returns:
            The session record with a deserialized "payload", or None if not found.

        Raises:
            CharactersRAGDBError: For database errors.
        """
        deleted_clause = "" if include_deleted else "AND deleted = 0"
        query = f"SELECT * FROM writing_sessions WHERE id = ? {deleted_clause}"  # nosec B608
        try:
            cursor = self.execute_query(query, (session_id,))
            row = cursor.fetchone()
            if not row:
                return None
            item = self._deserialize_row_fields(row, ["payload_json"])
            if not item:
                return None
            item["payload"] = item.pop("payload_json", None)
            return item  # noqa: TRY300
        except CharactersRAGDBError:  # noqa: TRY203
            raise

    def list_writing_sessions(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        """
        List non-deleted writing sessions with pagination.

        Args:
            limit: Maximum number of sessions to return.
            offset: Number of sessions to skip.

        Returns:
            A list of session summaries (id, name, last_modified, version).

        Raises:
            CharactersRAGDBError: For database errors.
        """
        query = (
            "SELECT id, name, last_modified, version "
            "FROM writing_sessions WHERE deleted = 0 "
            "ORDER BY last_modified DESC LIMIT ? OFFSET ?"
        )
        try:
            cursor = self.execute_query(query, (limit, offset))
            return [dict(row) for row in cursor.fetchall()]
        except CharactersRAGDBError as exc:
            logger.error(f"Database error listing writing sessions: {exc}")
            raise

    def count_writing_sessions(self) -> int:
        """
        Return the count of non-deleted writing sessions.

        Returns:
            The number of active (non-deleted) sessions.

        Raises:
            CharactersRAGDBError: For database errors.
        """
        query = "SELECT COUNT(*) AS cnt FROM writing_sessions WHERE deleted = 0"
        try:
            cursor = self.execute_query(query)
            row = cursor.fetchone()
            return int(row["cnt"]) if row else 0
        except CharactersRAGDBError as exc:
            logger.error(f"Database error counting writing sessions: {exc}")
            raise

    def update_writing_session(
        self,
        session_id: str,
        update_data: dict[str, Any],
        expected_version: int,
    ) -> bool | None:
        """
        Update a writing session using optimistic locking.

        Args:
            session_id: The session UUID to update.
            update_data: Fields to update; payload can be provided as "payload" (dict)
                or "payload_json" (str-like).
            expected_version: The version the client expects to update.

        Returns:
            True if the update succeeds.

        Raises:
            InputError: If update_data is empty or payload is invalid.
            ConflictError: If the session is missing, deleted, or version-mismatched.
            CharactersRAGDBError: For database errors.
        """
        payload = update_data.get("payload")
        if isinstance(payload, dict):
            update_data = dict(update_data)
            update_data["payload_json"] = self._serialize_writing_payload(
                update_data.pop("payload"),
                "Session",
            )
        else:
            payload_json = update_data.get("payload_json")
            if payload_json is not None and not isinstance(payload_json, str):
                update_data = dict(update_data)
                update_data["payload_json"] = self._serialize_writing_payload(
                    payload_json,
                    "Session",
                )
        allowed_fields = ["name", "payload_json", "schema_version", "version_parent_id"]
        return self.update_generic_item(
            "writing_sessions",
            session_id,
            update_data,
            expected_version,
            allowed_fields,
            pk_col_name="id",
            owner_client_id=str(self.client_id),
        )

    def soft_delete_writing_session(self, session_id: str, expected_version: int) -> bool | None:
        """
        Soft-delete a writing session using optimistic locking.

        Args:
            session_id: The session UUID to soft-delete.
            expected_version: The version the client expects to delete.

        Returns:
            True if the session was deleted or already deleted.

        Raises:
            ConflictError: If the session is missing or version-mismatched.
            CharactersRAGDBError: For database errors.
        """
        return self.soft_delete_generic_item(
            "writing_sessions", session_id, expected_version, pk_col_name="id", owner_client_id=str(self.client_id),
        )

    def restore_writing_session(
        self,
        session_id: str,
        *,
        name: str,
        payload: dict,
        schema_version: int,
        version_parent_id: str | None,
    ) -> None:
        """Restore a soft-deleted writing session while preserving its ID."""
        existing = self.get_writing_session(session_id, include_deleted=True)
        if not existing:
            raise ConflictError(
                f"Session with ID '{session_id}' not found.",
                entity="writing_sessions",
                entity_id=session_id,
            )
        payload_json = json.dumps(payload, ensure_ascii=True)
        next_version = int(existing.get("version") or 1) + 1
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE writing_sessions
                   SET name = ?,
                       payload_json = ?,
                       schema_version = ?,
                       version_parent_id = ?,
                       deleted = 0,
                       last_modified = CURRENT_TIMESTAMP,
                       version = ?,
                       client_id = ?
                 WHERE id = ?
                """,
                (
                    name,
                    payload_json,
                    int(schema_version),
                    version_parent_id,
                    next_version,
                    self.client_id,
                    session_id,
                ),
            )

    def import_writing_snapshot(
        self,
        *,
        mode: str,
        sessions: list[dict[str, Any]],
        templates: list[dict[str, Any]],
        themes: list[dict[str, Any]],
    ) -> dict[str, int]:
        """Atomically import a writing snapshot (sessions, templates, themes).

        All operations execute on a single connection within one transaction
        so a failure mid-import triggers a full rollback.

        Args:
            mode: ``"merge"`` or ``"replace"``.
            sessions: List of session dicts with keys: name, payload, schema_version,
                      id (optional), version_parent_id (optional).
            templates: List of template dicts with keys: name, payload, schema_version,
                       version_parent_id (optional), is_default (optional).
            themes: List of theme dicts with keys: name, class_name, css, schema_version,
                    version_parent_id (optional), is_default (optional), order_index (optional).

        Returns:
            Dict with counts: ``{"sessions": N, "templates": N, "themes": N}``.
        """
        now = self._get_current_utc_timestamp_iso()
        imported = {"sessions": 0, "templates": 0, "themes": 0}

        with self.transaction() as conn:
            # --- replace mode: soft-delete all existing items ---
            if mode == "replace":
                conn.execute(
                    "UPDATE writing_sessions SET deleted = 1, last_modified = ?, client_id = ? "
                    "WHERE deleted = 0",
                    (now, self.client_id),
                )
                conn.execute(
                    "UPDATE writing_templates SET deleted = 1, last_modified = ?, client_id = ? "
                    "WHERE deleted = 0",
                    (now, self.client_id),
                )
                conn.execute(
                    "UPDATE writing_themes SET deleted = 1, last_modified = ?, client_id = ? "
                    "WHERE deleted = 0",
                    (now, self.client_id),
                )

            # --- sessions ---
            for s in sessions:
                s_name = self._normalize_writing_name(s["name"], "Session")
                s_payload = json.dumps(s["payload"], ensure_ascii=True)
                s_schema = int(s.get("schema_version") or 1)
                s_vp = self._normalize_nullable_text(s.get("version_parent_id"))
                s_id = (s.get("id") or "").strip() or None

                if s_id:
                    row = conn.execute(
                        "SELECT version, deleted FROM writing_sessions WHERE id = ?",
                        (s_id,),
                    ).fetchone()
                    if row is not None:
                        cur_ver = int(row[0] if isinstance(row, (list, tuple)) else row["version"])
                        is_deleted = bool(row[1] if isinstance(row, (list, tuple)) else row["deleted"])
                        if is_deleted:
                            conn.execute(
                                "UPDATE writing_sessions SET name=?, payload_json=?, schema_version=?, "
                                "version_parent_id=?, deleted=0, last_modified=?, version=?, client_id=? "
                                "WHERE id=?",
                                (s_name, s_payload, s_schema, s_vp, now, cur_ver + 1, self.client_id, s_id),
                            )
                        else:
                            conn.execute(
                                "UPDATE writing_sessions SET name=?, payload_json=?, schema_version=?, "
                                "version_parent_id=?, last_modified=?, version=?, client_id=? "
                                "WHERE id=?",
                                (s_name, s_payload, s_schema, s_vp, now, cur_ver + 1, self.client_id, s_id),
                            )
                    else:
                        conn.execute(
                            "INSERT INTO writing_sessions "
                            "(id, name, payload_json, schema_version, version_parent_id, "
                            "created_at, last_modified, deleted, client_id, version) "
                            "VALUES (?,?,?,?,?,?,?,0,?,1)",
                            (s_id, s_name, s_payload, s_schema, s_vp, now, now, self.client_id),
                        )
                else:
                    new_id = self._generate_uuid()
                    conn.execute(
                        "INSERT INTO writing_sessions "
                        "(id, name, payload_json, schema_version, version_parent_id, "
                        "created_at, last_modified, deleted, client_id, version) "
                        "VALUES (?,?,?,?,?,?,?,0,?,1)",
                        (new_id, s_name, s_payload, s_schema, s_vp, now, now, self.client_id),
                    )
                imported["sessions"] += 1

            # --- templates ---
            for t in templates:
                t_name = self._normalize_writing_name(t["name"], "Template")
                t_payload = json.dumps(t["payload"], ensure_ascii=True)
                t_schema = int(t.get("schema_version") or 1)
                t_vp = self._normalize_nullable_text(t.get("version_parent_id"))
                t_default = 1 if t.get("is_default") else 0

                row = conn.execute(
                    "SELECT id, version FROM writing_templates WHERE name = ?",
                    (t_name,),
                ).fetchone()
                if row is not None:
                    template_id = int(row[0] if isinstance(row, (list, tuple)) else row["id"])
                    cur_ver = int(row[1] if isinstance(row, (list, tuple)) else row["version"])
                    conn.execute(
                        "UPDATE writing_templates SET payload_json=?, schema_version=?, "
                        "version_parent_id=?, is_default=?, deleted=0, last_modified=?, version=?, client_id=? "
                        "WHERE id=?",
                        (t_payload, t_schema, t_vp, t_default, now, cur_ver + 1, self.client_id, template_id),
                    )
                else:
                    conn.execute(
                        "INSERT INTO writing_templates "
                        "(name, payload_json, schema_version, version_parent_id, is_default, "
                        "created_at, last_modified, deleted, client_id, version) "
                        "VALUES (?,?,?,?,?,?,?,0,?,1)",
                        (t_name, t_payload, t_schema, t_vp, t_default, now, now, self.client_id),
                    )
                imported["templates"] += 1

            # --- themes ---
            for th in themes:
                th_name = self._normalize_writing_name(th["name"], "Theme")
                th_class = str(th.get("class_name") or "").strip()
                th_css = str(th.get("css") or "").strip()
                th_schema = int(th.get("schema_version") or 1)
                th_vp = self._normalize_nullable_text(th.get("version_parent_id"))
                th_default = 1 if th.get("is_default") else 0
                th_order = int(th.get("order_index") or 0)

                row = conn.execute(
                    "SELECT id, version FROM writing_themes WHERE name = ?",
                    (th_name,),
                ).fetchone()
                if row is not None:
                    theme_id = int(row[0] if isinstance(row, (list, tuple)) else row["id"])
                    cur_ver = int(row[1] if isinstance(row, (list, tuple)) else row["version"])
                    conn.execute(
                        "UPDATE writing_themes SET class_name=?, css=?, schema_version=?, "
                        "version_parent_id=?, is_default=?, order_index=?, deleted=0, last_modified=?, "
                        "version=?, client_id=? WHERE id=?",
                        (th_class, th_css, th_schema, th_vp, th_default, th_order, now,
                         cur_ver + 1, self.client_id, theme_id),
                    )
                else:
                    conn.execute(
                        "INSERT INTO writing_themes "
                        "(name, class_name, css, schema_version, version_parent_id, is_default, "
                        "order_index, created_at, last_modified, deleted, client_id, version) "
                        "VALUES (?,?,?,?,?,?,?,?,?,0,?,1)",
                        (th_name, th_class, th_css, th_schema, th_vp, th_default, th_order,
                         now, now, self.client_id),
                    )
                imported["themes"] += 1

        return imported

    def clone_writing_session(self, session_id: str, *, name: str | None = None) -> dict[str, Any]:
        """
        Clone a writing session, optionally renaming the copy.

        Args:
            session_id: The source session UUID to clone.
            name: Optional name for the cloned session.

        Returns:
            The newly created session record.

        Raises:
            ConflictError: If the source session does not exist.
            CharactersRAGDBError: If the cloned session cannot be retrieved.
        """
        existing = self.get_writing_session(session_id)
        if not existing:
            raise ConflictError("Writing session not found.", entity="writing_sessions", entity_id=session_id)  # noqa: TRY003
        clone_name = self._normalize_writing_name(name or f"{existing['name']} (copy)", "Session")
        payload = existing.get("payload") or {}
        schema_version = int(existing.get("schema_version") or 1)
        new_id = self.add_writing_session(
            name=clone_name,
            payload=payload,
            schema_version=schema_version,
            version_parent_id=session_id,
        )
        cloned = self.get_writing_session(new_id)
        if not cloned:
            raise CharactersRAGDBError("Cloned session not found after creation.")  # noqa: TRY003
        return cloned

    def add_writing_template(
        self,
        name: str,
        payload: dict[str, Any],
        *,
        schema_version: int = 1,
        version_parent_id: str | None = None,
        is_default: bool = False,
    ) -> int | None:
        """
        Create a writing template for the Writing Playground.

        Args:
            name: Template name.
            payload: Template payload to store; will be JSON-serialized.
            schema_version: Payload schema version (must be >= 1).
            version_parent_id: Optional parent template ID for versioning.
            is_default: Whether the template should be marked as default.

        Returns:
            The template ID for the newly created record.

        Raises:
            InputError: If inputs are invalid or payload cannot be serialized.
            ConflictError: If a template with the same name already exists.
            CharactersRAGDBError: For database errors.
        """
        if not isinstance(schema_version, int) or schema_version < 1:
            raise InputError("Template schema_version must be an integer >= 1.")  # noqa: TRY003
        template_name = self._normalize_writing_name(name, "Template")
        payload_json = self._serialize_writing_payload(payload, "Template")
        item_data = {
            "payload_json": payload_json,
            "schema_version": schema_version,
            "version_parent_id": self._normalize_nullable_text(version_parent_id),
            "is_default": bool(is_default),
        }
        other_fields_map = {
            "payload_json": "payload_json",
            "schema_version": "schema_version",
            "version_parent_id": "version_parent_id",
            "is_default": "is_default",
        }
        return self.add_generic_item(
            "writing_templates", "name", item_data, template_name, other_fields_map, owner_client_id=str(self.client_id),
        )

    def get_writing_template_by_name(self, name: str) -> dict[str, Any] | None:
        """
        Fetch a writing template by name.

        Args:
            name: Template name.

        Returns:
            The template record with a deserialized "payload", or None if not found.

        Raises:
            CharactersRAGDBError: For database errors.
        """
        template_name = self._normalize_writing_name(name, "Template")
        row = self.get_generic_item_by_unique_text(
            "writing_templates", "name", template_name, owner_client_id=str(self.client_id),
        )
        if not row:
            return None
        item = dict(row)
        payload_json = item.get("payload_json")
        if isinstance(payload_json, str):
            try:
                item["payload"] = json.loads(payload_json)
            except json.JSONDecodeError:
                item["payload"] = None
        else:
            item["payload"] = None
        item.pop("payload_json", None)
        return item

    def list_writing_templates(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        """
        List non-deleted writing templates with pagination.

        Args:
            limit: Maximum number of templates to return.
            offset: Number of templates to skip.

        Returns:
            A list of template records with deserialized "payload".

        Raises:
            CharactersRAGDBError: For database errors.
        """
        query = (
            "SELECT * FROM writing_templates WHERE deleted = 0 "
            "ORDER BY name ASC LIMIT ? OFFSET ?"
        )
        try:
            cursor = self.execute_query(query, (limit, offset))
            items = []
            for row in cursor.fetchall():
                item = dict(row)
                payload_json = item.get("payload_json")
                if isinstance(payload_json, str):
                    try:
                        item["payload"] = json.loads(payload_json)
                    except json.JSONDecodeError:
                        item["payload"] = None
                else:
                    item["payload"] = None
                item.pop("payload_json", None)
                items.append(item)
            return items  # noqa: TRY300
        except CharactersRAGDBError as exc:
            logger.error(f"Database error listing writing templates: {exc}")
            raise

    def count_writing_templates(self) -> int:
        """
        Return the count of non-deleted writing templates.

        Returns:
            The number of active (non-deleted) templates.

        Raises:
            CharactersRAGDBError: For database errors.
        """
        query = "SELECT COUNT(*) AS cnt FROM writing_templates WHERE deleted = 0"
        try:
            cursor = self.execute_query(query)
            row = cursor.fetchone()
            return int(row["cnt"]) if row else 0
        except CharactersRAGDBError as exc:
            logger.error(f"Database error counting writing templates: {exc}")
            raise

    def update_writing_template(
        self,
        name: str,
        update_data: dict[str, Any],
        expected_version: int,
    ) -> bool | None:
        """
        Update a writing template using optimistic locking.

        Args:
            name: Template name to update.
            update_data: Fields to update; payload can be provided as "payload" (dict)
                or "payload_json" (str-like).
            expected_version: The version the client expects to update.

        Returns:
            True if the update succeeds.

        Raises:
            InputError: If update_data is empty or payload is invalid.
            ConflictError: If the template is missing, deleted, or version-mismatched.
            CharactersRAGDBError: For database errors.
        """
        template_name = self._normalize_writing_name(name, "Template")
        payload = update_data.get("payload")
        if isinstance(payload, dict):
            update_data = dict(update_data)
            update_data["payload_json"] = self._serialize_writing_payload(
                update_data.pop("payload"),
                "Template",
            )
        else:
            payload_json = update_data.get("payload_json")
            if payload_json is not None and not isinstance(payload_json, str):
                update_data = dict(update_data)
                update_data["payload_json"] = self._serialize_writing_payload(
                    payload_json,
                    "Template",
                )
        allowed_fields = ["name", "payload_json", "schema_version", "version_parent_id", "is_default"]
        return self.update_generic_item(
            "writing_templates",
            template_name,
            update_data,
            expected_version,
            allowed_fields,
            pk_col_name="name",
            unique_col_name_in_data="name",
            owner_client_id=str(self.client_id),
        )

    def soft_delete_writing_template(self, name: str, expected_version: int) -> bool | None:
        """
        Soft-delete a writing template using optimistic locking.

        Args:
            name: Template name to delete.
            expected_version: The version the client expects to delete.

        Returns:
            True if the template was deleted or already deleted.

        Raises:
            ConflictError: If the template is missing or version-mismatched.
            CharactersRAGDBError: For database errors.
        """
        template_name = self._normalize_writing_name(name, "Template")
        return self.soft_delete_generic_item(
            "writing_templates", template_name, expected_version, pk_col_name="name", owner_client_id=str(self.client_id),
        )

    def add_writing_theme(
        self,
        name: str,
        *,
        class_name: str | None = None,
        css: str | None = None,
        schema_version: int = 1,
        version_parent_id: str | None = None,
        is_default: bool = False,
        order_index: int = 0,
    ) -> int | None:
        """
        Create a writing theme for the Writing Playground.

        Args:
            name: Theme name.
            class_name: Optional CSS class name for the theme.
            css: Optional raw CSS string.
            schema_version: Theme schema version (must be >= 1).
            version_parent_id: Optional parent theme ID for versioning.
            is_default: Whether the theme should be marked as default.
            order_index: Ordering index for theme lists.

        Returns:
            The theme ID for the newly created record.

        Raises:
            InputError: If inputs are invalid.
            ConflictError: If a theme with the same name already exists.
            CharactersRAGDBError: For database errors.
        """
        if not isinstance(schema_version, int) or schema_version < 1:
            raise InputError("Theme schema_version must be an integer >= 1.")  # noqa: TRY003
        theme_name = self._normalize_writing_name(name, "Theme")
        if order_index is None:
            order_index = 0
        item_data = {
            "class_name": self._normalize_nullable_text(class_name),
            "css": css,
            "schema_version": schema_version,
            "version_parent_id": self._normalize_nullable_text(version_parent_id),
            "is_default": bool(is_default),
            "order_index": int(order_index),
        }
        other_fields_map = {
            "class_name": "class_name",
            "css": "css",
            "schema_version": "schema_version",
            "version_parent_id": "version_parent_id",
            "is_default": "is_default",
            "order_index": "order_index",
        }
        return self.add_generic_item(
            "writing_themes", "name", item_data, theme_name, other_fields_map, owner_client_id=str(self.client_id),
        )

    def get_writing_theme_by_name(self, name: str) -> dict[str, Any] | None:
        """
        Fetch a writing theme by name.

        Args:
            name: Theme name.

        Returns:
            The theme record, or None if not found.

        Raises:
            CharactersRAGDBError: For database errors.
        """
        theme_name = self._normalize_writing_name(name, "Theme")
        row = self.get_generic_item_by_unique_text(
            "writing_themes", "name", theme_name, owner_client_id=str(self.client_id),
        )
        return dict(row) if row else None

    def list_writing_themes(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        """
        List non-deleted writing themes ordered by sort index.

        Args:
            limit: Maximum number of themes to return.
            offset: Number of themes to skip.

        Returns:
            A list of theme records.

        Raises:
            CharactersRAGDBError: For database errors.
        """
        query = (
            "SELECT * FROM writing_themes WHERE deleted = 0 "
            "ORDER BY order_index ASC, name ASC LIMIT ? OFFSET ?"
        )
        try:
            cursor = self.execute_query(query, (limit, offset))
            return [dict(row) for row in cursor.fetchall()]
        except CharactersRAGDBError as exc:
            logger.error(f"Database error listing writing themes: {exc}")
            raise

    def count_writing_themes(self) -> int:
        """
        Return the count of non-deleted writing themes.

        Returns:
            The number of active (non-deleted) themes.

        Raises:
            CharactersRAGDBError: For database errors.
        """
        query = "SELECT COUNT(*) AS cnt FROM writing_themes WHERE deleted = 0"
        try:
            cursor = self.execute_query(query)
            row = cursor.fetchone()
            return int(row["cnt"]) if row else 0
        except CharactersRAGDBError as exc:
            logger.error(f"Database error counting writing themes: {exc}")
            raise

    def update_writing_theme(
        self,
        name: str,
        update_data: dict[str, Any],
        expected_version: int,
    ) -> bool | None:
        """
        Update a writing theme using optimistic locking.

        Args:
            name: Theme name to update.
            update_data: Fields to update.
            expected_version: The version the client expects to update.

        Returns:
            True if the update succeeds.

        Raises:
            InputError: If update_data is empty.
            ConflictError: If the theme is missing, deleted, or version-mismatched.
            CharactersRAGDBError: For database errors.
        """
        theme_name = self._normalize_writing_name(name, "Theme")
        allowed_fields = [
            "name",
            "class_name",
            "css",
            "schema_version",
            "version_parent_id",
            "is_default",
            "order_index",
        ]
        return self.update_generic_item(
            "writing_themes",
            theme_name,
            update_data,
            expected_version,
            allowed_fields,
            pk_col_name="name",
            unique_col_name_in_data="name",
            owner_client_id=str(self.client_id),
        )

    def soft_delete_writing_theme(self, name: str, expected_version: int) -> bool | None:
        """
        Soft-delete a writing theme using optimistic locking.

        Args:
            name: Theme name to delete.
            expected_version: The version the client expects to delete.

        Returns:
            True if the theme was deleted or already deleted.

        Raises:
            ConflictError: If the theme is missing or version-mismatched.
            CharactersRAGDBError: For database errors.
        """
        theme_name = self._normalize_writing_name(name, "Theme")
        return self.soft_delete_generic_item(
            "writing_themes", theme_name, expected_version, pk_col_name="name", owner_client_id=str(self.client_id),
        )

    # --- Writing Wordcloud Methods ---
    def _normalize_wordcloud_status(self, status: str) -> str:
        """
        Normalize and validate a wordcloud status value.

        Allowed values: queued, running, ready, failed.
        """
        if not status or not str(status).strip():
            raise InputError("Wordcloud status cannot be empty.")  # noqa: TRY003
        normalized = str(status).strip().lower()
        if normalized not in {"queued", "running", "ready", "failed"}:
            raise InputError(f"Invalid wordcloud status: {status}.")  # noqa: TRY003
        return normalized

    def add_writing_wordcloud_job(
        self,
        wordcloud_id: str,
        options: dict[str, Any],
        *,
        input_chars: int,
        status: str = "queued",
    ) -> None:
        """
        Create or reset a writing wordcloud job entry.

        Args:
            wordcloud_id: Deterministic cache key (hash).
            options: Wordcloud options payload.
            input_chars: Character count of input text.
            status: Initial status (queued by default).
        """
        if not wordcloud_id or not str(wordcloud_id).strip():
            raise InputError("Wordcloud ID cannot be empty.")  # noqa: TRY003
        normalized_status = self._normalize_wordcloud_status(status)
        options_json = self._serialize_json_payload(options, "Wordcloud options")
        now = self._get_current_utc_timestamp_iso()
        query = (
            "INSERT INTO writing_wordclouds "
            "(id, status, options_json, input_chars, created_at, last_modified, client_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET "
            "status=excluded.status, "
            "options_json=excluded.options_json, "
            "input_chars=excluded.input_chars, "
            "words_json=NULL, "
            "meta_json=NULL, "
            "error=NULL, "
            "last_modified=excluded.last_modified, "
            "client_id=excluded.client_id"
        )
        params = (
            str(wordcloud_id),
            normalized_status,
            options_json,
            int(input_chars),
            now,
            now,
            self.client_id,
        )
        try:
            self.execute_query(query, params, commit=True)
        except CharactersRAGDBError:
            raise
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            raise CharactersRAGDBError(f"Failed to create wordcloud job: {exc}") from exc  # noqa: TRY003

    def get_writing_wordcloud(self, wordcloud_id: str) -> dict[str, Any] | None:
        """
        Fetch a wordcloud job by ID.

        Returns the row with JSON fields deserialized (options, words, meta).
        """
        if not wordcloud_id or not str(wordcloud_id).strip():
            raise InputError("Wordcloud ID cannot be empty.")  # noqa: TRY003
        query = "SELECT * FROM writing_wordclouds WHERE id = ?"
        try:
            cursor = self.execute_query(query, (str(wordcloud_id),))
            row = cursor.fetchone()
            if not row:
                return None
            item = self._deserialize_row_fields(row, ["options_json", "words_json", "meta_json"])
            if not item:
                return None
            item["options"] = item.pop("options_json", None)
            item["words"] = item.pop("words_json", None)
            item["meta"] = item.pop("meta_json", None)
            return item  # noqa: TRY300
        except CharactersRAGDBError:
            raise
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            raise CharactersRAGDBError(f"Failed to fetch wordcloud job: {exc}") from exc  # noqa: TRY003

    def _update_writing_wordcloud_fields(self, wordcloud_id: str, update_data: dict[str, Any]) -> None:
        if not update_data:
            raise InputError("No data provided for wordcloud update.")  # noqa: TRY003
        allowed_fields = {
            "status",
            "options_json",
            "words_json",
            "meta_json",
            "error",
            "input_chars",
        }
        now = self._get_current_utc_timestamp_iso()
        fields_sql: list[str] = []
        params: list[Any] = []
        for key, value in update_data.items():
            if key not in allowed_fields:
                continue
            fields_sql.append(f"{key} = ?")
            params.append(value)
        if not fields_sql:
            raise InputError("No valid fields provided for wordcloud update.")  # noqa: TRY003
        fields_sql.extend(["last_modified = ?", "client_id = ?"])
        params.extend([now, self.client_id, str(wordcloud_id)])
        query = f"UPDATE writing_wordclouds SET {', '.join(fields_sql)} WHERE id = ?"  # nosec B608
        try:
            cursor = self.execute_query(query, tuple(params), commit=True)
            if getattr(cursor, "rowcount", 0) == 0:
                raise ConflictError("Wordcloud job not found.", entity="writing_wordclouds", entity_id=wordcloud_id)  # noqa: TRY003
        except CharactersRAGDBError:
            raise
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            raise CharactersRAGDBError(f"Failed to update wordcloud job: {exc}") from exc  # noqa: TRY003

    def set_writing_wordcloud_status(self, wordcloud_id: str, status: str, error: str | None = None) -> None:
        """Update wordcloud job status (and optional error)."""
        normalized_status = self._normalize_wordcloud_status(status)
        update_data: dict[str, Any] = {"status": normalized_status, "error": error}
        self._update_writing_wordcloud_fields(wordcloud_id, update_data)

    def set_writing_wordcloud_result(
        self,
        wordcloud_id: str,
        *,
        status: str,
        words: list[dict[str, Any]] | None = None,
        meta: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        """Persist wordcloud results and status."""
        normalized_status = self._normalize_wordcloud_status(status)
        update_data: dict[str, Any] = {"status": normalized_status, "error": error}
        if words is not None:
            update_data["words_json"] = self._serialize_json_payload(words, "Wordcloud result")
        if meta is not None:
            update_data["meta_json"] = self._serialize_json_payload(meta, "Wordcloud meta")
        self._update_writing_wordcloud_fields(wordcloud_id, update_data)

    def get_character_version_history(
        self,
        character_id: int,
        limit: int = 50,
        *,
        versions: tuple[int, ...] | None = None,
    ) -> list[dict[str, Any]]:
        """List up to limit changes newest first. A version filter keeps only its latest change per version."""
        if not isinstance(character_id, int) or character_id <= 0:
            raise InputError("character_id must be a positive integer.")  # noqa: TRY003
        if not isinstance(limit, int) or limit <= 0:
            raise InputError("limit must be a positive integer.")  # noqa: TRY003

        entity_col = "entity_id"
        try:
            cols = {c.get("name") for c in self.backend.get_table_info("sync_log")}
            if "entity_uuid" in cols and "entity_id" not in cols:
                entity_col = "entity_uuid"
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(
                "sync_log column introspection failed for character history: {}",
                exc,
            )

        entity_filter = f"entity = ? AND {entity_col} = ?"
        params: list[Any] = ["character_cards", str(character_id)]
        if versions is not None:
            if not versions:
                return []
            if any(not isinstance(version, int) or version < 1 for version in versions):
                raise InputError("versions must contain positive integers.")
            placeholders = ", ".join("?" for _ in versions)
            # The latest change wins when a retained version has several log rows.
            entity_filter = (
                f"change_id IN (SELECT MAX(change_id) FROM sync_log WHERE {entity_filter} "  # nosec B608
                f"AND version IN ({placeholders}) GROUP BY version)"
            )
            params.extend(versions)
        query = (
            "SELECT change_id, operation, timestamp, client_id, version, payload "  # nosec B608
            f"FROM sync_log WHERE {entity_filter} ORDER BY change_id DESC LIMIT ?"
        )

        try:
            cursor = self.execute_query(query, (*params, limit))
            entries: list[dict[str, Any]] = []
            for row in cursor.fetchall():
                entry = dict(row)
                payload_value = entry.get("payload")
                if isinstance(payload_value, str):
                    try:
                        entry["payload"] = json.loads(payload_value)
                    except json.JSONDecodeError:
                        logger.warning(
                            "Failed to decode character history payload for change_id {}.",
                            entry.get("change_id"),
                        )
                        entry["payload"] = {}
                elif payload_value is None:
                    entry["payload"] = {}
                entries.append(entry)
            return entries  # noqa: TRY300
        except CharactersRAGDBError:
            raise
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            logger.error(
                "Error retrieving character version history for {}: {}",
                character_id,
                exc,
            )
            raise CharactersRAGDBError(
                f"Failed to retrieve character version history: {exc}"
            ) from exc  # noqa: TRY003

    # --- Sync Log Methods ---
    def get_sync_log_entries(self, since_change_id: int = 0, limit: int | None = None,
                             entity_type: str | None = None) -> list[dict[str, Any]]:
        """Retrieves sync log entries newer than a given change_id, optionally filtered by entity type."""
        query_parts = ["SELECT * FROM sync_log WHERE change_id > ?"]
        params_list: list[Any] = [since_change_id]

        if entity_type:
            query_parts.append("AND entity = ?")
            params_list.append(entity_type)

        query_parts.append("ORDER BY change_id ASC")
        if limit is not None:
            query_parts.append("LIMIT ?")
            params_list.append(limit)

        query = " ".join(query_parts)

        try:
            cursor = self.execute_query(query, tuple(params_list), read_only=True)
            results = []
            for row in cursor.fetchall():
                entry = dict(row)
                try:
                    entry['payload'] = json.loads(entry['payload']) if entry['payload'] is not None else None
                except json.JSONDecodeError:
                    logger.warning(
                        f"Failed to decode JSON payload for sync_log ID {entry['change_id']}. Payload: {entry['payload'][:100]}")
                    entry['payload'] = None  # Or keep as string, depending on consumer needs
                results.append(entry)
            return results  # noqa: TRY300
        except CharactersRAGDBError as e:
            logger.error(f"Error fetching sync log entries: {e}")
            raise

    def get_latest_sync_log_change_id(self) -> int:
        """Returns the highest change_id from the sync_log table."""
        query = "SELECT MAX(change_id) as max_id FROM sync_log"
        try:
            cursor = self.execute_query(query, read_only=True)
            row = cursor.fetchone()
            return row['max_id'] if row and row['max_id'] is not None else 0
        except CharactersRAGDBError as e:
            logger.error(f"Error fetching latest sync log change_id: {e}")
            raise

    # --- Chat Grammar Methods ---
    def ensure_chat_grammars_table(self, *, connection: Any | None = None) -> None:
        """Initialize the grammar library and upgrade older per-user databases."""
        postgres = self.backend_type == BackendType.POSTGRESQL
        if connection is not None:
            conn = (
                connection
                if not postgres or isinstance(connection, BackendConnectionWrapper)
                else BackendConnectionWrapper(self, connection, self.backend, operation_owned=False)
            )
            _ensure_chat_grammars_table_on_connection(conn, postgres=postgres)
            return
        if postgres:
            backend = self.backend
            with backend.transaction() as raw_conn:
                conn = BackendConnectionWrapper(self, raw_conn, backend, operation_owned=False)
                _ensure_chat_grammars_table_on_connection(conn, postgres=True)
            return
        with self.transaction() as conn:
            _ensure_chat_grammars_table_on_connection(conn, postgres=False)

    @staticmethod
    def _normalize_chat_grammar_name(name: str) -> str:
        value = str(name or "").strip()
        if not value:
            raise InputError("Chat grammar name is required.")  # noqa: TRY003
        if len(value) > 255:
            raise InputError("Chat grammar name must be 255 characters or fewer.")  # noqa: TRY003
        return value

    @staticmethod
    def _normalize_chat_grammar_text(grammar_text: str) -> str:
        value = str(grammar_text or "").strip()
        if not value:
            raise InputError("Chat grammar text is required.")  # noqa: TRY003
        return value

    @staticmethod
    def _normalize_chat_grammar_validation_status(value: Any) -> str:
        normalized = str(value or "unchecked").strip().lower()
        if normalized not in _CHAT_GRAMMAR_VALIDATION_STATUSES:
            raise InputError("Chat grammar validation_status is invalid.")  # noqa: TRY003
        return normalized

    def _chat_grammar_from_row(self, row: Any) -> dict[str, Any] | None:
        if row is None:
            return None
        record = dict(row)
        return {
            "id": record.get("id"),
            "name": record.get("name"),
            "description": record.get("description"),
            "grammar_text": record.get("grammar_text"),
            "validation_status": record.get("validation_status"),
            "validation_error": record.get("validation_error"),
            "last_validated_at": record.get("last_validated_at"),
            "is_archived": bool(record.get("is_archived")),
            "created_at": record.get("created_at"),
            "updated_at": record.get("last_modified"),
            "last_modified": record.get("last_modified"),
            "deleted": bool(record.get("deleted")),
            "client_id": record.get("client_id"),
            "version": int(record.get("version") or 1),
        }

    def insert_chat_grammar(self, grammar_data: dict[str, Any]) -> str:
        """Create a saved chat grammar for the current client and return its ID."""
        name = self._normalize_chat_grammar_name(str(grammar_data.get("name") or ""))
        grammar_text = self._normalize_chat_grammar_text(str(grammar_data.get("grammar_text") or ""))
        description = grammar_data.get("description")
        validation_status = self._normalize_chat_grammar_validation_status(
            grammar_data.get("validation_status")
        )
        grammar_id = str(grammar_data.get("id") or uuid.uuid4())
        now = self._get_current_utc_timestamp_iso()
        active_value = False if self.backend_type == BackendType.POSTGRESQL else 0

        with self.transaction() as conn:
            existing = conn.execute(
                """
                SELECT id FROM chat_grammars
                 WHERE client_id = ? AND deleted = ? AND LOWER(name) = LOWER(?)
                 LIMIT 1
                """,
                (self.client_id, active_value, name),
            ).fetchone()
            if existing is not None:
                raise ConflictError("Chat grammar name already exists.", entity="chat_grammars", entity_id=name)  # noqa: TRY003

            conn.execute(
                """
                INSERT INTO chat_grammars (
                    id, name, description, grammar_text, validation_status,
                    is_archived, created_at, last_modified, deleted, client_id, version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    grammar_id,
                    name,
                    str(description) if description is not None else None,
                    grammar_text,
                    validation_status,
                    False if self.backend_type == BackendType.POSTGRESQL else 0,
                    now,
                    now,
                    active_value,
                    self.client_id,
                    1,
                ),
            )
        return grammar_id

    def get_chat_grammar(
        self,
        grammar_id: str,
        *,
        include_archived: bool = False,
        include_deleted: bool = False,
    ) -> dict[str, Any] | None:
        """Return one saved chat grammar by ID for the current client."""
        conditions = ["id = ?", "client_id = ?"]
        params: list[Any] = [str(grammar_id), self.client_id]
        if not include_deleted:
            conditions.append("deleted = ?")
            params.append(False if self.backend_type == BackendType.POSTGRESQL else 0)
        if not include_archived:
            conditions.append("is_archived = ?")
            params.append(False if self.backend_type == BackendType.POSTGRESQL else 0)
        cursor = self.execute_query(
            f"""
            SELECT id, name, description, grammar_text, validation_status, validation_error, last_validated_at,
                   is_archived, created_at, last_modified, deleted, client_id, version
              FROM chat_grammars
             WHERE {' AND '.join(conditions)}
             LIMIT 1
            """,  # nosec B608
            tuple(params),
        )
        return self._chat_grammar_from_row(cursor.fetchone())

    def list_chat_grammars(
        self,
        *,
        include_archived: bool = False,
        include_deleted: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List saved chat grammars for the current client."""
        safe_limit = max(1, min(int(limit or 100), 500))
        safe_offset = max(0, int(offset or 0))
        conditions = ["client_id = ?"]
        params: list[Any] = [self.client_id]
        if not include_deleted:
            conditions.append("deleted = ?")
            params.append(False if self.backend_type == BackendType.POSTGRESQL else 0)
        if not include_archived:
            conditions.append("is_archived = ?")
            params.append(False if self.backend_type == BackendType.POSTGRESQL else 0)
        params.extend([safe_limit, safe_offset])
        cursor = self.execute_query(
            f"""
            SELECT id, name, description, grammar_text, validation_status, validation_error, last_validated_at,
                   is_archived, created_at, last_modified, deleted, client_id, version
              FROM chat_grammars
             WHERE {' AND '.join(conditions)}
             ORDER BY last_modified DESC, name ASC
             LIMIT ? OFFSET ?
            """,  # nosec B608
            tuple(params),
        )
        return [
            grammar
            for row in cursor.fetchall()
            if (grammar := self._chat_grammar_from_row(row)) is not None
        ]

    def count_chat_grammars(
        self,
        *,
        include_archived: bool = False,
        include_deleted: bool = False,
    ) -> int:
        """Count saved chat grammars for the current client."""
        conditions = ["client_id = ?"]
        params: list[Any] = [self.client_id]
        if not include_deleted:
            conditions.append("deleted = ?")
            params.append(False if self.backend_type == BackendType.POSTGRESQL else 0)
        if not include_archived:
            conditions.append("is_archived = ?")
            params.append(False if self.backend_type == BackendType.POSTGRESQL else 0)
        cursor = self.execute_query(
            f"SELECT COUNT(*) AS cnt FROM chat_grammars WHERE {' AND '.join(conditions)}",  # nosec B608
            tuple(params),
        )
        row = cursor.fetchone()
        return int(row["cnt"] if row else 0)

    def update_chat_grammar(
        self,
        grammar_id: str,
        updates: dict[str, Any],
        *,
        expected_version: int,
    ) -> bool:
        """Update a saved chat grammar using optimistic version checks."""
        return bool(update_chat_grammar_record(self, grammar_id, updates, expected_version=expected_version))

    def archive_chat_grammar(self, grammar_id: str, *, expected_version: int) -> dict[str, Any]:
        """Archive a grammar using the same version check as PATCH."""
        return update_chat_grammar_record(self, grammar_id, {"is_archived": True}, expected_version=expected_version)

    def delete_chat_grammar(
        self, grammar_id: str, *, expected_version: int, hard_delete: bool = False,
    ) -> bool:
        """Delete the requested owner and revision, retaining soft deletion by default."""
        params = (str(grammar_id), self.client_id, expected_version)
        with self.transaction() as conn:
            if hard_delete:
                row = conn.execute(
                    "DELETE FROM chat_grammars WHERE id = ? AND client_id = ? AND version = ? RETURNING id", params,
                ).fetchone()
            else:
                row = conn.execute(
                    "UPDATE chat_grammars SET deleted = TRUE, last_modified = ?, version = version + 1 "
                    "WHERE id = ? AND client_id = ? AND version = ? AND deleted = FALSE RETURNING id",
                    (self._get_current_utc_timestamp_iso(), *params),
                ).fetchone()
            if row is None:
                _raise_for_stale_chat_grammar(conn, self.client_id, grammar_id, expected_version)
            return row is not None

    # --- Prompt Preset Methods ---
    @staticmethod
    def _normalize_prompt_preset_id(preset_id: str) -> str:
        value = str(preset_id or "").strip()
        if not value:
            raise InputError("Prompt preset ID is required.")  # noqa: TRY003
        if len(value) > 128:
            raise InputError("Prompt preset ID must be 128 characters or fewer.")  # noqa: TRY003
        return value

    @staticmethod
    def _normalize_prompt_preset_name(name: str) -> str:
        value = str(name or "").strip()
        if not value:
            raise InputError("Prompt preset name is required.")  # noqa: TRY003
        if len(value) > 255:
            raise InputError("Prompt preset name must be 255 characters or fewer.")  # noqa: TRY003
        return value

    @staticmethod
    def _serialize_prompt_preset_order(section_order: list[str]) -> str:
        if not isinstance(section_order, list):
            raise InputError("Prompt preset section_order must be a list.")  # noqa: TRY003
        normalized = [item for item in section_order if isinstance(item, str) and item.strip()]
        return json.dumps(normalized, ensure_ascii=True)

    @staticmethod
    def _serialize_prompt_preset_templates(section_templates: dict[str, str]) -> str:
        if not isinstance(section_templates, dict):
            raise InputError("Prompt preset section_templates must be an object.")  # noqa: TRY003
        normalized = {
            str(key): value
            for key, value in section_templates.items()
            if isinstance(key, str) and isinstance(value, str)
        }
        return json.dumps(normalized, ensure_ascii=True)

    @staticmethod
    def _decode_prompt_preset_json(value: Any, default: Any) -> Any:
        if isinstance(value, str) and value.strip():
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return default
        return default

    def _prompt_preset_from_row(self, row: Any) -> dict[str, Any] | None:
        if row is None:
            return None
        record = dict(row)
        section_order = self._decode_prompt_preset_json(record.get("section_order_json"), [])
        section_templates = self._decode_prompt_preset_json(record.get("section_templates_json"), {})
        return {
            "preset_id": record.get("preset_id"),
            "name": record.get("name"),
            "section_order": section_order if isinstance(section_order, list) else [],
            "section_templates": section_templates if isinstance(section_templates, dict) else {},
            "created_at": record.get("created_at"),
            "updated_at": record.get("last_modified"),
            "last_modified": record.get("last_modified"),
            "client_id": record.get("client_id"),
            "version": record.get("version"),
        }

    def upsert_prompt_preset(
        self,
        *,
        preset_id: str,
        name: str,
        section_order: list[str],
        section_templates: dict[str, str],
        create_only: bool = False,
    ) -> bool:
        """Write a custom preset, rejecting existing IDs (including tombstones) for create-only calls."""
        preset_id_value = self._normalize_prompt_preset_id(preset_id)
        name_value = self._normalize_prompt_preset_name(name)
        section_order_json = self._serialize_prompt_preset_order(section_order)
        section_templates_json = self._serialize_prompt_preset_templates(section_templates)
        now = self._get_current_utc_timestamp_iso()
        active_value = False if self.backend_type == BackendType.POSTGRESQL else 0

        try:
            with self.transaction() as conn:
                inserted = conn.execute(
                    """
                    INSERT INTO prompt_presets (
                        preset_id,
                        name,
                        section_order_json,
                        section_templates_json,
                        created_at,
                        last_modified,
                        deleted,
                        client_id,
                        version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(preset_id) DO NOTHING
                    """,
                    (
                        preset_id_value,
                        name_value,
                        section_order_json,
                        section_templates_json,
                        now,
                        now,
                        active_value,
                        self.client_id,
                        1,
                    ),
                )
                if inserted.rowcount == 1:
                    return True
                if create_only:
                    raise ConflictError(
                        "Preset ID is already in use", entity="prompt_presets", entity_id=preset_id_value
                    )

                conn.execute(
                    """
                    UPDATE prompt_presets
                       SET name = ?, section_order_json = ?, section_templates_json = ?,
                           deleted = ?, last_modified = ?, client_id = ?, version = version + 1
                     WHERE preset_id = ?
                    """,
                    (
                        name_value, section_order_json, section_templates_json,
                        active_value, now, self.client_id, preset_id_value,
                    ),
                )
                return True
        except (sqlite3.IntegrityError, BackendDatabaseError) as exc:
            logger.error("Failed to upsert prompt preset '{}': {}", preset_id_value, exc)
            raise CharactersRAGDBError(f"Failed to upsert prompt preset '{preset_id_value}': {exc}") from exc  # noqa: TRY003

    def get_prompt_preset(self, preset_id: str) -> dict[str, Any] | None:
        """Return one active custom prompt preset by ID."""
        preset_id_value = self._normalize_prompt_preset_id(preset_id)
        active_value = False if self.backend_type == BackendType.POSTGRESQL else 0
        cursor = self.execute_query(
            """
            SELECT preset_id, name, section_order_json, section_templates_json,
                   created_at, last_modified, client_id, version
              FROM prompt_presets
             WHERE preset_id = ? AND deleted = ?
             LIMIT 1
            """,
            (preset_id_value, active_value),
        )
        return self._prompt_preset_from_row(cursor.fetchone())

    def list_prompt_presets(self) -> list[dict[str, Any]]:
        """List active custom prompt presets."""
        active_value = False if self.backend_type == BackendType.POSTGRESQL else 0
        cursor = self.execute_query(
            """
            SELECT preset_id, name, section_order_json, section_templates_json,
                   created_at, last_modified, client_id, version
              FROM prompt_presets
             WHERE deleted = ?
             ORDER BY last_modified DESC, preset_id ASC
            """,
            (active_value,),
        )
        return [
            preset
            for row in cursor.fetchall()
            if (preset := self._prompt_preset_from_row(row)) is not None
        ]

    def delete_prompt_preset(self, preset_id: str) -> bool:
        """Soft-delete a custom prompt preset."""
        preset_id_value = self._normalize_prompt_preset_id(preset_id)
        now = self._get_current_utc_timestamp_iso()
        active_value = False if self.backend_type == BackendType.POSTGRESQL else 0
        deleted_value = True if self.backend_type == BackendType.POSTGRESQL else 1

        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT version, deleted FROM prompt_presets WHERE preset_id = ?",
                (preset_id_value,),
            ).fetchone()
            if existing is None:
                return False
            record = dict(existing)
            if bool(record.get("deleted")):
                return True
            cursor = conn.execute(
                """
                UPDATE prompt_presets
                   SET deleted = ?,
                       last_modified = ?,
                       client_id = ?,
                       version = ?
                 WHERE preset_id = ? AND deleted = ?
                """,
                (
                    deleted_value,
                    now,
                    self.client_id,
                    int(record.get("version") or 1) + 1,
                    preset_id_value,
                    active_value,
                ),
            )
            return bool(getattr(cursor, "rowcount", 0))


def _ensure_chat_grammars_table_on_connection(conn: Any, *, postgres: bool) -> None:
    """Create or upgrade the chat_grammars table on an existing connection/transaction."""
    flag = "BOOLEAN NOT NULL DEFAULT FALSE" if postgres else "INTEGER NOT NULL DEFAULT 0"
    stamp = "TIMESTAMPTZ" if postgres else "TEXT"
    if postgres:
        ready = conn.execute("""
            SELECT count(*) = 2 AND to_regclass('idx_chat_grammars_client_active_updated') IS NOT NULL AS ready
            FROM pg_attribute WHERE attrelid = to_regclass('chat_grammars') AND NOT attisdropped
              AND attname IN ('validation_error', 'last_validated_at')
        """).fetchone()
        if ready and ready["ready"]:
            return
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('chat_grammars'), hashtext(current_schema()))")
    else:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(chat_grammars)")}
        if {"validation_error", "last_validated_at"} <= columns and any(
            row[1] == "idx_chat_grammars_client_active_updated"
            for row in conn.execute("PRAGMA index_list(chat_grammars)")
        ):
            return
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS chat_grammars(
            id TEXT PRIMARY KEY NOT NULL, name TEXT NOT NULL, description TEXT,
            grammar_text TEXT NOT NULL, validation_status TEXT NOT NULL DEFAULT 'unchecked',
            validation_error TEXT, last_validated_at {stamp}, is_archived {flag},
            created_at {stamp} NOT NULL DEFAULT CURRENT_TIMESTAMP,
            last_modified {stamp} NOT NULL DEFAULT CURRENT_TIMESTAMP, deleted {flag},
            client_id TEXT NOT NULL DEFAULT 'unknown', version INTEGER NOT NULL DEFAULT 1
        )
    """)
    if postgres:
        conn.execute("ALTER TABLE chat_grammars ADD COLUMN IF NOT EXISTS validation_error TEXT")
        conn.execute("ALTER TABLE chat_grammars ADD COLUMN IF NOT EXISTS last_validated_at TIMESTAMPTZ")
    else:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(chat_grammars)")}
        if "validation_error" not in columns:
            conn.execute("ALTER TABLE chat_grammars ADD COLUMN validation_error TEXT")
        if "last_validated_at" not in columns:
            conn.execute("ALTER TABLE chat_grammars ADD COLUMN last_validated_at TEXT")
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_chat_grammars_client_active_updated
        ON chat_grammars(client_id, deleted, is_archived, last_modified DESC)
    """)


def _raise_for_stale_chat_grammar(
    conn: Any,
    client_id: str,
    grammar_id: str,
    expected_version: int,
) -> None:
    """Distinguish a lost version race from a missing record after a conditional write."""
    row = conn.execute(
        "SELECT version FROM chat_grammars WHERE id = ? AND client_id = ?",
        (str(grammar_id), client_id),
    ).fetchone()
    if row is not None and int(row["version"]) != int(expected_version):
        raise ConflictError("Version mismatch", entity="chat_grammars", entity_id=grammar_id)


def update_chat_grammar_record(
    db: CharactersRAGDB,
    grammar_id: str,
    updates: dict[str, Any],
    *,
    expected_version: int,
) -> dict[str, Any]:
    """Return the exact revision committed by an optimistic grammar edit."""
    allowed_fields = {
        "name",
        "description",
        "grammar_text",
        "validation_status",
        "validation_error",
        "last_validated_at",
        "is_archived",
    }
    update_data = {key: value for key, value in dict(updates or {}).items() if key in allowed_fields}
    if not update_data:
        raise InputError("No valid chat grammar fields were provided.")
    if "name" in update_data:
        update_data["name"] = db._normalize_chat_grammar_name(str(update_data["name"] or ""))
    if "grammar_text" in update_data:
        update_data["grammar_text"] = db._normalize_chat_grammar_text(str(update_data["grammar_text"] or ""))
    if "validation_status" in update_data:
        update_data["validation_status"] = db._normalize_chat_grammar_validation_status(
            update_data["validation_status"]
        )

    if isinstance(update_data.get("last_validated_at"), datetime):
        update_data["last_validated_at"] = update_data["last_validated_at"].isoformat()
    active_value = False if db.backend_type == BackendType.POSTGRESQL else 0
    with db.transaction() as conn:
        if "name" in update_data:
            duplicate = conn.execute(
                """
                SELECT id FROM chat_grammars
                 WHERE client_id = ? AND deleted = ? AND LOWER(name) = LOWER(?) AND id <> ?
                 LIMIT 1
                """,
                (db.client_id, active_value, update_data["name"], str(grammar_id)),
            ).fetchone()
            if duplicate is not None:
                raise ConflictError(
                    "Chat grammar name already exists.",
                    entity="chat_grammars",
                    entity_id=update_data["name"],
                )

        assignments = [f"{field} = ?" for field in update_data]
        assignments.extend(["last_modified = ?", "version = version + 1"])
        params = (
            *update_data.values(),
            db._get_current_utc_timestamp_iso(),
            str(grammar_id),
            db.client_id,
            active_value,
            expected_version,
        )
        row = conn.execute(
            f"UPDATE chat_grammars SET {', '.join(assignments)} "  # nosec B608
            "WHERE id = ? AND client_id = ? AND deleted = ? AND version = ? RETURNING *",
            params,
        ).fetchone()
        if row is None:
            _raise_for_stale_chat_grammar(conn, db.client_id, grammar_id, expected_version)
            raise InputError(f"Chat grammar {grammar_id} not found.")
        record = db._chat_grammar_from_row(row)
        if record is None:
            raise CharactersRAGDBError(f"Updated chat grammar {grammar_id} could not be decoded.")
        return record


def _delegate_store_method(store_attr: str, method_name: str) -> Callable[..., Any]:
    def _delegated(self: CharactersRAGDB, *args: Any, **kwargs: Any) -> Any:
        return getattr(getattr(self, store_attr), method_name)(*args, **kwargs)

    _delegated.__name__ = method_name
    _delegated.__qualname__ = f"CharactersRAGDB.{method_name}"
    return _delegated


def _resolve_moodboard_compatibility_dataset_id(
    self: CharactersRAGDB,
    *,
    owner_user_id: str,
    conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
) -> str:
    dataset = self.moodboard_sync_store.resolve_moodboard_compatibility_dataset_id(
        owner_user_id=owner_user_id,
        conn=conn,
    )
    if conn is not None:
        self._set_notes_moodboard_studio_v61_dataset_scope(conn, dataset)
    return dataset


def _resolve_studio_compatibility_dataset_id(
    self: CharactersRAGDB,
    *,
    owner_user_id: str,
    conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
) -> str:
    dataset = self.moodboard_sync_store.resolve_studio_compatibility_dataset_id(
        owner_user_id=owner_user_id,
        conn=conn,
    )
    if conn is not None:
        self._set_notes_moodboard_studio_v61_dataset_scope(conn, dataset)
    return dataset


def _get_note_studio_document_v61_scoped(
    self: CharactersRAGDB,
    note_id: str,
    *,
    conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
    for_update: bool = False,
) -> dict[str, Any] | None:
    if conn is not None:
        return self.note_store._fetch_note_studio_document_row(note_id, conn=conn, for_update=for_update)
    if for_update:
        raise InputError("Locking a Studio document requires a caller-owned transaction.")
    if not self.supports_notes_moodboard_studio_v61():
        return self.note_store.get_note_studio_document(note_id)
    with self.transaction() as conn:
        return self.note_store._fetch_note_studio_document_row(note_id, conn=conn)


def _delegate_conversation_store_method(method_name: str) -> Callable[..., Any]:
    return _delegate_store_method("conversation_store", method_name)


for _conversation_store_method in (
    "_ensure_conversation_settings_table",
    "upsert_conversation_settings",
    "get_conversation_settings",
    "get_conversation_settings_for_ids",
    "_normalize_conversation_state",
    "_normalize_conversation_character_scope",
    "_conversation_character_scope_clause",
    "_conversation_deleted_scope_clause",
    "_normalize_scope",
    "_normalize_conversation_assistant_identity",
    "add_conversation",
    "upsert_conversation_from_sync",
    "tombstone_conversation_from_sync",
    "tombstone_unsynced_conversation_from_sync",
    "unsynced_conversation_is_foreign",
    "get_conversation_by_id",
    "get_conversation_by_source_ref",
    "conversation_title_exists",
    "get_conversations_for_character",
    "count_conversations_for_user",
    "count_conversations_for_user_by_character",
    "count_conversations_grouped",
    "get_conversations_for_user",
    "get_conversations_for_user_and_character",
    "get_conversation_cluster",
    "update_conversation",
    "soft_delete_conversation",
    "restore_conversation",
    "hard_delete_conversation",
    "search_conversations_by_title",
    "_normalize_conversation_search_order",
    "_build_conversation_search_filters",
    "_conversation_deleted_text_search_clause",
    "search_conversations",
    "search_conversations_page",
):
    setattr(
        CharactersRAGDB,
        _conversation_store_method,
        _delegate_conversation_store_method(_conversation_store_method),
    )


for _character_store_method in (
    "add_character_card",
    "get_character_card_by_id",
    "get_character_cards_by_ids",
    "get_character_card_by_name",
    "list_character_cards",
    "query_character_cards",
    "query_character_setup_options",
    "get_character_setup_option_by_id",
    "_normalize_character_tags_for_operation",
    "_apply_character_tag_operation_to_list",
    "manage_character_tags",
    "update_character_card",
    "soft_delete_character_card",
    "restore_character_card",
    "search_character_cards",
    "search_character_cards_by_tags",
    "_check_json_support",
    "_search_cards_by_tags_json",
    "_search_cards_by_tags_fallback",
    "_estimate_text_token_count",
    "_normalize_exemplar_enum",
    "_normalize_exemplar_string_list",
    "_normalize_character_exemplar_row",
    "add_character_exemplar",
    "get_character_exemplar_by_id",
    "list_character_exemplars",
    "update_character_exemplar",
    "soft_delete_character_exemplar",
    "search_character_exemplars",
):
    setattr(
        CharactersRAGDB,
        _character_store_method,
        _delegate_store_method("character_store", _character_store_method),
    )


for _message_store_method in (
    "add_message",
    "insert_or_validate_user_turn",
    "get_conversation_history_snapshot",
    "get_conversation_history_selected_content",
    "confirm_legacy_history_projection",
    "validate_history_selection",
    "append_selected_history_input",
    "append_selected_history_inputs",
    "reuse_selected_history_admission",
    "validate_history_admission",
    "settle_history_admission",
    "read_history_recovery_messages",
    "settle_selected_existing_input",
    "append_message_from_sync",
    "tombstone_message_from_sync",
    "tombstone_unsynced_message_from_sync",
    "unsynced_message_is_foreign",
    "get_messages_by_sync_stable_id",
    "_insert_message_images",
    "append_message_image",
    "get_message_images",
    "get_message_conversation_id",
    "get_message_by_id",
    "get_messages_for_conversation",
    "count_root_messages_for_conversation",
    "get_root_messages_for_conversation",
    "get_messages_for_conversation_by_parent_ids",
    "add_retry_system_instruction_block",
    "get_retry_message_context",
    "has_system_message_for_conversation",
    "update_message",
    "soft_delete_message",
    "count_messages_by_content",
    "search_messages_by_content",
    "add_message_metadata",
    "get_message_metadata",
    "get_message_metadata_map",
    "set_message_metadata_extra",
    "set_message_rag_context",
    "get_message_rag_context",
    "get_messages_with_rag_context",
    "count_messages_for_conversation",
    "count_messages_for_conversations",
    "get_latest_message_for_conversation",
    "count_messages_since",
):
    setattr(
        CharactersRAGDB,
        _message_store_method,
        _delegate_store_method("message_store", _message_store_method),
    )


for _note_store_method in (
    "add_note",
    "get_note_by_id",
    "get_notes_by_ids",
    "create_note_studio_document",
    "ensure_note_studio_document",
    "upsert_note_studio_document",
    "update_note_studio_diagram_manifest",
    "list_notes",
    "list_deleted_notes",
    "get_notes_batch",
    "get_all_note_ids_for_graph",
    "get_note_ids_by_tag_for_graph",
    "get_note_ids_by_source_for_graph",
    "get_note_tag_edges",
    "count_notes",
    "count_deleted_notes",
    "count_user_notes",
    "count_notes_per_tag",
    "get_note_source_info",
    "update_note",
    "soft_delete_note",
    "delete_note",
    "restore_note",
    "search_notes",
    "search_note_titles",
    "count_note_titles_matching",
    "search_notes_with_keywords",
    "count_notes_matching_keywords",
    "link_note_to_keyword",
    "unlink_note_from_keyword",
    "unlink_note_to_keyword",
    "get_keywords_for_note",
    "get_keywords_for_notes",
    "get_note_counts_for_keywords",
    "upsert_note_from_sync",
    "tombstone_note_from_sync",
    "tombstone_unsynced_note_from_sync",
):
    setattr(
        CharactersRAGDB,
        _note_store_method,
        _delegate_store_method("note_store", _note_store_method),
    )

CharactersRAGDB.get_note_studio_document = _get_note_studio_document_v61_scoped  # type: ignore[method-assign]


for _task_store_method in (
    "create_task",
    "get_task",
    "get_task_projection",
    "list_tasks",
    "update_unlinked_task_metadata_record_only",
    "update_task_record",
    "set_task_projection",
    "mark_task_unlinked",
    "soft_delete_task",
    "record_task_event",
    "list_task_activity",
    "list_recent_task_activity",
    "list_recent_unread_task_activity",
    "mark_task_activity_read",
    "mark_task_activity_dismissed",
    "get_task_activity_read_state",
    "get_reconciliation_state",
    "set_reconciliation_state",
    "create_task_projection_drift",
    "get_task_projection_drift",
    "list_task_projection_drifts",
    "compare_and_set_task_projection_drift",
    "candidate_notes_for_task_discovery",
    "count_candidate_notes_for_task_discovery",
    "resolve_task_compatibility_dataset_id",
    "bind_local_task_graph_to_dataset",
):
    setattr(
        CharactersRAGDB,
        _task_store_method,
        _delegate_store_method("task_store", _task_store_method),
    )


CharactersRAGDB.resolve_moodboard_compatibility_dataset_id = _resolve_moodboard_compatibility_dataset_id  # type: ignore[method-assign]
CharactersRAGDB.resolve_studio_compatibility_dataset_id = _resolve_studio_compatibility_dataset_id  # type: ignore[method-assign]


for _keyword_store_method in (
    "add_keyword",
    "get_keyword_by_id",
    "get_keyword_by_text",
    "list_keywords",
    "count_keywords",
    "soft_delete_keyword",
    "rename_keyword",
    "_merge_keyword_links_for_table",
    "merge_keywords",
    "search_keywords",
    "add_keyword_collection",
    "get_keyword_collection_by_id",
    "get_keyword_collection_by_name",
    "list_keyword_collections",
    "count_keyword_collections",
    "update_keyword_collection",
    "soft_delete_keyword_collection",
    "search_keyword_collections",
    "link_conversation_to_keyword",
    "unlink_conversation_from_keyword",
    "get_keywords_for_conversation",
    "get_keywords_for_conversations",
    "count_conversation_keyword_links",
    "list_conversation_keyword_links",
    "list_conversation_keyword_links_for_ids",
    "count_conversation_keyword_links_for_ids",
    "get_conversations_for_keyword",
    "link_collection_to_keyword",
    "unlink_collection_from_keyword",
    "unlink_collection_to_keyword",
    "get_keywords_for_collection",
    "count_collection_keyword_links",
    "list_collection_keyword_links",
    "get_collections_for_keyword",
    "get_notes_for_keyword",
):
    setattr(
        CharactersRAGDB,
        _keyword_store_method,
        _delegate_store_method("keyword_store", _keyword_store_method),
    )


for _persona_state_store_method in (
    "_ensure_persona_live_voice_session_summaries_table",
    "upsert_persona_live_voice_session_summary",
    "list_persona_live_voice_session_summaries",
    "get_persona_live_voice_session_summary",
    "_ensure_persona_setup_events_table",
    "_persona_setup_event_row_to_dict",
    "_decode_persona_json_object",
    "record_persona_setup_event",
    "list_persona_setup_events",
    "get_persona_setup_analytics_summary",
    "_persona_profile_row_to_dict",
    "_persona_buddy_row_to_dict",
    "_decode_persona_json_list",
    "_persona_visual_pack_row_to_dict",
    "_persona_visual_asset_row_to_dict",
    "_persona_visual_candidate_row_to_dict",
    "_persona_visual_library_item_row_to_dict",
    "_normalize_persona_visual_library_tags",
    "_require_persona_visual_library_item_owner",
    "_normalize_persona_visual_enum",
    "_require_persona_visual_pack_owner",
    "_persona_scope_rule_row_to_dict",
    "_persona_policy_rule_row_to_dict",
    "_persona_session_row_to_dict",
    "_normalize_persona_session_activity_surface",
    "_persona_memory_row_to_dict",
    "_persona_exemplar_row_to_dict",
    "_require_active_persona_profile_owner",
    "_normalize_persona_exemplar_tone",
    "create_persona_exemplar",
    "get_persona_exemplar",
    "list_persona_exemplars",
    "update_persona_exemplar",
    "soft_delete_persona_exemplar",
    "create_persona_profile",
    "get_persona_profile",
    "list_persona_profiles",
    "get_persona_profiles_by_ids",
    "update_persona_profile",
    "soft_delete_persona_profile",
    "restore_persona_profile",
    "get_persona_buddy",
    "list_persona_buddies",
    "upsert_persona_buddy",
    "get_persona_buddy_preferences",
    "upsert_persona_buddy_preferences",
    "patch_persona_buddy_overlay_preferences",
    "create_persona_visual_pack",
    "get_persona_visual_pack_for_user",
    "get_persona_visual_pack",
    "list_persona_visual_packs",
    "get_active_persona_visual_pack",
    "create_persona_visual_pack_review",
    "get_persona_visual_pack_current_review",
    "list_persona_visual_pack_current_reviews",
    "update_persona_visual_pack_payload",
    "activate_persona_visual_pack",
    "deactivate_persona_visual_pack",
    "update_persona_visual_pack_manifest",
    "update_persona_visual_pack_status",
    "soft_delete_persona_visual_pack_with_assets",
    "upsert_persona_visual_library_item",
    "list_persona_visual_library_items",
    "get_persona_visual_library_item",
    "get_persona_visual_library_item_by_source",
    "update_persona_visual_library_item",
    "soft_delete_persona_visual_library_item",
    "create_persona_visual_asset",
    "get_persona_visual_asset",
    "list_persona_visual_assets",
    "create_persona_visual_candidate",
    "get_persona_visual_candidate",
    "list_persona_visual_candidates",
    "update_persona_visual_candidate_status",
    "list_persona_scope_rules",
    "replace_persona_scope_rules",
    "list_persona_policy_rules",
    "list_persona_policy_rules_for_personas",
    "replace_persona_policy_rules",
    "create_persona_session",
    "get_persona_session",
    "list_persona_sessions",
    "list_focused_persona_sessions",
    "update_persona_session",
    "add_persona_memory_entry",
    "list_persona_memory_entries",
    "get_persona_memory_entry_by_id",
    "count_persona_memory_entries",
    "set_persona_memory_archived",
    "update_persona_memory_entry",
    "backfill_persona_memory_scope_namespace",
    "soft_delete_persona_memory_entry",
):
    setattr(
        CharactersRAGDB,
        _persona_state_store_method,
        _delegate_store_method("persona_state_store", _persona_state_store_method),
    )


# --- Transaction Context Manager Class (Helper for `with db.transaction():`) ---
class TransactionContextManager:
    def __init__(self, db_instance: CharactersRAGDB, *, publication_admission: Any = None):
        self.db = db_instance
        self.conn: sqlite3.Connection | None = None
        self.is_outermost_transaction = False
        self._publication_admission = publication_admission

    def __enter__(self) -> sqlite3.Connection:
        admission = self._publication_admission
        if admission is not None:
            self.conn = admission.connection
            if self.conn.in_transaction:
                raise InputError("Keyword publication requires a fresh transaction-free connection")
            admission.connection._publication_owner_begin(admission)
            self.is_outermost_transaction = True
            return self.conn
        self.conn = self.db.get_connection()
        if not self.conn.in_transaction:
            begin_immediate_if_needed(self.conn)
            # Reload any schema changed by a concurrent upgrade or repair
            # before the caller's first write. Otherwise SQLite re-prepares
            # an INSERT on a table with an FTS5 trigger plus another AFTER INSERT trigger
            # mid-statement and fails with "no such table". The write lock is held now,
            # so the schema cannot change again inside this transaction.
            self.conn.execute("SELECT 1 FROM sqlite_master LIMIT 1")
            self.is_outermost_transaction = True
            logger.debug(f"Transaction started (outermost) on thread {threading.get_ident()}.")
        else:
            # SQLite handles nested transactions using savepoints automatically with BEGIN/COMMIT.
            # However, true nested transactions are not supported directly. Python's `in_transaction`
            # might not reflect savepoint depth. We only manage the outermost BEGIN/COMMIT/ROLLBACK.
            logger.debug(
                f"Entering possibly nested transaction block on thread {threading.get_ident()}.")
        return self.conn

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.conn:  # Should not happen if __enter__ succeeded
            logger.error("Transaction context: Connection is None in __exit__.")
            return False # Re-raise exception if any

        admission = getattr(self.db._connection_state(), "publication_admission", None)
        if admission is not None:
            if exc_type is not None:
                admission.rollback_only = True
            if self._publication_admission is admission and self.is_outermost_transaction:
                return self._exit_publication(exc_type)
            return False

        if self.is_outermost_transaction:
            if exc_type:
                logger.error(
                    "Transaction (outermost) failed, rolling back on thread {}: {}",
                    threading.get_ident(), exc_type.__name__)
                try:
                    self.conn.rollback()
                    logger.debug(f"Rollback successful on thread {threading.get_ident()}.")
                except sqlite3.Error as rb_err:
                    logger.critical("Rollback FAILED on thread {}: {}", threading.get_ident(), type(rb_err).__name__)
            else:
                try:
                    self.conn.commit()
                    logger.debug(
                        f"Transaction (outermost) committed successfully on thread {threading.get_ident()}.")
                except sqlite3.Error as commit_err:
                    logger.error("Commit FAILED on thread {}, attempting rollback: {}",
                                 threading.get_ident(), type(commit_err).__name__)
                    try:
                        self.conn.rollback()
                        logger.debug(f"Rollback after failed commit successful on thread {threading.get_ident()}.")
                    except sqlite3.Error as rb_err_after_commit_fail:
                        logger.critical(
                            "Rollback after failed commit also FAILED on thread {}: {}",
                            threading.get_ident(), type(rb_err_after_commit_fail).__name__)
                    # Re-raise the commit error so the caller knows the transaction failed.
                    # Encapsulate it if it's not already a DB-specific error from our library.
                    if not isinstance(commit_err, CharactersRAGDBError):
                        raise CharactersRAGDBError(f"Commit failed: {commit_err}") from commit_err  # noqa: TRY003
                    else:
                        raise
        elif exc_type:
            # If an exception occurred in a nested block, we don't do anything here.
            # The outermost block will handle the rollback.
            logger.debug(
                f"Exception in nested transaction block on thread {threading.get_ident()}: {exc_type.__name__}. Outermost transaction will handle rollback if this exception propagates.")

        # Return False to re-raise any exceptions that occurred within the `with` block,
        # allowing them to be handled by the caller or to propagate further up.
        # This is standard behavior for context managers.
        return False

    def _exit_publication(self: TransactionContextManager | BackendManagedTransaction, exc_type) -> bool:
        """Settle only this owner's publication, never swallow strict failure."""
        admission = self._publication_admission
        admission.validate_generation(self.conn)
        admission.phase = "settling"
        failed = admission.rollback_only or exc_type is not None
        settlement_error = False
        try:
            if not failed:
                try:
                    admission.connection._publication_owner_commit(admission)
                except Exception:  # noqa: BLE001 - sanitized owner settlement boundary
                    settlement_error = True
                    admission.rollback_only = True
                    if not admission.connection.in_transaction and admission.native_outcome != "committed":
                        admission.native_outcome = "unknown"
            if failed or settlement_error:
                admission.connection._publication_owner_rollback(admission)
            if admission.connection.in_transaction or admission.native_outcome == "unknown":
                raise CharactersRAGDBError("Keyword publication settlement failed")
        except BaseException as exc:  # noqa: BLE001 - retire before preserving process control
            if admission.native_outcome == "pending":
                admission.native_outcome = "unknown"
            try:
                self._finish_publication(discard=True)
            except BaseException as cleanup_error:
                if isinstance(exc, Exception) and not isinstance(cleanup_error, Exception):
                    raise
            if not isinstance(exc, Exception):
                raise
            message = (
                "Keyword publication settlement outcome is unknown"
                if admission.native_outcome == "unknown"
                else "Keyword publication settlement failed"
            )
            raise CharactersRAGDBError(message) from None
        try:
            self._finish_publication()
        except CharactersRAGDBError:
            if exc_type is None:
                raise
            logger.error("Keyword publication cleanup failed while preserving the primary body error")
        if settlement_error or (failed and exc_type is None):
            raise CharactersRAGDBError("Keyword publication was rolled back") from None
        return False

    def _finish_publication(self, *, discard: bool = False) -> None:
        """Verify cleanup before retirement; invalidate any uncertain checkout."""
        admission = self._publication_admission
        if admission.phase == "retired":
            return
        if not admission.owner_began:
            # A provisional owner must never settle a pre-start borrower's work.
            admission.retire()
            return
        admission.phase = "settling"
        conn = admission.connection
        process_control_error = None
        try:
            if admission.native_outcome == "pending":
                admission.native_outcome = "unknown"
            if discard or conn.in_transaction or admission.native_outcome == "unknown":
                discard = True
            else:
                conn._refresh_publication_authorizer()
        except BaseException as exc:  # noqa: BLE001 - interrupted cleanup invalidates capability
            discard = True
            if not isinstance(exc, Exception):
                process_control_error = exc
        try:
            if discard:
                try:
                    conn._publication_owner_dispose(admission)
                except BaseException as exc:  # noqa: BLE001 - detach even interrupted native disposal
                    logger.error("Keyword publication native checkout disposal failed")
                    if not isinstance(exc, Exception) and process_control_error is None:
                        process_control_error = exc
        finally:
            with admission.pool._lock:
                if discard:
                    admission.pool._detach_connection(conn)
                    admission.state.conn = None
                admission.retire()
        if process_control_error is not None:
            raise process_control_error
        if discard:
            if admission.native_outcome == "committed":
                raise KeywordPublicationCommittedCleanupError(
                    "Keyword publication committed but cleanup failed"
                ) from None
            if admission.native_outcome == "rolled_back":
                raise CharactersRAGDBError("Keyword publication rolled back but cleanup failed") from None
            raise CharactersRAGDBError("Keyword publication settlement outcome is unknown; cleanup failed") from None


from tldw_Server_API.app.core.DB_Management.chacha import (
    postgres_schema,
    schema_bootstrap,
    sqlite_schema,
)
from tldw_Server_API.app.core.DB_Management.chacha.migrations import (
    bind,
    sqlite_steps,
)

#
# End of ChaChaNotes_DB.py
#######################################################################################################################
