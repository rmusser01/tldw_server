"""The stores' view of the CharactersRAGDB they sit on (TASK-13950.22).

``CharactersRAGDB.ctx`` builds one ``ChaChaContext`` per DB. A store that takes it reads the DB's public
state and its few shared helpers here, and reaches no private DB member.

Rules:
  * every member reads the DB at call time and never captures a bound method, so a test that patches
    ``db.execute_query`` or ``CharactersRAGDB._CURRENT_SCHEMA_VERSION`` after construction still lands;
  * its only private DB reads are ``PINNED_DB_PRIVATES``;
  * its only private imports are ``PINNED_MODULE_PRIVATES``.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.query_utils import (
    prepare_backend_statement,
    transform_sqlite_query_for_postgres,
)
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import outside_chacha_operation
from tldw_Server_API.app.core.DB_Management.chacha.revision_backend import backend_for_revision_read

# R27: ChaChaNotes_DB keeps using these two. Moving them here would make ChaChaNotes_DB import this module at
# load, which cycles. The import is safe because ChaChaNotes_DB imports this module only inside ``ctx``.
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    _SAFE_IDENTIFIER_RE,
    CharactersRAGDBError,
    ConflictError,
    InputError,
    OwnerScope,
    UniqueConstraintError,
    _owner_is_scoped,
)
from tldw_Server_API.app.core.DB_Management.sqlite_policy import _sqlite_readonly_uri
from tldw_Server_API.app.core.exceptions import NotesTaskContractError
from tldw_Server_API.app.core.Flashcards.asset_refs import sanitize_flashcard_text_for_search
from tldw_Server_API.app.core.Sync_Contracts.notes_task_contract import (
    canonical_json_bytes,
    notes_task_object_hash,
    parse_notes_task_v1,
)
from tldw_Server_API.app.core.Utils.sync_wire.notes_moodboard_studio_contract import (
    canonical_json_bytes as moodboard_studio_canonical_json_bytes,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

# Class attributes tests patch (139 and 49 times for the two versions), so the context reads them at call time.
# R29: the runtime version is public (``db.runtime_schema_version``) and the bootstrap writes it, so it is no pin.
# ``_run_sqlite_linear_migration_step`` is the one call-through: the legacy SQLite init must reach the class's step map (tests patch
# ``_sqlite_linear_migration_steps`` on the class), and one pinned reach here replaces four in the moved body. PR H offset it, and
# the bootstrap's two ``ctx.db._ensure_*_table`` calls (kept on the DB so an instance stub of them stays live), by moving six reaches of
# ``shared_workspace_chat_store`` and ``note_graph_suggestion_store`` onto the ``ctx.new_uuid`` and ``ctx.map_table`` they forward to.
# ``_connection_state`` is the second call-through: the workspace store reads the transaction depth, and tests give a fake DB their own
# ``_connection_state``. The two workspace bodies that read it reach it through one pinned reach here (PR I2).
PINNED_DB_PRIVATES: frozenset[str] = frozenset(
    {"_CURRENT_SCHEMA_VERSION", "_POSTGRES_SCHEMA_VERSION", "_SCHEMA_NAME", "_run_sqlite_linear_migration_step", "_connection_state"}
)
PINNED_MODULE_PRIVATES: frozenset[str] = frozenset({"_owner_is_scoped", "_SAFE_IDENTIFIER_RE"})

_ORDER_BY_COLUMN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?$")
_REVISION_WORKER_BACKEND: ContextVar[tuple[ChaChaContext, DatabaseBackend] | None] = ContextVar(
    "revision_worker_backend", default=None,
)


@contextmanager
def committed_revision_worker(ctx: ChaChaContext, backend: DatabaseBackend) -> Iterator[None]:
    """Carry an already checked backend, but never the caller's connection, into a read worker."""
    token = _REVISION_WORKER_BACKEND.set((ctx, backend))
    try:
        with outside_chacha_operation():
            yield
    finally:
        _REVISION_WORKER_BACKEND.reset(token)


class ChaChaContext:
    """Public DB state, call-throughs and pure helpers shared by the ChaCha stores."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self._db = db

    # --- State -------------------------------------------------------------------------------------

    @property
    def db(self) -> CharactersRAGDB:
        """The DB itself, for public calls into another domain."""
        return self._db

    @property
    def backend(self) -> Any:
        """The DB's active backend."""
        return self._db.backend

    @property
    def backend_type(self) -> BackendType:
        """The DB's backend type."""
        return self._db.backend_type

    @property
    def client_id(self) -> str:
        """The client id the DB stamps on its writes."""
        return self._db.client_id

    @property
    def owner_user_id(self) -> str:
        """The DB's construction-time owner."""
        return self._db.owner_user_id

    @property
    def db_path_str(self) -> str:
        """The DB path as a string, or ``:memory:``."""
        return self._db.db_path_str

    @property
    def is_memory_db(self) -> bool:
        """Whether the DB is an in-memory SQLite database."""
        return self._db.is_memory_db

    @property
    def code_schema_version(self) -> int:
        """The schema version this code builds."""
        return self._db._CURRENT_SCHEMA_VERSION

    @property
    def postgres_schema_version(self) -> int:
        """The PostgreSQL schema version this code builds."""
        return self._db._POSTGRES_SCHEMA_VERSION

    @property
    def schema_name(self) -> str:
        """The schema's name in the version table."""
        return self._db._SCHEMA_NAME

    @property
    def runtime_schema_version(self) -> int | None:
        """The schema version the bootstrap recorded for this DB, or None before it ran."""
        return self._db.runtime_schema_version

    # --- Call-throughs ------------------------------------------------------------------------------

    def transaction(self, *, preserve_existing: bool = False) -> Any:
        """Open the DB's transaction context manager."""
        if preserve_existing:  # the default keeps the call shape of a fake that takes no keyword
            return self._db.transaction(preserve_existing=True)
        return self._db.transaction()

    def savepoint_transaction(self, *, conn: Any | None = None) -> Any:
        """Open a product write that can roll back independently of its caller."""
        return self._db.savepoint_transaction(conn=conn)

    def get_connection(self) -> Any:
        """Return the DB's connection for this thread."""
        return self._db.get_connection()

    def execute_query(self, query: str, params: Any = None, **kwargs: Any) -> Any:
        """Run one statement through the DB."""
        if params is None:
            return self._db.execute_query(query, **kwargs)
        return self._db.execute_query(query, params, **kwargs)

    def execute_many(self, query: str, params_list: Any, *, commit: bool = False) -> Any:
        """Run one statement over many parameter sets through the DB."""
        return self._db.execute_many(query, params_list, commit=commit)

    def idle_revision_backend(self, *, for_worker: bool = False) -> DatabaseBackend | None:
        """Return a ready backend only outside the current caller's transaction."""
        backend = backend_for_revision_read(self._db, for_worker=for_worker)
        if backend is None or backend.initialized_pool is None:
            return None
        state = self.connection_state()
        if getattr(state, "tx_depth", 0) or getattr(state, "tx_owner", None) is not None:
            return None
        connection = getattr(state, "conn", None)
        if connection is None:
            return backend
        if backend.backend_type == BackendType.POSTGRESQL:
            status = getattr(getattr(connection, "info", None), "transaction_status", None)
            return backend if getattr(status, "name", None) == "IDLE" else None
        try:
            return None if connection.in_transaction else backend
        except sqlite3.Error:
            raise CharactersRAGDBError("Query execution failed.") from None

    def read_committed_revision_row(
        self, query: str, *, postgres_guard: str, sqlite_guard: str, params: tuple[str, ...], owner_id: str,
        postgres_guard_params: tuple[str, ...] = (),
        sqlite_guard_params: tuple[str, ...] = (),
        postgres_query: str | None = None,
        all_rows: bool = False,
    ) -> Any:
        """Read committed revision evidence without backend refresh or caller-transaction borrowing."""
        bound = _REVISION_WORKER_BACKEND.get()
        if bound is not None and bound[0] is not self:
            return None
        backend = bound[1] if bound is not None else self.idle_revision_backend()
        if backend is None:
            return None
        pool = backend.initialized_pool
        if pool is None:
            return None
        if backend.backend_type == BackendType.POSTGRESQL:
            from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLConnectionPool

            if not isinstance(pool, PostgreSQLConnectionPool):
                return None
            try:
                apply_and_verify_scope: Callable[..., None] = getattr(backend, "apply_and_verify_scope")  # noqa: B009 -- PostgreSQL scope binding is absent from the shared backend interface
                with pool.connection(timeout=1.0) as reader:
                    apply_and_verify_scope(reader, fallback_user_id=owner_id)
                    with backend.transaction(connection=reader):
                        backend.execute("SET TRANSACTION READ ONLY", connection=reader, log_errors=False)
                        backend.execute("SET LOCAL statement_timeout = '1s'", connection=reader, log_errors=False)
                        result = backend.execute(
                            (query if postgres_query is None else postgres_query) + postgres_guard,
                            (*params, *postgres_guard_params), connection=reader, log_errors=False,
                        )
                        return result.rows if all_rows else next(iter(result.rows), None)
            except (AttributeError, DatabaseError):
                raise CharactersRAGDBError("Query execution failed.") from None

        try:
            # An unfinished SELECT can pin a stale snapshot even without an explicit transaction.
            path = getattr(pool, "db_path", None)
            if not isinstance(path, str) or not Path(path).is_absolute():
                return None
            with closing(sqlite3.connect(_sqlite_readonly_uri(Path(path)), uri=True, timeout=1.0)) as reader:
                reader.row_factory = sqlite3.Row
                cursor = reader.execute(query + sqlite_guard, (*params, *sqlite_guard_params))
                return cursor.fetchall() if all_rows else cursor.fetchone()
        except sqlite3.Error as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_CANTOPEN:
                return None
            raise CharactersRAGDBError("Query execution failed.") from None

    def connection_state(self) -> Any:
        """Return the DB's connection state for this operation: ``tx_depth`` tells whether a transaction is open."""
        return self._db._connection_state()

    def run_sqlite_migration_step(self, conn: Any, *, from_version: int, target_version: int, initial_version: int) -> int:
        """Run the SQLite migration step that leaves ``from_version``, through the DB's step map, and return the new version."""
        return self._db._run_sqlite_linear_migration_step(
            conn, from_version=from_version, target_version=target_version, initial_version=initial_version
        )

    # --- Helpers ------------------------------------------------------------------------------------

    def utc_now_iso(self) -> str:
        """
        Generates the current UTC timestamp in ISO 8601 format with 'Z' for UTC.

        Example: "2023-10-27T10:30:00.123Z"
        """
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")

    def new_uuid(self) -> str:
        """Generate a new UUID version 4 as a string."""
        return str(uuid.uuid4())

    @staticmethod
    def normalize_nullable_text(value: Any) -> str | None:
        """Normalize optional text fields; returns None for empty/whitespace."""
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        return str(value)

    def map_table(self, table_name: str) -> str:
        """Map logical table names to backend-specific physical names.

        This avoids name collisions with other modules when sharing a Postgres database.
        """
        if self.backend_type == BackendType.POSTGRESQL:
            mapping = {
                "keywords": "chacha_keywords",
            }
            return mapping.get(table_name, table_name)
        return table_name

    def owner_filter(
        self, owner_client_id: str | OwnerScope | None, alias: str = "", *, table: str = "?",
    ) -> tuple[str, tuple[str, ...]]:
        """Apply the PostgreSQL owner; SQLite IDs label devices. None raises on PostgreSQL."""
        if not _owner_is_scoped(self.backend_type, owner_client_id, "_selected_owner_filter", table):
            return "", ()
        if not isinstance(owner_client_id, str):
            raise InputError("Invalid owner identifier")
        if alias and not _SAFE_IDENTIFIER_RE.fullmatch(alias):
            raise InputError("Invalid owner filter alias")
        column = f"{alias}.client_id" if alias else "client_id"
        return f" AND {column} = ?", (owner_client_id,)

    def current_db_version(
        self, conn: Any, table_name: str, pk_col_name: str, pk_value: Any,
        *, owner_client_id: str | OwnerScope | None = None,
    ) -> int:
        """
        Fetches the current version of an active (not soft-deleted) record.

        Used for optimistic locking checks before an update or soft delete.

        Raises:
            ConflictError: If the record is not found (with `entity` and `entity_id` attributes
                           set in the exception) or if the record is found but is soft-deleted.
        """
        if not (_SAFE_IDENTIFIER_RE.fullmatch(table_name or "") and _SAFE_IDENTIFIER_RE.fullmatch(pk_col_name or "")):
            raise CharactersRAGDBError(
                f"Unsafe identifier in version lookup: table={table_name!r}, column={pk_col_name!r}"
            )
        owner_clause, owner_params = self.owner_filter(owner_client_id, table=table_name)
        cursor = conn.execute(f"SELECT version, deleted FROM {table_name} WHERE {pk_col_name} = ?{owner_clause}", (pk_value,) + owner_params)  # nosec B608
        row = cursor.fetchone()

        if not row:
            logger.warning(f"Record not found in {table_name} with {pk_col_name} = {pk_value} for version check.")
            raise ConflictError(f"Record not found in {table_name}.", entity=table_name, entity_id=pk_value)

        if row['deleted']:
            logger.warning(f"Record in {table_name} with {pk_col_name} = {pk_value} is soft-deleted.")
            raise ConflictError(f"Record is soft-deleted in {table_name}.", entity=table_name, entity_id=pk_value)

        version: int = row["version"]
        return version

    def prepare_statement(
        self, query: str, params: tuple | list | dict | None = None,
    ) -> tuple[str, tuple | list | dict | None]:
        """Convert a SQLite-style statement for the active backend (R27: no DB private is read)."""
        return prepare_backend_statement(
            self.backend_type,
            query,
            params,
            transformer=transform_sqlite_query_for_postgres if self.backend_type == BackendType.POSTGRESQL else None,
            ensure_returning=False,
        )

    def keyword_link_filter(
        self, link_table: str, alias: str, *, owner_client_id: str | OwnerScope | None,
    ) -> tuple[str, tuple[str, ...]]:
        """Scope both ends of the keyword relationship. None raises on PostgreSQL."""
        if not _owner_is_scoped(self.backend_type, owner_client_id, "_selected_keyword_link_filter", link_table):
            return "", ()
        if not isinstance(owner_client_id, str):
            raise InputError("Invalid owner identifier")
        parents = {
            "note_keywords": ("notes", "note_id"),
            "conversation_keywords": ("conversations", "conversation_id"),
            "collection_keywords": ("keyword_collections", "collection_id"),
            "flashcard_keywords": ("flashcards", "card_id"),
        }
        parent_table, parent_column = parents[link_table]
        if not _SAFE_IDENTIFIER_RE.fullmatch(alias):
            raise InputError("Invalid keyword link alias")
        keyword_table = self.map_table("keywords")
        return (
            f" AND EXISTS (SELECT 1 FROM {parent_table} owner_parent "  # nosec B608
            f"WHERE owner_parent.id = {alias}.{parent_column} AND owner_parent.client_id = ?)"
            f" AND EXISTS (SELECT 1 FROM {keyword_table} owner_keyword "
            f"WHERE owner_keyword.id = {alias}.keyword_id AND owner_keyword.client_id = ?)",
            (owner_client_id, owner_client_id),
        )

    def require_owner_row(
        self, conn: Any, table_name: str, item_id: Any, owner_client_id: str | OwnerScope | None,
        *, include_deleted: bool = False,
    ) -> None:
        """Lock a scoped parent until its existing transaction completes. None raises on PostgreSQL."""
        if item_id is None:
            return
        if not _owner_is_scoped(self.backend_type, owner_client_id, "_require_selected_owner_row", table_name):
            return
        if table_name == "messages":
            # Message client IDs may name sync devices. Its conversation owns it.
            # Match the existing message-edit lock order: message, then conversation.
            row = conn.execute(
                "SELECT conversation_id FROM messages WHERE id = ? AND deleted = FALSE FOR UPDATE",
                (item_id,),
            ).fetchone()
            if row is not None:
                try:
                    self.require_owner_row(conn, "conversations", row["conversation_id"], owner_client_id)
                except ConflictError:
                    row = None
            if row is None:
                raise ConflictError("Referenced message not found", entity="messages", entity_id=item_id)
            return
        if table_name not in {"notes", "conversations", "keywords", "keyword_collections", "note_folders", "study_packs", "flashcards"}:
            raise InputError("Unsupported Notes parent table")
        lookup_column = "uuid" if table_name == "flashcards" else "id"
        table_name = self.map_table(table_name)
        deleted_clause = "" if include_deleted else " AND deleted = FALSE"
        row = conn.execute(
            f"SELECT id FROM {table_name} WHERE {lookup_column} = ? AND client_id = ?{deleted_clause} FOR UPDATE",  # nosec B608
            (item_id, owner_client_id),
        ).fetchone()
        if row is None:
            raise ConflictError("Referenced record not found", entity=table_name, entity_id=item_id)

    def unique_text_match_sql(self, table_name: str, column: str) -> str:
        """Return the equality predicate for a unique text column.

        Keywords and keyword collections are case-insensitive (TASK-13950.5). SQLite
        gets that from the columns' ``COLLATE NOCASE``; PostgreSQL strips NOCASE and
        indexes ``LOWER(keyword)``/``LOWER(name)`` instead, so it compares ``LOWER`` too.
        """
        if table_name in {"keywords", "keyword_collections"} and self.backend_type == BackendType.POSTGRESQL:
            return f"LOWER({column}) = LOWER(?)"
        return f"{column} = ?"

    def case_insensitive_order_expression(self, column: str, direction: str | None = None) -> str:
        """Return a case-insensitive ORDER BY expression for ``column``, validated against injection."""
        column_clean = (column or '').strip()
        if not _ORDER_BY_COLUMN_RE.match(column_clean):
            raise InputError(f"Invalid order-by column: {column!r}")
        direction_clean = (direction or '').strip()
        direction_clause = f" {direction_clean}" if direction_clean else ""
        if self.backend_type == BackendType.POSTGRESQL:
            return f"LOWER({column_clean}){direction_clause}"
        return f"{column_clean} COLLATE NOCASE{direction_clause}"

    def case_insensitive_order_clause(self, column: str, direction: str | None = None) -> str:
        """Return ``ORDER BY`` followed by the case-insensitive expression for ``column``."""
        return f"ORDER BY {self.case_insensitive_order_expression(column, direction)}"

    def is_unique_violation(self, error: Exception) -> bool:
        """Return True if the provided backend error represents a unique constraint violation."""
        if isinstance(error, UniqueConstraintError):
            return True
        seen: list[BaseException] = []
        current: BaseException | None = error
        while current is not None and current not in seen:
            seen.append(current)
            sqlstate = getattr(current, "sqlstate", None) or getattr(current, "pgcode", None)
            if sqlstate == "23505":
                return True
            message = str(current).lower()
            if "unique constraint" in message or "duplicate key" in message:
                return True
            current = current.__cause__ or current.__context__
        return False

    @staticmethod
    def chunk_list(lst: list, size: int) -> list[list]:
        """Split *lst* into sub-lists of at most *size* elements."""
        return [lst[i:i + size] for i in range(0, len(lst), size)]

    @staticmethod
    def canonical_json_text_v61(value: object) -> str:
        """Return the canonical moodboard/Studio JSON text of ``value``."""
        return moodboard_studio_canonical_json_bytes(value).decode("utf-8")

    @staticmethod
    def normalize_postgres_catalog_expression(value: Any) -> str:
        """Return a PostgreSQL catalog expression with casts, ``AS``, parentheses, quotes and whitespace removed."""
        normalized = str(value or "").lower()
        normalized = re.sub(r"::(?:pg_catalog\.)?(?:text|character varying|bigint|boolean)", "", normalized)
        normalized = re.sub(r"\bas\b", "", normalized)
        return re.sub(r'[\s()"]+', "", normalized)

    @staticmethod
    def note_task_v60_hash(value: object) -> str:
        """Return the ``sha256:`` hash of the canonical JSON bytes of ``value``."""
        return "sha256:" + hashlib.sha256(canonical_json_bytes(value)).hexdigest()

    @staticmethod
    def note_task_v60_json_safe(value: Any) -> Any:
        """Return ``value`` with datetimes as UTC ISO text, recursively through mappings and sequences."""
        if isinstance(value, datetime):
            normalized = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value
            return normalized.astimezone(timezone.utc).isoformat()
        if isinstance(value, Mapping):
            return {str(key): ChaChaContext.note_task_v60_json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [ChaChaContext.note_task_v60_json_safe(item) for item in value]
        return value

    @staticmethod
    def build_flashcard_search_shadow_fields(
        *,
        front: str | None,
        back: str | None,
        notes: str | None,
    ) -> tuple[str, str, str]:
        """Return sanitized search shadow text for flashcard FTS."""
        return (
            sanitize_flashcard_text_for_search(front),
            sanitize_flashcard_text_for_search(back),
            sanitize_flashcard_text_for_search(notes),
        )

    @staticmethod
    def canonicalize_legacy_task_v60(
        row: Mapping[str, Any], *, owner_user_id: str
    ) -> tuple[str, str | None, str | None]:
        """Hash representable task data canonically and retain bounded diagnostics otherwise."""
        source = dict(row)
        try:
            metadata = json.loads(str(source.get("metadata_json") or "{}"))
            if not isinstance(metadata, dict) or set(metadata) - {"due_date", "priority", "estimate"}:
                raise NotesTaskContractError("legacy task metadata is not canonical")
            parsed = parse_notes_task_v1(
                {
                    "task_id": source["id"], "note_id": source["note_id"],
                    "title": source["text"], "description": None, "status": source["status"],
                    "completed_at": source.get("completed_at"), "priority": metadata.get("priority"),
                    "due_date": metadata.get("due_date"), "estimate": metadata.get("estimate"),
                    "recurrence": None, "assignee_id": None, "tags": [], "custom": {},
                },
                owner_user_id=owner_user_id,
            )
            return (
                notes_task_object_hash(
                    parsed,
                    revision=int(source.get("canonical_revision") or source["version"]),
                    deleted=bool(source["deleted"]),
                ),
                None,
                None,
            )
        except (NotesTaskContractError, TypeError, ValueError, json.JSONDecodeError):
            source_hash = ChaChaContext.note_task_v60_hash({"source": source, "version": 1})
            return source_hash, "legacy_task_payload_invalid", source_hash

    def deserialize_row_fields(self, row: Any, json_fields: Sequence[str]) -> dict[str, Any] | None:
        """
        Converts a sqlite3.Row object to a dictionary, deserializing specified JSON fields.

        If a field listed in `json_fields` contains a string, it attempts to
        parse it as JSON. If parsing fails, the field value is set to None
        and a warning is logged.

        Args:
            row: The sqlite3.Row object to convert. If None, returns None.
            json_fields: A sequence of field names that should be treated as JSON strings
                         and deserialized.

        Returns:
            A dictionary representing the row with specified fields deserialized,
            or None if the input `row` is None.
        """
        if not row:
            return None
        item = dict(row)
        for field in json_fields:
            if field in item and isinstance(item[field], str):
                try:
                    item[field] = json.loads(item[field])
                except json.JSONDecodeError:
                    pk_val = item.get('id') or item.get('uuid', 'N/A')  # Try to get an identifier
                    logger.warning(
                        f"Failed to decode JSON for field '{field}' in row (ID: {pk_val}). Value: '{item[field][:100]}...'")
                    item[field] = None  # Or sensible default
        return item
