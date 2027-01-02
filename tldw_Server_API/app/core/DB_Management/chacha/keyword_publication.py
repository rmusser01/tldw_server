"""Private fresh-generation keyword publication admission."""

import hashlib
import json
import sqlite3
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from ..backends.base import BackendType, DatabaseBackend, LockWaitTimeoutError
from ..backends.publication_control import PublicationControlError
from ..backends.sqlite_backend import SQLiteConnectionPool, _PublicationSQLiteConnection
from .operation_scope import ConnectionState

if TYPE_CHECKING:
    from ..backends.postgresql_backend import PostgreSQLBackend, PostgreSQLConnectionPool
    from ..ChaChaNotes_DB import CharactersRAGDB


_OWNER_PHASES = {
    "start": "starting",
    "fts_checkpoint": "active",
    "commit": "settling",
    "rollback": "settling",
    "dispose": "settling",
}
# Built-in main-schema FTS5 tables declared by the ChaCha schema.
_SQLITE_FTS_TABLES = frozenset({
    "character_cards_fts",
    "character_exemplars_fts",
    "conversations_fts",
    "flashcards_fts",
    "keyword_collections_fts",
    "keywords_fts",
    "manuscript_scenes_fts",
    "messages_fts",
    "notes_fts",
    "quiz_questions_fts",
})


class _PublicationAdmission:
    """The sole authority for one connection, generation and owner execution."""

    def __init__(self, connection: Any, state: Any) -> None:
        self.connection = connection
        self.state = state
        self.generation = object()
        self.execution = ConnectionState._execution_key()
        self.phase = "starting"
        self.rollback_only = False
        self._transaction_lost = False
        self._control_violation = False
        self._in_flight = False
        self._owner_operation: tuple[str, object, tuple[int, Any]] | None = None
        self._sqlite_fts_observed: set[str] = set()
        self._sqlite_fts_touched: set[str] = set()
        self.owner_began = False
        self.commit_authorized = False
        self.native_outcome = "pending"
        self._callbacks = 0
        self.backend: DatabaseBackend
        self.pool: SQLiteConnectionPool | PostgreSQLConnectionPool | None = None
        self.owner_client_ids: tuple[str, ...] = ()
        self.schema_name: str
        self.lock_keys: tuple[tuple[int, int], ...]

    @property
    def _attached_pool(self) -> "SQLiteConnectionPool | PostgreSQLConnectionPool":
        """Publication controls require an attached checkout."""
        if self.pool is None:
            raise PublicationControlError()
        return self.pool

    @property
    def control_violation(self) -> bool:
        """Return only the current driver dispatch's refusal attribution."""
        return self._control_violation

    @property
    def sqlite_fts_checkpoint_active(self) -> bool:
        return self._owner_operation is not None and self._owner_operation[0] == "fts_checkpoint"

    @property
    def sqlite_fts_checkpoint_needed(self) -> bool:
        return bool(self._sqlite_fts_touched) and not self.rollback_only

    @staticmethod
    def _sqlite_fts_shadow_index(table: str | None) -> str | None:
        if table is None:
            return None
        index, _, suffix = table.rpartition("_")
        if index in _SQLITE_FTS_TABLES and suffix in {"data", "idx", "config", "docsize", "content"}:
            return index
        return None

    def observe_sqlite_fts_shadow_write(self, table: str | None) -> None:
        index = self._sqlite_fts_shadow_index(table)
        if index is not None:
            self._sqlite_fts_observed.add(index)

    def confirm_sqlite_fts_writes(self, executed: bool) -> None:
        if executed:
            self._sqlite_fts_touched.update(self._sqlite_fts_observed)
        self._sqlite_fts_observed.clear()

    def sqlite_fts_shadow_is_touched(self, table: str | None) -> bool:
        index = self._sqlite_fts_shadow_index(table)
        return index is not None and index in self._sqlite_fts_touched

    @contextmanager
    def dispatch_scope(self, connection: Any) -> Iterator[None]:
        """Refuse nested entry before resetting the enclosing attribution."""
        if (
            self.phase != "active"
            or self._in_flight
            or self._owner_operation is not None
            or not self.validate_generation(connection)
        ):
            self.refuse()
            raise PublicationControlError()
        self._control_violation = False
        self._in_flight = True
        try:
            yield
        except BaseException:
            self.rollback_only = True
            raise
        finally:
            self._in_flight = False

    def _current(self, connection: Any) -> bool:
        return (
            # SQLite state is thread-local; establish execution before reading it.
            self.execution_is_current()
            and connection is self.connection
            and connection._publication_control is self
            and self.state.publication_admission is self
            and self.state.conn is connection
        )

    def execution_is_current(self) -> bool:
        """Identify the owner execution without probing another checkout."""
        return self.execution == ConnectionState._execution_key()

    def refuse(self) -> None:
        """Late effect-free refusals cannot rewrite an authorized settlement."""
        with self._attached_pool._lock:
            self._control_violation = True
            if not self.commit_authorized:
                self.rollback_only = True

    @contextmanager
    def callback_scope(self) -> Iterator[None]:
        """Driver callbacks have no settlement authority, even when reentrant."""
        self._callbacks += 1
        try:
            yield
        finally:
            self._callbacks -= 1

    @contextmanager
    def owner_control(self, connection: Any, operation: str) -> Iterator[None]:
        """Track one private native operation; never grant public permission."""
        expected_phase = _OWNER_PHASES.get(operation)
        if (
            expected_phase is None
            or self.phase != expected_phase
            or not self._current(connection)
            or self._owner_operation is not None
            or self._in_flight
            or self._callbacks
            or (operation == "commit" and self.rollback_only)
            or (
                operation == "fts_checkpoint"
                and (
                    type(connection) is not _PublicationSQLiteConnection
                    or not self.sqlite_fts_checkpoint_needed
                    or not self.validate_generation(connection)
                )
            )
        ):
            raise PublicationControlError()
        self._control_violation = False
        self._owner_operation = operation, self.generation, self.execution
        try:
            yield
        finally:
            self._owner_operation = None

    def allow_control(self, connection: Any, operation: str) -> bool:
        """Every public control refuses, including during private settlement."""
        self.refuse()
        return False

    def authorize_owner(self, connection: Any, operation: str, decision: int = sqlite3.SQLITE_OK) -> bool:
        """Authorize only the fixed native operation currently owned here."""
        with self._attached_pool._lock:
            allowed = (
                self._current(connection)
                and self._owner_operation == (operation, self.generation, self.execution)
                and not self._callbacks
                and self.phase == _OWNER_PHASES.get(operation)
                and not (operation in {"start", "commit", "fts_checkpoint"} and self.rollback_only)
                and (
                    operation != "fts_checkpoint"
                    or (decision == sqlite3.SQLITE_OK and self.validate_generation(connection))
                )
            )
            if not allowed:
                self.refuse()
            elif operation == "commit" and decision == sqlite3.SQLITE_OK:
                self.commit_authorized = True
            return allowed

    def validate_generation(self, connection: Any) -> bool:
        """Public work requires this live record, execution and transaction."""
        if not self._current(connection) or self.phase != "active":
            self.refuse()
            return False
        try:
            live = (
                connection.in_transaction
                if isinstance(connection, sqlite3.Connection)
                else connection.info.transaction_status.name == "INTRANS"
            )
        except sqlite3.Error:
            live = False
        if self._transaction_lost or not live:
            self._transaction_lost = self.rollback_only = True
            return False
        return True

    def acquire(self, connection: Any) -> Any:
        """Acquisition must not probe or replace a live pinned generation."""
        if (
            self.phase != "active"
            or self._in_flight
            or self._owner_operation is not None
            or not self.validate_generation(connection)
        ):
            self.refuse()
            raise PublicationControlError() from None
        return connection

    def retire(self) -> None:
        """Retire only after verified settlement or checkout invalidation."""
        with self._attached_pool._lock:
            self.phase = "retired"
            self._owner_operation = None
            self.connection._publication_control = None
            if getattr(self.state, "publication_admission", None) is self:
                self.state.publication_admission = None


def chacha_in_transaction(db: "CharactersRAGDB") -> bool:
    """Whether this database's current operation already has a transaction.

    Endpoint publication owners use this before acquiring process locks to
    avoid borrowing an outer transaction with a reversed lock order.
    PostgreSQL cannot distinguish raw BEGIN from an implicit transaction by
    driver status. Publication owners must check before their own reads and
    treat any pre-existing transaction as borrowed, never settle it.
    """
    if db.backend_type == BackendType.SQLITE:
        return bool(db.get_connection().in_transaction)
    state = db.ctx.connection_state()
    backend = getattr(state, "backend_ref", None) or db.backend
    raw = db.get_connection()._connection
    driver_status = getattr(getattr(raw, "info", None), "transaction_status", None)
    return bool(
        getattr(db.ctx.connection_state(), "tx_depth", 0)
        or cast("PostgreSQLBackend", backend)._tx_depth(raw)
        or getattr(driver_status, "name", None) not in {None, "IDLE"}
    )


def require_managed_transaction_connection(db: "CharactersRAGDB", conn: Any) -> None:
    """Require the current operation's ChaCha transaction before publication.

    Native PostgreSQL backend transactions cannot safely use ambient ChaCha
    metadata methods, which otherwise may commit the caller's transaction.
    Foreign, idle, or native-only connections reject before any insertion.
    """
    from ..ChaChaNotes_DB import BackendConnectionWrapper, InputError

    current = db.get_connection()
    if db.backend_type == BackendType.SQLITE:
        valid = conn is current and current.in_transaction
    else:
        valid = (
            isinstance(conn, BackendConnectionWrapper)
            and conn._db is db
            and conn._connection is current._connection
            and getattr(db.ctx.connection_state(), "tx_depth", 0) > 0
            and cast("PostgreSQLBackend", conn._backend)._tx_depth(conn._connection) == 0
        )
    if not valid:
        raise InputError("Publication requires a connection from the current ChaCha transaction.")


@contextmanager
def tagging_read_snapshot(db: "CharactersRAGDB") -> Iterator[Any]:
    """Own a short read snapshot, yielding no checkout for caller-owned work."""
    from ..ChaChaNotes_DB import BackendManagedTransaction

    state = db.ctx.connection_state()
    if getattr(state, "borrowed", False) or getattr(state, "tx_depth", 0):
        yield None
        return
    if getattr(getattr(state, "conn", None), "in_transaction", False) or db.get_connection().in_transaction:
        yield None
        return
    checkout = state.conn
    if db.backend_type == BackendType.SQLITE:
        # Ordinary writes take BEGIN IMMEDIATE, which would block behind a deleter.
        checkout.execute("BEGIN DEFERRED")
        try:
            yield checkout
        finally:
            checkout.rollback()
    else:
        read = BackendManagedTransaction(db, preserve_existing=True)
        with read as conn:
            if not read._managed or state.conn is not checkout:
                yield None
                return
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            yield checkout


def require_keyword_publication(db: "CharactersRAGDB", conn: Any, *, owner_client_id: str | None = None) -> None:
    """Require a live admitted join; SQLite device labels are not owners."""
    from ..ChaChaNotes_DB import InputError

    state = db.ctx.connection_state()
    admission = getattr(state, "publication_admission", None)
    if db.backend_type == BackendType.POSTGRESQL:
        conn = getattr(conn, "_connection", conn)
    if (
        admission is None
        or admission.phase != "active"
        or admission.execution != ConnectionState._execution_key()
        or admission.connection is not conn
        or getattr(state, "conn", None) is not conn
        or conn is None
        or conn._publication_control is not admission
        or not conn.in_transaction
        or (
            db.backend_type == BackendType.POSTGRESQL
            and (
                not admission.validate_generation(conn)
                or (owner_client_id is not None and owner_client_id not in admission.owner_client_ids)
            )
        )
    ):
        raise InputError("Keyword publication requires the current admitted generation")


@contextmanager
def keyword_publication(db: "CharactersRAGDB", *, owner_client_ids: tuple[str, ...] | None = None) -> Iterator[Any]:
    """Own a fresh publication or join only an already-admitted owner."""
    from ..ChaChaNotes_DB import (
        CharactersRAGDBError,
        InputError,
        KeywordPublicationBusyError,
        TransactionContextManager,
    )

    if db.backend_type == BackendType.POSTGRESQL:
        with _postgresql_publication(db, owner_client_ids=owner_client_ids) as conn:
            yield conn
        return
    state = db.ctx.connection_state()
    # A retained callback must not run in the ordinary checkout health probe
    # before eligibility is known; an interrupt could discard borrowed work.
    conn = getattr(state, "conn", None)
    if conn is None:
        conn = db.get_connection()
    existing = getattr(state, "publication_admission", None)
    if existing is not None:
        require_keyword_publication(db, conn)
        try:
            yield conn
        except BaseException:
            existing.rollback_only = True
            raise
        return
    if (
        conn.in_transaction
        or type(conn) is not _PublicationSQLiteConnection
        or not conn._publication_capable
        or conn._publication_trace_callback is not None
        or conn._publication_progress_handler is not None
        or conn.isolation_level is not None
        or (hasattr(sqlite3, "LEGACY_TRANSACTION_CONTROL") and conn.autocommit != sqlite3.LEGACY_TRANSACTION_CONTROL)
    ):
        raise InputError("Keyword publication requires a fresh capable legacy SQLite connection")

    admission = _PublicationAdmission(conn, state)
    admission.backend = db.backend
    pool = cast(SQLiteConnectionPool, admission.backend.get_pool())
    manager = TransactionContextManager(db, publication_admission=admission)
    try:
        pool._attach_publication(admission)
        # Expire inactive statements only after pinning against native close.
        conn._refresh_publication_authorizer()
        try:
            manager.__enter__()
        except sqlite3.Error as exc:
            if getattr(exc, "sqlite_errorcode", 0) & 0xFF == sqlite3.SQLITE_BUSY:
                raise KeywordPublicationBusyError("Keyword publication is busy") from None
            raise CharactersRAGDBError("Keyword publication start failed") from None
        admission.phase = "active"
        try:
            # Refresh the schema under the SQLite write lock, as in the normal outer transaction.
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1")
            yield conn
            if admission.sqlite_fts_checkpoint_needed:
                try:
                    conn._publication_owner_fts_checkpoint(admission)
                except (sqlite3.Error, PublicationControlError):
                    raise CharactersRAGDBError("Keyword publication search checkpoint failed") from None
        except BaseException as exc:
            try:
                manager.__exit__(type(exc), exc, exc.__traceback__)
            except CharactersRAGDBError:
                if isinstance(exc, Exception):
                    raise
                logger.error("Keyword publication rollback failed while preserving the process-control exception")
            if isinstance(exc, PublicationControlError):
                raise CharactersRAGDBError(str(exc)) from None
            raise
        else:
            manager.__exit__(None, None, None)
    finally:
        if admission.pool is not None and admission.phase != "retired":
            primary = sys.exception()
            try:
                manager._finish_publication()
            except CharactersRAGDBError:
                if primary is None:
                    raise
                logger.error("Keyword publication cleanup failed while preserving the primary entry error")


def _publication_lock_keys(schema_name: str, owner_client_ids: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
    """Stable namespace keys; collisions only add conservative serialization."""
    keys = set()
    for owner in owner_client_ids:
        payload = json.dumps(
            ["tldw:chacha:keyword-publication", schema_name, owner],
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("ascii")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        keys.add((int.from_bytes(digest[:4], "big", signed=True), int.from_bytes(digest[4:], "big", signed=True)))
    return tuple(sorted(keys))


def _admit_postgresql(db: "CharactersRAGDB", admission: _PublicationAdmission) -> None:
    """Resolve real storage and take authority before ordered advisory guards."""
    from ..ChaChaNotes_DB import InputError, KeywordPublicationBusyError, SchemaError

    conn = admission.connection

    def execute(query, params=None):
        return conn._publication_admission_execute(admission, query, params)

    deadline = time.monotonic() + 5.0
    binding = execute("SELECT pg_catalog.current_setting('app.current_user_id', true) AS owner")[0]["owner"]
    if binding != db.client_id or any(owner != binding for owner in admission.owner_client_ids):
        raise InputError("Keyword publication owner binding is unavailable")
    tables = (
        "keywords",
        "note_task_scope_authority",
        "notes",
        "conversations",
        "keyword_collections",
        "conversation_keywords",
        "note_keywords",
        "collection_keywords",
        "flashcard_keywords",
    )
    resolved = []
    for table in tables:
        rows = execute(
            "SELECT n.nspname AS schema, c.relname AS name, c.relkind AS kind FROM pg_catalog.pg_class c "
            "JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE c.oid=pg_catalog.to_regclass(%s)",
            (db.ctx.map_table(table),),
        )
        if len(rows) != 1 or rows[0]["kind"] not in {"r", "p"}:
            raise SchemaError("Keyword publication schema is unavailable")
        resolved.append(rows[0])
    schema = resolved[0]["schema"]
    if any(row["schema"] != schema for row in resolved):
        raise SchemaError("Keyword publication schema is unavailable")
    admission.schema_name = schema
    admission.lock_keys = _publication_lock_keys(schema, admission.owner_client_ids)
    timeout = execute("SELECT setting::bigint AS milliseconds FROM pg_catalog.pg_settings WHERE name='lock_timeout'")[0]
    prior = timeout["milliseconds"]

    def budget():
        remaining = int((deadline - time.monotonic()) * 1000)
        if remaining <= 0:
            raise KeywordPublicationBusyError("Keyword publication is busy")
        milliseconds = min(prior, remaining) if prior else remaining
        execute("SELECT pg_catalog.set_config('lock_timeout', %s, true)", (f"{milliseconds}ms",))

    try:
        budget()
        authority = resolved[1]
        identifier = db.backend.escape_identifier
        execute(f"LOCK TABLE {identifier(schema)}.{identifier(authority['name'])} IN SHARE MODE")
        for key in admission.lock_keys:
            budget()
            execute("SELECT pg_catalog.pg_advisory_xact_lock(%s, %s)", key)
    except LockWaitTimeoutError:
        raise KeywordPublicationBusyError("Keyword publication is busy") from None
    execute("SELECT pg_catalog.set_config('lock_timeout', %s, true)", (f"{prior}ms",))


@contextmanager
def _postgresql_publication(db: "CharactersRAGDB", *, owner_client_ids: tuple[str, ...] | None) -> Iterator[Any]:
    """Own native PG start/settlement; never adopt caller work or a native context."""
    from ..backends.postgresql_backend import (
        PostgreSQLBackend,
        PostgreSQLConnectionPool,
        _PublicationPostgreSQLConnection,
        _PublicationPostgreSQLCursor,
    )
    from ..ChaChaNotes_DB import BackendManagedTransaction, CharactersRAGDBError, InputError

    state = db.ctx.connection_state()
    conn = getattr(state, "conn", None)
    if conn is None:
        conn = db.get_connection()._connection
    existing = getattr(state, "publication_admission", None)
    if existing is not None:
        require_keyword_publication(db, conn)
        if owner_client_ids is not None and any(owner not in existing.owner_client_ids for owner in owner_client_ids):
            raise InputError("Keyword publication cannot add an owner to an admitted generation")
        try:
            yield db.get_connection()
        except BaseException:
            existing.rollback_only = True
            raise
        return
    owners = (db.client_id,) if owner_client_ids is None else owner_client_ids
    pool = db.backend.get_pool()
    if (
        type(conn) is not _PublicationPostgreSQLConnection
        or not isinstance(pool, PostgreSQLConnectionPool)
        or conn._publication_pool is not pool
        or not callable(getattr(pool, "_reserve_lifecycle", None))
        or not conn._publication_capable
        or conn.cursor_factory is not _PublicationPostgreSQLCursor
        or conn.autocommit
        or conn.in_transaction
        or conn._publication_native_contexts
        or conn._publication_pipelines
        or conn._publication_advanced
        or conn.info.pipeline_status.name != "OFF"
        or any(conn._publication_callbacks.values())
        or not conn._publication_lexical_mode()
        or getattr(state, "tx_depth", 0)
        or getattr(state, "borrowed", False)
        or cast(PostgreSQLBackend, db.backend)._tx_depth(conn)
        or type(owners) is not tuple
        or not owners
        or any(type(owner) is not str or not owner or owner != db.client_id for owner in owners)
    ):
        raise InputError("Keyword publication requires a fresh capable bound PostgreSQL connection")
    admission = _PublicationAdmission(conn, state)
    admission.owner_client_ids = tuple(sorted(set(owners)))
    admission.backend = db.backend
    # The owning operation must retain the checkout through admission and retirement.
    with state.use() if isinstance(state, ConnectionState) else nullcontext():
        pool._attach_publication(admission)
        manager = BackendManagedTransaction(db, publication_admission=admission)
        try:
            wrapper = manager.__enter__()
            admission.phase = "admitting"
            try:
                _admit_postgresql(db, admission)
            except BaseException as exc:
                admission.phase = "active"
                manager.__exit__(type(exc), exc, exc.__traceback__)
                raise
            admission.phase = "active"
            try:
                yield wrapper
            except BaseException as exc:
                manager.__exit__(type(exc), exc, exc.__traceback__)
                if isinstance(exc, PublicationControlError):
                    raise CharactersRAGDBError(str(exc)) from None
                raise
            else:
                manager.__exit__(None, None, None)
        finally:
            if admission.phase != "retired":
                primary = sys.exception()
                try:
                    manager._finish_publication()
                except CharactersRAGDBError:
                    if primary is None:
                        raise
                    logger.error("Keyword publication cleanup failed while preserving the primary entry error")
