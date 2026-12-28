"""Persist the verified external deletion prefix and its identities in the home Sync DB."""

from __future__ import annotations

import base64
import json
import sqlite3
from contextlib import closing
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.config_sections.database import sync_notes_deletion_bindings_env
from tldw_Server_API.app.core.security_utils import check_pg_conninfo
from tldw_Server_API.app.core.Utils.sync_wire.errors import SyncStoreError

from .backends.base import BackendType, DatabaseError
from .notes_deletion_ledger import (
    LedgerLocation,
    LedgerRecoveryPage,
    LedgerStamp,
    LedgerUnavailable,
    NotesDeletionLedger,
)

if TYPE_CHECKING:
    from .backends.base import DatabaseConfig
    from .Sync_DB import SyncDatabase

publication_pins: ContextVar[dict | None] = ContextVar("notes_publication_pins", default=None)


def _pin_publication(row: dict, local: str | None, head: LedgerStamp) -> None:
    pins = publication_pins.get()
    if pins is not None:
        pins.setdefault((row["owner_id"], row["dataset_id"]), (row, local, head))


def verify_publication(pins: dict) -> None:
    """A newly accepted purge invalidates bytes rendered under an older home watermark."""
    for (owner, dataset), (row, local, head) in pins.items():
        _, page = _verify_scope(row, _bindings(owner).get(dataset), local)
        if page.head != head:
            raise LedgerUnavailable("Notes deletion authority changed during output")


class NotesDeletionCleanupPending(LedgerUnavailable):
    """An installed decision fences the complete dataset until serving cleanup qualifies."""


def ensure_notes_deletion_schema(db: SyncDatabase, connection: Any) -> None:
    """Keep a single verified scope stamp in the same database as its durable barriers."""
    from .notes_purge_attachments import ensure_attachment_schema

    ensure_attachment_schema(db, connection)
    db.execute(
        """CREATE TABLE IF NOT EXISTS sync_notes_purge_retired_envelopes (
        dataset_id TEXT NOT NULL, client_envelope_id TEXT NOT NULL, device_id TEXT, client_sequence BIGINT,
        PRIMARY KEY (dataset_id,client_envelope_id))""", connection=connection,
    )
    db.execute("CREATE INDEX IF NOT EXISTS idx_purged_notes_device_sequence ON "
               "sync_notes_purge_retired_envelopes(dataset_id,device_id,client_sequence)", connection=connection)
    db.execute(
        """CREATE TABLE IF NOT EXISTS sync_notes_purge_product_proofs (
        owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, note_id TEXT NOT NULL, incarnation TEXT NOT NULL,
        proof TEXT NOT NULL, PRIMARY KEY(owner_id,dataset_id,note_id,incarnation))""",
        connection=connection,
    )
    db.execute(
        """CREATE TABLE IF NOT EXISTS sync_notes_deletion_home (
        owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, generation TEXT NOT NULL,
        authority_id TEXT NOT NULL, ledger_id TEXT NOT NULL, sequence BIGINT NOT NULL,
        stamp_mac TEXT NOT NULL, default_personal INTEGER NOT NULL, quarantined INTEGER NOT NULL DEFAULT 0,
        genesis_mac TEXT NOT NULL,
        PRIMARY KEY (owner_id, dataset_id))""",
        connection=connection,
    )
    db.execute(
        """CREATE TABLE IF NOT EXISTS sync_notes_deletion_barriers (
        owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, generation TEXT NOT NULL,
        note_id TEXT NOT NULL, incarnation TEXT NOT NULL, purge_id TEXT NOT NULL, sequence BIGINT NOT NULL,
        retired_notes_cursor BIGINT CHECK(retired_notes_cursor>0),
        PRIMARY KEY (owner_id, dataset_id, generation, note_id))""",
        connection=connection,
    )

    columns = db.backend.get_table_info("sync_notes_deletion_barriers", connection=connection)
    if not any(column["name"] == "retired_notes_cursor" for column in columns):
        # Old receipts still reject replay. Only an exact retained envelope can certify its cursor.
        query = (
            "ALTER TABLE sync_notes_deletion_barriers ADD COLUMN IF NOT EXISTS retired_notes_cursor BIGINT CHECK(retired_notes_cursor>0)"
            if db.backend_type == BackendType.POSTGRESQL
            else "ALTER TABLE sync_notes_deletion_barriers ADD COLUMN retired_notes_cursor BIGINT CHECK(retired_notes_cursor>0)"
        )
        db.execute(query, connection=connection)
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_notes_deletion_retired_cursor ON sync_notes_deletion_barriers"
        "(owner_id,dataset_id,generation,retired_notes_cursor) WHERE retired_notes_cursor IS NOT NULL",
        connection=connection,
    )


def _bindings(owner_id: str) -> dict[str, dict]:
    """Read independently deployed operator pins. Never log the secret-valued input."""
    raw = sync_notes_deletion_bindings_env()
    if raw is None:
        return {}
    try:
        config = json.loads(raw)
        scopes = config.get(owner_id, {})
        if not isinstance(scopes, dict) or not all(isinstance(item, dict) for item in scopes.values()):
            raise ValueError
        return scopes
    except (ValueError, AttributeError, TypeError, RecursionError) as error:
        raise LedgerUnavailable("Invalid independent Notes enrollment configuration") from error


def require_unconfigured_default(owner_id: str) -> None:
    """Do not interpret a missing Sync database as an unprovisioned Notes default."""
    if any(binding.get("default_personal") is not False for binding in _bindings(owner_id).values()):
        raise LedgerUnavailable("Enrolled default Notes home is missing")


def _ledger(binding: dict, local: str | None) -> NotesDeletionLedger:
    from .DB_Backups import _get_backup_base_dir
    from .db_path_utils import DatabasePaths

    try:
        roots = tuple(Path(item) for item in binding.get("additional_backup_roots", []))
        if local and str(local) != ":memory:":
            roots += (Path(local).resolve().parent,)
        location = LedgerLocation(
            Path(binding["path"]),
            DatabasePaths.resolve_user_db_base_dir(),
            Path(_get_backup_base_dir()).resolve(),
            roots,
        )
        return NotesDeletionLedger(
            location, binding["authority_id"], binding["ledger_id"], base64.b64decode(binding["key"], validate=True)
        )
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise LedgerUnavailable("Invalid independent Notes ledger binding") from error


def _verify_scope(row: dict | None, binding: dict | None, local: str | None) -> tuple[LedgerStamp, LedgerRecoveryPage]:
    """Authenticate the exact home prefix and its owner-scoped decisions against the independent ledger."""
    if (
        not row
        or not binding
        or row["generation"] != binding.get("generation")
        or row["genesis_mac"] != binding.get("genesis_mac")
        or row["ledger_id"] != binding.get("ledger_id")
        or row["authority_id"] != binding.get("authority_id")
        or type(binding.get("default_personal")) is not bool
        or bool(row["default_personal"]) != binding["default_personal"]
    ):
        raise LedgerUnavailable("Missing or changed independent Notes enrollment")
    ledger = _ledger(binding, local)
    home = LedgerStamp(row["ledger_id"], row["sequence"], row["stamp_mac"])
    return home, ledger.recover(home, scope=(row["owner_id"], row["dataset_id"]))


class NotesDeletionHome:
    """Check owner-scoped enrollment and atomically install recoverable external decisions."""

    def __init__(self, db: SyncDatabase) -> None:
        self.db = db

    def _row(self, owner_id: str, dataset_id: str, connection: Any = None) -> dict | None:
        rows = self.db.execute(
            "SELECT * FROM sync_notes_deletion_home WHERE owner_id=? AND dataset_id=?",
            (owner_id, dataset_id),
            connection=connection,
        ).rows
        return rows[0] if rows else None

    def retired_notes_cursor(self, owner_id: str, dataset_id: str, *, connection: Any = None) -> int | None:
        """Return the verified retired Notes cursor, pausing a journal that could reuse it."""
        with self.db.backend.transaction(connection) as conn:
            row = self.db.execute(
                """SELECT MAX(b.retired_notes_cursor) AS retired FROM sync_notes_deletion_barriers b
                   JOIN sync_notes_deletion_home h ON h.owner_id=b.owner_id
                     AND h.dataset_id=b.dataset_id AND h.generation=b.generation
                   WHERE b.owner_id=? AND b.dataset_id=? AND b.retired_notes_cursor IS NOT NULL""",
                (owner_id, dataset_id), connection=conn,
            ).rows[0]
            retired = row["retired"]
            if retired is None:
                return None
            sql = (
                "SELECT pg_sequence_last_value(pg_get_serial_sequence('sync_envelopes','server_sequence')::regclass) AS allocated"
                if self.db.backend_type == BackendType.POSTGRESQL
                else "SELECT seq AS allocated FROM sqlite_sequence WHERE name='sync_envelopes'"
            )
            sequence = self.db.execute(sql, connection=conn).rows
            if not sequence or (sequence[0]["allocated"] or 0) < retired or self.db.execute(
                "SELECT 1 FROM sync_envelopes WHERE server_sequence=?", (retired,), connection=conn
            ).rows:
                raise LedgerUnavailable("The Notes journal sequence requires recovery")
            return int(retired)

    def is_protected(self, owner_id: str, dataset_id: str) -> bool:
        """Select already enrolled or independently configured scopes before streaming."""
        return self._row(owner_id, dataset_id) is not None or dataset_id in _bindings(owner_id)

    def enroll(self, owner_id: str, dataset_id: str) -> None:
        """Provision an empty independent ledger for the owner's Notes home or reserved default."""
        from tldw_Server_API.app.core.Sync_Contracts.reading_bookmarks import READING_ONLY_DATASET

        binding = _bindings(owner_id).get(dataset_id)
        dataset = self.db.get_dataset(dataset_id, owner_user_id=owner_id)
        reserved = bool(
            dataset and dataset.metadata.get(READING_ONLY_DATASET) is True
            and dataset.metadata.get("default_personal") is True
            and dataset.metadata.get("client_family") == "chatbook"
            and dataset.encryption_policy == "server_trusted_v1"
        )
        if (
            not binding
            or not dataset
            or dataset.scope_type != "personal"
            or dataset.archived_at is not None
            or ("notes.note" not in dataset.domains and not reserved)
            or not isinstance(binding.get("genesis_mac"), str)
            or not isinstance(binding.get("generation"), str)
            or not binding["generation"]
            or type(binding.get("default_personal")) is not bool
            or binding["default_personal"] != bool(dataset.metadata.get("default_personal"))
        ):
            raise LedgerUnavailable("Cannot enroll an unverified Notes scope")
        ledger = _ledger(binding, self.db.backend.config.sqlite_path)
        genesis = LedgerStamp(ledger.ledger_id, 0, binding["genesis_mac"])
        if ledger.recover(genesis).head != genesis:
            raise LedgerUnavailable("Initial enrollment requires an empty, independently verified ledger")
        with self.db.backend.transaction() as conn:
            existing = self._row(owner_id, dataset_id, conn)
            if existing:
                raise LedgerUnavailable("Notes home already enrolled")
            self.db.execute(
                """INSERT INTO sync_notes_deletion_home
                (owner_id,dataset_id,generation,authority_id,ledger_id,sequence,stamp_mac,default_personal,genesis_mac)
                VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    owner_id,
                    dataset_id,
                    binding["generation"],
                    ledger.authority_id,
                    ledger.ledger_id,
                    0,
                    genesis.mac,
                    int(binding["default_personal"]),
                    genesis.mac,
                ),
                connection=conn,
            )

    def _marked(self, owner_id: str) -> list[dict]:
        return self.db.execute(
            "SELECT dataset_id, default_personal FROM sync_notes_deletion_home WHERE owner_id=?", (owner_id,)
        ).rows

    def require_default_selection(self, owner_id: str, dataset_id: str | None) -> None:
        """Check the catalog default against independent and durable enrollment before bootstrap."""
        cfg = _bindings(owner_id)
        marked = self._marked(owner_id)
        defaults = {key for key, value in cfg.items() if value.get("default_personal") is not False}
        defaults.update(row["dataset_id"] for row in marked if row["default_personal"])
        if defaults and defaults != {dataset_id}:
            raise LedgerUnavailable("Enrolled default Notes home is missing or replaced")
        if dataset_id is not None:
            if (
                dataset_id in cfg
                and cfg[dataset_id].get("default_personal") is not True
                or any(row["dataset_id"] == dataset_id and not row["default_personal"] for row in marked)
            ):
                raise LedgerUnavailable("Unexpected default Notes home")
            self.require_ready(owner_id, dataset_id)

    def require_discovery(self, owner_id: str, dataset_ids: set[str]) -> None:
        """An incomplete catalog cannot silently omit independently enrolled Notes scopes."""
        expected = {row["dataset_id"] for row in self._marked(owner_id)} | set(_bindings(owner_id))
        if not expected <= dataset_ids:
            raise LedgerUnavailable("Restore inventory omits an enrolled Notes dataset")

    def require_ready(self, owner_id: str, dataset_id: str, *, connection: Any = None) -> None:
        """Verify the exact scope before access and catch up one bounded, transactional page."""
        try:
            self._check(owner_id, dataset_id, connection=connection)
        except (DatabaseError, sqlite3.Error) as error:
            raise LedgerUnavailable("Cannot verify or install the home Notes recovery state") from error

    def _check(self, owner_id: str, dataset_id: str, *, connection: Any = None) -> None:
        row = self._row(owner_id, dataset_id, connection)
        binding = _bindings(owner_id).get(dataset_id)
        if row is None and binding is None:
            return
        if row is None:
            raise LedgerUnavailable("Missing or changed independent Notes enrollment")
        home, page = _verify_scope(row, binding, self.db.backend.config.sqlite_path)
        _pin_publication(row, self.db.backend.config.sqlite_path, page.head)
        if page.entries:
            # An internal caller already holding a product/Sync write lock cannot start a second
            # transaction or acknowledge recovery inside a transaction its caller might roll back.
            if connection is not None:
                raise LedgerUnavailable("Reconcile Notes before beginning this mutation")
            with self.db.backend.transaction() as conn:
                last = page.entries[-1][0]
                quarantine = bool(row["quarantined"]) or any(
                    (item.owner_id, item.dataset_id) == (owner_id, dataset_id) for _, item in page.entries
                )
                changed = self.db.execute(
                    """UPDATE sync_notes_deletion_home SET sequence=?,stamp_mac=?,quarantined=?
                    WHERE owner_id=? AND dataset_id=? AND ledger_id=? AND sequence=? AND stamp_mac=?""",
                    (
                        last.sequence,
                        last.mac,
                        int(quarantine),
                        owner_id,
                        dataset_id,
                        home.ledger_id,
                        home.sequence,
                        home.mac,
                    ),
                    connection=conn,
                )
                if changed.rowcount != 1:
                    raise LedgerUnavailable("Concurrent Notes recovery; retry")
                for stamp, selection in page.entries:
                    if (selection.owner_id, selection.dataset_id) == (owner_id, dataset_id):
                        for note_id, incarnation in selection.items:
                            self.db.execute(
                                """INSERT INTO sync_notes_deletion_barriers
                                (owner_id,dataset_id,generation,note_id,incarnation,purge_id,sequence)
                                VALUES (?,?,?,?,?,?,?)""",
                                (
                                    owner_id,
                                    dataset_id,
                                    selection.dataset_generation,
                                    note_id,
                                    incarnation,
                                    selection.purge_id,
                                    stamp.sequence,
                                ),
                                connection=conn,
                            )
            if last != page.head:
                raise LedgerUnavailable("Additional Notes recovery pages are pending")
        installed = self._row(owner_id, dataset_id, connection)
        if not installed or installed["sequence"] != page.head.sequence or installed["stamp_mac"] != page.head.mac:
            raise LedgerUnavailable("Home Notes recovery changed during admission")
        if page.scope_has_barrier or installed["quarantined"]:
            if page.scope_has_unqualified or not page.scope_has_barrier:
                raise NotesDeletionCleanupPending("Installed Notes barriers are pending serving cleanup")
            from .notes_purge_cleanup import repair_home

            try:
                repair_home(self, owner_id, dataset_id, binding, page, connection=connection)
            except Exception as error:
                raise NotesDeletionCleanupPending("Native Notes cleanup requires recovery") from error


def _existing_owner_rows(owner_id: str, config: DatabaseConfig) -> list[dict]:
    """Read enrolled scope stamps without initializing a Sync database or running migrations."""
    from .backends.base import BackendType
    from .backends.factory import DatabaseBackendFactory

    select = "SELECT * FROM sync_notes_deletion_home WHERE owner_id=?"
    if config.backend_type == BackendType.POSTGRESQL:
        backend = DatabaseBackendFactory.create_backend(config)
        conn = backend.connect()
        try:
            if not backend.table_exists("sync_notes_deletion_home", connection=conn):
                return []
            return backend.execute(select, (owner_id,), connection=conn).rows
        finally:
            backend.disconnect(conn)
    if not config.sqlite_path or config.sqlite_path == ":memory:":
        return []
    db_path = Path(config.sqlite_path).expanduser().resolve()
    if not db_path.is_file():
        return []
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("BEGIN")
        if not conn.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='sync_notes_deletion_home'"
        ).fetchone():
            return []
        return [dict(row) for row in conn.execute(select, (owner_id,))]


def require_owner_notes_reads(owner_id: str) -> bool:
    """Check every relevant Sync enrollment before opening an owner's shared product Notes DB."""
    from .Sync_DB import SyncDatabase, _reject_shared_sync_store_in_multi_user_mode
    from .sync_storage_target import sync_storage_target_for_user

    try:
        bindings = _bindings(owner_id)
        target = sync_storage_target_for_user(owner_id)
        if target.configured:
            _reject_shared_sync_store_in_multi_user_mode()
        if target.backend == BackendType.POSTGRESQL:
            # The backend refuses this URL too, but this can name the setting. Other callers must keep getting
            # its DatabaseError: after a SyncStoreConfigurationError, chats saved meanwhile would never reach Sync.
            try:
                check_pg_conninfo(target.location)
            except ValueError as error:
                raise SyncStoreError(f"SYNC_V2_DATABASE_URL cannot be used: {error}") from None
        config = target.database_config()
        rows = {row["dataset_id"]: row for row in _existing_owner_rows(owner_id, config)}
        for dataset_id in rows.keys() | bindings.keys():
            row = rows.get(dataset_id)
            if row is None:
                raise LedgerUnavailable("Missing or changed independent Notes enrollment")
            home, page = _verify_scope(row, bindings.get(dataset_id), config.sqlite_path)
            _pin_publication(row, config.sqlite_path, page.head)
            if page.scope_has_unqualified or (row["quarantined"] and not page.scope_has_barrier):
                raise NotesDeletionCleanupPending("Owner Notes have a terminal deletion barrier")
            if page.scope_has_barrier:
                # A product-only restore can roll back the owner reservation with the
                # home stamp still current. Reconcile before letting any route read it.
                home_store = SyncDatabase(user_id=owner_id, storage_target=target, initialize=False)
                NotesDeletionHome(home_store).require_ready(owner_id, dataset_id)
                continue
            if page.head != home:
                raise LedgerUnavailable("Reconcile home Notes Sync before opening the product store")
        return bool(rows)
    except LedgerUnavailable:
        raise
    except SyncStoreError as error:
        # Clients are only told that Notes are paused. This text names the setting to correct, never its value.
        logger.error("Notes are unavailable: {}", error)
        raise LedgerUnavailable("Cannot establish the owner's Notes recovery status") from error
    except Exception as error:
        # This is a trust boundary. Driver and deployment errors cannot authorize product access.
        raise LedgerUnavailable("Cannot establish the owner's Notes recovery status") from error


def require_existing_product_owner(product) -> None:
    """Protect alternate content readers that already resolved an authenticated product handle."""
    from .ChaChaNotes_DB import CharactersRAGDB

    if not isinstance(product, CharactersRAGDB):
        return
    owner = str(product.owner_user_id)
    if not require_owner_notes_reads(owner):
        return
    from .backends.base import BackendType
    from .notes_purge_cleanup import _product_for

    active = _product_for(owner)
    if product is active:
        return
    if active.backend_type != product.backend_type:
        raise LedgerUnavailable("Notes product owner changed")
    if product.backend_type == BackendType.SQLITE and active.db_path != product.db_path:
        raise LedgerUnavailable("An alternate Notes database requires recovery")
    # An old open descriptor can outlive replacement of the file at its path.
    # Verify the selected handle actually observes every installed reservation.
    query = "SELECT note_id,incarnation,purge_id FROM notes_purged_identities WHERE owner_user_id=? ORDER BY note_id"
    current = [dict(r) for r in active.get_connection().execute(query, (owner,)).fetchall()]
    observed = [dict(r) for r in product.get_connection().execute(query, (owner,)).fetchall()]
    if current != observed:
        raise LedgerUnavailable("An alternate Notes product generation requires recovery")


def _enroll_from_cli() -> None:
    """Provision only the home marker for an already initialized and pinned external ledger."""
    import argparse

    from .Sync_DB import SyncDatabase
    from .sync_owner_storage import sync_v2_storage_exists_for_user

    parser = argparse.ArgumentParser(
        description="Enroll an existing Notes home with its separately provisioned ledger."
    )
    parser.add_argument("operation", choices=["enroll"])
    parser.add_argument("--owner-id", required=True)
    parser.add_argument("--dataset-id", required=True)
    args = parser.parse_args()
    try:
        if not sync_v2_storage_exists_for_user(args.owner_id):
            raise LedgerUnavailable("Existing Notes home was not found")
        db = SyncDatabase(user_id=args.owner_id)
        NotesDeletionHome(db).enroll(args.owner_id, args.dataset_id)
    except SyncStoreError as error:
        parser.exit(1, f"Enrollment refused. {error}\n")
    except (LedgerUnavailable, DatabaseError):
        parser.exit(
            1,
            "Enrollment refused. Verify the existing home, independent pin, empty ledger "
            "and any SYNC_V2_DATABASE_URL.\n",
        )


if __name__ == "__main__":
    _enroll_from_cli()
