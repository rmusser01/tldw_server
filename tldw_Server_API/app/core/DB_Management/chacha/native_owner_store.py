"""Durable native write admission and owner-wide closure epochs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.native_fork_store import NativeForkStoreError
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import NativeAdmission

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


class NativeOwnerStore:
    """Serialize native mutations after operation locks and before graph locks."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self._db = db

    def lock(self, client_id: str, *, conn: Any, create: bool = True) -> Mapping[str, Any]:
        """Create and lock the exact owned lifecycle row, including during cleanup."""
        self._db.native_forks._require_active_transaction(conn)
        if not client_id or client_id != self._db.client_id or client_id != self._db.owner_user_id:
            raise NativeForkStoreError("native_owner_mismatch")
        self._qualify(conn)
        suffix = " FOR UPDATE" if self._db.backend_type == BackendType.POSTGRESQL else ""
        query = (
            "SELECT * FROM native_chat_owner_lifecycle WHERE client_id = ? FOR UPDATE"
            if suffix
            else "SELECT * FROM native_chat_owner_lifecycle WHERE client_id = ?"
        )
        row = conn.execute(query, (client_id,)).fetchone()
        if row is None and create:
            now = self._db._get_current_utc_timestamp_iso()
            conn.execute(
                "INSERT INTO native_chat_owner_lifecycle "
                "(client_id, state, admission_epoch, owner_namespace_id, writer_protocol_version, created_at, updated_at) "
                "VALUES (?, 'open', 0, ?, 0, ?, ?) ON CONFLICT (client_id) DO NOTHING",
                (client_id, uuid4().hex, now, now),
            )
            row = conn.execute(query, (client_id,)).fetchone()
        if row is None:
            raise NativeForkStoreError("native_owner_namespace_missing")
        return dict(row)

    def capture(self, client_id: str, *, conn: Any) -> NativeAdmission:
        """Capture in a short separate transaction before asynchronous acceptance."""
        row = self.lock(client_id, conn=conn)
        if row["state"] != "open":
            raise NativeForkStoreError("native_owner_admission_closed")
        return NativeAdmission(client_id, row["admission_epoch"], row["owner_namespace_id"])

    def require_open(self, admission: NativeAdmission, *, conn: Any) -> None:
        """Require the original authenticated epoch; reopening cannot refresh it."""
        if not isinstance(admission, NativeAdmission):
            raise NativeForkStoreError("native_owner_admission_required")
        row = self.lock(admission.client_id, conn=conn)
        if admission.owner_namespace_id != row["owner_namespace_id"]:
            raise NativeForkStoreError("native_owner_namespace_stale")
        if row["admission_epoch"] != admission.epoch:
            raise NativeForkStoreError("native_owner_epoch_stale")
        if row["state"] != "open":
            raise NativeForkStoreError("native_owner_admission_closed")

    def close_admission(self, client_id: str, *, expected_epoch: int, conn: Any) -> int:
        """Close under the lifecycle lock only; repeat closure joins its same epoch."""
        row = self.lock(client_id, conn=conn)
        NativeAdmission(client_id, expected_epoch, row["owner_namespace_id"])
        if row["state"] == "erasing" and row["admission_epoch"] == expected_epoch + 1:
            return row["admission_epoch"]
        if row["state"] != "open" or row["admission_epoch"] != expected_epoch:
            raise NativeForkStoreError("native_owner_epoch_stale")
        closed_epoch = expected_epoch + 1
        conn.execute(
            "UPDATE native_chat_owner_lifecycle SET state = 'erasing', admission_epoch = ?, updated_at = ? "
            "WHERE client_id = ? AND state = 'open' AND admission_epoch = ?",
            (closed_epoch, self._db._get_current_utc_timestamp_iso(), client_id, expected_epoch),
        )
        return closed_epoch

    def reopen_admission(
        self, client_id: str, *, closed_epoch: int, conn: Any, completion_id: str | None = None
    ) -> None:
        """Idempotently reopen only the matching closed epoch, without advancing it."""
        row = self.lock(client_id, conn=conn)
        NativeAdmission(client_id, closed_epoch, row["owner_namespace_id"])
        if row["admission_epoch"] != closed_epoch:
            raise NativeForkStoreError("native_owner_epoch_stale")
        epoch = self._db.native_erasure.get_epoch_or_none(closed_epoch, conn=conn)
        if epoch is not None and (
            epoch.phase not in ("verified", "reopened") or completion_id is None or completion_id != epoch.completion_id
        ):
            raise NativeForkStoreError("native_erasure_incomplete")
        conn.execute(
            "UPDATE native_chat_owner_lifecycle SET state = 'open', updated_at = ? "
            "WHERE client_id = ? AND state = 'erasing' AND admission_epoch = ?",
            (self._db._get_current_utc_timestamp_iso(), client_id, closed_epoch),
        )

    def acknowledge_writer_cutover(
        self, *, owner_namespace_id: str, expected_epoch: int, protocol_version: int, conn: Any
    ) -> None:
        """Trusted fixed v1 namespace/epoch CAS; flags alone never qualify writers."""
        NativeAdmission(self._db.client_id, expected_epoch, owner_namespace_id)
        if type(protocol_version) is not int or protocol_version != 1:
            raise NativeForkStoreError("native_writer_protocol_invalid")
        row = self.lock(self._db.client_id, conn=conn, create=False)
        if row["owner_namespace_id"] != owner_namespace_id:
            raise NativeForkStoreError("native_owner_namespace_stale")
        if row["admission_epoch"] != expected_epoch:
            raise NativeForkStoreError("native_owner_epoch_stale")
        conn.execute(
            "UPDATE native_chat_owner_lifecycle SET writer_protocol_version = 1 WHERE client_id = ? AND owner_namespace_id = ? AND admission_epoch = ?",
            (self._db.client_id, owner_namespace_id, expected_epoch),
        )

    def _qualify(self, conn: Any) -> None:
        """Verify the current graph and effective PostgreSQL tenant on this handle."""
        from .native_catalog_convergence import qualify_chat_catalogs
        from .native_settlement_schema import POSTGRES_SETTLEMENT_VERSION, SQLITE_SETTLEMENT_VERSION

        postgres = self._db.backend_type == BackendType.POSTGRESQL
        version = self._db.ctx.postgres_schema_version if postgres else self._db.ctx.code_schema_version
        try:
            qualify_chat_catalogs(
                conn, postgres=postgres, require_erasure=True,
                require_settlement=version >= (POSTGRES_SETTLEMENT_VERSION if postgres else SQLITE_SETTLEMENT_VERSION),
            )
        except ValueError as exc:
            raise NativeForkStoreError("native_erasure_catalog_unqualified") from exc
        if (
            postgres
            and conn.execute("SELECT current_setting('app.current_user_id', true) AS tenant").fetchone()["tenant"]
            != self._db.client_id
        ):
            raise NativeForkStoreError("native_owner_mismatch")

    def is_erased_key(self, client_id: str, kind: str, operation_id: str, *, conn: Any) -> bool:
        """Read only minimal owned key authority, with no lifecycle or graph lock."""
        if not client_id or client_id != self._db.client_id:
            raise NativeForkStoreError("native_owner_mismatch")
        self._qualify(conn)
        return (
            conn.execute(
                "SELECT 1 FROM native_chat_erased_keys WHERE client_id = ? AND operation_kind = ? AND operation_id = ?",
                (client_id, kind, operation_id),
            ).fetchone()
            is not None
        )
