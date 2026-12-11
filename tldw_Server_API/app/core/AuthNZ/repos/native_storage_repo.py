"""Permanent original AuthNZ identities for configured chat stores."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.dsr_execution_schema import require_chat_pool_catalog
from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject, execution_json
from tldw_Server_API.app.core.AuthNZ.native_quota_erasure_schema import require_native_quota_erasure_catalog
from tldw_Server_API.app.core.AuthNZ.native_storage_authority_schema import (
    NATIVE_AUTHORITY_INVENTORY_LIMIT,
    require_native_storage_authority_catalog,
)
from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetIdentity, ErasedAssetReceipt
from tldw_Server_API.app.core.exceptions import SchemaReadinessError, TransactionPassthroughError
from tldw_Server_API.app.core.Storage.native_storage_authority import (
    NativeCatalogDescriptor,
    NativeStorageAuthority,
    _canonical_path,
    _identity,
    _integer,
    managed_native_root,
)

from ._dual_backend import execute, fetch_all

_MAX_RETAINED_CATALOG_DESCRIPTORS = 2048


class NativeStorageUnavailable(RuntimeError):
    """An original pool cannot be verified in the current AuthNZ store."""


class NativeReservationErased(NativeStorageUnavailable, TransactionPassthroughError):
    """A retained terminal key refuses all attempts to recreate its allocation."""


def original_quota_json(owner_namespace_id: str, user_pool_id: str, pool_ids: tuple[str, ...]) -> str:
    """Canonical original quota binding, shared by reserve and terminal replay."""
    return execution_json({
        "owner_namespace_id": owner_namespace_id,
        "user_pool_id": user_pool_id,
        "pool_ids": list(pool_ids),
    })


class _NativeConflict(ValueError, TransactionPassthroughError):
    """Preserve fixed identity conflict codes across rollback."""


@dataclass
class AuthnzNativeStorageRepo:
    """Resolve, bind and enumerate permanent erasure subjects."""

    db_pool: DatabasePool

    @property
    def _postgres(self) -> bool:
        return self.db_pool.pool is not None

    async def _rows(self, conn: Any, query: str, *args: Any) -> list[dict[str, Any]]:
        return await fetch_all(conn, self._postgres, query, args, ())

    async def _row(self, conn: Any, query: str, *args: Any, lock: bool = False) -> dict[str, Any] | None:
        if lock and self._postgres:
            query += " FOR NO KEY UPDATE"
        rows = await self._rows(conn, query, *args)
        return rows[0] if rows else None

    async def _execute(self, conn: Any, query: str, *args: Any) -> None:
        await execute(conn, self._postgres, query, args)

    @asynccontextmanager
    async def _transaction(self, *, read_only: bool = False) -> AsyncIterator[Any]:
        try:
            transaction = self.db_pool.transaction(read_only=True) if read_only else self.db_pool.transaction()
            async with transaction as conn:
                yield conn
        except _NativeConflict:
            raise
        except Exception as exc:
            raise NativeStorageUnavailable("native_storage_transaction_unavailable") from exc

    async def subject_pool_identity(self, user_id: int) -> str:
        """Resolve only the current attached incarnation; inactive users remain eligible."""
        if type(user_id) is not int or not 1 <= user_id <= 2**63 - 1:
            raise _NativeConflict("native_subject_pool_missing")
        async with self._transaction() as conn:
            await require_chat_pool_catalog(conn, postgres=self._postgres)
            rows = await self._rows(
                conn,
                """SELECT p.pool_id,p.original_entity_id,p.retired_at
                FROM native_storage_pools p JOIN users u ON u.id=p.user_id
                WHERE p.kind='user' AND p.user_id=?""",
                user_id,
            )
            if len(rows) != 1 or rows[0]["original_entity_id"] != user_id or rows[0]["retired_at"] is not None:
                raise _NativeConflict("native_subject_pool_missing")
            pool_id: str = rows[0]["pool_id"]
            return pool_id

    async def resolve_original_chat_subject(self, *, client_id: str, owner_namespace_id: str) -> FrozenChatSubject:
        """Resolve only an immutable retained binding, including retired original owners."""
        if (
            type(client_id) is not str
            or re.fullmatch(r"[1-9][0-9]*", client_id) is None
            or len(client_id) > 19
            or int(client_id) > 2**63 - 1
            or type(owner_namespace_id) is not str
            or re.fullmatch(r"[0-9a-f]{32}", owner_namespace_id) is None
        ):
            raise _NativeConflict("native_chat_original_subject_unavailable")
        async with self._transaction() as conn:
            await require_chat_pool_catalog(conn, postgres=self._postgres)
            rows = await self._rows(
                conn,
                "SELECT original_entity_id,pool_id,chat_owner_namespace_id FROM native_storage_pools "
                "WHERE kind='user' AND chat_owner_namespace_id=? LIMIT 2",
                owner_namespace_id,
            )
            if len(rows) != 1 or rows[0]["original_entity_id"] != int(client_id):
                raise _NativeConflict("native_chat_original_subject_unavailable")
            return FrozenChatSubject(int(client_id), rows[0]["pool_id"], client_id, owner_namespace_id)

    async def bind_chat_store_namespace(
        self, *, user_pool_id: str, owner_namespace_id: str, expected_user_uuid: str | None = None,
    ) -> None:
        """Bind once, with optional validation of the current account before writer admission."""
        # Validate namespace shape before entering the authority transaction.
        FrozenChatSubject(1, user_pool_id, "1", owner_namespace_id)
        async with self._transaction() as conn:
            await require_chat_pool_catalog(conn, postgres=self._postgres)
            row = await self._row(conn, "SELECT * FROM native_storage_pools WHERE pool_id=?", user_pool_id, lock=True)
            if row is None or row["kind"] != "user":
                raise _NativeConflict("native_subject_pool_missing")
            namespace = row["chat_owner_namespace_id"]
            if namespace == owner_namespace_id and expected_user_uuid is None:
                return
            if namespace is not None and namespace != owner_namespace_id:
                raise _NativeConflict("native_chat_namespace_conflict")
            if row["retired_at"] is not None or row["user_id"] != row["original_entity_id"]:
                raise _NativeConflict("native_subject_pool_retired")
            account = await self._row(conn, "SELECT uuid FROM users WHERE id=?", row["user_id"])
            if account is None or expected_user_uuid is not None and str(account["uuid"]) != expected_user_uuid:
                raise _NativeConflict("native_subject_pool_missing")
            if namespace == owner_namespace_id:
                return
            if await self._row(
                conn, "SELECT pool_id FROM native_storage_pools WHERE chat_owner_namespace_id=?", owner_namespace_id
            ):
                raise _NativeConflict("native_chat_namespace_conflict")
            await self._execute(
                conn,
                "UPDATE native_storage_pools SET chat_owner_namespace_id=? WHERE pool_id=?",
                owner_namespace_id,
                user_pool_id,
            )

    async def list_chat_cleanup_subjects(self, *, after_pool_id: str, limit: int) -> tuple[FrozenChatSubject, ...]:
        """Bounded discovery uses original identities, including inactive and detached pools."""
        if type(after_pool_id) is not str or type(limit) is not int or not 1 <= limit <= 1000:
            raise _NativeConflict("native_invalid_cleanup_page")
        async with self._transaction() as conn:
            await require_chat_pool_catalog(conn, postgres=self._postgres)
            rows = await self._rows(
                conn,
                """SELECT original_entity_id,pool_id,chat_owner_namespace_id
                FROM native_storage_pools WHERE kind='user' AND chat_owner_namespace_id IS NOT NULL
                AND pool_id>? ORDER BY pool_id LIMIT ?""",
                after_pool_id,
                limit,
            )
            return tuple(
                FrozenChatSubject(
                    row["original_entity_id"],
                    row["pool_id"],
                    str(row["original_entity_id"]),
                    row["chat_owner_namespace_id"],
                )
                for row in rows
            )

    @staticmethod
    def _erased_reservation_scope(identity: ErasedAssetIdentity) -> tuple[int, str, str]:
        if not isinstance(identity, ErasedAssetIdentity):
            raise NativeStorageUnavailable("native_reservation_identity_mismatch")
        try:
            subject = FrozenChatSubject(
                int(identity.client_id), identity.user_pool_id, identity.client_id, identity.owner_namespace_id
            )
            if identity.candidate_id != identity.quota_reservation_key or identity.pool_ids[0] != subject.user_pool_id:
                raise ValueError
        except ValueError:
            raise NativeStorageUnavailable("native_reservation_identity_mismatch") from None
        return (
            subject.user_id,
            original_quota_json(subject.owner_namespace_id, subject.user_pool_id, identity.pool_ids),
            execution_json(asdict(identity)),
        )

    async def _erased_reservation(
        self, conn: Any, identity: ErasedAssetIdentity, user_id: int, original_json: str, identity_json: str,
    ) -> ErasedAssetReceipt | None:
        row = await self._row(
            conn,
            """SELECT e.original_quota_json,e.identity_json,e.receipt_version,
                      EXISTS (SELECT 1 FROM native_chat_quota_reservations r
                              WHERE r.user_id=e.user_id AND r.candidate_key=e.candidate_key) AS allocation_present
               FROM native_chat_quota_erased_reservations e WHERE e.user_id=? AND e.candidate_key=?""",
            user_id,
            identity.quota_reservation_key,
        )
        if row is None:
            return None
        if row["allocation_present"]:
            raise _NativeConflict("native_reservation_identity_mismatch")
        if (row["original_quota_json"], row["identity_json"], row["receipt_version"]) != (
            original_json, identity_json, "native-erased-v1",
        ):
            raise _NativeConflict("native_reservation_erased")
        return ErasedAssetReceipt(identity, physical_erased=True, quota_erased=True)

    async def resolve_erased_reservation(self, identity: ErasedAssetIdentity) -> ErasedAssetReceipt | None:
        """Resolve only the exact original content-free terminal reservation."""
        user_id, original_json, identity_json = self._erased_reservation_scope(identity)
        try:
            async with self._transaction(read_only=True) as conn:
                await require_native_quota_erasure_catalog(conn, postgres=self._postgres)
                return await self._erased_reservation(conn, identity, user_id, original_json, identity_json)
        except _NativeConflict as exc:
            raise NativeStorageUnavailable(str(exc)) from None

    async def erase_released_reservation(
        self, identity: ErasedAssetIdentity, *, physical_ack: ErasedAssetReceipt,
    ) -> ErasedAssetReceipt:
        """Transfer an exact released allocation to permanent content-free authority."""
        if physical_ack != ErasedAssetReceipt(identity, physical_erased=True, quota_erased=False):
            raise NativeStorageUnavailable("native_physical_erasure_unconfirmed")
        user_id, original_json, identity_json = self._erased_reservation_scope(identity)
        key = identity.quota_reservation_key
        try:
            async with self._transaction() as conn:
                await require_native_quota_erasure_catalog(conn, postgres=self._postgres)
                allocation = await self._row(
                    conn,
                    "SELECT original_quota_json,state FROM native_chat_quota_reservations "
                    "WHERE user_id=? AND candidate_key=?",
                    user_id,
                    key,
                    lock=True,
                )
                if allocation is None:
                    terminal = await self._erased_reservation(conn, identity, user_id, original_json, identity_json)
                    if terminal is not None:
                        return terminal
                    raise _NativeConflict("native_reservation_identity_mismatch")
                if allocation["original_quota_json"] != original_json:
                    raise _NativeConflict("native_reservation_identity_mismatch")
                if allocation["state"] != "released":
                    raise _NativeConflict("native_reservation_not_released")
                await self._execute(
                    conn,
                    "INSERT INTO native_chat_quota_erased_reservations "
                    "(user_id,candidate_key,original_quota_json,identity_json,receipt_version,erased_at) "
                    "VALUES (?, ?, ?, ?, 'native-erased-v1', ?)",
                    user_id, key, original_json, identity_json, datetime.now(UTC).isoformat(),
                )
                deleted = await self._row(
                    conn,
                    "DELETE FROM native_chat_quota_reservations WHERE user_id=? AND candidate_key=? "
                    "AND state='released' AND original_quota_json=? RETURNING candidate_key",
                    user_id, key, original_json,
                )
                if deleted is None or deleted["candidate_key"] != key:
                    raise _NativeConflict("native_reservation_identity_mismatch")
                return ErasedAssetReceipt(identity, physical_erased=True, quota_erased=True)
        except _NativeConflict as exc:
            raise NativeStorageUnavailable(str(exc)) from None

    @staticmethod
    def _inventory_proof_key(proof: dict[str, Any]) -> tuple[str, str, str, str]:
        key = "terminal_digest" if proof.get("proof_kind") == "terminal_v2" else "transfer_digest"
        return proof["authority_id"], proof["root_generation"], key, proof[key]

    @staticmethod
    def _inventory(
        value: str, *, host_id: str, canonical_root: str, subject: FrozenChatSubject,
    ) -> dict[str, Any]:
        """Validate the bounded, canonical inventory supplied by the trusted catalog reader."""
        try:
            if (
                type(value) is not str or len(value) > NATIVE_AUTHORITY_INVENTORY_LIMIT
                or len(value.encode("utf-8")) > NATIVE_AUTHORITY_INVENTORY_LIMIT
            ):
                raise ValueError
            data = json.loads(value)
            if type(data) is not dict or set(data) != {
                "inventory_version", "user_id", "user_pool_id", "host_id", "canonical_root", "catalogs",
            }:
                raise ValueError
            if (
                data["inventory_version"] != "native-catalog-inventory-v1" or type(data["user_id"]) is not int
                or (data["user_id"], data["user_pool_id"], data["host_id"], data["canonical_root"])
                != (subject.user_id, subject.user_pool_id, host_id, canonical_root)
            ):
                raise ValueError
            catalogs = data["catalogs"]
            if type(catalogs) is not list or not 1 <= len(catalogs) <= 2048:
                raise ValueError
            catalog_keys = []
            proof_keys = set()
            authorities = set()
            chains = 0
            for catalog in catalogs:
                if type(catalog) is not dict or set(catalog) != {
                    "descriptor", "native_table_counts", "target_count", "unknown_count", "non_file_count", "proven_other",
                }:
                    raise ValueError
                descriptor = NativeCatalogDescriptor(**catalog["descriptor"])
                catalog_keys.append((descriptor.backend, descriptor.catalog_identity))
                counts = catalog["native_table_counts"]
                if type(counts) is not dict or len(counts) > 128:
                    raise ValueError
                for name, count in counts.items():
                    if re.fullmatch(r"native_[A-Za-z0-9_]{1,56}", name) is None:
                        raise ValueError
                    _integer(count)
                for key in ("target_count", "unknown_count", "non_file_count"):
                    _integer(catalog[key])
                proofs = catalog["proven_other"]
                if type(proofs) is not list or len(proofs) > 10000:
                    raise ValueError
                local_proofs = []
                for proof in proofs:
                    shared = {
                        "authority_id", "root_generation", "user_id", "user_pool_id", "host_id", "canonical_root",
                        "authority_snapshot_digest", "count",
                    }
                    if type(proof) is not dict:
                        raise ValueError
                    fields = set(proof)
                    if fields == shared | {"transfer_digest"}:
                        digest_field = "transfer_digest"
                    elif fields == shared | {"proof_kind", "terminal_digest"} and proof["proof_kind"] == "terminal_v2":
                        digest_field = "terminal_digest"
                    else:
                        raise ValueError
                    _integer(proof["user_id"], 1)
                    _integer(proof["count"], 1)
                    _identity(*(proof[key] for key in (
                        "authority_id", "root_generation", "user_pool_id", "host_id", "canonical_root",
                    )))
                    if (
                        not _canonical_path(proof["canonical_root"])
                        or (proof["host_id"], proof["canonical_root"]) == (host_id, canonical_root)
                    ):
                        raise ValueError
                    for key in ("authority_snapshot_digest", digest_field):
                        if type(proof[key]) is not str or re.fullmatch(r"[0-9a-f]{64}", proof[key]) is None:
                            raise ValueError
                    identity = AuthnzNativeStorageRepo._inventory_proof_key(proof)
                    if identity in proof_keys:
                        raise ValueError
                    proof_keys.add(identity)
                    local_proofs.append(identity)
                    authorities.add(proof["authority_id"])
                    chains += proof["count"]
                    if chains > 10000 or len(authorities) > 1024:
                        raise ValueError
                if local_proofs != sorted(local_proofs):
                    raise ValueError
            if catalog_keys != sorted(set(catalog_keys)) or any(
                sum(key[0] == backend for key in catalog_keys) > 1024 for backend in ("sqlite", "postgres")
            ) or execution_json(data) != value:
                raise ValueError
            return data
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            raise NativeStorageUnavailable("invalid_native_inventory") from None

    @staticmethod
    def _validate_location(host_id: str, canonical_root: str, subject: FrozenChatSubject) -> None:
        if not isinstance(subject, FrozenChatSubject):
            raise NativeStorageUnavailable("native_authority_subject_mismatch")
        try:
            _identity(host_id, canonical_root)
            if len(host_id) > 256 or len(canonical_root) > 4096 or not _canonical_path(canonical_root):
                raise ValueError
        except ValueError:
            raise NativeStorageUnavailable("invalid_native_authority_location") from None

    @asynccontextmanager
    async def _authority_transaction(self, *, read_only: bool = False) -> AsyncIterator[Any]:
        try:
            async with self._transaction(read_only=read_only) as conn:
                await require_chat_pool_catalog(conn, postgres=self._postgres)
                try:
                    await require_native_storage_authority_catalog(conn, postgres=self._postgres)
                except SchemaReadinessError:
                    raise _NativeConflict("native_storage_authority_catalog_unqualified") from None
                yield conn
        except _NativeConflict as exc:
            raise NativeStorageUnavailable(str(exc)) from None

    async def _authority_subject(self, conn: Any, subject: FrozenChatSubject, *, live: bool = False) -> None:
        if not isinstance(subject, FrozenChatSubject):
            raise _NativeConflict("native_authority_subject_mismatch")
        row = await self._row(
            conn,
            "SELECT kind,original_entity_id,chat_owner_namespace_id,user_id,retired_at "
            "FROM native_storage_pools WHERE pool_id=?",
            subject.user_pool_id,
            lock=live,
        )
        if row is None or (row["kind"], row["original_entity_id"], row["chat_owner_namespace_id"]) != (
            "user", subject.user_id, subject.owner_namespace_id,
        ):
            raise _NativeConflict("native_authority_subject_mismatch")
        if live and (
            row["retired_at"] is not None or row["user_id"] != subject.user_id
            or await self._row(conn, "SELECT id FROM users WHERE id=?", subject.user_id) is None
        ):
            raise _NativeConflict("native_authority_subject_not_live")

    async def _authority_at_location(
        self, conn: Any, host_id: str, canonical_root: str, subject: FrozenChatSubject,
    ) -> dict[str, Any] | None:
        rows = await self._rows(
            conn,
            "SELECT * FROM native_storage_authorities WHERE user_pool_id=? OR (host_id=? AND canonical_root=?)",
            subject.user_pool_id, host_id, canonical_root,
        )
        if not rows:
            return None
        if len(rows) != 1 or (rows[0]["host_id"], rows[0]["canonical_root"], rows[0]["user_pool_id"]) != (
            host_id, canonical_root, subject.user_pool_id,
        ):
            raise _NativeConflict("native_authority_provisioning_conflict")
        return rows[0]

    async def begin_authority_provisioning(
        self, *, host_id: str, canonical_root: str, subject: FrozenChatSubject, inventory_json: str,
        require_new: bool = False,
    ) -> tuple[str, str]:
        """Commit one original intent, or require a fresh insert for physical setup."""
        self._validate_location(host_id, canonical_root, subject)
        if canonical_root != str(managed_native_root(subject.user_id)):
            raise NativeStorageUnavailable("invalid_native_authority_location")
        inventory = self._inventory(inventory_json, host_id=host_id, canonical_root=canonical_root, subject=subject)
        digest = hashlib.sha256(inventory_json.encode("utf-8")).hexdigest()
        async with self._authority_transaction() as conn:
            await self._authority_subject(conn, subject, live=True)
            row = await self._authority_at_location(conn, host_id, canonical_root, subject)
            if row is not None:
                if require_new or row["state"] != "ready" or row["inventory_digest"] != digest:
                    raise _NativeConflict("native_authority_provisioning_blocked")
                existing = self._ready_authority(row, subject)
                return existing.authority_id, existing.root_generation
            if any(catalog["target_count"] or catalog["unknown_count"] for catalog in inventory["catalogs"]):
                raise _NativeConflict("native_inventory_not_empty")
            authority_id, root_generation = uuid4().hex, uuid4().hex
            inserted = await self._row(
                conn,
                "INSERT INTO native_storage_authorities "
                "(authority_id,root_generation,host_id,canonical_root,user_pool_id,state,inventory_json,inventory_digest) "
                "VALUES (?, ?, ?, ?, ?, 'provisioning', ?, ?) ON CONFLICT DO NOTHING RETURNING authority_id",
                authority_id, root_generation, host_id, canonical_root, subject.user_pool_id, inventory_json, digest,
            )
            if inserted is None or inserted["authority_id"] != authority_id:
                raise _NativeConflict("native_authority_provisioning_conflict")
            return authority_id, root_generation

    @staticmethod
    def _ready_authority(row: dict[str, Any], subject: FrozenChatSubject) -> NativeStorageAuthority:
        try:
            if row["state"] != "ready" or row["user_pool_id"] != subject.user_pool_id:
                raise ValueError
            inventory_json = row["inventory_json"]
            inventory = AuthnzNativeStorageRepo._inventory(
                inventory_json, host_id=row["host_id"], canonical_root=row["canonical_root"], subject=subject,
            )
            if (
                hashlib.sha256(inventory_json.encode("utf-8")).hexdigest() != row["inventory_digest"]
                or any(catalog["target_count"] or catalog["unknown_count"] for catalog in inventory["catalogs"])
            ):
                raise ValueError
            identities_json = row["permanent_identities_json"]
            identities = json.loads(identities_json)
            if execution_json(identities) != identities_json:
                raise ValueError
            return NativeStorageAuthority(
                row["authority_id"], row["root_generation"], row["host_id"], subject.user_id, row["user_pool_id"],
                Path(row["canonical_root"]), row["filesystem_type"], row["root_device"], row["root_inode"],
                identities, row["inventory_digest"],
            )
        except (ValueError, TypeError, KeyError, NativeStorageUnavailable, RecursionError):
            raise _NativeConflict("native_authority_not_ready") from None

    async def finish_authority_provisioning(
        self, *, subject: FrozenChatSubject, authority_id: str, root_generation: str, filesystem_type: str,
        root_device: int, root_inode: int, permanent_identities: tuple[tuple[str, int, int], ...],
    ) -> NativeStorageAuthority:
        """Seal the original intent or verify an exact replay of its recorded identities."""
        async with self._authority_transaction() as conn:
            await self._authority_subject(conn, subject)
            row = await self._row(
                conn, "SELECT * FROM native_storage_authorities WHERE authority_id=? AND user_pool_id=?",
                authority_id, subject.user_pool_id, lock=True,
            )
            if row is None or row["root_generation"] != root_generation or row["state"] == "blocked":
                raise _NativeConflict("native_authority_provisioning_conflict")
            try:
                identities_json = execution_json(permanent_identities)
            except (ValueError, TypeError, RecursionError):
                raise _NativeConflict("native_authority_provisioning_conflict") from None
            candidate = self._ready_authority(
                dict(row, state="ready", filesystem_type=filesystem_type, root_device=root_device, root_inode=root_inode,
                     permanent_identities_json=identities_json),
                subject,
            )
            if row["state"] == "ready":
                if candidate != self._ready_authority(row, subject):
                    raise _NativeConflict("native_authority_provisioning_conflict")
                return candidate
            await self._execute(
                conn,
                "UPDATE native_storage_authorities SET state='ready', filesystem_type=?, root_device=?, root_inode=?, "
                "permanent_identities_json=? WHERE authority_id=? AND root_generation=? "
                "AND user_pool_id=? AND state='provisioning'",
                filesystem_type, root_device, root_inode, identities_json, authority_id, root_generation, subject.user_pool_id,
            )
            sealed = await self._row(
                conn, "SELECT * FROM native_storage_authorities WHERE authority_id=? AND user_pool_id=?",
                authority_id, subject.user_pool_id,
            )
            if sealed is None or self._ready_authority(sealed, subject) != candidate:
                raise _NativeConflict("native_authority_provisioning_conflict")
            return candidate

    async def find_ready_authority(
        self, *, host_id: str, canonical_root: str, subject: FrozenChatSubject,
    ) -> NativeStorageAuthority | None:
        """Distinguish absent enrollment from retained pending, conflicting or blocked authority."""
        self._validate_location(host_id, canonical_root, subject)
        async with self._authority_transaction() as conn:
            await self._authority_subject(conn, subject)
            row = await self._authority_at_location(conn, host_id, canonical_root, subject)
            return self._ready_authority(row, subject) if row is not None else None

    async def read_ready_authority(
        self, *, host_id: str, canonical_root: str, subject: FrozenChatSubject,
    ) -> NativeStorageAuthority:
        """Read enrolled facts through their original scope, including retired pools."""
        authority = await self.find_ready_authority(host_id=host_id, canonical_root=canonical_root, subject=subject)
        if authority is None:
            raise NativeStorageUnavailable("native_authority_not_ready")
        return authority

    async def read_erasure_ready_authorities(self, subject: FrozenChatSubject) -> tuple[NativeStorageAuthority, ...]:
        """Resolve every retained root for the exact original owner without provisioning."""
        async with self._authority_transaction(read_only=True) as conn:
            await self._authority_subject(conn, subject)
            rows = await self._rows(
                conn, "SELECT * FROM native_storage_authorities WHERE user_pool_id=? ORDER BY authority_id LIMIT 1025",
                subject.user_pool_id,
            )
            if len(rows) > 1024:
                raise NativeStorageUnavailable("native_authority_inventory_unproven")
            return tuple(self._ready_authority(row, subject) for row in rows)

    async def read_native_catalog_owner_inventory(self) -> dict[str, tuple[dict[str, Any], ...]]:
        """Read original live and retired routes, including unbound and unusable locations."""
        async with self._authority_transaction(read_only=True) as conn:
            owners = await self._rows(conn, """WITH owners AS (
                SELECT p.original_entity_id AS user_id,p.pool_id AS user_pool_id,
                       p.chat_owner_namespace_id AS owner_namespace_id,p.retired_at,
                       p.user_id AS pool_user_id,u.id AS live_user_id
                FROM native_storage_pools p LEFT JOIN users u ON u.id=p.user_id WHERE p.kind='user'
                UNION ALL
                SELECT u.id,NULL,NULL,NULL,u.id,u.id FROM users u
                WHERE NOT EXISTS (
                    SELECT 1 FROM native_storage_pools p WHERE p.kind='user' AND p.user_id=u.id
                )
            ) SELECT * FROM owners ORDER BY user_id,user_pool_id LIMIT 10001""")
            locations = await self._rows(conn, """SELECT a.authority_id,a.root_generation,a.host_id,a.canonical_root,
                       a.user_pool_id,a.state,a.inventory_digest,p.original_entity_id AS user_id,
                       p.chat_owner_namespace_id AS owner_namespace_id,p.kind AS pool_kind
                FROM native_storage_authorities a LEFT JOIN native_storage_pools p ON p.pool_id=a.user_pool_id
                ORDER BY a.authority_id LIMIT 1025""")
            if len(owners) > 10000 or len(locations) > 1024:
                raise _NativeConflict("native_authority_inventory_unproven")
            for owner in owners:
                if (
                    type(owner["user_id"]) is not int or not 1 <= owner["user_id"] <= 2**63 - 1
                    or owner["live_user_id"] != owner["pool_user_id"]
                    or owner["live_user_id"] not in (None, owner["user_id"])
                    or (owner["live_user_id"] is None) != (owner["retired_at"] is not None)
                    or (owner["user_pool_id"] is None and owner["owner_namespace_id"] is not None)
                ):
                    raise _NativeConflict("native_authority_inventory_unproven")
                del owner["pool_user_id"]
            # Limit distinct descriptors across all retained inventories and share
            # equal snapshots' descriptor tuples without losing their associations.
            descriptors: dict[NativeCatalogDescriptor, NativeCatalogDescriptor] = {}
            groups: dict[tuple[NativeCatalogDescriptor, ...], tuple[NativeCatalogDescriptor, ...]] = {}
            # Fetch one bounded inventory value at a time. The database guards
            # hold each row's original pool, location and inventory fixed.
            for location in locations:
                if location.pop("pool_kind") != "user":
                    raise _NativeConflict("native_authority_inventory_unproven")
                subject = FrozenChatSubject(
                    location["user_id"], location["user_pool_id"], str(location["user_id"]),
                    location["owner_namespace_id"],
                )
                self._validate_location(location["host_id"], location["canonical_root"], subject)
                stored = await self._row(
                    conn, "SELECT inventory_json FROM native_storage_authorities WHERE authority_id=?",
                    location["authority_id"],
                )
                if stored is None:
                    raise _NativeConflict("native_authority_inventory_unproven")
                inventory_json = stored["inventory_json"]
                inventory = self._inventory(
                    inventory_json, host_id=location["host_id"], canonical_root=location["canonical_root"],
                    subject=subject,
                )
                if (
                    hashlib.sha256(inventory_json.encode("utf-8")).hexdigest() != location["inventory_digest"]
                    or any(catalog["target_count"] or catalog["unknown_count"] for catalog in inventory["catalogs"])
                ):
                    raise _NativeConflict("native_authority_inventory_unproven")
                group = []
                for catalog in inventory["catalogs"]:
                    descriptor = NativeCatalogDescriptor(**catalog["descriptor"])
                    group.append(descriptors.setdefault(descriptor, descriptor))
                    if len(descriptors) > _MAX_RETAINED_CATALOG_DESCRIPTORS:
                        raise _NativeConflict("native_authority_inventory_unproven")
                ordered_descriptors = tuple(group)
                location["catalog_descriptors"] = groups.setdefault(ordered_descriptors, ordered_descriptors)
        return {"owners": tuple(owners), "authority_locations": tuple(locations)}

    async def block_authority(self, *, subject: FrozenChatSubject, authority_id: str, code: str) -> None:
        """Retain a permanent bounded blocker for the exact original authority."""
        if type(code) is not str or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code) is None:
            raise ValueError("invalid_native_blocker_code")
        async with self._authority_transaction() as conn:
            await self._authority_subject(conn, subject)
            row = await self._row(
                conn, "SELECT state,blocker_code FROM native_storage_authorities WHERE authority_id=? AND user_pool_id=?",
                authority_id, subject.user_pool_id, lock=True,
            )
            if row is None:
                raise _NativeConflict("native_authority_not_found")
            if row["state"] == "blocked":
                if row["blocker_code"] != code:
                    raise _NativeConflict("native_authority_provisioning_conflict")
                return
            updated = await self._row(
                conn, "UPDATE native_storage_authorities SET state='blocked',blocker_code=? "
                "WHERE authority_id=? AND user_pool_id=? RETURNING authority_id",
                code, authority_id, subject.user_pool_id,
            )
            if updated is None or updated["authority_id"] != authority_id:
                raise _NativeConflict("native_authority_provisioning_conflict")
