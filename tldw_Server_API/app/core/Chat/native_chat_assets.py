"""Private native preparation, guarded exact reads and conservative byte reclamation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import stat
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, TypeVar

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import (
    AuthnzNativeStorageRepo,
    NativeReservationErased,
    NativeStorageUnavailable,
)
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.native_chat_asset_store import (
    NativeQuotaReleasePendingError,
    NativeRetentionStorage,
)
from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetIdentity, ErasedAssetReceipt
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
    chacha_operation,
    current_operation_holds_connection,
    outside_chacha_operation,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Sync.v2.blob_store import (
    STREAM_CHUNK_SIZE,
    LocalSyncBlobStore,
    SyncBlobStoreError,
    _lock_file_at,
    _MissingBlobDirectoryError,
    _open_directory_chain,
    _open_target_at,
    _require_native_storage_capabilities,
    _same_inode,
    _verify_named_open_blob,
)

from .native_asset_terminals import read_erased_asset_anchor, seal_erased_asset_anchor

T = TypeVar("T")

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Chat.native_fork_projection import AuthorizedNativeOwner
    from tldw_Server_API.app.core.Chat.native_fork_schemas import NativeAssetRetentionRequestV1
    from tldw_Server_API.app.core.DB_Management.chacha.native_chat_asset_store import NativeCandidate
    from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import NativeAssetSettlementSource
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
        NativeQuotaOwner,
        NativeQuotaReservation,
    )
    from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService


async def _read_native_upload(upload: Any, limit: int) -> bytes:
    """Own the bounded input without creating a named staging copy."""
    with BytesIO() as payload:
        try:
            while chunk := await upload.read(min(1024 * 1024, limit - payload.tell() + 1)):
                if len(chunk) > limit - payload.tell():
                    raise ValueError("native_upload_validation_failed")
                payload.write(chunk)
            if payload.tell() == 0 and limit != 0:
                raise ValueError("native_upload_validation_failed")
            return payload.getvalue()
        except Exception:  # noqa: BLE001 - Preserve the upload boundary's fixed error for reader failures.
            raise ValueError("native_upload_validation_failed") from None
        finally:
            close = getattr(upload, "close", None)
            if asyncio.iscoroutinefunction(close):
                await close()
            elif callable(close):
                close()


async def _run_candidate_worker(operation: Callable[[threading.Event], T]) -> T:
    """Drain the guarded worker on cancellation before returning control to the caller."""
    cancelled = threading.Event()
    work = asyncio.create_task(asyncio.to_thread(operation, cancelled))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        cancelled.set()
        while not work.done():
            try:
                await asyncio.wait({work})
            except asyncio.CancelledError:
                continue
        if not work.cancelled() and (error := work.exception()) is not None:
            from loguru import logger

            logger.debug("Cancelled native candidate worker settled (error_type={})", type(error).__name__)
        raise


class NativeChatAssetIO:
    """Use only server-derived user storage and original durable candidate descriptors.

    Preparation verifies uploaded bytes before prepared CAS; it does not adopt claims.
    Public native capabilities stay disabled until their callers qualify.
    """

    def __init__(self, db: CharactersRAGDB, *, user_id: int) -> None:
        if type(user_id) is not int or user_id < 1:
            raise ValueError("native_asset_user_required")
        if db.owner_user_id != str(user_id) or db.client_id != db.owner_user_id:
            raise ValueError("native_asset_owner_mismatch")
        self._db = db
        self._owner_user_id = db.owner_user_id
        self._user_root = DatabasePaths.resolve_user_base_directory(user_id)

    async def reserve_quota(
        self,
        owner: AuthorizedNativeOwner,
        kind: str,
        operation_id: str,
        request_digest: str,
        generation: int,
        candidate_id: str,
        *,
        quota_owner: NativeQuotaOwner,
        quota_service: StorageQuotaService,
    ) -> NativeQuotaReservation:
        """Reconcile original authority outside chat transactions, then confirm the live writer."""
        self._require_outermost(owner)
        self._db.native_assets._quota_identity(owner, quota_owner)
        with self._db.transaction() as conn:
            self._db.native_assets.require_unregistered_candidate(owner.client_id, candidate_id, conn=conn)
        reservation = await quota_service.resolve_native_reservation(quota_owner, candidate_id)
        self._require_outermost(owner)
        with self._db.transaction() as conn:
            refresh = False
            if reservation is None:
                self._db.native_assets._require_live_attempt(
                    owner,
                    kind,
                    operation_id,
                    request_digest,
                    generation,
                    datetime.now(timezone.utc),
                    conn=conn,
                )
                _, candidate = self._db.native_assets._locked_candidate_for_operation(
                    owner,
                    kind,
                    operation_id,
                    request_digest,
                    candidate_id,
                    conn=conn,
                )
                refresh = candidate["state"] == "prepared"
            if not refresh:
                if self._db.native_assets.reconcile_prepared_quota(
                    owner,
                    kind,
                    operation_id,
                    request_digest,
                    candidate_id,
                    generation,
                    quota_owner,
                    reservation,
                    conn=conn,
                ):
                    return reservation
                size, admission = self._db.native_assets.record_quota_reservation_intent(
                    owner,
                    kind,
                    operation_id,
                    request_digest,
                    candidate_id,
                    generation,
                    quota_owner,
                    conn=conn,
                )
        if refresh:
            reservation = await quota_service.resolve_native_reservation(quota_owner, candidate_id)
            self._require_outermost(owner)
            with self._db.transaction() as conn:
                if not self._db.native_assets.reconcile_prepared_quota(
                    owner,
                    kind,
                    operation_id,
                    request_digest,
                    candidate_id,
                    generation,
                    quota_owner,
                    reservation,
                    conn=conn,
                ):
                    raise ValueError("stale_candidate")
            return reservation
        if kind == "native_asset_retention_v1":
            from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import _verify_configured_owner

            self._require_outermost(owner)
            _verify_configured_owner(self._db, quota_owner.user_id, admission.owner_namespace_id)
            native = AuthnzNativeStorageRepo(quota_service.db_pool)
            pool_id = await native.subject_pool_identity(quota_owner.user_id)
            subject = FrozenChatSubject(quota_owner.user_id, pool_id, admission.client_id, admission.owner_namespace_id)
            await native.bind_chat_store_namespace(
                user_pool_id=subject.user_pool_id,
                owner_namespace_id=subject.owner_namespace_id,
                expected_user_uuid=quota_owner.user_uuid,
            )
            reservation = await quota_service.reserve_native_bytes(
                quota_owner, candidate_id, size, chat_subject=subject,
            )
        elif reservation is None:
            reservation = await quota_service.reserve_native_bytes(quota_owner, candidate_id, size)
        self._require_outermost(owner)
        with self._db.transaction() as conn:
            if not self._db.native_assets.reconcile_prepared_quota(
                owner,
                kind,
                operation_id,
                request_digest,
                candidate_id,
                generation,
                quota_owner,
                reservation,
                conn=conn,
            ):
                self._db.native_assets.confirm_quota_reservation(
                    owner,
                    kind,
                    operation_id,
                    request_digest,
                    candidate_id,
                    generation,
                    quota_owner,
                    reservation,
                    conn=conn,
                )
        return reservation

    async def reclaim_quota(
        self, owner: AuthorizedNativeOwner, kind: str, operation_id: str, request_digest: str,
        candidate_id: str, *, quota_service: StorageQuotaService,
    ) -> bool:
        """Drain/remove bytes first; settle only the persisted original release intent."""
        self._require_outermost(owner)
        try:
            return await asyncio.to_thread(self.reclaim, owner, kind, operation_id, request_digest, candidate_id)
        except NativeQuotaReleasePendingError:
            pass
        self._require_outermost(owner)
        with self._db.transaction() as conn:
            quota_owner, _size, _generation = self._db.native_assets.read_quota_release_intent(
                owner, kind, operation_id, request_digest, candidate_id, conn=conn,
            )
        released = await quota_service.release_native_bytes(quota_owner, candidate_id)
        self._require_outermost(owner)
        with self._db.transaction() as conn:
            generation = self._db.native_assets.confirm_quota_release(
                owner, kind, operation_id, request_digest, candidate_id, released, conn=conn,
            )
            return self._db.native_assets.finish_reclamation(
                owner, kind, operation_id, request_digest, candidate_id, generation, conn=conn,
            )

    def _require_outermost(self, owner: AuthorizedNativeOwner) -> None:
        if (
            owner.client_id != self._owner_user_id
            or self._db.client_id != self._owner_user_id
            or self._db.owner_user_id != self._owner_user_id
        ):
            raise ValueError("operation_owner_mismatch")
        state = self._db._connection_state()
        connection = getattr(state, "conn", None)
        backend = self._db._get_pinned_backend() or self._db._backend
        if backend.backend_type == BackendType.SQLITE:
            nested = bool(getattr(connection, "in_transaction", False))
        else:
            nested = bool(getattr(state, "tx_depth", 0))
            if connection is not None:
                status = getattr(getattr(connection, "info", None), "transaction_status", None)
                nested = bool(nested or backend._tx_depth(connection) or getattr(status, "name", None) != "IDLE")
        if nested:
            raise ValueError("native_assets_outermost_required")

    def _require_retention_outermost(self, owner: AuthorizedNativeOwner) -> None:
        """Cross-store registration cannot borrow a caller's PostgreSQL checkout."""
        self._require_outermost(owner)
        backend = self._db._get_pinned_backend() or self._db._backend
        if backend.backend_type != BackendType.POSTGRESQL:
            return
        if current_operation_holds_connection(self._db):
            raise ValueError("native_assets_outermost_required")
        with outside_chacha_operation():
            if getattr(self._db._connection_state(), "conn", None) is not None:
                raise ValueError("native_assets_outermost_required")

    @contextmanager
    def _guard(
        self, owner: AuthorizedNativeOwner, candidate_id: str, *, create: bool = True, durable: bool = False,
    ) -> Iterator[tuple[int, Callable[[], tuple[int, int]]]]:
        from .native_storage_candidate import candidate_guard_name

        self._require_outermost(owner)
        if not isinstance(candidate_id, str) or not 1 <= len(candidate_id) <= 256:
            raise ValueError("invalid_candidate_identity")
        _require_native_storage_capabilities()
        name = candidate_guard_name(owner.client_id, candidate_id)
        with (
            _open_directory_chain(self._user_root.parent, (), create=False) as parent,
            _open_directory_chain(parent, (self._user_root.name,), create=False) as user,
            _open_directory_chain(user, ("chat_assets",), create=create) as root,
            _open_directory_chain(root, ("_locks",), create=create) as lock_parent,
            _open_directory_chain(lock_parent, ("native-candidates",), create=create) as locks,
            _lock_file_at(locks, name, timeout=10, create=create) as locked,
        ):
            def check_identity() -> tuple[int, int]:
                self._require_outermost(owner)
                for entry, directory, descriptor, label in (
                    (self._user_root.name, parent, user, "user directory"),
                    ("chat_assets", user, root, "storage root"),
                    ("_locks", root, lock_parent, "candidate guard directory"),
                    ("native-candidates", lock_parent, locks, "candidate guard directory"),
                ):
                    named = os.stat(entry, dir_fd=directory, follow_symlinks=False)
                    if not _same_inode(named, os.fstat(descriptor)):
                        raise SyncBlobStoreError(f"Native {label} identity changed")
                named_lock = os.stat(name, dir_fd=locks, follow_symlinks=False)
                pinned = os.fstat(locked)
                if not stat.S_ISREG(named_lock.st_mode) or not _same_inode(named_lock, pinned):
                    raise SyncBlobStoreError("Native candidate guard identity changed")
                return pinned.st_dev, pinned.st_ino

            check_identity()
            if durable:
                # Terminal replay needs the exact guard to survive a crash as well.
                for descriptor in (locked, locks, lock_parent, root, user, parent):
                    os.fsync(descriptor)
            yield root, check_identity
            check_identity()

    def _seal_erased_asset_anchor(
        self,
        owner: AuthorizedNativeOwner,
        identity: ErasedAssetIdentity,
        *,
        expected_root: tuple[int, int],
        expected_guard: tuple[int, int],
    ) -> None:
        """Seal validated removal evidence using only the registered root and guard."""
        if identity.client_id != owner.client_id:
            raise SyncBlobStoreError("native_storage_identity_mismatch")
        try:
            with self._guard(owner, identity.candidate_id, create=False, durable=True) as (root, check):
                root_stat = os.fstat(root)
                if (root_stat.st_dev, root_stat.st_ino) != expected_root or check() != expected_guard:
                    raise SyncBlobStoreError("native_storage_identity_mismatch")
                seal_erased_asset_anchor(root, identity, check)
        except (_MissingBlobDirectoryError, FileNotFoundError):
            raise SyncBlobStoreError("native_storage_identity_mismatch") from None

    @staticmethod
    def _require_unerased_namespace(root: int, row: dict[str, Any], guard_identity: tuple[int, int]) -> None:
        terminal = read_erased_asset_anchor(root, row["storage_namespace_id"])
        if terminal is None:
            return
        identity, original_guard = terminal
        if (
            original_guard != guard_identity
            or identity.client_id != row["client_id"]
            or identity.candidate_id != row["candidate_id"]
            or identity.attempt_generation != row["attempt_generation"]
            or identity.upload_id != row["upload_id"]
        ):
            raise SyncBlobStoreError("native_storage_identity_mismatch")
        raise SyncBlobStoreError("native_asset_erased")

    def _descriptor(
        self,
        owner: AuthorizedNativeOwner,
        kind: str,
        operation_id: str,
        digest: str,
        generation: int,
        candidate_id: str,
    ) -> dict[str, Any]:
        with self._db.transaction() as conn:
            row = self._db.native_assets.read_candidate_for_write(
                owner,
                kind,
                operation_id,
                digest,
                generation,
                candidate_id,
                now=datetime.now(timezone.utc),
                conn=conn,
            )
        self._canonical_key(
            row["storage_namespace_id"],
            row["upload_id"],
            row["expected_hash"],
            row["expected_size_bytes"],
            row["storage_key"],
        )
        if row["expected_size_bytes"] == 0:
            raise ValueError("unsupported_zero_size_native_asset")
        return row

    @staticmethod
    def _canonical_key(namespace: str, upload: str, digest: str, size: int, stored: str | None) -> str:
        if not isinstance(upload, str) or re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,255}", upload) is None:
            raise ValueError("invalid_native_upload_identity")
        if type(size) is not int or size < 0:
            raise ValueError("invalid_native_asset_size")
        key = LocalSyncBlobStore.namespace_storage_key(namespace, "sha256:" + digest)
        if stored is not None and stored != key:
            raise ValueError("candidate_storage_identity_conflict")
        return key

    def write_chunk(
        self,
        owner: AuthorizedNativeOwner,
        kind: str,
        operation_id: str,
        request_digest: str,
        generation: int,
        candidate_id: str,
        *,
        chunk_index: int,
        payload: bytes,
        expected_hash: str,
    ) -> str:
        """Admit under the stable guard, then close DB work before bounded byte IO."""
        self._require_outermost(owner)
        self._descriptor(owner, kind, operation_id, request_digest, generation, candidate_id)
        with self._guard(owner, candidate_id) as (root, check):
            row = self._descriptor(owner, kind, operation_id, request_digest, generation, candidate_id)
            self._require_unerased_namespace(root, row, check())
            key = LocalSyncBlobStore._write_native_chunk(
                root_directory=root,
                upload_id=row["upload_id"],
                chunk_index=chunk_index,
                payload=payload,
                expected_hash=expected_hash,
                expected_total_size=row["expected_size_bytes"],
            )
            check()
            return key

    def publish(
        self,
        owner: AuthorizedNativeOwner,
        kind: str,
        operation_id: str,
        request_digest: str,
        generation: int,
        candidate_id: str,
        *,
        chunk_indexes: list[int],
    ) -> str:
        """Publish verified bytes; separate actual MIME admission owns prepared state."""
        self._require_outermost(owner)
        self._descriptor(owner, kind, operation_id, request_digest, generation, candidate_id)
        with self._guard(owner, candidate_id) as (root, check):
            row = self._descriptor(owner, kind, operation_id, request_digest, generation, candidate_id)
            self._require_unerased_namespace(root, row, check())
            key = LocalSyncBlobStore._commit_native_upload(
                root_directory=root,
                upload_id=row["upload_id"],
                storage_namespace_id=row["storage_namespace_id"],
                payload_hash="sha256:" + row["expected_hash"],
                expected_size=row["expected_size_bytes"],
                chunk_indexes=chunk_indexes,
            )
            check()
            return key

    def _upload_policy(self, row: dict[str, Any], filename: str, validator: Any) -> tuple[str, int]:
        """Reuse destination policy without treating a filename as byte evidence."""
        from tldw_Server_API.app.core.config import get_config_value, settings
        from tldw_Server_API.app.core.Ingestion_Media_Processing.document_upload_preflight import (
            DEFAULT_MAX_CHAT_UPLOAD_BYTES,
            _media_type_for,
        )
        from tldw_Server_API.app.core.Utils.image_validation import get_allowed_image_mime_types

        representation = row["representation"]
        if representation in {"embedded_image_v1", "generated_image_revision_v1"}:
            if row["mime_type"] not in get_allowed_image_mime_types():
                raise ValueError("native_asset_mime_unsupported")
            media_type = "image"
            limit = int(settings.get("MAX_MESSAGE_IMAGE_BYTES", 5 * 1024 * 1024))
        elif representation in {"document_original_v1", "document_text_v1"}:
            media_type = _media_type_for(filename)
            if media_type == "unsupported":
                raise ValueError("native_asset_representation_unsupported")
            if representation == "document_text_v1" and row["mime_type"] not in {"text/plain", "text/markdown"}:
                raise ValueError("native_asset_mime_unsupported")
            key = {"pdf": "max_pdf_file_size_mb", "ebook": "max_epub_file_size_mb", "document": "max_document_file_size_mb"}[media_type]
            default = "100" if media_type == "ebook" else "50"
            current_bytes = int(float(get_config_value("Media-Processing", key, default=default)) * 1024 * 1024)
            limit = min(DEFAULT_MAX_CHAT_UPLOAD_BYTES, current_bytes)
        else:
            raise ValueError("native_asset_representation_unsupported")
        config = validator.get_media_config(media_type)
        if not config or row["mime_type"] not in config.get("allowed_mimetypes", set()):
            raise ValueError("native_asset_mime_unsupported")
        configured_bytes = int(config["max_size_mb"] * 1024 * 1024)
        limit = min(limit, configured_bytes)
        if limit < 1 or row["expected_size_bytes"] > limit:
            raise ValueError("native_asset_size_limit")
        return media_type, limit

    async def register_retention_candidate(
        self,
        owner: AuthorizedNativeOwner,
        request: NativeAssetRetentionRequestV1,
        generation: int,
        *,
        reference_id: str,
        candidate_id: str,
        namespace_id: str,
        upload_id: str,
        size_bytes: int,
        mime_type: str,
        quota_owner: NativeQuotaOwner,
        native: AuthnzNativeStorageRepo,
        host_id: str,
    ) -> NativeCandidate:
        """Freeze verified root metadata before physical registration or quota allocation."""
        from .native_storage_provisioning import require_ready_native_storage_root

        storage = await self._resolve_retention_storage(owner, quota_owner, native, host_id)
        await require_ready_native_storage_root(native, storage.subject, storage.authority)
        self._require_retention_outermost(owner)
        with chacha_operation(independent=True):
            self._require_retention_configuration(storage)
            with self._db.transaction() as conn:
                return self._db.native_assets.reserve_retention_candidate(
                    owner, request, generation,
                    reference_id=reference_id, candidate_id=candidate_id, namespace_id=namespace_id,
                    upload_id=upload_id, size_bytes=size_bytes, mime_type=mime_type, conn=conn,
                    storage=storage,
                )

    async def _resolve_retention_storage(
        self, owner: AuthorizedNativeOwner, quota_owner: NativeQuotaOwner, native: AuthnzNativeStorageRepo, host_id: str,
        *, for_reclamation: bool = False,
    ) -> NativeRetentionStorage:
        """Resolve the original account, configured catalog and enrolled root snapshot."""
        from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import _verify_configured_owner
        from tldw_Server_API.app.core.Storage.native_storage_authority import managed_native_root

        self._require_retention_outermost(owner)
        self._db.native_assets._quota_identity(owner, quota_owner)
        root = managed_native_root(quota_owner.user_id)
        if root != self._user_root / "chat_assets":
            raise NativeStorageUnavailable("native_storage_identity_mismatch")
        with chacha_operation(independent=True):
            _verify_configured_owner(self._db, quota_owner.user_id)
            if for_reclamation:
                # Cleanup retains the original namespace after write admission closes.
                with self._db.transaction() as conn:
                    original = self._db.native_owners.lock(owner.client_id, conn=conn, create=False)
                    namespace = original["owner_namespace_id"]
            else:
                namespace = self._db.capture_chat_write_admission().owner_namespace_id
        subject = await native.resolve_original_chat_subject(
            client_id=owner.client_id, owner_namespace_id=namespace,
        )
        if not for_reclamation:
            await native.bind_chat_store_namespace(
                user_pool_id=subject.user_pool_id,
                owner_namespace_id=subject.owner_namespace_id,
                expected_user_uuid=quota_owner.user_uuid,
            )
        authority = await native.read_ready_authority(
            host_id=host_id, canonical_root=str(root), subject=subject,
        )
        return NativeRetentionStorage(subject, authority, quota_owner)

    def _require_retention_configuration(self, storage: NativeRetentionStorage) -> None:
        from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import _verify_configured_owner
        from tldw_Server_API.app.core.Storage.native_storage_authority import managed_native_root

        subject = storage.subject
        _verify_configured_owner(self._db, subject.user_id, subject.owner_namespace_id)
        if managed_native_root(subject.user_id) != storage.authority.root:
            raise NativeStorageUnavailable("native_storage_identity_mismatch")

    async def _registered_retention_storage(
        self, owner: AuthorizedNativeOwner, quota_owner: NativeQuotaOwner, quota_service: StorageQuotaService,
        host_id: str, *, for_reclamation: bool = False,
    ) -> tuple[AuthnzNativeStorageRepo, NativeRetentionStorage]:
        """Use the quota service's own committed AuthNZ pool for all authority checks."""
        from tldw_Server_API.app.core.AuthNZ.database import DatabasePool

        self._require_retention_outermost(owner)
        await quota_service.initialize()
        if not isinstance(quota_service.db_pool, DatabasePool):
            raise ValueError("native_quota_requires_committed_authority")
        native = AuthnzNativeStorageRepo(quota_service.db_pool)
        storage = await self._resolve_retention_storage(
            owner, quota_owner, native, host_id, for_reclamation=for_reclamation,
        )
        return native, storage

    def _read_retention_transfer(
        self, owner: AuthorizedNativeOwner, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, storage: NativeRetentionStorage, *, allow_prepared: bool = False,
    ) -> dict[str, Any]:
        with chacha_operation(independent=True):
            self._require_retention_configuration(storage)
            with self._db.transaction() as conn:
                return self._db.native_assets.read_registered_retention_transfer(
                    owner, request, generation, candidate_id, storage, conn=conn, allow_prepared=allow_prepared,
                )

    async def _confirm_original_retention_quota(
        self, owner: AuthorizedNativeOwner, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, storage: NativeRetentionStorage, native: AuthnzNativeStorageRepo,
        *, allow_prepared: bool = False,
    ) -> dict[str, Any]:
        """Resolve the exact active reservation and recheck admission on a fresh checkout."""
        from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaReservationStore

        self._require_retention_outermost(owner)
        original = await NativeQuotaReservationStore(native.db_pool).resolve_registered(
            storage.quota_owner, candidate_id, storage.subject,
        )
        if original is None:
            raise ValueError("quota_reservation_unconfirmed")
        reservation, stamp = original
        await native.bind_chat_store_namespace(
            user_pool_id=storage.subject.user_pool_id,
            owner_namespace_id=storage.subject.owner_namespace_id,
            expected_user_uuid=storage.quota_owner.user_uuid,
        )
        self._require_retention_outermost(owner)
        with chacha_operation(independent=True):
            self._require_retention_configuration(storage)
            with self._db.transaction() as conn:
                return self._db.native_assets.confirm_registered_retention_quota(
                    owner, request, generation, candidate_id, storage, reservation, stamp, conn=conn,
                    allow_prepared=allow_prepared,
                )

    def _block_retention_mismatch(
        self, storage: NativeRetentionStorage, candidate_id: str, generation: int,
        transfer_digest: str, observed_proof: str | None,
    ) -> None:
        with chacha_operation(independent=True):
            self._require_retention_configuration(storage)
            with self._db.transaction() as conn:
                self._db.native_assets.block_registered_retention_storage(
                    storage.subject.client_id, candidate_id, generation, transfer_digest,
                    "native_storage_identity_mismatch", observed_physical_digest=observed_proof, conn=conn,
                )

    async def seal_retention_candidate(
        self, owner: AuthorizedNativeOwner, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, *, quota_owner: NativeQuotaOwner, quota_service: StorageQuotaService, host_id: str,
    ) -> NativeCandidate:
        """Confirm the original quota and pin this transfer's empty physical staging layout."""
        from .native_storage_candidate import open_native_candidate_registration
        from .native_storage_provisioning import require_ready_native_storage_root

        native, storage = await self._registered_retention_storage(owner, quota_owner, quota_service, host_id)
        assets = self._db.native_assets
        read_transfer = partial(self._read_retention_transfer, owner, request, generation, candidate_id, storage)

        self._require_retention_outermost(owner)
        read_transfer()
        await require_ready_native_storage_root(native, storage.subject, storage.authority)
        self._require_retention_outermost(owner)
        pending = read_transfer()
        if pending["reserve_ack_json"] is None:
            await quota_service.reserve_native_bytes(
                quota_owner, candidate_id, pending["expected_size_bytes"], chat_subject=storage.subject,
            )
        confirmed = await self._confirm_original_retention_quota(
            owner, request, generation, candidate_id, storage, native,
        )

        def finish(cancelled: threading.Event) -> NativeCandidate:
            observed_proof = confirmed["physical_registration_digest"]

            def require_active() -> None:
                if cancelled.is_set():
                    raise ValueError("native_registration_cancelled")

            def checked_transfer() -> dict[str, Any]:
                require_active()
                current = read_transfer()
                if (
                    current["transfer_digest"] != confirmed["transfer_digest"]
                    or current["reserve_ack_json"] != confirmed["reserve_ack_json"]
                ):
                    raise ValueError("native_transfer_conflict")
                return current

            def read_recorded() -> str | None:
                nonlocal observed_proof
                current = checked_transfer()
                observed_proof = current["physical_registration_digest"]
                if current["blocker_code"] is not None:
                    raise NativeStorageUnavailable(current["blocker_code"])
                return current["physical_registration_json"]

            def admit() -> None:
                if checked_transfer()["physical_registration_digest"] != observed_proof:
                    raise ValueError("native_transfer_conflict")

            def block_mismatch() -> None:
                self._block_retention_mismatch(storage, candidate_id, generation, confirmed["transfer_digest"], observed_proof)

            require_active()
            with open_native_candidate_registration(
                storage.authority, client_id=owner.client_id, candidate_id=candidate_id,
                namespace_id=confirmed["storage_namespace_id"], upload_id=confirmed["upload_id"],
                transfer_digest=confirmed["transfer_digest"], read_recorded=read_recorded, admit=admit,
                on_mismatch=block_mismatch, expected_size=confirmed["expected_size_bytes"],
                expected_key=confirmed["storage_key"],
            ) as proof:
                with chacha_operation(independent=True):
                    self._require_retention_configuration(storage)
                    with self._db.transaction() as conn:
                        require_active()
                        candidate = assets.seal_registered_retention_storage(
                            owner, request, generation, candidate_id, storage,
                            transfer_digest=confirmed["transfer_digest"], proof=proof, conn=conn,
                        )
                observed_proof = hashlib.sha256(proof.encode("utf-8")).hexdigest()
                return candidate

        try:
            return await _run_candidate_worker(finish)
        except NativeStorageUnavailable:
            await require_ready_native_storage_root(native, storage.subject, storage.authority)
            raise

    async def publish_registered_retention_upload(
        self, owner: AuthorizedNativeOwner, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, *, upload: Any, quota_owner: NativeQuotaOwner, quota_service: StorageQuotaService,
        host_id: str,
    ) -> NativeCandidate:
        """Publish validated bytes only on the candidate's exact sealed storage."""
        from .native_storage_provisioning import require_ready_native_storage_root
        from .native_storage_publication import publish_sealed_native_candidate

        native, storage = await self._registered_retention_storage(owner, quota_owner, quota_service, host_id)
        self._require_retention_outermost(owner)

        def read_transfer() -> dict[str, Any]:
            row = self._read_retention_transfer(owner, request, generation, candidate_id, storage, allow_prepared=True)
            if row["physical_registration_json"] is None:
                raise ValueError("native_physical_registration_unsealed")
            if row["blocker_code"] is not None:
                raise NativeStorageUnavailable(row["blocker_code"])
            return row

        original = read_transfer()
        await require_ready_native_storage_root(native, storage.subject, storage.authority)
        payload, filename, validator = await self._read_candidate_upload(upload, original)
        confirmed = await self._confirm_original_retention_quota(
            owner, request, generation, candidate_id, storage, native, allow_prepared=True,
        )
        immutable_proof = ("transfer_digest", "physical_registration_digest", "reserve_ack_json")
        if any(confirmed[field] != original[field] for field in immutable_proof):
            raise ValueError("native_transfer_conflict")

        def publish(cancelled: threading.Event) -> NativeCandidate:
            def require_active() -> None:
                if cancelled.is_set():
                    raise ValueError("native_upload_cancelled")

            def current_transfer() -> dict[str, Any]:
                require_active()
                current = read_transfer()
                if any(current[field] != confirmed[field] for field in immutable_proof):
                    raise ValueError("native_transfer_conflict")
                self._upload_policy(current, filename, validator)
                require_active()
                return current

            def read_recorded() -> tuple[str, str | None]:
                current = current_transfer()
                return current["physical_registration_json"], current["prepared_proof_json"]

            def admit() -> None:
                current_transfer()

            require_active()
            self._validate_upload_payload(confirmed, payload, filename, validator)
            require_active()
            transfer_digest = confirmed["transfer_digest"]
            registration_digest = confirmed["physical_registration_digest"]
            with publish_sealed_native_candidate(
                storage.authority, client_id=owner.client_id, candidate_id=candidate_id,
                namespace_id=confirmed["storage_namespace_id"], upload_id=confirmed["upload_id"],
                transfer_digest=transfer_digest, storage_key=confirmed["storage_key"],
                payload=payload, expected_hash=confirmed["expected_hash"],
                on_mismatch=partial(
                    self._block_retention_mismatch, storage, candidate_id, generation, transfer_digest, registration_digest,
                ),
                read_recorded=read_recorded, admit=admit,
            ) as proof:
                with chacha_operation(independent=True):
                    self._require_retention_configuration(storage)
                    with self._db.transaction() as conn:
                        self._upload_policy(confirmed, filename, validator)
                        require_active()
                        candidate = self._db.native_assets.mark_registered_retention_prepared(
                            owner, request, generation, candidate_id, storage,
                            transfer_digest=transfer_digest, physical_registration_digest=registration_digest,
                            proof=proof, conn=conn,
                        )
                        require_active()
                        return candidate

        try:
            return await _run_candidate_worker(publish)
        except NativeStorageUnavailable:
            await require_ready_native_storage_root(native, storage.subject, storage.authority)
            raise

    async def reclaim_registered_retention_candidate(
        self, owner: AuthorizedNativeOwner, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, *, quota_owner: NativeQuotaOwner, quota_service: StorageQuotaService, host_id: str,
    ) -> bool:
        """Fence a sealed transfer, verify removal, then release its original quota."""
        from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaReservationStore

        from .native_storage_provisioning import require_ready_native_storage_root
        from .native_storage_reclamation import reclaim_sealed_native_candidate

        native, storage = await self._registered_retention_storage(
            owner, quota_owner, quota_service, host_id, for_reclamation=True,
        )
        await require_ready_native_storage_root(native, storage.subject, storage.authority)
        self._require_retention_outermost(owner)
        assets = self._db.native_assets
        with chacha_operation(independent=True):
            self._require_retention_configuration(storage)
            with self._db.transaction() as conn:
                claimed = assets.claim_registered_retention_reclamation(
                    owner, request, generation, candidate_id, storage, now=datetime.now(timezone.utc), conn=conn,
                )
        if claimed is None:
            return False

        original = await NativeQuotaReservationStore(native.db_pool).resolve_registered(
            storage.quota_owner, candidate_id, storage.subject,
        )
        if original is None:
            raise NativeQuotaReleasePendingError("quota_release_unconfirmed")
        reservation, stamp = original
        if stamp != claimed["original_quota_json"] or reservation.size_bytes != claimed["expected_size_bytes"]:
            raise NativeQuotaReleasePendingError("quota_release_unconfirmed")

        def remove(cancelled: threading.Event) -> dict[str, Any]:
            def require_active() -> None:
                if cancelled.is_set():
                    raise ValueError("native_reclamation_cancelled")

            def read_recorded() -> tuple[str, str | None, str | None]:
                require_active()
                with chacha_operation(independent=True):
                    self._require_retention_configuration(storage)
                    with self._db.transaction() as conn:
                        current = assets.read_registered_retention_reclamation(
                            owner, request, generation, candidate_id, storage, conn=conn,
                        )
                require_active()
                if reservation.state == "released" and current["removal_proof_json"] is None:
                    raise NativeQuotaReleasePendingError("quota_release_unconfirmed")
                return (
                    current["physical_registration_json"], current["prepared_proof_json"],
                    current["removal_proof_json"],
                )

            def admit() -> None:
                read_recorded()

            require_active()
            transfer_digest = claimed["transfer_digest"]
            with reclaim_sealed_native_candidate(
                storage.authority, client_id=owner.client_id, candidate_id=candidate_id,
                namespace_id=claimed["storage_namespace_id"], upload_id=claimed["upload_id"],
                transfer_digest=transfer_digest, storage_key=claimed["storage_key"],
                expected_size=claimed["expected_size_bytes"], expected_hash=claimed["expected_hash"],
                on_mismatch=partial(
                    self._block_retention_mismatch, storage, candidate_id, generation, transfer_digest,
                    claimed["physical_registration_digest"],
                ),
                read_recorded=read_recorded, admit=admit,
            ) as proof:
                with chacha_operation(independent=True):
                    self._require_retention_configuration(storage)
                    with self._db.transaction() as conn:
                        require_active()
                        recorded = assets.record_registered_retention_removal(
                            owner, request, generation, candidate_id, storage, proof=proof, conn=conn,
                        )
                        require_active()
                        return recorded

        try:
            removed = await _run_candidate_worker(remove)
        except NativeStorageUnavailable:
            await require_ready_native_storage_root(native, storage.subject, storage.authority)
            raise
        if removed["state"] == "discarded":
            return False
        self._require_retention_outermost(owner)
        if quota_service.db_pool is not native.db_pool:
            raise ValueError("native_quota_requires_committed_authority")
        identity = ErasedAssetIdentity(
            client_id=owner.client_id, owner_namespace_id=storage.subject.owner_namespace_id,
            candidate_id=candidate_id, attempt_generation=generation,
            quota_reservation_key=removed["quota_reservation_key"], user_pool_id=storage.subject.user_pool_id,
            pool_ids=tuple(json.loads(stamp)["pool_ids"]),
            authority_id=storage.authority.authority_id, root_generation=storage.authority.root_generation,
            host_id=storage.authority.host_id, namespace_id=removed["storage_namespace_id"],
            upload_id=removed["upload_id"],
        )
        released = await quota_service.release_verified_native_bytes(
            storage.quota_owner, reservation.size_bytes, identity,
            physical_ack=ErasedAssetReceipt(identity, physical_erased=True, quota_erased=False),
            expected_stamp=stamp,
        )
        self._require_retention_outermost(owner)
        with chacha_operation(independent=True):
            self._require_retention_configuration(storage)
            with self._db.transaction() as conn:
                return assets.finish_registered_retention_reclamation(
                    owner, request, generation, candidate_id, storage, reservation=released, stamp=stamp, conn=conn,
                )

    async def erase_settled_metadata(
        self, owner: AuthorizedNativeOwner, *, closed_epoch: int, candidate_id: str, attempt_generation: int,
        quota_service: StorageQuotaService, host_id: str,
    ) -> ErasedAssetReceipt:
        """Redact a discarded registered candidate within its bound owner erasure epoch."""
        from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
        from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import _verify_configured_owner
        from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
            NativeQuotaReservation,
            NativeQuotaReservationStore,
        )
        from tldw_Server_API.app.core.Storage.native_storage_authority import managed_native_root

        from .native_storage_provisioning import require_ready_native_storage_root
        from .native_storage_terminal import erase_registered_native_candidate_metadata

        self._require_retention_outermost(owner)
        erasure = self._db.native_erasure
        lookup = partial(
            erasure.read_registered_asset_settlement, owner, closed_epoch=closed_epoch,
            candidate_id=candidate_id, attempt_generation=attempt_generation,
        )
        with chacha_operation(independent=True):
            _verify_configured_owner(self._db, int(self._owner_user_id))
            with self._db.transaction() as conn:
                original = lookup(conn=conn)
        identity = original.identity
        if host_id != identity.host_id:
            raise NativeStorageUnavailable("native_storage_identity_mismatch")

        await quota_service.initialize()
        if not isinstance(quota_service.db_pool, DatabasePool):
            raise ValueError("native_quota_requires_committed_authority")
        native = AuthnzNativeStorageRepo(quota_service.db_pool)
        subject = await native.resolve_original_chat_subject(
            client_id=identity.client_id, owner_namespace_id=identity.owner_namespace_id,
        )
        if subject.user_pool_id != identity.user_pool_id:
            raise NativeStorageUnavailable("native_storage_identity_mismatch")
        root = managed_native_root(subject.user_id)
        authority = await native.read_ready_authority(host_id=host_id, canonical_root=str(root), subject=subject)
        if (
            (authority.authority_id, authority.root_generation) != (identity.authority_id, identity.root_generation)
            or (original.authority is not None and authority != original.authority)
        ):
            raise NativeStorageUnavailable("native_storage_identity_mismatch")

        physical = ErasedAssetReceipt(identity, physical_erased=True, quota_erased=False)
        terminal = ErasedAssetReceipt(identity, physical_erased=True, quota_erased=True)
        quota_ack = await native.resolve_erased_reservation(identity)
        transfer = original.transfer
        if quota_ack is None:
            if transfer is None or original.quota_owner is None or original.receipt == terminal:
                raise NativeStorageUnavailable("native_reservation_identity_mismatch")
            ledger = NativeQuotaReservationStore(native.db_pool)
            try:
                original_allocation = await ledger.resolve_registered(
                    original.quota_owner, identity.quota_reservation_key, subject,
                )
            except NativeReservationErased:
                quota_ack = await native.resolve_erased_reservation(identity)
                if quota_ack is None:
                    raise NativeStorageUnavailable("native_reservation_identity_mismatch") from None
            else:
                released = NativeQuotaReservation(
                    original.quota_owner, identity.quota_reservation_key, transfer["expected_size_bytes"], "released",
                )
                if original_allocation != (released, transfer["original_quota_json"]):
                    raise NativeStorageUnavailable("native_reservation_identity_mismatch")

        def require_configuration() -> None:
            self._require_retention_outermost(owner)
            _verify_configured_owner(self._db, subject.user_id, subject.owner_namespace_id)
            if managed_native_root(subject.user_id) != root or root != self._user_root / "chat_assets":
                raise NativeStorageUnavailable("native_storage_identity_mismatch")

        def exact_source(conn: Any) -> NativeAssetSettlementSource:
            current = lookup(conn=conn)
            if (
                current.identity != identity
                or (current.authority is not None and current.authority != authority)
                or (current.transfer is not None and current.transfer != transfer)
            ):
                raise NativeStorageUnavailable("native_storage_identity_mismatch")
            return current

        def acknowledge(receipt: ErasedAssetReceipt, require_active: Callable[[], None]) -> None:
            with chacha_operation(independent=True):
                require_configuration()
                with self._db.transaction() as conn:
                    current = exact_source(conn)
                    require_active()
                    if current.receipt != terminal and current.receipt != receipt:
                        erasure.record_settlement(receipt, closed_epoch=closed_epoch, conn=conn)
                    require_active()

        def erase(cancelled: threading.Event, *, confirmed_anchor: bytes | None = None) -> bytes:
            verify_only = confirmed_anchor is not None or quota_ack is not None or original.receipt is not None

            def require_active() -> None:
                if cancelled.is_set():
                    raise ValueError("native_erasure_cancelled")

            def read_recorded() -> dict[str, Any] | None:
                require_active()
                with chacha_operation(independent=True):
                    require_configuration()
                    with self._db.transaction() as conn:
                        current = exact_source(conn)
                require_active()
                return current.transfer if verify_only or current.receipt is None else None

            def admit() -> None:
                read_recorded()

            def block_mismatch() -> None:
                if transfer is not None and original.quota_owner is not None:
                    self._block_retention_mismatch(
                        NativeRetentionStorage(subject, authority, original.quota_owner),
                        candidate_id, attempt_generation, transfer["transfer_digest"],
                        transfer["physical_registration_digest"],
                    )

            require_active()
            with erase_registered_native_candidate_metadata(
                authority, identity, read_recorded=read_recorded, admit=admit, on_mismatch=block_mismatch,
                require_terminal=verify_only,
            ) as anchor:
                if confirmed_anchor is not None and anchor != confirmed_anchor:
                    block_mismatch()
                    raise NativeStorageUnavailable("native_storage_identity_mismatch")
                acknowledge(physical if confirmed_anchor is None else terminal, require_active)
            return anchor

        async def acknowledge_under_guard(confirmed_anchor: bytes | None = None) -> bytes:
            await require_ready_native_storage_root(native, subject, authority)
            try:
                return await _run_candidate_worker(partial(erase, confirmed_anchor=confirmed_anchor))
            except NativeStorageUnavailable:
                await require_ready_native_storage_root(native, subject, authority)
                raise

        anchor = await acknowledge_under_guard()
        self._require_retention_outermost(owner)
        if quota_service.db_pool is not native.db_pool:
            raise ValueError("native_quota_requires_committed_authority")
        if quota_ack is None:
            quota_ack = await quota_service.erase_released_reservation(identity, physical_ack=physical)
        if quota_ack != terminal:
            raise NativeStorageUnavailable("native_reservation_identity_mismatch")
        await acknowledge_under_guard(anchor)
        return terminal

    async def prepare_retention_upload(
        self,
        owner: AuthorizedNativeOwner,
        request: NativeAssetRetentionRequestV1,
        generation: int,
        *,
        reference_id: str,
        candidate_id: str,
        namespace_id: str,
        upload_id: str,
        size_bytes: int,
        mime_type: str,
        upload: Any,
        quota_owner: NativeQuotaOwner,
        quota_service: StorageQuotaService,
    ) -> NativeCandidate:
        """Prepare one reviewed candidate without publishing claims or readiness."""
        from tldw_Server_API.app.core.Chat.native_fork_schemas import NativeAssetRetentionRequestV1

        self._require_outermost(owner)
        self._db.native_assets._quota_identity(owner, quota_owner)
        if not isinstance(request, NativeAssetRetentionRequestV1):
            raise ValueError("invalid_retention_request")
        request = NativeAssetRetentionRequestV1.model_validate(request.model_dump(mode="json"))

        def admit() -> NativeCandidate:
            self._require_outermost(owner)
            with self._db.transaction() as conn:
                return self._db.native_assets.reserve_retention_candidate(
                    owner,
                    request,
                    generation,
                    reference_id=reference_id,
                    candidate_id=candidate_id,
                    namespace_id=namespace_id,
                    upload_id=upload_id,
                    size_bytes=size_bytes,
                    mime_type=mime_type,
                    conn=conn,
                )

        admit()
        await self.reserve_quota(
            owner,
            request.operation_kind,
            request.operation_id,
            request.request_digest,
            generation,
            candidate_id,
            quota_owner=quota_owner,
            quota_service=quota_service,
        )
        candidate = admit()
        if candidate.state == "prepared":
            return candidate
        await self.prepare_upload(
            owner,
            request.operation_kind,
            request.operation_id,
            request.request_digest,
            generation,
            candidate_id,
            upload=upload,
        )
        return admit()

    async def prepare_upload(
        self, owner: AuthorizedNativeOwner, kind: str, operation_id: str, request_digest: str,
        generation: int, candidate_id: str, *, upload: Any,
    ) -> NativeCandidate:
        """Validate through the house sink, then prepare the original reserved candidate."""
        self._require_outermost(owner)
        row = self._descriptor(owner, kind, operation_id, request_digest, generation, candidate_id)
        payload, filename, validator = await self._read_candidate_upload(upload, row)
        self._require_outermost(owner)
        return await _run_candidate_worker(partial(
            self._prepare_upload, owner, kind, operation_id, request_digest, generation,
            candidate_id, payload, filename, row, validator,
        ))

    async def _read_candidate_upload(self, upload: Any, row: dict[str, Any]) -> tuple[bytes, str, Any]:
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Upload_Sink import get_default_file_validator

        filename = getattr(upload, "filename", None)
        if not isinstance(filename, str) or not filename:
            raise ValueError("native_upload_filename_required")
        filename = Path(filename).name
        validator = get_default_file_validator()
        self._upload_policy(row, filename, validator)
        payload = await _read_native_upload(upload, row["expected_size_bytes"])
        return payload, filename, validator

    def _validate_upload_payload(self, row: dict[str, Any], payload: bytes, filename: str, validator: Any) -> None:
        from tldw_Server_API.app.core.Utils.image_validation import validate_uploaded_image_bytes

        media_type, limit = self._upload_policy(row, filename, validator)
        if not payload and row["expected_size_bytes"] == 0 and row["representation"] == "document_text_v1":
            suffix = Path(filename).suffix.lower()
            text_suffixes = {".txt"} if row["mime_type"] == "text/plain" else {".md", ".markdown"}
            allowed_suffixes = validator.get_media_config(media_type).get("allowed_extensions") or ()
            if suffix not in text_suffixes or suffix not in {value.lower() for value in allowed_suffixes}:
                raise ValueError("native_upload_validation_failed")
            if hashlib.sha256(payload).hexdigest() != row["expected_hash"]:
                raise ValueError("native_asset_content_mismatch")
            return
        if not validator.validate_bytes(
            payload, original_filename=filename, media_type_key=media_type, max_size_mb_override=limit / (1024 * 1024),
        ):
            raise ValueError("native_upload_validation_failed")
        if (
            len(payload) != row["expected_size_bytes"]
            or hashlib.sha256(payload).hexdigest() != row["expected_hash"]
        ):
            raise ValueError("native_asset_content_mismatch")
        mime_type = row["mime_type"]
        if media_type == "image":
            if not validate_uploaded_image_bytes(payload, mime_type, max_bytes=limit)[0]:
                raise ValueError("native_asset_image_invalid")
        elif mime_type in {"text/plain", "text/markdown"}:
            try:
                payload.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise ValueError("native_asset_text_invalid") from exc
        else:
            config = validator.get_media_config(media_type)
            result = validator.validate_bytes(
                payload, original_filename=filename, media_type_key=media_type,
                allowed_extensions_override=config["allowed_extensions"],
                allowed_mimetypes_override={mime_type}, max_size_mb_override=limit / (1024 * 1024),
            )
            if result.mime_detection_source not in {"magic", "python-magic"}:
                raise ValueError("native_asset_mime_unverified")
            if not result or result.detected_mime_type != mime_type:
                raise ValueError("native_asset_mime_mismatch")

    def _prepare_upload(
        self, owner: AuthorizedNativeOwner, kind: str, operation_id: str, digest: str,
        generation: int, candidate_id: str, payload: bytes, filename: str, initial_row: dict[str, Any],
        validator: Any, cancelled: threading.Event,
    ) -> NativeCandidate:
        def require_active() -> None:
            if cancelled.is_set():
                raise ValueError("native_upload_cancelled")

        require_active()
        self._validate_upload_payload(initial_row, payload, filename, validator)
        require_active()
        with self._guard(owner, candidate_id) as (root, check):
            row = self._descriptor(owner, kind, operation_id, digest, generation, candidate_id)
            self._require_unerased_namespace(root, row, check())
            if any(row[field] != initial_row[field] for field in (
                "expected_hash", "expected_size_bytes", "mime_type", "representation", "storage_namespace_id", "upload_id",
            )):
                raise ValueError("candidate_storage_identity_conflict")
            self._upload_policy(row, filename, validator)
            check()
            indexes = []
            for offset in range(0, len(payload), STREAM_CHUNK_SIZE):
                require_active()
                self._descriptor(owner, kind, operation_id, digest, generation, candidate_id)
                check()
                require_active()
                chunk = payload[offset:offset + STREAM_CHUNK_SIZE]
                index = offset // STREAM_CHUNK_SIZE
                LocalSyncBlobStore._write_native_chunk(
                    root_directory=root, upload_id=row["upload_id"], chunk_index=index, payload=chunk,
                    expected_hash="sha256:" + hashlib.sha256(chunk).hexdigest(), expected_total_size=len(payload),
                )
                indexes.append(index)
            require_active()
            self._descriptor(owner, kind, operation_id, digest, generation, candidate_id)
            check()
            require_active()
            key = LocalSyncBlobStore._commit_native_upload(
                root_directory=root, upload_id=row["upload_id"], storage_namespace_id=row["storage_namespace_id"],
                payload_hash="sha256:" + row["expected_hash"], expected_size=len(payload), chunk_indexes=indexes,
            )
            check()
            require_active()
            with self._db.transaction() as conn:
                current = self._db.native_assets.read_candidate_for_write(
                    owner, kind, operation_id, digest, generation, candidate_id,
                    now=datetime.now(timezone.utc), conn=conn,
                )
                self._upload_policy(current, filename, validator)
                require_active()
                prepared = self._db.native_assets.mark_candidate_prepared(
                    owner, kind, operation_id, digest, generation, candidate_id,
                    row["expected_hash"], len(payload), row["mime_type"], key,
                    now=datetime.now(timezone.utc), conn=conn,
                )
                require_active()
                return prepared

    @staticmethod
    def _remove_directory(root: int, parents: tuple[str, ...], name: str) -> None:
        try:
            with _open_directory_chain(root, parents, create=False) as directory:
                try:
                    shutil.rmtree(name, dir_fd=directory)
                except FileNotFoundError:
                    pass
                try:
                    os.stat(name, dir_fd=directory, follow_symlinks=False)
                except FileNotFoundError:
                    os.fsync(directory)
                    return
                raise SyncBlobStoreError("Native candidate removal is unconfirmed")
        except _MissingBlobDirectoryError:
            return

    @contextmanager
    def read_owned_asset(
        self, owner: AuthorizedNativeOwner, conversation_id: str, asset_id: str, revision: str,
    ) -> Iterator[tuple[dict[str, Any], BinaryIO]]:
        """Yield exact committed fork bytes under the guard, without source fallback.

        The trusted caller owns bounded consumption inside this context. Public
        streaming, retention claims and canonical bundle admission remain unqualified.
        """
        self._require_outermost(owner)

        def descriptor() -> dict[str, Any]:
            self._require_outermost(owner)
            with self._db.transaction() as conn:
                return self._db.native_assets.read_committed_asset(owner, conversation_id, asset_id, revision, conn=conn)

        admitted = descriptor()
        key = self._canonical_key(
            admitted["storage_namespace_id"], admitted["upload_id"], admitted["content_hash"],
            admitted["size_bytes"], admitted["storage_key"],
        )
        with self._guard(owner, admitted["candidate_id"]) as (root, check):
            if descriptor() != admitted:
                raise ValueError("native_asset_claim_conflict")
            self._require_unerased_namespace(root, admitted, check())
            with _open_directory_chain(root, ("blobs", "v2", admitted["storage_namespace_id"]), create=False) as directory:
                name = key.rsplit("/", 1)[1]
                with _open_target_at(directory, name) as handle:
                    check()
                    inode = _verify_named_open_blob(
                        handle, directory=directory, name=name,
                        payload_hash="sha256:" + admitted["content_hash"], expected_size=admitted["size_bytes"],
                    )
                    check()
                    if descriptor() != admitted:
                        raise ValueError("native_asset_claim_conflict")
                    check()
                    yield dict(admitted), handle
                    check()
                    _verify_named_open_blob(
                        handle, directory=directory, name=name, expected_inode=inode,
                        payload_hash="sha256:" + admitted["content_hash"], expected_size=admitted["size_bytes"],
                    )
                    if descriptor() != admitted:
                        raise ValueError("native_asset_claim_conflict")

    def reclaim(
        self, owner: AuthorizedNativeOwner, kind: str, operation_id: str, request_digest: str, candidate_id: str
    ) -> bool:
        """Commit the fence, drain writers, remove exact bytes, and retain uncertain quota."""
        self._require_outermost(owner)
        with self._db.transaction() as conn:
            candidate = self._db.native_assets.claim_reclamation(
                owner,
                kind,
                operation_id,
                request_digest,
                candidate_id,
                now=datetime.now(timezone.utc),
                conn=conn,
            )
            if candidate is not None:
                self._db.native_assets._require_exclusive_paths(
                    owner.client_id,
                    candidate_id,
                    candidate.namespace_id,
                    candidate.upload_id,
                    conn=conn,
                )
        if candidate is None:
            return False
        key = self._canonical_key(
            candidate.namespace_id,
            candidate.upload_id,
            candidate.expected_hash,
            candidate.size_bytes,
            candidate.storage_key,
        )
        with self._guard(owner, candidate_id) as (root, check):
            with self._db.transaction() as conn:
                _, current = self._db.native_assets._locked_candidate_for_operation(
                    owner, kind, operation_id, request_digest, candidate_id, conn=conn
                )
                expected = {
                    "state": "reclaiming",
                    "attempt_generation": candidate.generation,
                    "storage_namespace_id": candidate.namespace_id,
                    "upload_id": candidate.upload_id,
                    "expected_hash": candidate.expected_hash,
                    "expected_size_bytes": candidate.size_bytes,
                    "storage_key": candidate.storage_key,
                }
                if any(current[field] != value for field, value in expected.items()):
                    raise ValueError("stale_reclamation")
                self._db.native_assets._require_unclaimed(owner, candidate_id, conn=conn)
                self._db.native_assets._require_exclusive_paths(
                    owner.client_id, candidate_id, candidate.namespace_id, candidate.upload_id, conn=conn
                )
            try:
                with _open_directory_chain(root, ("blobs", "v2", candidate.namespace_id), create=False) as directory:
                    try:
                        handle = _open_target_at(directory, key.rsplit("/", 1)[1])
                    except FileNotFoundError:
                        handle = None
                    if handle is not None:
                        with handle:
                            _verify_named_open_blob(
                                handle,
                                directory=directory,
                                name=key.rsplit("/", 1)[1],
                                payload_hash="sha256:" + candidate.expected_hash,
                                expected_size=candidate.size_bytes,
                            )
            except _MissingBlobDirectoryError:
                pass
            check()
            self._remove_directory(root, ("blobs", "v2"), candidate.namespace_id)
            self._remove_directory(root, ("_uploads",), candidate.upload_id)
            check()
            with self._db.transaction() as conn:
                self._db.native_assets.record_release_after_removal(
                    owner, kind, operation_id, request_digest, candidate_id, candidate.generation, conn=conn
                )
            with self._db.transaction() as conn:
                return self._db.native_assets.finish_reclamation(
                    owner, kind, operation_id, request_digest, candidate_id, candidate.generation, conn=conn
                )
