"""Drive a frozen request's erasure against its configured owner database."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import DsrExecutionReceipt
from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import AuthnzDataSubjectRequestsRepo
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo, NativeStorageUnavailable
from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import get_chacha_db_for_owner
from tldw_Server_API.app.core.config_sections.chat import chat_erasure_enabled
from tldw_Server_API.app.core.DB_Management.chacha.native_fork_store import NativeForkStoreError
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ChatErasureEpoch
    from tldw_Server_API.app.core.DB_Management.chacha.native_import_residuals import HydrationMediaCleanup
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store


_CHAT_CATEGORY = "chat_messages"
_BATCH_LIMIT = 32


async def _configured_request(receipt: DsrExecutionReceipt) -> tuple[CharactersRAGDB, DsrExecutionReceipt, DatabasePool]:
    """Reload the durable authority before opening the exact pre-existing ChaCha owner."""
    if not isinstance(receipt, DsrExecutionReceipt) or _CHAT_CATEGORY not in receipt.categories:
        raise NativeForkStoreError("native_erasure_request_mismatch")
    pool = await get_db_pool()
    current = await AuthnzDataSubjectRequestsRepo(db_pool=pool).get_execution(receipt.request_id)
    if current is None or (current.execution_id, current.subject, current.categories) != (
        receipt.execution_id, receipt.subject, receipt.categories,
    ) or current.revision < receipt.revision:
        raise NativeForkStoreError("native_erasure_request_mismatch")
    subject = current.subject
    original = await AuthnzNativeStorageRepo(pool).resolve_original_chat_subject(
        client_id=subject.client_id, owner_namespace_id=subject.owner_namespace_id,
    )
    if original != subject:
        raise NativeForkStoreError("native_erasure_request_mismatch")
    db = await get_chacha_db_for_owner(subject.user_id, expected_owner_namespace_id=subject.owner_namespace_id)
    return db, current, pool


def _require_running(receipt: DsrExecutionReceipt) -> None:
    if receipt.state != "executing" or receipt.outcomes[_CHAT_CATEGORY]["state"] != "running":
        raise NativeForkStoreError("native_erasure_request_not_running")


async def ensure_chat_erasure_binding(receipt: DsrExecutionReceipt) -> ChatErasureEpoch:
    """Resolve the original binding or commit closure before enumerating work."""
    db, current, _ = await _configured_request(receipt)
    with chacha_operation(independent=True), db.transaction() as conn:
        original = db.native_erasure.get_request_epoch(current.execution_id, request_id=current.request_id, conn=conn)
        if original is None:
            _require_running(current)
        return db.native_erasure.bind_request(current, conn=conn)


async def resolve_chat_erasure_outcome(receipt: DsrExecutionReceipt) -> dict[str, int | str] | None:
    """Return the exact original reopened epoch's safe outcome for DSR acknowledgment."""
    db, current, _ = await _configured_request(receipt)
    with chacha_operation(independent=True), db.transaction() as conn:
        epoch = db.native_erasure.get_request_epoch(current.execution_id, request_id=current.request_id, conn=conn)
    if epoch is None or epoch.phase != "reopened" or epoch.completion_id is None:
        return None
    result = {
        "status": "completed", "deleted_count": epoch.deleted_messages,
        "closed_epoch": epoch.closed_epoch, "completion_id": epoch.completion_id,
    }
    acknowledged = current.outcomes[_CHAT_CATEGORY]
    if acknowledged["state"] == "acknowledged" and any(acknowledged[key] != result[key] for key in result if key != "status"):
        raise NativeForkStoreError("native_erasure_completion_stale")
    return result


def _require_phase(
    db: CharactersRAGDB, receipt: DsrExecutionReceipt, closed_epoch: int, expected_revision: int, *, conn: object,
) -> ChatErasureEpoch:
    epoch = db.native_erasure.get_request_epoch(receipt.execution_id, request_id=receipt.request_id, conn=conn)
    if epoch is None or epoch.closed_epoch != closed_epoch or epoch.revision != expected_revision:
        raise NativeForkStoreError("native_erasure_phase_stale")
    return epoch


def _advance(
    db: CharactersRAGDB, receipt: DsrExecutionReceipt, epoch: ChatErasureEpoch, *,
    next_phase: str, require_complete: Callable[..., None],
) -> ChatErasureEpoch:
    with chacha_operation(independent=True), db.transaction() as conn:
        _require_phase(db, receipt, epoch.closed_epoch, epoch.revision, conn=conn)
        require_complete(epoch.closed_epoch, conn=conn)
        return db.native_erasure.advance_phase(
            epoch.closed_epoch, expected_revision=epoch.revision,
            expected_phase=epoch.phase, next_phase=next_phase, conn=conn,
        )


async def _copy_stores(receipt: DsrExecutionReceipt) -> tuple[SyncV2Store, JobManager]:
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Sync.v2.factory import configured_sync_v2_copy_store_for_owner

    jobs = await asyncio.to_thread(JobManager.for_chat_copy_erasure)
    sync = await configured_sync_v2_copy_store_for_owner(receipt.subject)
    return sync, jobs


async def _redact_local(
    db: CharactersRAGDB, receipt: DsrExecutionReceipt, epoch: ChatErasureEpoch, pool: DatabasePool,
) -> ChatErasureEpoch:
    from tldw_Server_API.app.core.Chatbooks.hydration_media_storage import (
        prepare_hydration_metadata,
        settle_hydration_media,
    )
    from tldw_Server_API.app.core.DB_Management.chacha.native_import_residuals import (
        acknowledge_hydration_media_cleanup,
        next_hydration_media_cleanup,
        prepare_hydration_media_cleanup,
        redact_import_chat_payloads,
    )
    from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB

    subject, closed_epoch = receipt.subject, epoch.closed_epoch
    stores = await _copy_stores(receipt)
    for store in stores:
        await store.close_owner_chat_copy_fence(subject, closed_epoch=closed_epoch)
    for store in stores:
        if await store.redact_owner_chat_payloads(subject, closed_epoch=closed_epoch, limit=_BATCH_LIMIT):
            return epoch
    with chacha_operation(independent=True), db.transaction() as conn:
        _require_phase(db, receipt, closed_epoch, epoch.revision, conn=conn)
        if db.native_erasure.redact_local_chat_content(closed_epoch, limit=_BATCH_LIMIT, conn=conn):
            return epoch
        cleanup = next_hydration_media_cleanup(db, subject, closed_epoch=closed_epoch, conn=conn)
        if cleanup is None:
            if redact_import_chat_payloads(
                db, subject, closed_epoch=closed_epoch, limit=_BATCH_LIMIT, conn=conn, allow_hydration_retirements=True,
            ):
                return epoch
            if ResearchSessionsDB.for_user(subject.client_id).redact_owner_chat_payloads(
                subject, closed_epoch=closed_epoch, limit=_BATCH_LIMIT,
            ):
                return epoch
    if cleanup is not None:
        await _require_single_hydration_owner(receipt, pool)
        current_proofs = cleanup.metadata_proofs or {}
        if len(current_proofs) < len(cleanup.copies):
            prepared = await asyncio.to_thread(
                prepare_hydration_metadata, subject.client_id, cleanup.copies, planned=current_proofs,
            )
            if prepared:
                with chacha_operation(independent=True), db.transaction() as conn:
                    _require_phase(db, receipt, closed_epoch, epoch.revision, conn=conn)
                    prepare_hydration_media_cleanup(db, subject, cleanup, prepared, closed_epoch=closed_epoch, conn=conn)
                return epoch
        await asyncio.to_thread(
            settle_hydration_media, subject.client_id, cleanup.copies, metadata_proofs=cleanup.metadata_proofs,
        )
        with chacha_operation(independent=True), db.transaction() as conn:
            _require_phase(db, receipt, closed_epoch, epoch.revision, conn=conn)
            acknowledge_hydration_media_cleanup(db, subject, cleanup, closed_epoch=closed_epoch, conn=conn)
        return epoch
    return _advance(
        db, receipt, epoch, next_phase="settle_assets", require_complete=db.native_erasure.require_local_content_redacted,
    )


async def _settle_assets(
    db: CharactersRAGDB, receipt: DsrExecutionReceipt, epoch: ChatErasureEpoch, pool: DatabasePool,
) -> ChatErasureEpoch:
    from tldw_Server_API.app.core.Chat.native_chat_assets import NativeChatAssetIO
    from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService

    store, closed_epoch = db.native_erasure, epoch.closed_epoch
    reclaim = epoch.phase == "settle_assets"
    with chacha_operation(independent=True), db.transaction() as conn:
        _require_phase(db, receipt, closed_epoch, epoch.revision, conn=conn)
        select = store.list_candidates_to_reclaim if reclaim else store.list_candidates_to_redact
        candidates = select(closed_epoch, limit=_BATCH_LIMIT, conn=conn)
    if candidates:
        adapter, quota = NativeChatAssetIO(db, user_id=receipt.subject.user_id), StorageQuotaService(pool)
        for candidate in candidates:
            if candidate.host_id is None:
                raise NativeForkStoreError("native_erasure_asset_authority_unavailable")
            if reclaim:
                if candidate.request is None or candidate.quota_owner is None:
                    raise NativeForkStoreError("native_erasure_asset_authority_unavailable")
                await adapter.reclaim_registered_retention_candidate(
                    candidate.owner, candidate.request, candidate.attempt_generation, candidate.candidate_id,
                    quota_owner=candidate.quota_owner, quota_service=quota, host_id=candidate.host_id,
                )
            else:
                await adapter.erase_settled_metadata(
                    candidate.owner, closed_epoch=closed_epoch, candidate_id=candidate.candidate_id,
                    attempt_generation=candidate.attempt_generation, quota_service=quota, host_id=candidate.host_id,
                )
        return epoch
    if reclaim:
        return _advance(db, receipt, epoch, next_phase="redact_settled", require_complete=store.require_assets_reclaimed)
    with chacha_operation(independent=True), db.transaction() as conn:
        # The mutator takes operation locks first. A stale request rolls back this transaction.
        redacted = store.redact_settled_operations(closed_epoch, limit=_BATCH_LIMIT, conn=conn)
        _require_phase(db, receipt, closed_epoch, epoch.revision, conn=conn)
        if redacted:
            return epoch
    return _advance(db, receipt, epoch, next_phase="verify", require_complete=store.require_settled_graph_redacted)


async def _verify_settled_assets(
    db: CharactersRAGDB, receipt: DsrExecutionReceipt, epoch: ChatErasureEpoch, pool: DatabasePool,
) -> None:
    from tldw_Server_API.app.core.Chat.native_storage_provisioning import verify_reclaimed_native_storage_root
    from tldw_Server_API.app.core.Chat.native_storage_terminal import verify_registered_erased_asset
    from tldw_Server_API.app.core.Storage.native_storage_authority import managed_native_root

    subject = receipt.subject
    native = AuthnzNativeStorageRepo(pool)
    root = managed_native_root(subject.user_id)
    authorities = await native.read_erasure_ready_authorities(subject)
    if any(authority.root != root for authority in authorities):
        raise NativeStorageUnavailable("native_storage_identity_mismatch")
    registered = {(entry.authority_id, entry.root_generation, entry.host_id): entry for entry in authorities}
    cursor = ""
    while True:
        with chacha_operation(independent=True), db.transaction() as conn:
            _require_phase(db, receipt, epoch.closed_epoch, epoch.revision, conn=conn)
            proofs = db.native_erasure.list_settlement_proofs(
                epoch.closed_epoch, after_candidate_id=cursor, limit=_BATCH_LIMIT, conn=conn,
            )
        if not proofs:
            break
        for proof in proofs:
            identity = proof.identity
            authority = registered.get((identity.authority_id, identity.root_generation, identity.host_id))
            if authority is None or await native.resolve_erased_reservation(identity) != proof:
                raise NativeForkStoreError("native_erasure_asset_authority_unavailable")
            await asyncio.to_thread(verify_registered_erased_asset, authority, identity)
            cursor = identity.candidate_id
    if not authorities:
        try:
            root.lstat()
        except FileNotFoundError:
            return
        raise NativeStorageUnavailable("native_storage_identity_mismatch")
    for authority in authorities:
        await asyncio.to_thread(verify_reclaimed_native_storage_root, authority)


def _verify_local_inventory(
    db: CharactersRAGDB, receipt: DsrExecutionReceipt, epoch: ChatErasureEpoch, *, conn: object,
) -> None:
    from tldw_Server_API.app.core.DB_Management.chacha.native_import_residuals import verify_import_chat_payloads_erased
    from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB

    _require_phase(db, receipt, epoch.closed_epoch, epoch.revision, conn=conn)
    db.native_erasure.verify_epoch_ready(epoch.closed_epoch, conn=conn)
    verify_import_chat_payloads_erased(db, receipt.subject, conn=conn, allow_hydration_retirements=True)
    ResearchSessionsDB.for_user(receipt.subject.client_id).verify_owner_chat_payloads_erased(receipt.subject)


async def _require_single_hydration_owner(receipt: DsrExecutionReceipt, pool: DatabasePool) -> None:
    """Qualify the single configured user before checking another store's files."""
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.app.core.AuthNZ.settings import is_single_user_mode
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    owner = receipt.subject.user_id
    if not is_single_user_mode() or DatabasePaths.get_single_user_id() != owner:
        raise ValueError("native_erasure_hydration_media_unqualified")
    owners = await AuthnzUsersRepo(db_pool=pool).list_owner_ids_page(after_id=None, limit=2)
    if owners != [{"id": owner}]:
        raise ValueError("native_erasure_hydration_media_retained")


async def _load_hydration_retirements(
    db: CharactersRAGDB, receipt: DsrExecutionReceipt, epoch: ChatErasureEpoch, pool: DatabasePool,
) -> tuple[HydrationMediaCleanup, ...]:
    from tldw_Server_API.app.core.DB_Management.chacha.native_import_residuals import hydration_media_retirements

    after = ""
    retirements = []
    while True:
        with chacha_operation(independent=True), db.transaction() as conn:
            _require_phase(db, receipt, epoch.closed_epoch, epoch.revision, conn=conn)
            page = hydration_media_retirements(
                db, receipt.subject, closed_epoch=epoch.closed_epoch, after=after, limit=_BATCH_LIMIT, conn=conn,
            )
        if page and not after:
            await _require_single_hydration_owner(receipt, pool)
        retirements.extend(page)
        if len(page) < _BATCH_LIMIT:
            return tuple(retirements)
        after = page[-1].job_id


def _commit_erasure_finish(
    db: CharactersRAGDB, receipt: DsrExecutionReceipt, epoch: ChatErasureEpoch,
    retirements: tuple[HydrationMediaCleanup, ...],
) -> ChatErasureEpoch:
    from tldw_Server_API.app.core.Chatbooks.hydration_media_storage import guard_verified_hydration_media
    from tldw_Server_API.app.core.DB_Management.chacha.native_import_residuals import (
        clear_hydration_media_retirements,
        record_hydration_embedding_posts,
        require_hydration_retirements_unchanged,
    )

    subject, closed_epoch = receipt.subject, epoch.closed_epoch
    inventories = tuple((cleanup.copies, cleanup.metadata_proofs or {}) for cleanup in retirements)
    guard = (
        guard_verified_hydration_media(subject.client_id, inventories, clean_chroma=epoch.phase == "verify")
        if inventories else nullcontext()
    )
    # Hold Chroma and MediaDB in that order before ChaCha, after external awaits.
    with guard as settlement, chacha_operation(independent=True), db.transaction() as conn:
        _verify_local_inventory(db, receipt, epoch, conn=conn)
        require_hydration_retirements_unchanged(subject, retirements, conn=conn)
        if settlement is not None:
            if settlement.embedding_updates:
                record_hydration_embedding_posts(subject, retirements, settlement.embedding_updates, conn=conn)
                settlement.recheck()
                return epoch
            settlement.finish()
        if epoch.phase == "verify":
            result = db.native_erasure.mark_verified(closed_epoch, expected_revision=epoch.revision, conn=conn)
        else:
            clear_hydration_media_retirements(db, subject, conn=conn)
            result = db.native_erasure.reopen_verified(closed_epoch, completion_id=epoch.completion_id, conn=conn)
        if settlement is not None:
            settlement.recheck()
        return result


async def _finish_epoch(
    db: CharactersRAGDB, receipt: DsrExecutionReceipt, epoch: ChatErasureEpoch, pool: DatabasePool,
) -> ChatErasureEpoch:
    subject, closed_epoch = receipt.subject, epoch.closed_epoch
    stores = await _copy_stores(receipt)
    retirements = await _load_hydration_retirements(db, receipt, epoch, pool)
    if epoch.phase == "verify":
        for store in stores:
            await store.verify_owner_chat_copy_fence(subject, closed_epoch=closed_epoch)
    else:
        # No normal writer can capture this verified epoch until every copy fence is ready.
        if epoch.completion_id is None:
            raise NativeForkStoreError("native_erasure_completion_stale")
        for store in stores:
            await store.reopen_owner_chat_copy_fence(subject, closed_epoch=closed_epoch)
    await _verify_settled_assets(db, receipt, epoch, pool)
    if retirements:
        return await asyncio.to_thread(_commit_erasure_finish, db, receipt, epoch, retirements)
    return _commit_erasure_finish(db, receipt, epoch, retirements)


async def run_chat_erasure_phase(
    receipt: DsrExecutionReceipt, *, closed_epoch: int, expected_revision: int,
) -> ChatErasureEpoch:
    """Execute one bounded durable transition for the originally bound request."""
    if type(closed_epoch) is not int or closed_epoch < 1 or type(expected_revision) is not int or expected_revision < 0:
        raise NativeForkStoreError("native_erasure_phase_stale")
    db, current, pool = await _configured_request(receipt)
    with chacha_operation(independent=True), db.transaction() as conn:
        epoch = _require_phase(db, current, closed_epoch, expected_revision, conn=conn)
    if epoch.phase == "reopened":
        return epoch
    if not chat_erasure_enabled():
        raise NativeForkStoreError("native_erasure_disabled")
    _require_running(current)
    if epoch.phase == "purge":
        if await asyncio.to_thread(db.native_erasure.purge_owned_chats, closed_epoch, limit=_BATCH_LIMIT):
            with chacha_operation(independent=True), db.transaction() as conn:
                return _require_phase(db, current, closed_epoch, expected_revision, conn=conn)
        return _advance(
            db, current, epoch, next_phase="redact_local", require_complete=db.native_erasure.require_purge_drained,
        )
    if epoch.phase == "redact_local":
        return await _redact_local(db, current, epoch, pool)
    if epoch.phase in {"settle_assets", "redact_settled"}:
        return await _settle_assets(db, current, epoch, pool)
    return await _finish_epoch(db, current, epoch, pool)
