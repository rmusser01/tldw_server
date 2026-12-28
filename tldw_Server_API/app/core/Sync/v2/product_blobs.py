"""Logical, product-parent-bound access to immutable M2 byte storage."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, BinaryIO

from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock

from .errors import SyncStoreError
from .models import SyncBlobObject, SyncDomain

if TYPE_CHECKING:
    from .service import SyncV2Service
    from .store import SyncV2Store


def require_product_blob(
    service: SyncV2Service,
    *,
    user_id: str,
    dataset_id: str,
    domain: SyncDomain,
    entity_id: str,
    attachment_id: str,
    content_type: str,
    size_bytes: int,
    payload_hash: str,
    upload_id: str | None = None,
    store: SyncV2Store | None = None,
) -> SyncBlobObject:
    """Resolve the exact completed upload under its owner and product parent."""
    if domain not in {"chat.message", "media.item"}:
        raise SyncStoreError("Unsupported product file domain")
    blob = (store or service.store).product_blob_binding(
        dataset_id=dataset_id,
        owner_user_id=user_id,
        domain=domain,
        entity_id=entity_id,
        attachment_id=attachment_id,
        content_type=content_type,
        size_bytes=size_bytes,
        payload_hash=payload_hash,
        upload_id=upload_id,
    )
    if blob is None or blob.content_type != content_type or blob.size_bytes != size_bytes:
        raise SyncStoreError("Product attachment is unavailable for this parent")
    service._validate_blob_storage_metadata(blob_store=service._require_blob_transfer(), blob=blob)
    return blob


def publish_product_blob(
    service: SyncV2Service,
    source: BinaryIO,
    *,
    user_id: str,
    dataset_id: str,
    domain: SyncDomain,
    entity_id: str,
    attachment_id: str,
    content_type: str,
    size_bytes: int,
    payload_hash: str,
) -> SyncBlobObject:
    """Stage one native original in bounded M2 chunks, safely resuming its upload."""
    scope = {"user_id": user_id, "dataset_id": dataset_id}
    binding = {
        "domain": domain,
        "entity_id": entity_id,
        "attachment_id": attachment_id,
        "content_type": content_type,
        "size_bytes": size_bytes,
        "payload_hash": payload_hash,
    }
    chunk_size = min(service.settings.max_chunk_bytes, 1024 * 1024)
    count = max(1, (size_bytes + chunk_size - 1) // chunk_size)
    key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    # One idempotency key shares both the missing-chunk snapshot and staging
    # directory. A peer must observe completion before it attempts either step.
    # Bound the number of persistent lock files, even across many revisions.
    stripe = hashlib.sha256(json.dumps([user_id, dataset_id, key]).encode()).hexdigest()[:3]
    lock = service._require_blob_transfer().resolve_storage_key(f"_locks/product/{stripe}.lock")
    with FileLock(lock):
        session = service.create_blob_upload_session(
            user_id=user_id,
            dataset_id=dataset_id,
            domain=domain,
            entity_id=entity_id,
            attachment_id=attachment_id,
            content_type=content_type,
            size_bytes=size_bytes,
            payload_hash=payload_hash,
            device_id=None,
            chunk_size=chunk_size,
            chunk_count=count,
            idempotency_key="product-" + key,
        )
        source.seek(0)
        digest = hashlib.sha256()
        missing = set(session.missing_chunks)
        for index in range(count):
            offset = index * chunk_size
            expected = min(chunk_size, size_bytes - offset)
            chunk = source.read(expected)
            if len(chunk) != expected:
                raise SyncStoreError("Native product file size changed")
            digest.update(chunk)
            if index in missing:
                service.upload_blob_chunk(
                    **scope,
                    upload_id=session.upload_id,
                    chunk_index=index,
                    offset_bytes=offset,
                    chunk_payload=chunk,
                    chunk_hash="sha256:" + hashlib.sha256(chunk).hexdigest(),
                )
        if source.read(1) or "sha256:" + digest.hexdigest() != payload_hash:
            raise SyncStoreError("Native product file digest changed")
        return service.complete_blob_upload(**scope, upload_id=session.upload_id)
