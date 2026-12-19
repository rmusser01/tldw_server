"""Transfer and verify all original attachments on a personal saved message."""

from __future__ import annotations

import hashlib
import io

from tldw_Server_API.app.core.Sync_Contracts.chat_files import descriptors, validate_descriptors
from tldw_Server_API.app.core.Sync_Contracts.manual_products import CHAT_FILES, selected_for_device

from .errors import SyncStoreError
from .product_blobs import publish_product_blob, require_product_blob


def available(service, dataset) -> bool:
    from .chat_first_link import available as chat_available

    if not (
        chat_available(service, dataset)
        and service.settings.supports_attachments
        and service.blob_store is not None
        and service.adapters.supports_version("chat.message", 2)
    ):
        return False
    try:
        service._pull_token_secret()
    except SyncStoreError:
        return False
    return True


def selected(device, dataset) -> bool:
    return (
        device is not None and selected_for_device(dataset.metadata, device.device_id, (CHAT_FILES,))
        and 2 in device.capabilities.get("supported_adapter_versions", {}).get("chat.message", ())
    )


def _binding(dataset_id, user_id, message_id, descriptor):
    return {
        "user_id": user_id,
        "dataset_id": dataset_id,
        "domain": "chat.message",
        "entity_id": message_id,
        "attachment_id": descriptor["attachment_id"],
        "content_type": descriptor["mime_type"],
        "size_bytes": descriptor["size_bytes"],
        "payload_hash": "sha256:" + descriptor["sha256"],
    }


def validate_image(file: dict) -> None:
    if file["mime_type"].startswith("image/"):
        # Use the same decoder and image limits that normal saved history uses to render it.
        from tldw_Server_API.app.core.Chat.saved_images import InvalidSavedImage, validate_saved_image
        from tldw_Server_API.app.core.config import settings

        try:
            validate_saved_image(
                file["data"], file["mime_type"], max_bytes=int(settings.get("MAX_MESSAGE_IMAGE_BYTES", 5 * 1024 * 1024))
            )
        except InvalidSavedImage as exc:
            raise ValueError("Invalid saved Chat image") from exc


def publish_files(service, dataset_id, owner_id, message_id, files):
    manifest = descriptors(dataset_id, message_id, files)
    for entry, file in zip(manifest, files, strict=True):
        validate_image(file)
        publish_product_blob(service, io.BytesIO(file["data"]), **_binding(dataset_id, owner_id, message_id, entry))
    return manifest


def bound_files(service, store, dataset, message_id, payload, *, read):
    entries = validate_descriptors(dataset.dataset_id, message_id, payload.get("attachments"))
    parent_id = payload.get("conversation_id")
    parent = store.get_object_state(dataset.dataset_id, "chat.conversation", parent_id)
    if parent is None or parent.deleted:
        raise SyncStoreError("Chat attachment parent is unavailable")
    db = service.materializers["chat.message"].note_db
    if not db.execute_query(
        "SELECT id FROM conversations WHERE id=? AND client_id=? AND scope_type='global' AND deleted=FALSE",
        (parent_id, dataset.owner_user_id),
    ).fetchone():
        raise SyncStoreError("Chat attachment parent is unavailable")
    result = []
    for entry in entries:
        blob = require_product_blob(
            service, store=store, **_binding(dataset.dataset_id, dataset.owner_user_id, message_id, entry)
        )
        if read:
            data = b"".join(
                service.blob_store.iter_blob(
                    blob.storage_key, size=entry["size_bytes"], chunk_size=service.settings.max_chunk_bytes
                )
            )
            if len(data) != entry["size_bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise SyncStoreError("Chat original failed integrity verification")
            file = {"display_name": entry["display_name"], "mime_type": entry["mime_type"], "data": data}
            validate_image(file)
            result.append(file)
    return result
