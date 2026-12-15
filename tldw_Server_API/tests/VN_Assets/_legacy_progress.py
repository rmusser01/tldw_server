"""Native V0 reservation and publication used by progress and provenance tests."""

from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository


def publish_legacy_item(
    repo: VNAssetPacksRepository,
    batch_id: int,
    slot_id: int,
    variant_index: int,
    *,
    file_id: int = 18,
) -> dict:
    pack_id = repo.get_batch(batch_id)["pack_id"]
    key = (batch_id, slot_id, variant_index)
    item = repo.reserve_legacy_variant_item(
        *key,
        item_fields={
            "pack_id": pack_id,
            "source_context_snapshot": {
                "batch_id": batch_id,
                "slot_id": slot_id,
                "pack_id": pack_id,
                "variant_index": variant_index,
            },
        },
    )
    return repo.record_batch_variant_success(
        *key,
        item["id"],
        storage={
            "generated_file_id": file_id,
            "storage_ref": f"fixture-{file_id}.png",
            "mime_type": "image/png",
            "width": 32,
            "height": 32,
            "bytes": 1,
        },
    )
