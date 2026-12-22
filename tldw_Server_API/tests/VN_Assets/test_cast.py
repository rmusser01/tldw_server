"""Exercise cast membership through persistence, generation and playback."""

import json
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.VN_Assets.recipe import build_authored_recipe
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService
from tldw_Server_API.app.core.VN_Assets.vn_asset_schemas import (
    VNAssetPackCreate,
    VNAssetPromptPreviewRequest,
    VNAssetSlotUpdate,
)
from tldw_Server_API.app.core.VN_Play.assets import resolve_visual_directive
from tldw_Server_API.app.core.VN_Play.constants import EVENT_SESSION_RESTORED, EVENT_VISUAL_DIRECTIVE_APPLIED
from tldw_Server_API.app.core.VN_Play.state import derive_scene_state


@pytest.fixture
def cast_service(tmp_path: Path):
    """Use real, owner-local character records."""
    db = CharactersRAGDB(str(tmp_path / "cast.db"), client_id="vn-cast")
    try:
        ids = [db.add_character_card({"name": name, "description": name}) for name in ("Mira", "Jules")]
        yield VNAssetPackService(db, owner_user_id=1), ids
    finally:
        db.close_connection()


def test_cast_generation_and_manifest(cast_service):
    """A preferred guest must never win the lead's expression."""
    service, (lead, guest) = cast_service
    pack = service.create_pack(
        VNAssetPackCreate(
            title="Pair",
            primary_character_id=lead,
            cast={"lead": lead, "guest": guest},
            apply_starter_matrix=True,
        )
    )
    slots = service.repo.list_slots(pack.id)
    assert len([s for s in slots if s["asset_type"] == "background"]) == 2
    happy = [s for s in slots if json.loads(s["labels_json"]).get("emotion") == "happy"]
    assert len(happy) == 2
    recipe = build_authored_recipe(
        service.repo, service.repo.get_pack(pack.id), happy, owner_user_id=1, variant_count=1
    )
    for entry in recipe["slots"]:
        member = entry["member_key"]
        name = "Mira" if member == "lead" else "Jules"
        assert entry["character_id"] == pack.cast[member]
        assert name in entry["prompt_snapshot"]["prompt"]
        assert name in service.preview_prompt(pack.id, VNAssetPromptPreviewRequest(slot_id=entry["slot_id"])).prompt
        service.repo.create_item(
            pack_id=pack.id,
            slot_id=entry["slot_id"],
            variant_index=0,
            review_status="approved",
            generated_file_id=entry["slot_id"],
            source="uploaded",
        )
    manifest = service.build_manifest(pack.id).model_dump()
    assert manifest["schema_version"] == "vn_asset_manifest.v2"
    assert {x["member_key"] for x in manifest["missing_required"] if "member_key" in x} == {"lead", "guest"}
    assert any("member_key" not in row for row in manifest["missing_required"])
    directive = {"asset_type": "sprite", "labels": {"emotion": "happy"}}
    assert not resolve_visual_directive(manifest, directive, seed="test").applied
    for key, position in (("lead", "left"), ("guest", "right")):
        item = resolve_visual_directive(manifest, {**directive, "member_key": key}, seed="test").item
        assert item["stage_position"] == position
        assert item["member_key"] == key
        assert (
            resolve_visual_directive(manifest, {"asset_type": "sprite", "slot_key": item["slot_key"]}, seed="test").item
            == item
        )
    with pytest.raises(ValueError, match="cast"):
        service.update_slot(happy[0]["id"], VNAssetSlotUpdate(labels={}))


def test_cast_rejects_unavailable_actor_before_pack_write(cast_service):
    service, (lead, guest) = cast_service
    with pytest.raises(ValueError, match="character_not_found"):
        service.create_pack(
            VNAssetPackCreate(title="Pair", primary_character_id=lead, cast={"lead": lead, "guest": guest + 100})
        )
    assert not service.list_packs()


def test_restore_and_swap_keep_other_actor():
    lead = {"member_key": "lead", "slot_key": "neutral", "item_id": 1, "asset_type": "sprite"}
    guest = {"member_key": "guest", "slot_key": "guest", "item_id": 2, "asset_type": "sprite"}
    happy = {**lead, "slot_key": "happy", "item_id": 3}
    restored = {
        "event_type": EVENT_SESSION_RESTORED,
        "event_payload": {"scene_state_snapshot": {"active_sprite_items": [lead, guest]}},
    }
    swap = {
        "event_type": EVENT_VISUAL_DIRECTIVE_APPLIED,
        "event_payload": {
            "scripted": True,
            "directive": {"op": "show_sprite", "slot_key": "happy"},
            "item": happy,
        },
    }
    assert derive_scene_state([restored, swap]).active_sprite_items == [happy, guest]


def test_cast_coverage_cannot_be_bypassed(cast_service):
    """A pack must account for both neutral sprites, even before applying a matrix."""
    service, (lead, guest) = cast_service
    pack = service.create_pack(
        VNAssetPackCreate(title="Cast", primary_character_id=lead, cast={"lead": lead, "guest": guest})
    )
    assert "missing_cast_slot:guest:sprite.guest.neutral" in service.get_readiness(pack.id).errors
    slots = service.apply_matrix(pack.id, "starter", {})
    neutral = next(s for s in slots if s.slot_key == "sprite.guest.neutral")
    with pytest.raises(ValueError, match="cast"):
        service.update_slot(neutral.id, VNAssetSlotUpdate(required_for_runtime=False))
    with pytest.raises(ValueError, match="cast"):
        service.delete_slot(pack.id, neutral.id)


def test_single_pack_stays_v1(cast_service):
    service, (lead, _) = cast_service
    pack = service.create_pack(VNAssetPackCreate(title="Solo", primary_character_id=lead))
    manifest = service.build_manifest(pack.id).model_dump()
    assert manifest["schema_version"] == "vn_asset_manifest.v1"
    assert "member_keys" not in manifest and "missing_required" not in manifest
    assert "cast" not in pack.model_dump()


def test_cast_invalid_binding(cast_service):
    service, (lead, guest) = cast_service
    for cast in ({"lead": lead, "guest": lead}, {"lead": guest, "guest": lead}):
        with pytest.raises(ValueError, match="invalid_pack_cast"):
            service.create_pack(VNAssetPackCreate(title="Bad", primary_character_id=lead, cast=cast))


def test_cast_custom_slots_are_unique_and_required_slots_protected(cast_service):
    """Custom and generated sprites share a single identity space."""
    from tldw_Server_API.app.core.VN_Assets.vn_asset_schemas import VNAssetSlotCreate

    service, (lead, guest) = cast_service
    pack = service.create_pack(
        VNAssetPackCreate(title="Cast", primary_character_id=lead, cast={"lead": lead, "guest": guest})
    )
    request = VNAssetSlotCreate(
        asset_type="sprite", slot_key="custom", labels={"member_key": "guest", "emotion": "happy", "pose": "standing"}
    )
    with pytest.raises(ValueError, match="invalid_cast_neutral_slot"):
        service.create_slot(pack.id, request.model_copy(update={"labels": {**request.labels, "emotion": "neutral"}}))
    slot = service.create_slot(pack.id, request)
    with pytest.raises(ValueError, match="duplicate_cast_sprite"):
        service.create_slot(pack.id, request.model_copy(update={"slot_key": "other"}))
    with pytest.raises(ValueError, match="duplicate_cast_sprite"):
        service.apply_matrix(pack.id, "starter", {})
    assert len(service.list_slots(pack.id)) == 1
    with pytest.raises(ValueError, match="required_cast_slot"):
        service.delete_slot(pack.id, slot.id)
    with pytest.raises(ValueError, match="required_cast_slot"):
        service.update_slot(slot.id, VNAssetSlotUpdate(required_for_runtime=False))


def test_cast_shared_slots_cannot_be_scoped_to_an_actor(cast_service):
    """Shared assets must remain exportable after creation and editing."""
    from tldw_Server_API.app.core.VN_Assets.vn_asset_schemas import VNAssetSlotCreate

    service, (lead, guest) = cast_service
    pack = service.create_pack(
        VNAssetPackCreate(title="Cast", primary_character_id=lead, cast={"lead": lead, "guest": guest})
    )
    scoped = VNAssetSlotCreate(asset_type="background", slot_key="park", labels={"member_key": "lead"})
    with pytest.raises(ValueError, match="invalid_cast_member"):
        service.create_slot(pack.id, scoped)
    slot = service.create_slot(pack.id, scoped.model_copy(update={"labels": {}}))
    with pytest.raises(ValueError, match="invalid_cast_member"):
        service.update_slot(slot.id, VNAssetSlotUpdate(labels=scoped.labels))
    solo = service.create_pack(VNAssetPackCreate(title="Solo", primary_character_id=lead))
    assert service.create_slot(solo.id, scoped).labels == scoped.labels


@pytest.mark.parametrize("key", ["sprite.lead.neutral", "sprite.guest.neutral"])
def test_shared_slot_cannot_take_a_reserved_neutral_key(cast_service, key):
    """Creation reserves these keys. A rename must too, or the pack can no longer be exported."""
    from tldw_Server_API.app.core.VN_Assets.vn_asset_schemas import VNAssetSlotCreate

    service, (lead, guest) = cast_service
    pack = service.create_pack(
        VNAssetPackCreate(title="Cast", primary_character_id=lead, cast={"lead": lead, "guest": guest})
    )
    slot = service.create_slot(pack.id, VNAssetSlotCreate(asset_type="background", slot_key="room", labels={}))
    with pytest.raises(ValueError, match="invalid_cast_neutral_slot"):
        service.update_slot(slot.id, VNAssetSlotUpdate(slot_key=key))
    assert service.update_slot(slot.id, VNAssetSlotUpdate(slot_key="hall")).slot_key == "hall"
