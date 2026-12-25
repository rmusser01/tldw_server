"""Exercise cleanup of checkpointed VN imports and their real storage effects."""

import json

import pytest

from tldw_Server_API.app.core.Storage.generated_file_helpers import save_and_register_vn_asset_image
from tldw_Server_API.app.core.VN_Assets.portability.importer import VNPackImporter
from tldw_Server_API.tests.Storage.test_generated_file_helpers import (
    real_sqlite_storage_service as real_sqlite_storage_service,
)
from tldw_Server_API.tests.VN_Assets import test_portability_import as fixtures
from tldw_Server_API.tests.VN_Assets.test_portability_import import (
    chacha_db as chacha_db,
)
from tldw_Server_API.tests.VN_Assets.test_portability_import import (
    repo as repo,
)
from tldw_Server_API.tests.VN_Assets.test_portability_import import (
    target_character_id as target_character_id,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def _request(repo, tmp_path, action):
    items = fixtures._item_payload()["items"][:1]
    files = {item["asset_path"]: fixtures.PNG_BYTES for item in items}
    if action == "import_included_character":
        files["metadata/character.json"] = fixtures.canonical_json_bytes({"character": {"name": "Imported Mira"}})
    path = fixtures._write_import_archive_from_payloads(
        tmp_path / "compensate.tldw-vnpack",
        pack=fixtures._pack_payload(),
        slots=fixtures._slot_payload(),
        items={"items": items},
        asset_payloads=files,
    )
    preview = await fixtures._create_completed_preview(repo, path)
    return {
        "preview_id": preview["id"],
        "job_id": "compensate",
        "trust_mode": fixtures.TRUST_MODE_TRUSTED_RESTORE,
        "target_mode": "create_new",
        "character_action": action,
    }


def _journal(repo):
    return repo.get_import_journal(1, owner_user_id=fixtures.USER_ID)


@pytest.mark.parametrize("action", ["create_placeholder_character", "import_included_character"])
@pytest.mark.parametrize("failure", ["pack", "asset"])
async def test_new_character_failure_allows_retry(repo, tmp_path, monkeypatch, action, failure):
    request = await _request(repo, tmp_path, action)
    saver = fixtures.FakeGeneratedFileSaver(fail_on_call=1 if failure == "asset" else None)
    importer = VNPackImporter(repo=repo, owner_user_id=fixtures.USER_ID, save_vn_asset_image=saver)
    character_ids = []
    create = repo.create_pack

    def insert(**kwargs):
        character_ids.append(kwargs["primary_character_id"])
        if failure == "pack":
            raise RuntimeError("save_failed")
        return create(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(repo, "create_pack", insert)
        with pytest.raises(RuntimeError, match="save_failed"):
            await importer.import_pack(**request)
    assert len(character_ids) == 1
    assert repo.get_character(character_ids[0]) is None
    assert not repo.list_packs(owner_user_id=fixtures.USER_ID)
    cleanup = json.loads(_journal(repo)["cleanup_status_json"])
    if failure == "asset":
        assert cleanup["soft_deleted_character_id"] == character_ids[0]
    result = await importer.import_pack(**request, journal_id=1)
    pack = repo.get_pack(result["pack_id"])
    assert repo.get_character(pack["primary_character_id"]) is not None


@pytest.mark.parametrize("adopt", ["pack", "edit"])
async def test_new_character_adopted_during_import_is_retained(repo, tmp_path, adopt):
    request = await _request(repo, tmp_path, "import_included_character")
    adopted = {}

    async def save(**kwargs):
        character = repo.get_pack(kwargs["pack_id"])["primary_character_id"]
        if adopt == "pack":
            repo.create_pack(owner_user_id=fixtures.USER_ID, primary_character_id=character, title="Keep")
        else:
            repo.db.update_character_card(character, {"name": "Edited"}, 1)
        adopted.update(repo.get_character(character))
        raise RuntimeError("save_failed")

    importer = VNPackImporter(repo=repo, owner_user_id=fixtures.USER_ID, save_vn_asset_image=save)
    with pytest.raises(RuntimeError, match="save_failed"):
        await importer.import_pack(**request)
    cleanup = json.loads(_journal(repo)["cleanup_status_json"])
    assert cleanup["retained_character_id"] == adopted["id"]
    assert repo.get_character(adopted["id"]) == adopted


def _stop(stage, _details):
    if stage == "creating_items":
        raise RuntimeError("stop_after_attachment")


async def test_refused_file_cleanup_is_retryable(repo, target_character_id, tmp_path):
    archive = fixtures._write_import_archive(tmp_path / "partial.tldw-vnpack", two_present=True)
    preview = await fixtures._create_completed_preview(repo, archive)
    request = {
        "preview_id": preview["id"],
        "job_id": "partial",
        "trust_mode": fixtures.TRUST_MODE_TRUSTED_RESTORE,
        "target_mode": "create_new",
        "character_action": "link_existing_character",
    }
    original = repo.get_character(target_character_id)
    removed = []

    def unregister(file_id, *, hard_delete):
        assert hard_delete
        removed.append(file_id)
        return len(removed) != 2

    def stop_after_second(stage, details):
        if details.get("created_items") == 2:
            _stop(stage, details)

    importer = VNPackImporter(
        repo=repo,
        owner_user_id=fixtures.USER_ID,
        save_vn_asset_image=fixtures.FakeGeneratedFileSaver(),
        unregister_generated_file=unregister,
    )
    with pytest.raises(RuntimeError, match="stop_after_attachment"):
        await importer.import_pack(**request, target_character_id=target_character_id, progress=stop_after_second)
    assert json.loads(_journal(repo)["cleanup_status_json"])["status"] == "discarding"
    await importer.import_pack(**request, target_character_id=target_character_id, journal_id=1)
    assert removed == [9001, 9002, 9002]
    assert repo.get_character(target_character_id) == original


async def test_existing_pack_rollback_restores_storage_and_links(
    repo,
    target_character_id,
    tmp_path,
    monkeypatch,
    real_sqlite_storage_service,
):
    storage, owner, outputs = real_sqlite_storage_service
    monkeypatch.setattr(fixtures, "USER_ID", owner)
    pack = repo.create_pack(owner_user_id=owner, primary_character_id=target_character_id, title="Imported Backup")
    pack_id = pack["id"]
    slot = repo.create_slot(pack_id=pack_id, asset_type="sprite", slot_key="sprite.primary.old")
    original = repo.create_item(
        pack_id=pack_id,
        slot_id=slot["id"],
        variant_index=0,
        preferred=True,
        review_status="approved",
    )
    kept = await save_and_register_vn_asset_image(
        user_id=owner,
        image_bytes=fixtures.PNG_BYTES,
        image_format="png",
        pack_id=pack_id,
        item_id=original["id"],
        asset_type="sprite",
    )
    repo.update_item_storage(
        original["id"],
        generated_file_id=kept["id"],
        storage_ref=kept["storage_path"],
        mime_type="image/png",
        width=128,
        height=256,
        bytes=len(fixtures.PNG_BYTES),
    )
    repo.create_item(pack_id=pack_id, slot_id=slot["id"], variant_index=1, parent_item_id=original["id"])
    request = await _request(repo, tmp_path, "link_existing_character")
    request.update(
        target_pack_id=pack_id,
        target_mode="update_existing",
        target_character_id=target_character_id,
        conflict_decisions={"confirm_all_risky_diffs": True},
    )
    files = await storage.get_generated_files_repo()

    async def snapshot():
        return (
            repo.get_pack(pack_id),
            repo.get_character(target_character_id),
            repo.list_slots(pack_id, include_import_staging=True),
            repo.list_items(pack_id, include_import_staging=True),
            {p for p in outputs.rglob("*") if p.is_file()},
            await files.get_user_storage_usage(owner),
            (await storage._get_user_storage_info(owner))["storage_used_mb"],
        )

    before = await snapshot()
    saved = []

    async def save(**kwargs):
        record = await save_and_register_vn_asset_image(**kwargs)
        saved.append(record["id"])
        assert (outputs / record["storage_path"]).is_file()
        assert (await storage._get_user_storage_info(owner))["storage_used_mb"] > before[-1]
        return record

    importer = VNPackImporter(repo=repo, owner_user_id=owner, save_vn_asset_image=save, import_storage=storage)
    with pytest.raises(RuntimeError, match="stop_after_attachment"):
        await importer.import_pack(**request, progress=_stop)
    assert saved and await snapshot() == before
    cleanup = json.loads(_journal(repo)["cleanup_status_json"])
    assert cleanup["status"] == "completed" and cleanup["unregistered_generated_file_ids"] == saved
    assert cleanup["deleted_slot_ids"] and cleanup["deleted_item_ids"]
