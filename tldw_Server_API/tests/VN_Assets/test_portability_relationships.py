"""Native cross-install coverage for relationships in the v1 VN asset archive."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.VN_Assets.portability.exporter import VNPackExporter
from tldw_Server_API.app.core.VN_Assets.portability.fingerprints import sha256_bytes, sha256_file
from tldw_Server_API.app.core.VN_Assets.portability.importer import VNPackImporter
from tldw_Server_API.app.core.VN_Assets.portability.models import VNPackExportOptions
from tldw_Server_API.app.core.VN_Assets.portability.preview import VNPackImportPreviewer
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService
from tldw_Server_API.app.core.VN_Assets.vn_asset_schemas import VNAssetSlotUpdate
from tldw_Server_API.tests.VN_Assets.test_portability_export import FakeGeneratedFilesRepo
from tldw_Server_API.tests.VN_Assets.test_portability_import import (
    USER_ID,
    _create_completed_preview,
    _item_payload,
    _pack_payload,
    _slot_payload,
    _write_import_archive_from_payloads,
)


@contextmanager
def _installation(path: Path) -> Iterator[tuple[VNAssetPacksRepository, int]]:
    db = CharactersRAGDB(str(path), client_id=path.stem)
    try:
        repo = VNAssetPacksRepository.initialized(db)
        character = db.add_character_card({"name": "Archivist", "description": "Observatory guide"})
        yield repo, character
    finally:
        db.close_connection()


def _pack(repo: VNAssetPacksRepository, character: int, title: str) -> int:
    return repo.create_pack(owner_user_id=USER_ID, primary_character_id=character, title=title)["id"]


def _slot(repo: VNAssetPacksRepository, pack: int, kind: str, **fields: Any) -> int:
    return repo.create_slot(pack_id=pack, asset_type=kind, slot_key=f"{kind}.observatory", **fields)["id"]


def _manifest(repo: VNAssetPacksRepository, pack_id: int) -> dict:
    return VNAssetPackService(repo.db, owner_user_id=USER_ID).build_manifest(pack_id).model_dump()["assets"]


def _file_record(path: Path, item_id: int) -> dict:
    return {
        "id": 700 + item_id,
        "user_id": USER_ID,
        "filename": path.name,
        "original_filename": path.name,
        "storage_path": str(path),
        "file_size_bytes": path.stat().st_size,
        "mime_type": "image/png",
        "source_feature": "vn_assets",
        "source_ref": f"vn_asset_item:{item_id}",
    }


async def _scene_archive(root: Path, reverse: bool) -> Path:
    with _installation(root / "source.db") as (repo, character):
        pack = _pack(repo, character, "Observatory")
        service = VNAssetPackService(repo.db, owner_user_id=USER_ID)
        kinds = ["sprite", "background", "depth_companion"]
        slots = {kind: _slot(repo, pack, kind) for kind in (reversed(kinds) if reverse else kinds)}
        for parent, child in zip(kinds, kinds[1:]):
            service.update_slot_for_pack(pack, slots[child], VNAssetSlotUpdate(depends_on_slot_id=slots[parent]))
        records = {}
        background = None
        for kind, color in [("background", 33), ("depth_companion", 220)]:
            path = root / f"{kind}.png"
            Image.new("L", (2, 2), color=color).save(path)
            item = repo.create_item(
                pack_id=pack,
                slot_id=slots[kind],
                variant_index=int(kind == "background"),
                review_status="approved",
                preferred=True,
                mime_type="image/png",
                width=2,
                height=2,
                parent_item_id=background,
                depth_kind="prompted" if background else None,
            )
            record = _file_record(path, item["id"])
            records[record["id"]] = record
            repo.update_item_storage(
                item["id"],
                generated_file_id=record["id"],
                storage_ref=str(path),
                mime_type="image/png",
                width=2,
                height=2,
                bytes=path.stat().st_size,
            )
            if kind == "background":
                background = item["id"]
        assert _manifest(repo, pack)["backgrounds"][0]["depth_companion_status"] == "available"
        exporter = VNPackExporter(
            repo=repo,
            owner_user_id=USER_ID,
            generated_files_repo=FakeGeneratedFilesRepo(records),
            read_generated_file_bytes=lambda row: Path(row["storage_path"]).read_bytes(),
            staging_root=root,
        )
        result = await exporter.export_pack(pack_id=pack, options=VNPackExportOptions())
        return result.archive_path


def _matched_item(repo: VNAssetPacksRepository, pack: int, slot: int, path: Path, parent: int | None = None) -> int:
    return repo.create_item(
        pack_id=pack,
        slot_id=slot,
        variant_index=int(path.stem == "background"),
        generated_file_id=854,
        storage_ref=str(path),
        mime_type="image/png",
        review_status="approved",
        source_context_snapshot={"asset_sha256": sha256_bytes(path.read_bytes())},
        parent_item_id=parent,
    )["id"]


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
@pytest.mark.parametrize("mode", ["create_new", "update_existing"])
@pytest.mark.asyncio
async def test_exported_scene_restores_file_bytes_slot_chain_and_player_depth(
    tmp_path: Path,
    reverse: bool,
    mode: str,
) -> None:
    archive = await _scene_archive(tmp_path, reverse)
    with _installation(tmp_path / "destination.db") as (repo, character):
        other = _pack(repo, character, "Other installation")
        filler = _slot(repo, other, "background")
        repo.create_item(pack_id=other, slot_id=filler)
        target = matched_bg = None
        if mode == "update_existing":
            target = _pack(repo, character, "Observatory")
            ancestor = _slot(repo, target, "sprite")
            bg_slot = _slot(repo, target, "background", depends_on_slot_id=ancestor)
            matched_bg = _matched_item(repo, target, bg_slot, tmp_path / "background.png")
        preview = await _create_completed_preview(repo, archive)

        def save(**kwargs: Any) -> dict:
            path = tmp_path / f"installed-{kwargs['asset_type']}.png"
            path.write_bytes(kwargs["image_bytes"])
            return _file_record(path, kwargs["item_id"])

        result = await VNPackImporter(repo=repo, owner_user_id=USER_ID, save_vn_asset_image=save).import_pack(
            preview_id=preview["id"],
            job_id="restore-scene",
            trust_mode="trusted_restore",
            target_mode=mode,
            character_action="link_existing_character",
            target_character_id=character,
            target_pack_id=target,
        )
        pack = result["pack_id"]
        slots = {row["asset_type"]: row for row in repo.list_slots(pack)}
        assert slots["background"]["depends_on_slot_id"] == slots["sprite"]["id"]
        assert slots["depth_companion"]["depends_on_slot_id"] == slots["background"]["id"]
        assets = _manifest(repo, pack)
        (bg,) = assets["backgrounds"]
        (depth,) = assets["depth_companions"]
        assert bg["depth_companion_status"] == "available"
        assert (bg["depth_companion_item_id"], depth["parent_item_id"]) == (depth["item_id"], bg["item_id"])
        assert bg["item_id"] != 1
        if matched_bg is not None:
            assert bg["item_id"] == matched_bg
        for kind, item_id in [("background", bg["item_id"]), ("depth_companion", depth["item_id"])]:
            assert Path(repo.get_item(item_id)["storage_ref"]).read_bytes() == (tmp_path / f"{kind}.png").read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("issue", "code"),
    [
        ("missing_slot", "dependent_slot_not_found"),
        ("cycle", "slot_dependency_cycle"),
        ("duplicate_slot", "duplicate_source_slot_id"),
        ("duplicate_item", "duplicate_source_item_id"),
        ("missing_item", "parent_item_not_found"),
        ("invalid_parent_kind", "invalid_item_parent"),
        ("cross_pack", "invalid_item_parent"),
    ],
)
async def test_invalid_archive_fails_preview_and_stored_preview_commit_before_writes(
    tmp_path: Path,
    issue: str,
    code: str,
) -> None:
    slots = _slot_payload()
    items = _item_payload()
    slot = slots["slots"][0]
    first, second = items["items"]
    if issue == "missing_slot":
        slot["depends_on_slot_id"] = 900
    elif issue == "cycle":
        slots["slots"].append(dict(slot, source_slot_id=901, slot_key="other", depends_on_slot_id=300))
        slot["depends_on_slot_id"] = 901
    elif issue == "duplicate_slot":
        slots["slots"].append(dict(slot, slot_key="other"))
    elif issue == "duplicate_item":
        second["source_item_id"] = first["source_item_id"]
    elif issue == "missing_item":
        second["parent_item_id"] = 999
    elif issue == "cross_pack":
        slot.update(asset_type="background", slot_key="background.sky")
        slots["slots"].append(dict(slot, source_slot_id=301, asset_type="depth_companion", slot_key="depth.sky"))
        first.update(asset_type="background", slot_key="background.sky", source_pack_id=100)
        second.update(
            asset_type="depth_companion",
            slot_key="depth.sky",
            source_slot_id=301,
            source_pack_id=101,
            parent_item_id=first["source_item_id"],
        )
    else:
        second["parent_item_id"] = first["source_item_id"]
    binary = b"stored image"
    first["asset_sha256"] = sha256_bytes(binary)
    path = _write_import_archive_from_payloads(
        tmp_path / "bad.tldw-vnpack",
        pack=_pack_payload(),
        slots=slots,
        items=items,
        asset_payloads={first["asset_path"]: binary},
    )
    with _installation(tmp_path / "destination.db") as (repo, character):
        # An older server may already have marked this archive ready to import.
        with zipfile.ZipFile(path) as archive:
            fingerprint = json.loads(archive.read("manifest.json"))["canonical_payload_fingerprint"]
        prior = repo.create_import_preview(
            owner_user_id=USER_ID,
            job_id="old",
            status="completed",
            archive_path=str(path),
            archive_sha256=sha256_file(path),
            canonical_payload_fingerprint=fingerprint,
        )
        with pytest.raises(ValueError, match=code):
            await VNPackImportPreviewer(repo=repo).create_preview(archive_path=path, owner_user_id=USER_ID)
        with pytest.raises(ValueError, match=code):
            await VNPackImporter(repo=repo, owner_user_id=USER_ID, save_vn_asset_image=pytest.fail).import_pack(
                preview_id=prior["id"],
                job_id="rechecked",
                trust_mode="trusted_restore",
                target_mode="create_new",
                character_action="link_existing_character",
                target_character_id=character,
            )
        assert repo.list_packs(owner_user_id=USER_ID) == []
        assert repo.db.execute_query("SELECT COUNT(*) FROM vn_pack_import_journal").fetchone()[0] == 0


@pytest.mark.parametrize(
    ("trust_mode", "existing", "expect"),
    [
        ("trusted_restore", "unlinked", "available"),
        ("untrusted_import", "unlinked", "unavailable"),
        ("trusted_restore", "linked", "available"),
        ("trusted_restore", "different", "blocked"),
    ],
)
@pytest.mark.asyncio
async def test_matched_depth_repair_preserves_local_review_and_existing_links(
    tmp_path: Path,
    trust_mode: str,
    existing: str,
    expect: str,
) -> None:
    source = await _scene_archive(tmp_path, False)
    # V1 permits either array order, including a child listed before its parent.
    with zipfile.ZipFile(source) as zf:
        pack = json.loads(zf.read("metadata/pack.json"))
        slots = json.loads(zf.read("metadata/slots.json"))
        items = json.loads(zf.read("metadata/items.json"))
        items["items"].reverse()
        assert items["items"][0]["parent_item_id"] == items["items"][1]["source_item_id"]
        archive = _write_import_archive_from_payloads(
            tmp_path / "child-first.tldw-vnpack",
            pack=pack,
            slots=slots,
            items=items,
            asset_payloads={row["asset_path"]: zf.read(row["asset_path"]) for row in items["items"]},
        )
    with _installation(tmp_path / "destination.db") as (repo, character):
        target = _pack(repo, character, "Observatory")
        # The sprite slot is new. A conflict must block before even this row is created.
        bg_slot = _slot(repo, target, "background")
        depth_slot = _slot(repo, target, "depth_companion", depends_on_slot_id=bg_slot)
        filler = repo.create_item(pack_id=target, slot_id=bg_slot, variant_index=8)["id"]
        background = _matched_item(repo, target, bg_slot, tmp_path / "background.png")
        parent = {"linked": background, "different": filler, "unlinked": None}[existing]
        depth = _matched_item(repo, target, depth_slot, tmp_path / "depth_companion.png", parent)
        preview = await _create_completed_preview(repo, archive)
        old_slots = repo.list_slots(target)
        before = repo.get_item(depth)
        importer = VNPackImporter(repo=repo, owner_user_id=USER_ID, save_vn_asset_image=pytest.fail)
        options = {
            "preview_id": preview["id"],
            "job_id": "merge-scene",
            "trust_mode": trust_mode,
            "target_mode": "update_existing",
            "character_action": "link_existing_character",
            "target_character_id": character,
            "target_pack_id": target,
        }
        if expect == "blocked":
            (candidate,) = json.loads(preview["proposed_plan_json"])["update_existing"]["candidate_packs"]
            assert candidate["blocked"]
            with pytest.raises(ValueError, match="update_blocked"):
                await importer.import_pack(**options)
            assert repo.list_slots(target) == old_slots
            assert repo.get_item(depth) == before
            return
        result = await importer.import_pack(**options)
        assert result["created_records"]["item_ids"] == []
        after = repo.get_item(depth)
        assert after["generated_file_id"] == before["generated_file_id"]
        assert after["review_status"] == before["review_status"]
        assert after["parent_item_id"] == (background if expect == "available" else None)
        assert _manifest(repo, target)["backgrounds"][0]["depth_companion_status"] == expect


@pytest.mark.asyncio
async def test_reverse_slot_update_visits_each_dependency_a_bounded_number_of_times(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.VN_Assets.portability import preview as preview_module

    count = 160
    slots = [
        dict(_slot_payload()["slots"][0], source_slot_id=n, slot_key=f"stage-{n}", depends_on_slot_id=n - 1 or None)
        for n in range(count, 0, -1)
    ]
    slots.extend(
        [dict(slots[-1], source_slot_id=201, slot_key="side-B"), dict(slots[-1], source_slot_id=202, slot_key="side-A")]
    )
    archive = _write_import_archive_from_payloads(
        tmp_path / "long-chain.tldw-vnpack",
        pack=_pack_payload(),
        slots={"slots": slots},
        items={"items": []},
    )
    visits = 0

    class CountedSlot(dict):
        def get(self, key: str, default: Any = None) -> Any:
            nonlocal visits
            if key == "depends_on_slot_id":
                visits += 1
            return super().get(key, default)

    section_list = preview_module._section_list

    def load_counted(value: Any, *, key: str, path: str) -> list:
        rows = section_list(value, key=key, path=path)
        return [CountedSlot(slot) for slot in rows] if key == "slots" else rows

    with _installation(tmp_path / "destination.db") as (repo, character):
        target = _pack(repo, character, "Imported Backup")
        preview = await _create_completed_preview(repo, archive)
        # Commit now takes its slot records directly from the fresh validation pass.
        monkeypatch.setattr(preview_module, "_section_list", load_counted)
        await VNPackImporter(repo=repo, owner_user_id=USER_ID, save_vn_asset_image=pytest.fail).import_pack(
            preview_id=preview["id"],
            job_id="deep-chain",
            trust_mode="trusted_restore",
            target_mode="update_existing",
            character_action="link_existing_character",
            target_character_id=character,
            target_pack_id=target,
        )
        restored = repo.list_slots(target)
        assert len(restored) == count + 2
        assert [row["slot_key"] for row in restored if row["depends_on_slot_id"] is None] == [
            "stage-1",
            "side-B",
            "side-A",
        ]
        assert visits <= 6 * len(slots)


@pytest.mark.parametrize("invalid", ["wrong_owner", "foreign_background", "wrong_kind", "moved_parent"])
def test_attachment_is_atomic_and_scoped_to_owned_depth_and_background(tmp_path: Path, invalid: str) -> None:
    with _installation(tmp_path / "destination.db") as (repo, character):
        target = _pack(repo, character, "Observatory")
        bg_slot = _slot(repo, target, "background")
        depth_slot = _slot(repo, target, "depth_companion")
        parent = repo.create_item(pack_id=target, slot_id=bg_slot)["id"]
        first = repo.create_item(pack_id=target, slot_id=depth_slot)["id"]
        second = repo.create_item(pack_id=target, slot_id=depth_slot, variant_index=1)["id"]
        bad_parent, owner = parent, USER_ID
        if invalid == "wrong_owner":
            owner += 1
        elif invalid == "foreign_background":
            other = _pack(repo, character, "Separate pack")
            bad_parent = repo.create_item(pack_id=other, slot_id=_slot(repo, other, "background"))["id"]
        elif invalid == "wrong_kind":
            bad_parent = first
        else:
            bad_parent = repo.create_item(pack_id=target, slot_id=bg_slot, variant_index=1)["id"]
            repo.restore_item_parents(pack_id=target, owner_user_id=owner, parents=[(second, parent)])
        before = repo.list_items(target)
        with pytest.raises(ValueError, match="import_item_parent_conflict"):
            repo.restore_item_parents(
                pack_id=target, owner_user_id=owner, parents=[(first, parent), (second, bad_parent)]
            )
        assert repo.list_items(target) == before


@pytest.mark.asyncio
async def test_failed_journal_publication_rolls_back_trusted_matched_parent_repair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = await _scene_archive(tmp_path, False)
    with _installation(tmp_path / "destination.db") as (repo, character):
        target = _pack(repo, character, "Observatory")
        ancestor = _slot(repo, target, "sprite")
        background = _slot(repo, target, "background", depends_on_slot_id=ancestor)
        depth = _slot(repo, target, "depth_companion", depends_on_slot_id=background)
        _matched_item(repo, target, background, tmp_path / "background.png")
        local_depth = _matched_item(repo, target, depth, tmp_path / "depth_companion.png")
        preview = await _create_completed_preview(repo, archive)
        original = repo.update_import_journal

        def fail_completed(journal_id: int, fields: dict, **kwargs: Any) -> Any:
            if fields.get("status") == "completed":
                raise RuntimeError("receipt unavailable")
            return original(journal_id, fields, **kwargs)

        monkeypatch.setattr(repo, "update_import_journal", fail_completed)
        with pytest.raises(RuntimeError, match="receipt unavailable"):
            await VNPackImporter(repo=repo, owner_user_id=USER_ID, save_vn_asset_image=pytest.fail).import_pack(
                preview_id=preview["id"],
                job_id="failed-publication",
                trust_mode="trusted_restore",
                target_mode="update_existing",
                character_action="link_existing_character",
                target_character_id=character,
                target_pack_id=target,
            )
        assert repo.get_item(local_depth)["parent_item_id"] is None
        assert repo.db.execute_query("SELECT status FROM vn_pack_import_journal").fetchone()[0] == "failed"
