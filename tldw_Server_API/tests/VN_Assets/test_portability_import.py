from __future__ import annotations

import asyncio
import json
import zipfile
from collections.abc import Generator, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.VN_Assets.jobs import (
    VN_PACK_IMPORT_COMMIT_JOB_TYPE,
    build_pack_import_commit_payload,
    create_pack_import_commit_job,
    pack_import_commit_idempotency_key,
)
from tldw_Server_API.app.core.VN_Assets.portability.constants import (
    ASSET_BYTES_STATUS_MISSING,
    ASSET_BYTES_STATUS_PRESENT,
    CHECKSUMS_PATH,
    MANIFEST_PATH,
    TRUST_MODE_TRUSTED_RESTORE,
    TRUST_MODE_UNTRUSTED_IMPORT,
    VNPACK_SCHEMA_VERSION,
)
from tldw_Server_API.app.core.VN_Assets.portability.fingerprints import (
    canonical_json_bytes,
    canonical_payload_fingerprint,
    sha256_bytes,
)
from tldw_Server_API.app.core.VN_Assets.portability.importer import VNPackImporter
from tldw_Server_API.app.core.VN_Assets.portability.preview import VNPackImportPreviewer

USER_ID = 42
PNG_BYTES = b"\x89PNG\r\n\x1a\nimport-test-png"


class ImportWorkerStopped(BaseException):
    """Simulate a worker stop that bypasses ordinary exception cleanup."""


class FakeGeneratedFileSaver:
    def __init__(self, *, fail_on_call: int | None = None, interruption: str | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.records: list[dict[str, Any]] = []
        self.fail_on_call = fail_on_call
        self.interruption = interruption

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(dict(kwargs))
        interruption, self.interruption = self.interruption, None
        if interruption == "before_registration":
            raise ImportWorkerStopped
        source_ref = f"vn_asset_item:{kwargs['item_id']}"
        for record in self.records:
            if record["user_id"] == kwargs["user_id"] and record["source_ref"] == source_ref:
                return record
        call_number = len(self.calls)
        if self.fail_on_call == call_number:
            raise RuntimeError("save_failed")
        record = {
            "id": 9000 + call_number,
            "user_id": kwargs["user_id"],
            "storage_path": f"vn_assets/imported-{kwargs['item_id']}.png",
            "mime_type": "image/png",
            "source_feature": "vn_assets",
            "source_ref": source_ref,
            "file_size_bytes": len(kwargs["image_bytes"]),
        }
        self.records.append(record)
        if interruption == "after_registration":
            raise ImportWorkerStopped
        return record


class FakeJobs:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []

    def create_job(self, **kwargs: Any) -> dict[str, Any]:
        job = {"id": len(self.created) + 1, "status": "queued", **kwargs}
        self.created.append(job)
        return job


@pytest.fixture
def chacha_db(tmp_path: Path) -> Generator[CharactersRAGDB, None, None]:
    database = CharactersRAGDB(str(tmp_path / "ChaChaNotes.db"), client_id="vn-import-test")
    yield database
    database.close_connection()


@pytest.fixture
def repo(chacha_db: CharactersRAGDB) -> VNAssetPacksRepository:
    return VNAssetPacksRepository.initialized(chacha_db)


@pytest.fixture
def target_character_id(chacha_db: CharactersRAGDB) -> int:
    character_id = chacha_db.add_character_card(
        {
            "name": "Local Mira",
            "description": "Local character selected for import.",
            "personality": "Careful.",
            "scenario": "Restoring an archive.",
        }
    )
    assert character_id is not None
    return int(character_id)


def _pack_payload() -> dict[str, Any]:
    return {
        "pack": {
            "source_pack_id": 100,
            "title": "Imported Backup",
            "description": "A portable backup pack.",
            "status": "draft",
            "content_rating": "general",
            "primary_character_id": 200,
            "source_world_book_ids": [],
            "scenario_notes": "A restored scene.",
            "style_prompt": "clean style",
            "negative_prompt": "low quality",
            "default_backend": "comfyui",
            "default_model": "test-model",
            "default_dimensions": {"width": 128, "height": 256, "format": "png"},
            "style_lock": {"palette": "soft"},
            "generation_budget": {"max_items": 2},
        }
    }


def _slot_payload() -> dict[str, Any]:
    return {
        "slots": [
            {
                "source_slot_id": 300,
                "asset_type": "sprite",
                "slot_key": "sprite.primary.neutral",
                "labels": {"expression": "neutral"},
                "prompt_template": "neutral pose",
                "negative_prompt_template": "blur",
                "variant_count": 2,
                "width": 128,
                "height": 256,
                "requires_review": True,
                "required_for_runtime": True,
                "status": "approved",
            }
        ]
    }


def _item_payload(*, two_present: bool = False) -> dict[str, Any]:
    items = [
        {
            "source_item_id": 400,
            "source_slot_id": 300,
            "asset_type": "sprite",
            "slot_key": "sprite.primary.neutral",
            "variant_index": 0,
            "mime_type": "image/png",
            "width": 128,
            "height": 256,
            "bytes": len(PNG_BYTES),
            "review_status": "approved",
            "preferred": True,
            "source": "generated",
            "asset_bytes_status": ASSET_BYTES_STATUS_PRESENT,
            "asset_path": "assets/items/neutral-0.png",
            "asset_sha256": sha256_bytes(PNG_BYTES),
            "asset_size_bytes": len(PNG_BYTES),
        },
        {
            "source_item_id": 401,
            "source_slot_id": 300,
            "asset_type": "sprite",
            "slot_key": "sprite.primary.neutral",
            "variant_index": 1,
            "mime_type": "image/png",
            "width": 128,
            "height": 256,
            "bytes": 2048,
            "review_status": "approved",
            "preferred": False,
            "source": "generated",
            "asset_bytes_status": ASSET_BYTES_STATUS_MISSING,
        },
    ]
    if two_present:
        second = dict(items[1])
        second["asset_bytes_status"] = ASSET_BYTES_STATUS_PRESENT
        second["asset_path"] = "assets/items/neutral-1.png"
        second["asset_sha256"] = sha256_bytes(PNG_BYTES + b"-two")
        second["asset_size_bytes"] = len(PNG_BYTES + b"-two")
        items[1] = second
    return {"items": items}


def _write_import_archive(archive_path: Path, *, two_present: bool = False) -> Path:
    pack = _pack_payload()
    slots = _slot_payload()
    items = _item_payload(two_present=two_present)
    return _write_import_archive_from_payloads(
        archive_path,
        pack=pack,
        slots=slots,
        items=items,
        asset_payloads={
            str(item["asset_path"]): PNG_BYTES if item["variant_index"] == 0 else PNG_BYTES + b"-two"
            for item in items["items"]
            if item["asset_bytes_status"] == ASSET_BYTES_STATUS_PRESENT
        },
    )


def _write_import_archive_from_payloads(
    archive_path: Path,
    *,
    pack: dict[str, Any],
    slots: dict[str, Any],
    items: dict[str, Any],
    asset_payloads: dict[str, bytes] | None = None,
) -> Path:
    payloads = {
        "metadata/pack.json": canonical_json_bytes(pack),
        "metadata/slots.json": canonical_json_bytes(slots),
        "metadata/items.json": canonical_json_bytes(items),
    }
    payloads.update(asset_payloads or {})

    checksums = {path: sha256_bytes(content) for path, content in sorted(payloads.items())}
    manifest = {
        "schema_version": VNPACK_SCHEMA_VERSION,
        "archive_profile": "backup",
        "pack_title": pack["pack"]["title"],
        "content_rating": "general",
        "source_pack_fingerprint": "source-pack-fingerprint",
        "canonical_payload_fingerprint": canonical_payload_fingerprint(
            {"pack": pack["pack"], "slots": slots["slots"], "items": items["items"]}
        ),
        "counts": {
            "slots": len(slots["slots"]),
            "items": len(items["items"]),
            "assets_with_bytes": sum(
                1
                for item in items["items"]
                if item.get("asset_bytes_status") == ASSET_BYTES_STATUS_PRESENT
            ),
        },
        "include_images": True,
        "include_character": False,
        "include_world_books": False,
        "provenance_mode": "redacted",
        "encryption": {"encrypted": False, "scheme": None},
        "sections": [{"path": path, "sha256": digest} for path, digest in sorted(checksums.items())],
        "warnings": [],
    }
    payloads[MANIFEST_PATH] = canonical_json_bytes(manifest)
    checksums[MANIFEST_PATH] = sha256_bytes(payloads[MANIFEST_PATH])
    payloads[CHECKSUMS_PATH] = canonical_json_bytes(checksums)

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, content in sorted(payloads.items()):
            archive.writestr(path, content)
    return archive_path


async def _create_completed_preview(
    repo: VNAssetPacksRepository,
    archive_path: Path,
    *,
    expires_at: str | None = None,
    archive_sha256: str | None = None,
) -> dict[str, Any]:
    preview_result = await VNPackImportPreviewer(repo=repo).create_preview(
        archive_path=archive_path,
        owner_user_id=USER_ID,
    )
    return repo.create_import_preview(
        owner_user_id=USER_ID,
        job_id="preview-job-1",
        status="completed",
        archive_path=str(archive_path),
        archive_sha256=archive_sha256 or preview_result["archive_sha256"],
        canonical_payload_fingerprint=preview_result["canonical_payload_fingerprint"],
        schema_version=preview_result["schema_version"],
        bundle_summary=preview_result["bundle_summary"],
        validation_warnings=preview_result["validation_warnings"],
        conflicts=preview_result["conflicts"],
        proposed_plan=preview_result["proposed_plan"],
        quota_estimate=preview_result["quota_estimate"],
        required_choices=preview_result["required_choices"],
        expires_at=expires_at or (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
    )


@pytest.mark.asyncio
async def test_import_commit_rejects_expired_preview(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
) -> None:
    archive_path = _write_import_archive(tmp_path / "expired.tldw-vnpack")
    preview = await _create_completed_preview(
        repo,
        archive_path,
        expires_at=(datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat(),
    )
    importer = VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID,
        save_vn_asset_image=FakeGeneratedFileSaver(),
    )

    with pytest.raises(ValueError, match="import_preview_expired"):
        await importer.import_pack(
            preview_id=int(preview["id"]),
            job_id="job-import-expired",
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="create_new",
            character_action="link_existing_character",
            target_character_id=target_character_id,
        )


@pytest.mark.asyncio
async def test_import_commit_rejects_mutated_archive_checksum(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
) -> None:
    archive_path = _write_import_archive(tmp_path / "mutated.tldw-vnpack")
    preview = await _create_completed_preview(repo, archive_path, archive_sha256="0" * 64)
    importer = VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID,
        save_vn_asset_image=FakeGeneratedFileSaver(),
    )

    with pytest.raises(ValueError, match="import_archive_checksum_changed"):
        await importer.import_pack(
            preview_id=int(preview["id"]),
            job_id="job-import-mutated",
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="create_new",
            character_action="link_existing_character",
            target_character_id=target_character_id,
        )


@pytest.mark.asyncio
async def test_import_commit_preflights_total_asset_quota_before_creating_pack(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
) -> None:
    archive_path = _write_import_archive(tmp_path / "quota.tldw-vnpack")
    preview = await _create_completed_preview(repo, archive_path)
    saver = FakeGeneratedFileSaver()
    quota_checks: list[int] = []

    async def preflight_quota(user_id: int, new_bytes: int, *, raise_on_exceed: bool = False) -> tuple[bool, dict[str, Any]]:
        quota_checks.append(new_bytes)
        raise RuntimeError("quota_failed")

    importer = VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID,
        save_vn_asset_image=saver,
        preflight_storage_quota=preflight_quota,
    )

    with pytest.raises(RuntimeError, match="quota_failed"):
        await importer.import_pack(
            preview_id=int(preview["id"]),
            job_id="job-import-quota",
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="create_new",
            character_action="link_existing_character",
            target_character_id=target_character_id,
        )

    assert quota_checks == [len(PNG_BYTES)]
    assert saver.calls == []
    assert repo.list_packs(owner_user_id=USER_ID) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_status", [{}, {"status": "completed"}])
async def test_legacy_import_with_writes_started_requires_manual_recovery(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
    cleanup_status: dict[str, str],
) -> None:
    preview = await _create_completed_preview(repo, _write_import_archive(tmp_path / "legacy.tldw-vnpack"))
    preview_id = int(preview["id"])
    journal = repo.create_import_journal(
        owner_user_id=USER_ID,
        preview_id=preview_id,
        job_id="legacy-import",
        status="failed",
        stage="failed",
        trust_mode=TRUST_MODE_TRUSTED_RESTORE,
        target_mode="create_new",
        created_records={"writes_started": True},
        cleanup_status=cleanup_status,
    )
    saver = FakeGeneratedFileSaver()
    importer = VNPackImporter(repo=repo, owner_user_id=USER_ID, save_vn_asset_image=saver)

    with pytest.raises(ValueError, match="import_legacy_checkpoint_incomplete"):
        await importer.import_pack(
            preview_id=preview_id,
            job_id="legacy-import",
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="create_new",
            character_action="link_existing_character",
            target_character_id=target_character_id,
            journal_id=journal["id"],
        )

    current = repo.get_import_journal(journal["id"], owner_user_id=USER_ID)
    assert json.loads(current["cleanup_status_json"]) == {"status": "manual_required"}
    assert repo.list_packs(owner_user_id=USER_ID) == []
    assert saver.calls == []


@pytest.mark.asyncio
async def test_create_new_trusted_restore_imports_pack_items_and_journal(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
) -> None:
    archive_path = _write_import_archive(tmp_path / "trusted.tldw-vnpack")
    preview = await _create_completed_preview(repo, archive_path)
    saver = FakeGeneratedFileSaver()
    importer = VNPackImporter(repo=repo, owner_user_id=USER_ID, save_vn_asset_image=saver)

    result = await importer.import_pack(
        preview_id=int(preview["id"]),
        job_id="job-import-trusted",
        trust_mode=TRUST_MODE_TRUSTED_RESTORE,
        target_mode="create_new",
        character_action="link_existing_character",
        target_character_id=target_character_id,
    )

    new_pack = repo.get_pack(result["pack_id"])
    assert new_pack is not None
    assert new_pack["title"] == "Imported Backup"
    assert int(new_pack["primary_character_id"]) == target_character_id

    slots = repo.list_slots(result["pack_id"])
    assert [slot["slot_key"] for slot in slots] == ["sprite.primary.neutral"]

    items = repo.list_items(result["pack_id"])
    assert len(items) == 2
    present = next(item for item in items if item["variant_index"] == 0)
    missing = next(item for item in items if item["variant_index"] == 1)
    assert present["review_status"] == "approved"
    assert bool(present["preferred"]) is True
    assert present["generated_file_id"] == saver.records[0]["id"]
    assert saver.records[0]["user_id"] == USER_ID
    assert saver.records[0]["source_ref"] == f"vn_asset_item:{present['id']}"
    assert saver.calls[0]["pack_id"] == result["pack_id"]
    assert saver.calls[0]["item_id"] == present["id"]
    assert saver.calls[0]["check_quota"] is True
    assert missing["review_status"] == "hidden"
    assert bool(missing["preferred"]) is False
    assert missing["generated_file_id"] is None
    assert missing["storage_ref"] is None

    journal = repo.get_import_journal(result["import_id"], owner_user_id=USER_ID)
    assert journal is not None
    assert journal["status"] == "completed"
    id_maps = json.loads(journal["id_maps_json"])
    created_records = json.loads(journal["created_records_json"])
    assert id_maps["packs"]["100"] == result["pack_id"]
    assert id_maps["slots"]["300"] == slots[0]["id"]
    assert id_maps["items"]["400"] == present["id"]
    assert created_records["generated_file_ids"] == [saver.records[0]["id"]]


@pytest.mark.asyncio
async def test_untrusted_import_resets_byte_backed_items_to_draft(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
) -> None:
    archive_path = _write_import_archive(tmp_path / "untrusted.tldw-vnpack")
    preview = await _create_completed_preview(repo, archive_path)
    importer = VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID,
        save_vn_asset_image=FakeGeneratedFileSaver(),
    )

    result = await importer.import_pack(
        preview_id=int(preview["id"]),
        job_id="job-import-untrusted",
        trust_mode=TRUST_MODE_UNTRUSTED_IMPORT,
        target_mode="create_new",
        character_action="link_existing_character",
        target_character_id=target_character_id,
    )

    items = repo.list_items(result["pack_id"])
    present = next(item for item in items if item["variant_index"] == 0)
    missing = next(item for item in items if item["variant_index"] == 1)
    assert present["review_status"] == "draft"
    assert bool(present["preferred"]) is False
    assert missing["review_status"] == "hidden"


@pytest.mark.asyncio
async def test_import_failure_unregisters_created_generated_files(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
) -> None:
    archive_path = _write_import_archive(tmp_path / "failure.tldw-vnpack", two_present=True)
    preview = await _create_completed_preview(repo, archive_path)
    saver = FakeGeneratedFileSaver(fail_on_call=2)
    unregistered: list[tuple[int, bool]] = []

    async def unregister(file_id: int, *, hard_delete: bool = False) -> bool:
        unregistered.append((file_id, hard_delete))
        return True

    importer = VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID,
        save_vn_asset_image=saver,
        unregister_generated_file=unregister,
    )

    with pytest.raises(RuntimeError, match="save_failed"):
        await importer.import_pack(
            preview_id=int(preview["id"]),
            job_id="job-import-failure",
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="create_new",
            character_action="link_existing_character",
            target_character_id=target_character_id,
        )

    journal = repo.get_import_journal(1, owner_user_id=USER_ID)
    assert journal is not None
    assert journal["status"] == "failed"
    cleanup_status = json.loads(journal["cleanup_status_json"])
    assert unregistered == [(saver.records[0]["id"], True)]
    assert cleanup_status["unregistered_generated_file_ids"] == [saver.records[0]["id"]]


@pytest.mark.asyncio
async def test_interrupted_import_cannot_be_resumed_by_another_owner(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
) -> None:
    """Only the owner can resume an interrupted import, and the retry keeps its saved file."""
    archive = _write_import_archive(tmp_path / "interrupted.tldw-vnpack", two_present=True)
    preview = await _create_completed_preview(repo, archive)
    saver = FakeGeneratedFileSaver()
    removed: list[int] = []

    async def interrupt_second_save(**kwargs: Any) -> dict[str, Any]:
        if saver.records:
            raise asyncio.CancelledError()
        return await saver(**kwargs)

    async def unregister(file_id: int, *, hard_delete: bool = False) -> bool:
        removed.append(file_id)
        return True

    request: dict[str, Any] = {
        "preview_id": int(preview["id"]),
        "job_id": "interrupted-import",
        "trust_mode": TRUST_MODE_TRUSTED_RESTORE,
        "target_mode": "create_new",
        "character_action": "link_existing_character",
        "target_character_id": target_character_id,
    }
    first = VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID,
        save_vn_asset_image=interrupt_second_save,
        unregister_generated_file=unregister,
    )
    with pytest.raises(asyncio.CancelledError):
        await first.import_pack(**request)

    journal = repo.get_import_journal(1, owner_user_id=USER_ID)
    assert journal is not None
    assert repo.get_import_journal(journal["id"], owner_user_id=USER_ID + 1) is None
    foreign = VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID + 1,
        save_vn_asset_image=saver,
        unregister_generated_file=unregister,
    )
    with pytest.raises(ValueError, match="import_journal_not_found"):
        await foreign.import_pack(journal_id=journal["id"], **request)
    assert repo.get_import_journal(journal["id"], owner_user_id=USER_ID) == journal
    assert len(saver.records) == 1 and not removed

    retry = VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID,
        save_vn_asset_image=saver,
        unregister_generated_file=unregister,
    )
    result = await retry.import_pack(journal_id=journal["id"], **request)
    assert result["import_id"] == journal["id"] and not removed
    assert len(saver.records) == 2
    assert all(row["user_id"] == USER_ID for row in saver.records)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_point",
    ["delivery", "archive-deleted", "completion-progress", "legacy-progress"],
)
async def test_worker_recovers_completed_import_after_interrupted_delivery(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
) -> None:
    from tldw_Server_API.app.core.VN_Assets.worker import VNAssetGenerationWorker

    archive = _write_import_archive(tmp_path / "interrupted.tldw-vnpack")
    preview_id = int((await _create_completed_preview(repo, archive))["id"])
    job_id = "123"
    journal = repo.create_import_journal(
        owner_user_id=USER_ID,
        preview_id=preview_id,
        job_id=job_id,
        status="queued",
        stage="queued",
        trust_mode=TRUST_MODE_TRUSTED_RESTORE,
        target_mode="create_new",
    )
    import_id = int(journal["id"])
    repo.create_portability_job(
        owner_user_id=USER_ID,
        job_id=job_id,
        operation="import_commit",
        status="queued",
        stage="queued",
        preview_id=preview_id,
        import_id=import_id,
    )
    job = {
        "id": int(job_id),
        "job_type": VN_PACK_IMPORT_COMMIT_JOB_TYPE,
        "owner_user_id": str(USER_ID),
        "payload": build_pack_import_commit_payload(
            import_id=import_id,
            preview_id=preview_id,
            request_id="interrupted",
            user_id=USER_ID,
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="create_new",
            character_action="link_existing_character",
            target_character_id=target_character_id,
        ),
    }
    saver = FakeGeneratedFileSaver()
    worker = VNAssetGenerationWorker(repo=repo, jobs_manager=FakeJobs(), save_vn_asset_image=saver)
    update_portability_job = repo.update_portability_job

    def stop_before_delivery(
        row_job_id: str,
        fields: Mapping[str, Any],
        *,
        owner_user_id: int | None = None,
    ) -> dict[str, Any] | None:
        if fields.get("status") == "completed" or (
            failure_point == "completion-progress" and fields.get("stage") == "completed"
        ):
            raise RuntimeError("worker stopped before publishing Jobs result")
        return update_portability_job(row_job_id, fields, owner_user_id=owner_user_id)

    with monkeypatch.context() as patch:
        patch.setattr(repo, "update_portability_job", stop_before_delivery)
        with pytest.raises(RuntimeError, match="worker stopped before publishing Jobs result"):
            await worker.handle_job_async(job)

    completed = repo.get_import_journal(import_id, owner_user_id=USER_ID)
    assert completed is not None
    assert completed["status"] == "completed"
    pack_id = completed["target_pack_id"]
    if failure_point == "archive-deleted":
        archive.unlink()
        repo.update_import_preview(preview_id, {"status": "deleted"}, owner_user_id=USER_ID)

    if failure_point == "legacy-progress":
        # Older workers could overwrite status after the create-new journal committed.
        failed_status = {
            "status": "failed",
            "stage": "failed",
            "error_code": "import_failed",
            "error_message": "temporary progress write failure",
        }
        job_id = "124"
        legacy = repo.create_import_journal(
            **failed_status,
            owner_user_id=USER_ID,
            preview_id=preview_id,
            job_id=job_id,
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="create_new",
            target_pack_id=pack_id,
            completed_at=completed["completed_at"],
            id_maps=json.loads(completed["id_maps_json"]),
            created_records=json.loads(completed["created_records_json"]),
            cleanup_status={"status": "not_required"},
        )
        import_id = int(legacy["id"])
        repo.create_portability_job(
            **failed_status,
            owner_user_id=USER_ID,
            job_id=job_id,
            operation="import_commit",
            preview_id=preview_id,
            import_id=import_id,
        )
        job["id"] = int(job_id)
        job["payload"]["import_id"] = import_id

    result = await worker.handle_job_async(job)

    assert result == {
        "status": "imported",
        "import_id": import_id,
        "preview_id": preview_id,
        "pack_id": pack_id,
        "id_maps": json.loads(completed["id_maps_json"]),
        "created_records": json.loads(completed["created_records_json"]),
    }
    assert [pack["id"] for pack in repo.list_packs(owner_user_id=USER_ID)] == [pack_id]
    assert len(saver.calls) == 1
    replayed = repo.get_import_journal(import_id, owner_user_id=USER_ID)
    assert replayed is not None
    for field in (
        "status",
        "stage",
        "target_pack_id",
        "completed_at",
        "id_maps_json",
        "created_records_json",
        "cleanup_status_json",
        "error_code",
        "error_message",
    ):
        assert replayed[field] == completed[field]
    portability = repo.get_portability_job_by_job_id(job_id, owner_user_id=USER_ID)
    assert portability is not None
    assert portability["error_code"] is None and portability["error_message"] is None
    assert (portability["status"], portability["stage"], portability["pack_id"]) == (
        "completed",
        "completed",
        pack_id,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["before_registration", "after_registration"])
async def test_create_new_reuses_interrupted_pack_and_asset_registration(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
    interruption: str,
) -> None:
    archive_path = _write_import_archive(tmp_path / "resume.tldw-vnpack")
    preview = await _create_completed_preview(repo, archive_path)
    saver = FakeGeneratedFileSaver(interruption=interruption)
    request = {
        "preview_id": int(preview["id"]),
        "job_id": "resume-new",
        "trust_mode": TRUST_MODE_TRUSTED_RESTORE,
        "target_mode": "create_new",
        "character_action": "link_existing_character",
        "target_character_id": target_character_id,
    }

    with pytest.raises(ImportWorkerStopped):
        await VNPackImporter(repo=repo, owner_user_id=USER_ID, save_vn_asset_image=saver).import_pack(**request)

    staged = json.loads(repo.get_import_journal(1, owner_user_id=USER_ID)["created_records_json"])
    partial_pack = repo.get_pack(staged["pack_id"])
    assert repo.list_packs(owner_user_id=USER_ID) == []
    pending_item_id = saver.calls[0]["item_id"]
    assert repo.get_item(pending_item_id)["review_status"] == "hidden"
    now = datetime.now(timezone.utc)
    with repo.db.transaction() as conn:
        conn.execute(
            "UPDATE vn_pack_import_journal SET created_at = ? WHERE id = ?",
            ((now - timedelta(seconds=10)).isoformat(), 1),
        )
    repo.update_import_preview(
        request["preview_id"], {"expires_at": (now - timedelta(seconds=5)).isoformat()}, owner_user_id=USER_ID,
    )
    result = await VNPackImporter(repo=repo, owner_user_id=USER_ID, save_vn_asset_image=saver).import_pack(
        **request, journal_id=1,
    )

    assert [row["id"] for row in repo.list_packs(owner_user_id=USER_ID)] == [partial_pack["id"]]
    assert result["pack_id"] == partial_pack["id"]
    assert {call["item_id"] for call in saver.calls} == {pending_item_id}
    assert len(saver.records) == 1
    assert repo.get_item(pending_item_id)["generated_file_id"] == saver.records[0]["id"]


@pytest.mark.asyncio
async def test_import_losing_its_delivery_keeps_checkpoint_for_successor(
    repo: VNAssetPacksRepository, target_character_id: int, tmp_path: Path,
) -> None:
    archive_path = _write_import_archive(tmp_path / "lost-lease.tldw-vnpack")
    preview = await _create_completed_preview(repo, archive_path)
    saver = FakeGeneratedFileSaver()

    def require_delivery() -> None:
        if saver.records:
            raise ValueError("import lease lost after registration")

    would_unregister = []

    async def unregister(file_id: int, *, hard_delete: bool) -> bool:
        would_unregister.append(file_id)
        return True

    request = {
        "preview_id": int(preview["id"]), "job_id": "lost-lease", "trust_mode": TRUST_MODE_TRUSTED_RESTORE,
        "target_mode": "create_new", "character_action": "link_existing_character", "target_character_id": target_character_id,
    }
    importer = VNPackImporter(
        repo=repo, owner_user_id=USER_ID, save_vn_asset_image=saver,
        require_delivery=require_delivery, unregister_generated_file=unregister,
    )
    with pytest.raises(ValueError, match="import lease lost"):
        await importer.import_pack(**request)

    assert not would_unregister
    journal = repo.get_import_journal(1, owner_user_id=USER_ID)
    assert journal["status"] == "processing"
    result = await VNPackImporter(repo=repo, owner_user_id=USER_ID, save_vn_asset_image=saver).import_pack(
        **request, journal_id=1,
    )
    assert result["created_records"]["generated_file_ids"] == [saver.records[0]["id"]]


@pytest.mark.asyncio
async def test_retry_repairs_an_attached_item_whose_registration_was_removed(
    repo: VNAssetPacksRepository, target_character_id: int, tmp_path: Path,
) -> None:
    archive_path = _write_import_archive(tmp_path / "retry-removed-file.tldw-vnpack")
    preview = await _create_completed_preview(repo, archive_path)
    saver = FakeGeneratedFileSaver()

    def stop_after_attach(stage: str, _details: dict[str, Any]) -> None:
        if stage == "creating_items":
            raise ImportWorkerStopped

    request = {
        "preview_id": int(preview["id"]), "job_id": "removed-file", "trust_mode": TRUST_MODE_TRUSTED_RESTORE,
        "target_mode": "create_new", "character_action": "link_existing_character", "target_character_id": target_character_id,
    }
    with pytest.raises(ImportWorkerStopped):
        await VNPackImporter(repo=repo, owner_user_id=USER_ID, save_vn_asset_image=saver).import_pack(
            **request, progress=stop_after_attach,
        )
    item_id = saver.calls[0]["item_id"]
    removed_file_id = saver.records.pop()["id"]
    assert repo.get_item(item_id)["generated_file_id"] == removed_file_id

    result = await VNPackImporter(repo=repo, owner_user_id=USER_ID, save_vn_asset_image=saver).import_pack(
        **request, journal_id=1,
    )

    assert {call["item_id"] for call in saver.calls} == {item_id}
    assert repo.get_item(item_id)["generated_file_id"] == saver.records[0]["id"] != removed_file_id
    assert result["created_records"]["generated_file_ids"] == [saver.records[0]["id"]]


def test_pack_import_commit_job_helpers_use_import_group() -> None:
    jobs = FakeJobs()

    payload = build_pack_import_commit_payload(
        import_id=9,
        preview_id=5,
        request_id="req-1",
        user_id=USER_ID,
        trust_mode=TRUST_MODE_TRUSTED_RESTORE,
        target_mode="create_new",
        character_action="link_existing_character",
        target_character_id=12,
        target_pack_id=33,
    )
    idempotency_key = pack_import_commit_idempotency_key(
        user_id=USER_ID,
        preview_id=5,
        import_id=9,
        request_id="req-1",
    )
    job = create_pack_import_commit_job(
        jobs,
        import_id=9,
        preview_id=5,
        request_id="req-1",
        user_id=USER_ID,
        trust_mode=TRUST_MODE_TRUSTED_RESTORE,
        target_mode="create_new",
        character_action="link_existing_character",
        target_character_id=12,
        target_pack_id=33,
    )

    assert payload["import_id"] == 9
    assert payload["preview_id"] == 5
    assert payload["target_character_id"] == 12
    assert payload["target_pack_id"] == 33
    assert idempotency_key == "vn_assets:user:42:portability:import-commit:5:9:req-1"
    assert job["job_type"] == VN_PACK_IMPORT_COMMIT_JOB_TYPE
    assert job["batch_group"] == idempotency_key
    assert job["payload"]["target_pack_id"] == 33


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", [None, "before_registration", "after_registration"])
async def test_update_existing_non_destructive(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
    interruption: str | None,
) -> None:
    existing_pack = repo.create_pack(
        owner_user_id=USER_ID,
        primary_character_id=target_character_id,
        title="Imported Backup",
    )
    existing_slot = repo.create_slot(
        pack_id=int(existing_pack["id"]),
        asset_type="sprite",
        slot_key="sprite.primary.neutral",
        labels={"expression": "neutral"},
        variant_count=1,
    )
    existing_item = repo.create_item(
        pack_id=int(existing_pack["id"]),
        slot_id=int(existing_slot["id"]),
        variant_index=0,
        generated_file_id=777,
        storage_ref="vn_assets/local-existing.png",
        review_status="approved",
        preferred=True,
        source_context_snapshot={"source_item_fingerprint": "local-item-fp"},
    )
    pack = _pack_payload()
    slots = {
        "slots": [
            {
                "source_slot_id": 300,
                "asset_type": "sprite",
                "slot_key": "sprite.primary.neutral",
                "labels": {"expression": "neutral"},
                "variant_count": 1,
            },
            {
                "source_slot_id": 301,
                "asset_type": "sprite",
                "slot_key": "sprite.primary.smile",
                "labels": {"expression": "smile"},
                "variant_count": 1,
            },
        ]
    }
    items = {
        "items": [
            {
                "source_item_id": 400,
                "source_slot_id": 300,
                "asset_type": "sprite",
                "slot_key": "sprite.primary.neutral",
                "variant_index": 0,
                "review_status": "approved",
                "preferred": True,
                "source_item_fingerprint": "local-item-fp",
                "asset_bytes_status": ASSET_BYTES_STATUS_MISSING,
            },
            {
                "source_item_id": 401,
                "source_slot_id": 301,
                "asset_type": "sprite",
                "slot_key": "sprite.primary.smile",
                "variant_index": 0,
                "mime_type": "image/png",
                "width": 128,
                "height": 256,
                "bytes": len(PNG_BYTES),
                "review_status": "approved",
                "preferred": True,
                "asset_bytes_status": ASSET_BYTES_STATUS_PRESENT,
                "asset_path": "assets/items/smile.png",
                "asset_sha256": sha256_bytes(PNG_BYTES),
                "asset_size_bytes": len(PNG_BYTES),
            },
        ]
    }
    archive_path = _write_import_archive_from_payloads(
        tmp_path / "update-existing.tldw-vnpack",
        pack=pack,
        slots=slots,
        items=items,
        asset_payloads={"assets/items/smile.png": PNG_BYTES},
    )
    preview = await _create_completed_preview(repo, archive_path)
    saver = FakeGeneratedFileSaver(interruption=interruption)
    unregistered: list[int] = []

    async def unregister(file_id: int, *, hard_delete: bool = False) -> bool:
        unregistered.append(file_id)
        return True

    importer = VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID,
        save_vn_asset_image=saver,
        unregister_generated_file=unregister,
    )

    request = {
        "preview_id": int(preview["id"]),
        "job_id": "job-update-existing",
        "trust_mode": TRUST_MODE_TRUSTED_RESTORE,
        "target_mode": "update_existing",
        "character_action": "link_existing_character",
        "target_character_id": target_character_id,
        "target_pack_id": int(existing_pack["id"]),
        "conflict_decisions": {"confirm_diff_ids": []},
    }
    if interruption:
        with pytest.raises(ImportWorkerStopped):
            await importer.import_pack(**request)
        assert repo.get_item(saver.calls[0]["item_id"])["review_status"] == "hidden"
        importer = VNPackImporter(
            repo=repo, owner_user_id=USER_ID, save_vn_asset_image=saver, unregister_generated_file=unregister,
        )
    result = await importer.import_pack(**request, journal_id=1 if interruption else None)

    assert result["pack_id"] == existing_pack["id"]
    refreshed_existing_item = repo.get_item(int(existing_item["id"]))
    assert refreshed_existing_item is not None
    assert refreshed_existing_item["generated_file_id"] == 777
    assert refreshed_existing_item["storage_ref"] == "vn_assets/local-existing.png"
    assert bool(refreshed_existing_item["preferred"]) is True
    all_slots = repo.list_slots(int(existing_pack["id"]))
    assert {slot["slot_key"] for slot in all_slots} == {
        "sprite.primary.neutral",
        "sprite.primary.smile",
    }
    all_items = repo.list_items(int(existing_pack["id"]))
    assert len(all_items) == 2
    added_item = next(item for item in all_items if item["id"] != existing_item["id"])
    assert added_item["generated_file_id"] == saver.records[0]["id"]
    assert {call["item_id"] for call in saver.calls} == {added_item["id"]}
    assert len(saver.records) == 1
    assert unregistered == []

    journal = repo.get_import_journal(result["import_id"], owner_user_id=USER_ID)
    assert journal is not None
    id_maps = json.loads(journal["id_maps_json"])
    created_records = json.loads(journal["created_records_json"])
    assert id_maps["items"]["400"] == existing_item["id"]
    assert id_maps["items"]["401"] == added_item["id"]
    assert created_records["slot_ids"] == [next(slot["id"] for slot in all_slots if slot["slot_key"].endswith("smile"))]
    assert created_records["item_ids"] == [added_item["id"]]

    # Simulate redelivery before the worker publishes the durable update result.
    from tldw_Server_API.app.core.VN_Assets.worker import VNAssetGenerationWorker

    job_id = journal["job_id"]
    preview_id = int(preview["id"])
    import_id = int(result["import_id"])
    job = {
        "id": job_id,
        "job_type": VN_PACK_IMPORT_COMMIT_JOB_TYPE,
        "owner_user_id": str(USER_ID),
        "payload": build_pack_import_commit_payload(
            import_id=import_id,
            preview_id=preview_id,
            request_id="update-existing",
            user_id=USER_ID,
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="update_existing",
            character_action="link_existing_character",
            target_character_id=target_character_id,
            target_pack_id=int(existing_pack["id"]),
        ),
    }
    for bound_job_id in (job_id, "other-job"):
        repo.create_portability_job(
            owner_user_id=USER_ID,
            job_id=bound_job_id,
            operation="import_commit",
            status="processing",
            stage="creating_items",
            preview_id=preview_id,
            import_id=import_id,
        )
    worker = VNAssetGenerationWorker(repo=repo, jobs_manager=FakeJobs(), save_vn_asset_image=saver)
    with pytest.raises(ValueError, match="vn_pack_import_commit_job_not_found"):
        await worker.handle_job_async({**job, "id": "other-job"})
    calls_before_replay = len(saver.calls)
    assert await worker.handle_job_async(job) == result
    assert len(saver.calls) == calls_before_replay
    assert repo.get_import_journal(import_id, owner_user_id=USER_ID) == journal


@pytest.mark.asyncio
async def test_update_existing_refuses_risky_diffs_without_confirmation(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
) -> None:
    existing_pack = repo.create_pack(
        owner_user_id=USER_ID,
        primary_character_id=target_character_id,
        title="Imported Backup",
    )
    repo.create_slot(
        pack_id=int(existing_pack["id"]),
        asset_type="sprite",
        slot_key="sprite.primary.neutral",
        labels={"expression": "angry"},
        variant_count=1,
    )
    archive_path = _write_import_archive(tmp_path / "risky-update.tldw-vnpack")
    preview = await _create_completed_preview(repo, archive_path)
    importer = VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID,
        save_vn_asset_image=FakeGeneratedFileSaver(),
    )

    with pytest.raises(ValueError, match="update_confirmation_required"):
        await importer.import_pack(
            preview_id=int(preview["id"]),
            job_id="job-update-risks",
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="update_existing",
            character_action="link_existing_character",
            target_character_id=target_character_id,
            target_pack_id=int(existing_pack["id"]),
            conflict_decisions={"confirm_diff_ids": []},
        )

    assert repo.list_items(int(existing_pack["id"])) == []


@pytest.mark.asyncio
async def test_update_existing_requires_manual_resolution_for_variant_index_match(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
) -> None:
    existing_pack = repo.create_pack(
        owner_user_id=USER_ID,
        primary_character_id=target_character_id,
        title="Imported Backup",
    )
    slot = repo.create_slot(
        pack_id=int(existing_pack["id"]),
        asset_type="sprite",
        slot_key="sprite.primary.neutral",
        labels={"expression": "neutral"},
        prompt_template="neutral pose",
        negative_prompt_template="blur",
        variant_count=2,
        width=128,
        height=256,
    )
    existing_item = repo.create_item(
        pack_id=int(existing_pack["id"]),
        slot_id=int(slot["id"]),
        variant_index=0,
        review_status="draft",
    )
    archive_path = _write_import_archive(tmp_path / "manual-resolution.tldw-vnpack")
    preview = await _create_completed_preview(repo, archive_path)
    saver = FakeGeneratedFileSaver()
    importer = VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID,
        save_vn_asset_image=saver,
    )

    with pytest.raises(ValueError, match="update_manual_resolution_required"):
        await importer.import_pack(
            preview_id=int(preview["id"]),
            job_id="job-update-manual-resolution",
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="update_existing",
            character_action="link_existing_character",
            target_character_id=target_character_id,
            target_pack_id=int(existing_pack["id"]),
            conflict_decisions={"confirm_all_risky_diffs": True},
        )

    assert [item["id"] for item in repo.list_items(int(existing_pack["id"]))] == [existing_item["id"]]
    assert saver.calls == []


@pytest.mark.asyncio
async def test_update_existing_refuses_changed_plan_after_preview(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
) -> None:
    existing_pack = repo.create_pack(
        owner_user_id=USER_ID,
        primary_character_id=target_character_id,
        title="Imported Backup",
    )
    repo.create_slot(
        pack_id=int(existing_pack["id"]),
        asset_type="sprite",
        slot_key="sprite.primary.neutral",
        labels={"expression": "neutral"},
        variant_count=1,
    )
    pack = _pack_payload()
    slots = {
        "slots": [
            {
                "source_slot_id": 300,
                "asset_type": "sprite",
                "slot_key": "sprite.primary.neutral",
                "labels": {"expression": "neutral"},
                "variant_count": 1,
            },
            {
                "source_slot_id": 301,
                "asset_type": "sprite",
                "slot_key": "sprite.primary.smile",
                "labels": {"expression": "smile"},
                "variant_count": 1,
            },
        ]
    }
    items = {
        "items": [
            {
                "source_item_id": 401,
                "source_slot_id": 301,
                "asset_type": "sprite",
                "slot_key": "sprite.primary.smile",
                "variant_index": 0,
                "mime_type": "image/png",
                "width": 128,
                "height": 256,
                "bytes": len(PNG_BYTES),
                "review_status": "approved",
                "preferred": True,
                "asset_bytes_status": ASSET_BYTES_STATUS_PRESENT,
                "asset_path": "assets/items/smile.png",
                "asset_sha256": sha256_bytes(PNG_BYTES),
                "asset_size_bytes": len(PNG_BYTES),
            }
        ]
    }
    archive_path = _write_import_archive_from_payloads(
        tmp_path / "changed-plan.tldw-vnpack",
        pack=pack,
        slots=slots,
        items=items,
        asset_payloads={"assets/items/smile.png": PNG_BYTES},
    )
    preview = await _create_completed_preview(repo, archive_path)
    repo.create_slot(
        pack_id=int(existing_pack["id"]),
        asset_type="sprite",
        slot_key="sprite.primary.smile",
        labels={"expression": "smile"},
        variant_count=1,
    )
    saver = FakeGeneratedFileSaver()
    importer = VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID,
        save_vn_asset_image=saver,
    )

    with pytest.raises(ValueError, match="update_plan_changed"):
        await importer.import_pack(
            preview_id=int(preview["id"]),
            job_id="job-update-plan-changed",
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="update_existing",
            character_action="link_existing_character",
            target_character_id=target_character_id,
            target_pack_id=int(existing_pack["id"]),
            conflict_decisions={"confirm_diff_ids": []},
        )

    assert saver.calls == []
    assert repo.list_items(int(existing_pack["id"])) == []


@pytest.mark.asyncio
async def test_import_accepts_real_storage_checksum_when_item_omits_asset_sha256(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
) -> None:
    pack = _pack_payload()
    slots = {
        "slots": [
            {
                "source_slot_id": 300,
                "asset_type": "sprite",
                "slot_key": "sprite.primary.neutral",
                "labels": {"expression": "neutral"},
                "variant_count": 1,
            }
        ]
    }
    items = {
        "items": [
            {
                "source_item_id": 400,
                "source_slot_id": 300,
                "asset_type": "sprite",
                "slot_key": "sprite.primary.neutral",
                "variant_index": 0,
                "mime_type": "image/png",
                "width": 128,
                "height": 256,
                "bytes": len(PNG_BYTES),
                "review_status": "approved",
                "preferred": True,
                "asset_bytes_status": ASSET_BYTES_STATUS_PRESENT,
                "asset_path": "assets/items/neutral.png",
                "asset_size_bytes": len(PNG_BYTES),
            }
        ]
    }
    archive_path = _write_import_archive_from_payloads(
        tmp_path / "no-item-sha256.tldw-vnpack",
        pack=pack,
        slots=slots,
        items=items,
        asset_payloads={"assets/items/neutral.png": PNG_BYTES},
    )
    preview = await _create_completed_preview(repo, archive_path)
    base_saver = FakeGeneratedFileSaver()

    async def saver_with_real_checksum(**kwargs: Any) -> dict[str, Any]:
        record = await base_saver(**kwargs)
        record["checksum"] = sha256_bytes(kwargs["image_bytes"])
        return record

    result = await VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID,
        save_vn_asset_image=saver_with_real_checksum,
    ).import_pack(
        preview_id=int(preview["id"]),
        job_id="job-no-item-sha",
        trust_mode=TRUST_MODE_TRUSTED_RESTORE,
        target_mode="create_new",
        character_action="link_existing_character",
        target_character_id=target_character_id,
    )

    assert result["status"] == "imported"
    created_items = repo.list_items(result["pack_id"])
    assert len(created_items) == 1
    assert created_items[0]["generated_file_id"] == base_saver.records[0]["id"]

    # A genuinely wrong storage checksum must still be rejected.
    bad_preview = await _create_completed_preview(repo, archive_path)
    bad_base = FakeGeneratedFileSaver()

    async def saver_with_wrong_checksum(**kwargs: Any) -> dict[str, Any]:
        record = await bad_base(**kwargs)
        record["checksum"] = "0" * 64
        return record

    with pytest.raises(ValueError, match="import_storage_binding_mismatch"):
        await VNPackImporter(
            repo=repo,
            owner_user_id=USER_ID,
            save_vn_asset_image=saver_with_wrong_checksum,
        ).import_pack(
            preview_id=int(bad_preview["id"]),
            job_id="job-wrong-checksum",
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="create_new",
            character_action="link_existing_character",
            target_character_id=target_character_id,
        )


@pytest.mark.asyncio
async def test_retried_import_clears_stale_error_fields_on_completion(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.core.VN_Assets.worker import VNAssetGenerationWorker

    archive_path = _write_import_archive(tmp_path / "retry-clear-error.tldw-vnpack")
    preview = await _create_completed_preview(repo, archive_path)
    preview_id = int(preview["id"])
    job_id = "205"
    journal = repo.create_import_journal(
        owner_user_id=USER_ID,
        preview_id=preview_id,
        job_id=job_id,
        status="queued",
        stage="queued",
        trust_mode=TRUST_MODE_TRUSTED_RESTORE,
        target_mode="create_new",
        archive_path=str(archive_path),
        archive_sha256=preview["archive_sha256"],
        canonical_payload_fingerprint=preview["canonical_payload_fingerprint"],
        created_records={"writes_started": False},
    )
    import_id = int(journal["id"])
    repo.create_portability_job(
        owner_user_id=USER_ID,
        job_id=job_id,
        operation="import_commit",
        status="queued",
        stage="queued",
        preview_id=preview_id,
        import_id=import_id,
    )
    job = {
        "id": int(job_id),
        "job_type": VN_PACK_IMPORT_COMMIT_JOB_TYPE,
        "owner_user_id": str(USER_ID),
        "payload": build_pack_import_commit_payload(
            import_id=import_id,
            preview_id=preview_id,
            request_id="retry-clear-error",
            user_id=USER_ID,
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="create_new",
            character_action="link_existing_character",
            target_character_id=target_character_id,
        ),
    }
    saver = FakeGeneratedFileSaver(fail_on_call=1)
    worker = VNAssetGenerationWorker(
        repo=repo,
        jobs_manager=FakeJobs(),
        save_vn_asset_image=saver,
    )

    with pytest.raises(RuntimeError, match="save_failed"):
        await worker.handle_job_async(job)

    failed_journal = repo.get_import_journal(import_id, owner_user_id=USER_ID)
    failed_portability = repo.get_portability_job_by_job_id(job_id, owner_user_id=USER_ID)
    assert failed_journal is not None and failed_journal["error_code"] == "import_failed"
    assert failed_journal["error_message"] == "save_failed"
    assert failed_portability is not None and failed_portability["error_code"] == "import_failed"
    assert failed_portability["error_message"] == "save_failed"

    saver.fail_on_call = None
    result = await worker.handle_job_async(job)

    assert result["status"] == "imported"
    completed_journal = repo.get_import_journal(import_id, owner_user_id=USER_ID)
    completed_portability = repo.get_portability_job_by_job_id(job_id, owner_user_id=USER_ID)
    assert completed_journal is not None
    assert (completed_journal["status"], completed_journal["stage"]) == ("completed", "completed")
    assert completed_journal["error_code"] is None
    assert completed_journal["error_message"] is None
    assert completed_portability is not None
    assert (completed_portability["status"], completed_portability["stage"]) == ("completed", "completed")
    assert completed_portability["error_code"] is None
    assert completed_portability["error_message"] is None


@pytest.mark.asyncio
async def test_update_existing_refuses_publishing_into_soft_deleted_pack(
    repo: VNAssetPacksRepository,
    target_character_id: int,
    tmp_path: Path,
) -> None:
    existing_pack = repo.create_pack(
        owner_user_id=USER_ID,
        primary_character_id=target_character_id,
        title="Imported Backup",
    )
    repo.create_slot(
        pack_id=int(existing_pack["id"]),
        asset_type="sprite",
        slot_key="sprite.primary.neutral",
        labels={"expression": "neutral"},
        variant_count=1,
    )
    pack = _pack_payload()
    slots = {
        "slots": [
            {
                "source_slot_id": 300,
                "asset_type": "sprite",
                "slot_key": "sprite.primary.neutral",
                "labels": {"expression": "neutral"},
                "variant_count": 1,
            },
            {
                "source_slot_id": 301,
                "asset_type": "sprite",
                "slot_key": "sprite.primary.smile",
                "labels": {"expression": "smile"},
                "variant_count": 1,
            },
        ]
    }
    items = {
        "items": [
            {
                "source_item_id": 401,
                "source_slot_id": 301,
                "asset_type": "sprite",
                "slot_key": "sprite.primary.smile",
                "variant_index": 0,
                "mime_type": "image/png",
                "width": 128,
                "height": 256,
                "bytes": len(PNG_BYTES),
                "review_status": "approved",
                "preferred": True,
                "asset_bytes_status": ASSET_BYTES_STATUS_PRESENT,
                "asset_path": "assets/items/smile.png",
                "asset_sha256": sha256_bytes(PNG_BYTES),
                "asset_size_bytes": len(PNG_BYTES),
            }
        ]
    }
    archive_path = _write_import_archive_from_payloads(
        tmp_path / "soft-deleted-target.tldw-vnpack",
        pack=pack,
        slots=slots,
        items=items,
        asset_payloads={"assets/items/smile.png": PNG_BYTES},
    )
    preview = await _create_completed_preview(repo, archive_path)
    saver = FakeGeneratedFileSaver()
    unregistered: list[int] = []

    async def unregister(file_id: int, *, hard_delete: bool = False) -> bool:
        unregistered.append(file_id)
        return True

    def delete_target_before_completion(stage: str, _details: dict[str, Any]) -> None:
        if stage == "creating_items":
            repo.soft_delete_pack(int(existing_pack["id"]))

    importer = VNPackImporter(
        repo=repo,
        owner_user_id=USER_ID,
        save_vn_asset_image=saver,
        unregister_generated_file=unregister,
    )

    with pytest.raises(ValueError, match="target_pack_not_found"):
        await importer.import_pack(
            preview_id=int(preview["id"]),
            job_id="job-soft-deleted-target",
            trust_mode=TRUST_MODE_TRUSTED_RESTORE,
            target_mode="update_existing",
            character_action="link_existing_character",
            target_character_id=target_character_id,
            target_pack_id=int(existing_pack["id"]),
            conflict_decisions={"confirm_diff_ids": []},
            progress=delete_target_before_completion,
        )

    journal = repo.get_import_journal(1, owner_user_id=USER_ID)
    assert journal is not None
    assert journal["status"] == "failed"
    assert journal["completed_at"] is None
    assert unregistered == [saver.records[0]["id"]]


@pytest.mark.asyncio
async def test_cast_round_trip_rebinds_two_actors_after_interruption(repo, chacha_db, tmp_path, target_character_id):
    """Cross databases and restart with different local IDs without duplicating a file."""
    from tldw_Server_API.app.core.VN_Assets.portability.exporter import VNPackExporter
    from tldw_Server_API.app.core.VN_Assets.portability.models import VNPackExportOptions

    class Files:
        async def get_file_by_id(self, file_id):
            return {
                "id": file_id, "user_id": USER_ID, "source_feature": "vn_assets",
                "source_ref": f"vn_asset_item:{file_id}", "storage_path": f"vn_assets/{file_id}.png",
                "filename": f"{file_id}.png", "mime_type": "image/png",
            }

    source = CharactersRAGDB(str(tmp_path / "source.db"), client_id="source")
    try:
        origin = VNAssetPacksRepository.initialized(source)
        cast = {key: source.add_character_card({"name": key, "description": key}) for key in ("guest", "lead")}
        pack = origin.create_pack(owner_user_id=USER_ID, primary_character_id=cast["lead"], title="Pair", cast=cast)
        for index, key in enumerate(cast, 1):
            slot = origin.create_slot(
                pack_id=pack["id"], asset_type="sprite", slot_key=f"sprite.{key}.neutral",
                labels={"member_key": key, "emotion": "neutral", "pose": "standing"}, required_for_runtime=True,
            )
            origin.create_item(
                pack_id=pack["id"], slot_id=slot["id"], variant_index=0, generated_file_id=index,
                mime_type="image/png", storage_ref=f"vn_assets/{index}.png", review_status="approved",
                generation_job_id="source-job",
            )
        background_key = f"background.{cast['lead']}.day"
        labels = {"matrix": "starter", "primary_character_id": cast["lead"], "slot_name": "day"}
        background = origin.create_slot(
            pack_id=pack["id"], asset_type="background", slot_key=background_key, labels=labels,
        )
        origin.create_slot(
            pack_id=pack["id"], asset_type="depth_companion", slot_key=f"depth_companion.{cast['lead']}.day",
            labels={**labels, "parent_slot_key": background_key}, depends_on_slot_id=background["id"],
            required_for_runtime=False, variant_count=0,
        )
        exporter = VNPackExporter(
            repo=origin, owner_user_id=USER_ID, generated_files_repo=Files(),
            read_generated_file_bytes=lambda _: PNG_BYTES, staging_root=tmp_path / "export",
        )
        archive = await exporter.export_pack(pack_id=pack["id"], options=VNPackExportOptions(strict=True))
    finally:
        source.close_connection()
    guest = chacha_db.add_character_card({"name": "Local guest", "description": "Local"})
    preview = await _create_completed_preview(repo, archive.archive_path)
    assert preview["schema_version"] == "tldw.vnpack.v2"
    saver = FakeGeneratedFileSaver(interruption="after_registration")
    importer = VNPackImporter(repo=repo, owner_user_id=USER_ID, save_vn_asset_image=saver)
    request = {
        "preview_id": preview["id"],
        "job_id": "cast-restore",
        "trust_mode": TRUST_MODE_UNTRUSTED_IMPORT,
        "target_mode": "create_new",
        "character_action": "link_existing_character",
        "target_character_id": target_character_id,
        "target_guest_character_id": guest,
    }
    with pytest.raises(ImportWorkerStopped):
        await importer.import_pack(**request)
    journal = repo.get_import_journal(1, owner_user_id=USER_ID)
    result = await importer.import_pack(**request, journal_id=journal["id"])
    restored = repo.get_pack(result["pack_id"])
    assert json.loads(restored["cast_json"]) == {"lead": target_character_id, "guest": guest}
    assert result["id_maps"]["characters"] == {str(cast["lead"]): target_character_id, str(cast["guest"]): guest}
    slots = repo.list_slots(restored["id"])
    assert {slot["slot_key"]: json.loads(slot["labels_json"])["member_key"] for slot in slots if slot["asset_type"] == "sprite"} == {
        "sprite.lead.neutral": "lead", "sprite.guest.neutral": "guest",
    }
    assert len(saver.records) == 2
    assert [item["review_status"] for item in repo.list_items(restored["id"])] == ["draft", "draft"]
    shared = next(slot for slot in slots if slot["asset_type"] == "background")
    depth = next(slot for slot in slots if slot["asset_type"] == "depth_companion")
    assert shared["slot_key"] == f"background.{target_character_id}.day"
    assert depth["depends_on_slot_id"] == shared["id"]
    assert json.loads(depth["labels_json"])["parent_slot_key"] == shared["slot_key"]
    assert all(item["generation_job_id"] is None for item in repo.list_items(restored["id"]))

    from tldw_Server_API.app.core.VN_Assets.worker import VNAssetGenerationWorker

    journal = repo.create_import_journal(
        owner_user_id=USER_ID, preview_id=preview["id"], job_id="123", status="queued", stage="queued",
        trust_mode=TRUST_MODE_TRUSTED_RESTORE, target_mode="create_new",
    )
    repo.create_portability_job(
        owner_user_id=USER_ID, job_id="123", operation="import_commit", status="queued", stage="queued",
        preview_id=preview["id"], import_id=journal["id"],
    )
    worker = VNAssetGenerationWorker(repo=repo, jobs_manager=FakeJobs(), save_vn_asset_image=saver)
    job = {
        "id": 123, "job_type": VN_PACK_IMPORT_COMMIT_JOB_TYPE, "owner_user_id": str(USER_ID),
        "payload": build_pack_import_commit_payload(
            import_id=journal["id"], preview_id=preview["id"], request_id="pair", user_id=USER_ID,
            trust_mode=TRUST_MODE_TRUSTED_RESTORE, target_mode="create_new",
            character_action="link_existing_character", target_character_id=target_character_id,
            target_guest_character_id=guest,
        ),
    }
    trusted = await worker.handle_job_async(job)
    assert repo.get_pack(trusted["pack_id"])["cast_json"] == restored["cast_json"]
    assert [item["review_status"] for item in repo.list_items(trusted["pack_id"])] == ["approved", "approved"]
