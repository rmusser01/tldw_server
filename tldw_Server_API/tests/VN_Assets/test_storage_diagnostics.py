"""Owner isolation and receipt redaction for VN storage diagnostics."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService
from tldw_Server_API.app.core.VN_Assets.storage_diagnostics import storage_diagnostics


@pytest.fixture
def service(tmp_path: Path) -> Iterator[VNAssetPackService]:
    """Create a real per-user DB with retained, live and unrelated packs."""
    db = CharactersRAGDB(str(tmp_path / "ChaChaNotes.db"), client_id="diagnostics")
    try:
        character = db.add_character_card({"name": "Mira", "description": "Archivist"})
        service = VNAssetPackService(db, owner_user_id=42)
        for owner in (42, 42, 77):
            service.repo.create_pack(owner_user_id=owner, primary_character_id=character, title="Private")
        service.repo.soft_delete_pack(1)
        yield service
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_only_matching_live_registrations_contribute(service: VNAssetPackService) -> None:
    """Count each file once, even when other items reference it."""
    repo = service.repo
    records = []
    for file_id, (pack, status) in enumerate(
        [(1, "hidden"), (2, "approved"), (2, "rejected"), (2, "draft"), (3, "approved"), (2, "draft")], 1
    ):
        slot = repo.create_slot(pack_id=pack, slot_key=str(file_id), asset_type="portrait")
        item = repo.create_item(
            pack_id=pack,
            slot_id=slot["id"],
            review_status=status,
            generated_file_id=file_id,
            bytes=999,
        )
        records.append(
            {
                "id": file_id,
                "user_id": 77 if file_id == 3 else 42,
                "source_feature": "vn_assets",
                "source_ref": f"vn_asset_item:{item['id']}",
                "is_deleted": file_id == 4,
                "file_size_bytes": file_id * 10,
                "storage_path": "private.png",
            }
        )
    records[-1]["source_ref"] = "vn_asset_item:999"
    files = AsyncMock()
    files.get_files_by_ids.return_value = records
    result = await storage_diagnostics(service, files)
    files.get_files_by_ids.assert_awaited_once_with([1, 2, 3, 4, 6])
    assert result == {
        "registered_bytes": 30,
        "file_count": 2,
        "by_review_status": {
            "hidden": {"registered_bytes": 10, "file_count": 1},
            "approved": {"registered_bytes": 20, "file_count": 1},
            "rejected": {"registered_bytes": 0, "file_count": 0},
            "draft": {"registered_bytes": 0, "file_count": 0},
        },
        "cleanup_history": [],
    }


@pytest.mark.asyncio
async def test_only_recent_owned_cleanup_summaries(service: VNAssetPackService) -> None:
    """Apply ownership and scope filters before limiting results."""
    for index in range(25):
        service.repo.create_idempotency_record(
            owner_user_id=77 if index == 24 else 42,
            scope="upload" if index == 23 else "vn_asset_cleanup",
            resource_id=f"pack:{3 if index == 22 else 1 + index % 2}",
            idempotency_key=f"private-{index}",
            payload_hash="private",
            response={
                "dry_run": False,
                "files_deleted": index,
                "reclaimed_bytes": 20,
                "blocked_count": 1,
                "cleanup_blocked": [{"path": "private"}],
                "failed_step": {"item_id": 2, "file_id": 3, "stage": "unlink"} if index == 21 else None,
            },
        )
    files = AsyncMock()
    result = await storage_diagnostics(service, files)
    files.get_files_by_ids.assert_not_awaited()
    history = result["cleanup_history"]
    assert [row["files_deleted"] for row in history] == list(range(21, 1, -1))
    assert history[0] == {
        "audit_id": 22,
        "pack_id": 2,
        "status": "partial_failure",
        "updated_at": history[0]["updated_at"],
        "files_deleted": 21,
        "reclaimed_bytes": 20,
        "blocked_count": 1,
    }
    assert history[1]["status"] == "completed"


@pytest.mark.asyncio
async def test_unfinished_receipt_and_shared_file_across_pages(
    service: VNAssetPackService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A duplicate file pointer on a later page does not inflate totals."""
    monkeypatch.setattr("tldw_Server_API.app.core.VN_Assets.storage_diagnostics._PAGE_SIZE", 1)
    repo = service.repo
    repo.claim_idempotency_record(
        owner_user_id=42,
        scope="vn_asset_cleanup",
        resource_id="pack:2",
        idempotency_key="pending",
        payload_hash="private",
    )
    slot = repo.create_slot(pack_id=2, slot_key="portrait", asset_type="portrait")
    item = repo.create_item(pack_id=2, slot_id=slot["id"], generated_file_id=8)
    repo.create_item(pack_id=2, slot_id=slot["id"], variant_index=1, generated_file_id=8)
    files = AsyncMock()
    files.get_files_by_ids.return_value = [
        {
            "id": 8,
            "user_id": 42,
            "source_feature": "vn_assets",
            "source_ref": f"vn_asset_item:{item['id']}",
            "file_size_bytes": 30,
        }
    ]
    result = await storage_diagnostics(service, files)
    assert files.get_files_by_ids.await_count == 2
    assert result["file_count"] == 1
    assert result["registered_bytes"] == 30
    assert result["cleanup_history"][0]["status"] == "in_progress"
    assert result["cleanup_history"][0]["reclaimed_bytes"] == 0
