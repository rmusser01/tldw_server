from __future__ import annotations

import asyncio as real_asyncio
import hashlib
import json
from datetime import datetime, timedelta, timezone
from os import utime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import vn_assets as vn_assets_endpoint
from tldw_Server_API.app.api.v1.endpoints.vn_assets import router as vn_assets_router
from tldw_Server_API.app.api.v1.schemas.storage_schemas import GeneratedFile
from tldw_Server_API.app.api.v1.schemas.vn_asset_schemas import (
    VNAssetCleanupRequest,
    VNAssetPackCreate,
    VNAssetReviewRequest,
)
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.DB_Management.VNPlay_DB import VNPlayRepository
from tldw_Server_API.app.core.DB_Management.VNScripts_DB import VNScriptsRepository
from tldw_Server_API.app.core.VN_Assets import service as vn_asset_service
from tldw_Server_API.app.core.VN_Assets.cleanup_blockers import VNAssetCleanupBlockerProvider
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService
from tldw_Server_API.app.core.VN_Platform.idempotency import canonical_multipart_payload_hash, canonical_payload_hash

USER_ID = 42
PNG_BYTES = b"\x89PNG\r\n\x1a\nvn-asset-test"
VALID_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR"
    b"\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00"
    b"\x1f\x15\xc4\x89"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


class FakeStorageService:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.records: dict[str, dict[str, Any]] = {}

    async def get_vn_generated_file(self, *, user_id: int, source_ref: str) -> dict[str, Any] | None:
        """Return an owned registration only when its stored bytes are valid."""
        from tldw_Server_API.app.core.VN_Assets.storage import resolve_vn_asset_storage_path

        record = self.records.get(source_ref)
        if record is None or record["user_id"] != user_id:
            return None
        path = resolve_vn_asset_storage_path(user_id=user_id, storage_path=record["storage_path"])
        if not path.is_file() or path.stat().st_size != record["file_size_bytes"]:
            raise RuntimeError("Registered VN file has missing or invalid bytes")
        return record

    async def register_generated_file(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        record = {"id": 901, "is_deleted": False, **kwargs}
        self.records[kwargs["source_ref"]] = record
        return record


class FakeGeneratedFilesRepo:
    def __init__(self) -> None:
        self.records: dict[int, dict[str, Any]] = {}
        self.accessed_ids: list[int] = []
        self.hard_deleted_ids: list[int] = []

    async def get_file_by_id(self, file_id: int) -> dict[str, Any] | None:
        return self.records.get(file_id)

    async def get_files_by_ids(self, file_ids: list[int]) -> list[dict[str, Any]]:
        return [self.records[file_id] for file_id in file_ids if file_id in self.records]

    async def list_files(
        self, *, user_id: int, source_feature: str, offset: int, limit: int,
    ) -> tuple[list[dict[str, Any]], int]:
        records = [
            record for record in self.records.values()
            if record["user_id"] == user_id and record["source_feature"] == source_feature and not record["is_deleted"]
        ]
        return records[offset:offset + limit], len(records)

    async def registered_storage_paths(self, *, user_id: int, storage_paths: list[str]) -> set[str]:
        return {
            record["storage_path"] for record in self.records.values()
            if record["user_id"] == user_id and record["storage_path"] in storage_paths
        }

    async def update_accessed_at(self, file_id: int) -> None:
        self.accessed_ids.append(file_id)

    async def hard_delete_file(self, file_id: int) -> bool:
        self.hard_deleted_ids.append(file_id)
        self.records.pop(file_id, None)
        return True


@pytest.fixture
def chacha_db(tmp_path: Path) -> CharactersRAGDB:
    database = CharactersRAGDB(str(tmp_path / "ChaChaNotes.db"), client_id="vn-assets-storage-test")
    yield database
    database.close_connection()


@pytest.fixture
def character_id(chacha_db: CharactersRAGDB) -> int:
    return chacha_db.add_character_card(
        {
            "name": "Mira",
            "description": "A careful archivist.",
            "personality": "Patient and exacting.",
            "scenario": "Cataloging an orbital library.",
        }
    )


@pytest.fixture
def fake_generated_files_repo() -> FakeGeneratedFilesRepo:
    return FakeGeneratedFilesRepo()


@pytest.fixture
def outputs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "outputs"
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda user_id: path))
    return path


@pytest.fixture
def client(
    chacha_db: CharactersRAGDB,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> TestClient:
    app = FastAPI()
    app.include_router(vn_assets_router, prefix="/api/v1/vn")

    async def override_user() -> User:
        return User(id=USER_ID, username="vn-storage-user")

    async def override_chacha_db() -> CharactersRAGDB:
        return chacha_db

    async def override_generated_files_repo() -> FakeGeneratedFilesRepo:
        return fake_generated_files_repo

    async def override_storage_service() -> SimpleNamespace:
        async def unregister_generated_file(file_id: int, hard_delete: bool = False) -> bool:
            if not hard_delete:
                return False
            return await fake_generated_files_repo.hard_delete_file(file_id)

        return SimpleNamespace(unregister_generated_file=unregister_generated_file)

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_chacha_db_for_user] = override_chacha_db
    generated_files_repo_dep = getattr(vn_assets_endpoint, "_generated_files_repo", None)
    if generated_files_repo_dep is not None:
        app.dependency_overrides[generated_files_repo_dep] = override_generated_files_repo
    storage_service_dep = getattr(vn_assets_endpoint, "_storage_service", None)
    if storage_service_dep is not None:
        app.dependency_overrides[storage_service_dep] = override_storage_service
    return TestClient(app)


@pytest.fixture
def asset_with_generated_file(
    chacha_db: CharactersRAGDB,
    character_id: int,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    outputs_dir: Path,
) -> SimpleNamespace:
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    pack = service.create_pack(VNAssetPackCreate(title="Storage Pack", primary_character_id=character_id))
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]
    repo = VNAssetPacksRepository.initialized(chacha_db)
    item = repo.create_item(
        pack_id=pack.id,
        slot_id=slot.id,
        variant_index=0,
        generated_file_id=700,
        mime_type="image/png",
    )
    storage_path = "vn_assets/fixture.png"
    file_path = outputs_dir / storage_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_bytes(PNG_BYTES)
    fake_generated_files_repo.records[700] = {
        "id": 700,
        "user_id": USER_ID,
        "filename": "fixture.png",
        "original_filename": "fixture.png",
        "storage_path": storage_path,
        "mime_type": "image/png",
        "file_size_bytes": len(PNG_BYTES),
        "source_feature": "vn_assets",
        "source_ref": f"vn_asset_item:{item['id']}",
        "is_deleted": False,
    }
    return SimpleNamespace(pack_id=pack.id, slot_id=slot.id, item_id=item["id"], file_id=700)


@pytest.mark.asyncio
async def test_save_vn_asset_image_registers_vn_source_feature(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.AuthNZ.repos import generated_files_repo
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.Storage import generated_file_helpers

    outputs_dir = tmp_path / "outputs"
    fake_service = FakeStorageService()

    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda user_id: outputs_dir))

    async def fake_get_storage_service() -> FakeStorageService:
        return fake_service

    monkeypatch.setattr(generated_file_helpers, "get_storage_service", fake_get_storage_service)

    record = await generated_file_helpers.save_and_register_vn_asset_image(
        user_id=1,
        image_bytes=PNG_BYTES,
        image_format="png",
        pack_id=10,
        item_id=20,
        asset_type="sprite",
        labels={"expression": "happy"},
        check_quota=False,
    )

    assert generated_files_repo.SOURCE_FEATURE_VN_ASSETS in generated_files_repo.VALID_SOURCE_FEATURES
    assert record["source_feature"] == "vn_assets"
    assert record["source_ref"] == "vn_asset_item:20"
    assert record["folder_tag"] == "vn-assets/10"
    assert record["file_category"] == "image"
    assert record["mime_type"] == "image/png"
    assert record["tags"] == [
        "vn_pack:10",
        "vn_item:20",
        "asset_type:sprite",
        "label:expression:happy",
    ]
    assert record["check_quota"] is False
    assert (outputs_dir / record["storage_path"]).read_bytes() == PNG_BYTES


@pytest.mark.asyncio
async def test_save_vn_asset_image_cleans_file_when_storage_service_lookup_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.Storage import generated_file_helpers

    outputs_dir = tmp_path / "outputs"
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda user_id: outputs_dir))

    async def fail_get_storage_service() -> Any:
        raise RuntimeError("storage unavailable")

    monkeypatch.setattr(generated_file_helpers, "get_storage_service", fail_get_storage_service)

    with pytest.raises(RuntimeError, match="storage unavailable"):
        await generated_file_helpers.save_and_register_vn_asset_image(
            user_id=1,
            image_bytes=PNG_BYTES,
            image_format="png",
            pack_id=10,
            item_id=20,
            asset_type="sprite",
        )

    assert [path for path in outputs_dir.glob("**/*") if path.is_file()] == []


def test_storage_schema_accepts_vn_assets_source_feature() -> None:
    now = datetime.now(timezone.utc)

    file_record = GeneratedFile(
        id=700,
        uuid="vn-file-uuid",
        user_id=USER_ID,
        filename="fixture.png",
        storage_path="vn_assets/fixture.png",
        created_at=now,
        updated_at=now,
        file_category="image",
        source_feature="vn_assets",
    )

    assert file_record.source_feature == "vn_assets"


def test_unlink_vn_asset_storage_file_treats_delete_race_as_missing(
    outputs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.VN_Assets.storage import unlink_vn_asset_storage_file

    file_path = outputs_dir / "vn_assets" / "race.png"
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_bytes(PNG_BYTES)

    def race_unlink(self: Path) -> None:
        raise FileNotFoundError(str(self))

    monkeypatch.setattr(Path, "unlink", race_unlink)

    assert unlink_vn_asset_storage_file(user_id=USER_ID, storage_path="vn_assets/race.png") is False


def test_content_endpoint_streams_owned_generated_file(
    client: TestClient,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    response = client.get(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/items/"
        f"{asset_with_generated_file.item_id}/content"
    )

    assert response.status_code == 200
    assert response.content == PNG_BYTES
    assert response.headers["content-type"].startswith("image/png")
    assert fake_generated_files_repo.accessed_ids == [asset_with_generated_file.file_id]


def test_content_endpoint_streams_documented_octet_stream(
    client: TestClient,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    record = fake_generated_files_repo.records[asset_with_generated_file.file_id]
    record["mime_type"] = "application/octet-stream"
    record["filename"] = "fixture.bin"
    record["original_filename"] = "fixture.bin"

    response = client.get(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/items/"
        f"{asset_with_generated_file.item_id}/content"
    )

    assert response.status_code == 200
    assert response.content == PNG_BYTES
    assert response.headers["content-type"].startswith("application/octet-stream")
    assert fake_generated_files_repo.accessed_ids == [asset_with_generated_file.file_id]


def test_content_endpoint_denies_cross_user_generated_file(
    client: TestClient,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    fake_generated_files_repo.records[asset_with_generated_file.file_id]["user_id"] = 7

    response = client.get(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/items/"
        f"{asset_with_generated_file.item_id}/content"
    )

    assert response.status_code == 404
    assert fake_generated_files_repo.accessed_ids == []


def test_content_endpoint_rejects_storage_path_escape(
    client: TestClient,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    fake_generated_files_repo.records[asset_with_generated_file.file_id]["storage_path"] = "../fixture.png"

    response = client.get(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/items/"
        f"{asset_with_generated_file.item_id}/content"
    )

    assert response.status_code == 404
    assert fake_generated_files_repo.accessed_ids == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_feature", "chat"),
        ("source_ref", "vn_asset_item:999999"),
        ("is_deleted", True),
    ],
)
def test_content_endpoint_rejects_invalid_generated_file_provenance(
    client: TestClient,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    field: str,
    value: object,
) -> None:
    fake_generated_files_repo.records[asset_with_generated_file.file_id][field] = value

    response = client.get(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/items/"
        f"{asset_with_generated_file.item_id}/content"
    )

    assert response.status_code == 404
    assert fake_generated_files_repo.accessed_ids == []


def test_content_endpoint_rejects_disallowed_media_type_before_serving(
    client: TestClient,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    fake_generated_files_repo.records[asset_with_generated_file.file_id]["mime_type"] = "text/plain"

    response = client.get(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/items/"
        f"{asset_with_generated_file.item_id}/content"
    )

    assert response.status_code == 404
    assert fake_generated_files_repo.accessed_ids == []


def test_preview_endpoint_uses_same_owned_image_validation_as_content(
    client: TestClient,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    response = client.get(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/items/"
        f"{asset_with_generated_file.item_id}/preview"
    )

    assert response.status_code == 200
    assert response.content == PNG_BYTES
    assert response.headers["content-type"].startswith("image/png")
    assert fake_generated_files_repo.accessed_ids == [asset_with_generated_file.file_id]


def test_preview_endpoint_rejects_octet_stream_content(
    client: TestClient,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    fake_generated_files_repo.records[asset_with_generated_file.file_id]["mime_type"] = (
        "application/octet-stream"
    )

    response = client.get(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/items/"
        f"{asset_with_generated_file.item_id}/preview"
    )

    assert response.status_code == 404
    assert fake_generated_files_repo.accessed_ids == []


def test_content_endpoint_blocks_policy_denied_item_before_touching_file(
    client: TestClient,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    fake_generated_files_repo.records[asset_with_generated_file.file_id]["policy_blocked"] = True

    response = client.get(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/items/"
        f"{asset_with_generated_file.item_id}/content"
    )

    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "policy_blocked"
    assert fake_generated_files_repo.accessed_ids == []


@pytest.mark.asyncio
async def test_cleanup_dry_run_does_not_delete_files(
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    outputs_dir: Path,
) -> None:
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    service.review_item(
        asset_with_generated_file.item_id,
        VNAssetReviewRequest(review_status="rejected"),
    )

    response = await service.cleanup_pack(
        asset_with_generated_file.pack_id,
        VNAssetCleanupRequest(dry_run=True, statuses=["rejected"]),
        files_repo=fake_generated_files_repo,
    )

    assert response.files_would_delete == 1
    assert response.files_deleted == 0
    assert response.reclaimed_bytes == len(PNG_BYTES)
    assert fake_generated_files_repo.hard_deleted_ids == []
    assert fake_generated_files_repo.records[asset_with_generated_file.file_id]["is_deleted"] is False
    assert (outputs_dir / "vn_assets/fixture.png").read_bytes() == PNG_BYTES
    item = service.get_item_for_pack(asset_with_generated_file.pack_id, asset_with_generated_file.item_id)
    assert item.generated_file_id == asset_with_generated_file.file_id


@pytest.mark.asyncio
async def test_cleanup_executes_rejected_file_delete_and_removes_item(
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    outputs_dir: Path,
) -> None:
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    service.review_item(
        asset_with_generated_file.item_id,
        VNAssetReviewRequest(review_status="rejected"),
    )

    response = await service.cleanup_pack(
        asset_with_generated_file.pack_id,
        VNAssetCleanupRequest(dry_run=False, statuses=["rejected"]),
        files_repo=fake_generated_files_repo,
    )

    assert response.files_would_delete == 1
    assert response.files_deleted == 1
    assert response.removed_item_ids == [asset_with_generated_file.item_id]
    assert response.reclaimed_bytes == len(PNG_BYTES)
    assert fake_generated_files_repo.hard_deleted_ids == [asset_with_generated_file.file_id]
    assert not (outputs_dir / "vn_assets/fixture.png").exists()
    assert service.repo.get_item(asset_with_generated_file.item_id) is None


@pytest.mark.asyncio
async def test_cleanup_requires_confirmation_for_approved_assets(
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    service.review_item(
        asset_with_generated_file.item_id,
        VNAssetReviewRequest(review_status="approved"),
    )

    with pytest.raises(ValueError, match="cleanup_confirmation_required"):
        await service.cleanup_pack(
            asset_with_generated_file.pack_id,
            VNAssetCleanupRequest(
                dry_run=False,
                statuses=["approved"],
                include_approved=True,
            ),
            files_repo=fake_generated_files_repo,
        )


@pytest.mark.asyncio
async def test_cleanup_skips_generated_file_referenced_by_another_item(
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    outputs_dir: Path,
) -> None:
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    service.review_item(
        asset_with_generated_file.item_id,
        VNAssetReviewRequest(review_status="rejected"),
    )
    repo = VNAssetPacksRepository.initialized(chacha_db)
    repo.create_item(
        pack_id=asset_with_generated_file.pack_id,
        slot_id=asset_with_generated_file.slot_id,
        variant_index=1,
        generated_file_id=asset_with_generated_file.file_id,
        mime_type="image/png",
        review_status="draft",
    )

    response = await service.cleanup_pack(
        asset_with_generated_file.pack_id,
        VNAssetCleanupRequest(dry_run=False, statuses=["rejected"]),
        files_repo=fake_generated_files_repo,
    )

    assert response.files_would_delete == 0
    assert response.files_deleted == 0
    assert response.skipped_file_ids == [asset_with_generated_file.file_id]
    assert fake_generated_files_repo.hard_deleted_ids == []
    assert (outputs_dir / "vn_assets/fixture.png").exists()


class BlockingCleanupProvider:
    async def find_blockers(
        self,
        *,
        pack_id: int,
        owner_user_id: int,
        candidates: list[dict[str, Any]],
    ) -> dict[int, list[dict[str, str]]]:
        assert pack_id > 0
        assert owner_user_id == USER_ID
        return {
            int(candidate["generated_file_id"]): [
                {
                    "code": "active_vn_session",
                    "message": "File is still referenced by an active VN session.",
                }
            ]
            for candidate in candidates
        }


@pytest.mark.asyncio
async def test_cleanup_skips_blocked_generated_files_from_pluggable_provider(
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    outputs_dir: Path,
) -> None:
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    service.review_item(
        asset_with_generated_file.item_id,
        VNAssetReviewRequest(review_status="rejected"),
    )

    response = await service.cleanup_pack(
        asset_with_generated_file.pack_id,
        VNAssetCleanupRequest(dry_run=False, statuses=["rejected"]),
        files_repo=fake_generated_files_repo,
        blocker_provider=BlockingCleanupProvider(),
    )

    assert response.files_would_delete == 0
    assert response.files_deleted == 0
    assert response.blocked_count == 1
    assert response.skipped_file_ids == [asset_with_generated_file.file_id]
    assert response.cleanup_blocked == [
        {
            "item_id": asset_with_generated_file.item_id,
            "file_id": asset_with_generated_file.file_id,
            "blockers": [
                {
                    "code": "active_vn_session",
                    "message": "File is still referenced by an active VN session.",
                }
            ],
        }
    ]
    assert fake_generated_files_repo.hard_deleted_ids == []
    assert (outputs_dir / "vn_assets/fixture.png").exists()


@pytest.mark.asyncio
async def test_cleanup_skips_generated_files_referenced_by_published_script_manifest(
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    outputs_dir: Path,
) -> None:
    scripts_repo = VNScriptsRepository.initialized(chacha_db)
    script = scripts_repo.create_script(
        owner_user_id=USER_ID,
        title="Published route",
        primary_asset_pack_id=asset_with_generated_file.pack_id,
        policy_profile_id="local_default",
        generation_profile_id="story_default",
        status="published",
    )
    scripts_repo.create_manifest_snapshot(
        owner_user_id=USER_ID,
        script_id=int(script["id"]),
        asset_pack_id=asset_with_generated_file.pack_id,
        version_id=1,
        manifest={
            "assets": {
                "sprites": [
                    {
                        "item_id": asset_with_generated_file.item_id,
                        "generated_file_id": asset_with_generated_file.file_id,
                    }
                ]
            }
        },
        manifest_hash="manifest-hash",
    )
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    service.review_item(
        asset_with_generated_file.item_id,
        VNAssetReviewRequest(review_status="rejected"),
    )

    response = await service.cleanup_pack(
        asset_with_generated_file.pack_id,
        VNAssetCleanupRequest(dry_run=False, statuses=["rejected"]),
        files_repo=fake_generated_files_repo,
        blocker_provider=VNAssetCleanupBlockerProvider(chacha_db),
    )

    assert response.files_deleted == 0
    assert response.blocked_count == 1
    assert response.skipped_file_ids == [asset_with_generated_file.file_id]
    assert response.cleanup_blocked[0]["blockers"][0]["code"] == "published_script_manifest"
    assert fake_generated_files_repo.hard_deleted_ids == []
    assert (outputs_dir / "vn_assets/fixture.png").exists()


@pytest.mark.parametrize("reference", ["background", "depth", "sprite", "none"])
def test_cleanup_checks_live_scene_state_for_the_pack_owner(
    reference: str,
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    outputs_dir: Path,
) -> None:
    asset = asset_with_generated_file
    VNAssetPackService(chacha_db, owner_user_id=USER_ID).review_item(
        asset.item_id, VNAssetReviewRequest(review_status="hidden"),
    )
    play = VNPlayRepository.initialized(chacha_db)
    session_fields = {
        "mode": "freeform",
        "title": "Live scene",
        "primary_character_id": character_id,
        "vn_asset_pack_id": asset.pack_id,
    }
    other = play.create_session(owner_user_id=USER_ID + 1, **session_fields)
    play.set_scene_state(
        session_id=other["id"], owner_user_id=USER_ID + 1,
        current_background_item_id=asset.item_id,
    )
    session = play.create_session(owner_user_id=USER_ID, **session_fields)
    play.set_scene_state(
        session_id=session["id"], owner_user_id=USER_ID,
        current_background_item_id=asset.item_id if reference == "background" else None,
        current_depth_item_id=asset.item_id if reference == "depth" else None,
        active_sprite_items=[{"item_id": asset.item_id}] if reference == "sprite" else [],
    )
    expected_blockers = [] if reference == "none" else [{
        "item_id": asset.item_id,
        "file_id": asset.file_id,
        "blockers": [{
            "code": "vn_play_scene_state",
            "message": f"File is referenced by VN play scene_state {session['id']}.",
        }],
    }]
    url = f"/api/v1/vn/vn-assets/packs/{asset.pack_id}/cleanup"
    preview = client.post(url, json={"dry_run": True, "statuses": ["hidden"]})
    assert preview.status_code == 200, preview.text
    assert preview.json()["cleanup_blocked"] == expected_blockers
    assert preview.json()["files_would_delete"] == (1 if reference == "none" else 0)
    assert (outputs_dir / "vn_assets/fixture.png").is_file()

    cleanup = client.post(url, json={
        "dry_run": False, "statuses": ["hidden"], "idempotency_key": "scene-state-cleanup",
    })
    assert cleanup.status_code == 200, cleanup.text
    assert cleanup.json()["cleanup_blocked"] == expected_blockers
    assert cleanup.json()["files_deleted"] == (1 if reference == "none" else 0)
    assert fake_generated_files_repo.hard_deleted_ids == ([asset.file_id] if reference == "none" else [])
    assert (outputs_dir / "vn_assets/fixture.png").is_file() == (reference != "none")


def test_cleanup_endpoint_dry_run(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    service.review_item(
        asset_with_generated_file.item_id,
        VNAssetReviewRequest(review_status="hidden"),
    )

    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/cleanup",
        json={"dry_run": True, "statuses": ["hidden"]},
    )

    assert response.status_code == 200
    assert response.json()["files_would_delete"] == 1
    assert fake_generated_files_repo.hard_deleted_ids == []
    history = client.get(f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/cleanup/history")
    assert history.status_code == 200
    assert history.json()["entries"] == []


@pytest.mark.parametrize(
    ("review_status", "age_days", "eligible"),
    [
        ("rejected", 29, False),
        ("rejected", 30, True),
        ("hidden", 6, False),
        ("hidden", 7, True),
        ("approved", 45, False),
        ("draft", 45, False),
        ("hidden", None, False),
    ],
)
def test_retention_preview_applies_age_and_review_policy(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    review_status: str,
    age_days: int | None,
    eligible: bool,
) -> None:
    item_id = asset_with_generated_file.item_id
    repo = VNAssetPacksRepository.initialized(chacha_db)
    repo.update_item_review(item_id, review_status=review_status, preferred=False)
    old = datetime.now(timezone.utc) - timedelta(days=60)
    updated = (datetime.now(timezone.utc) - timedelta(days=age_days)).isoformat() if age_days is not None else "invalid"
    with chacha_db.transaction() as conn:
        conn.execute("UPDATE vn_asset_items SET created_at = ?, updated_at = ? WHERE id = ?", (old.isoformat(), updated, item_id))

    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/cleanup",
        json={"retention_only": True, "statuses": [review_status]},
    )

    assert response.status_code == 200
    assert response.json()["candidate_item_ids"] == ([item_id] if eligible else [])
    assert response.json()["files_would_delete"] == int(eligible)
    assert fake_generated_files_repo.hard_deleted_ids == []


@pytest.mark.parametrize("operation", ["generation", "export", "import"])
def test_retention_preview_defers_active_pack_work(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    operation: str,
) -> None:
    repo = VNAssetPacksRepository.initialized(chacha_db)
    pack_id = asset_with_generated_file.pack_id
    if operation == "generation":
        repo.create_batch(pack_id=pack_id, requested_by_user_id=USER_ID, status="processing")
    elif operation == "export":
        repo.create_portability_job(
            owner_user_id=USER_ID, job_id="export", operation="export", status="queued", stage="queued", pack_id=pack_id,
        )
    else:
        preview = repo.create_import_preview(
            owner_user_id=USER_ID, job_id="preview", status="completed", archive_path="staged.tldw-vnpack",
        )
        repo.create_import_journal(
            owner_user_id=USER_ID, preview_id=preview["id"], job_id="import", status="queued", stage="queued",
            trust_mode="trusted_restore", target_mode="update_existing",
        )

    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/cleanup", json={"retention_only": True},
    )

    assert response.status_code == 200
    assert response.json()["retention_deferred"] is True
    assert response.json()["candidate_item_ids"] == []


def test_retention_mode_cannot_execute_cleanup(
    client: TestClient, asset_with_generated_file: SimpleNamespace, fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/cleanup",
        json={"dry_run": False, "retention_only": True, "idempotency_key": "retention-conflict"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "retention_preview_requires_dry_run"
    assert fake_generated_files_repo.hard_deleted_ids == []


def test_cleanup_replays_receipt_created_before_retention_preview(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    pack_id = asset_with_generated_file.pack_id
    payload = {"dry_run": False, "statuses": ["rejected"], "idempotency_key": "old-cleanup"}
    old_request = VNAssetCleanupRequest.model_validate(payload).model_dump(
        mode="json", exclude={"idempotency_key", "retention_only"},
    )
    VNAssetPacksRepository.initialized(chacha_db).create_idempotency_record(
        owner_user_id=USER_ID, scope="vn_asset_cleanup", resource_id=f"pack:{pack_id}",
        idempotency_key="old-cleanup", payload_hash=canonical_payload_hash({"pack_id": pack_id, "request": old_request}),
        response={"dry_run": False, "files_deleted": 2},
    )

    response = client.post(f"/api/v1/vn/vn-assets/packs/{pack_id}/cleanup", json=payload)

    assert response.status_code == 200
    assert response.json()["files_deleted"] == 2
    assert fake_generated_files_repo.hard_deleted_ids == []


def _write_orphan_scan_fixture(outputs_dir: Path, item_id: int, *, age_hours: int = 48) -> str:
    ref = f"vn_assets/2025/10/01/vn_asset_{item_id}_20251001_120000_abcdef012345.png"
    path = outputs_dir / ref
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PNG_BYTES)
    timestamp = (datetime.now(timezone.utc) - timedelta(hours=age_hours)).timestamp()
    utime(path, (timestamp, timestamp))
    return ref


def test_orphan_report_pages_owned_files_without_flagging_live_or_trashed_paths(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    outputs_dir: Path,
    tmp_path: Path,
) -> None:
    orphan = _write_orphan_scan_fixture(outputs_dir, 8001)
    _write_orphan_scan_fixture(outputs_dir, 8002, age_hours=1)
    trashed = _write_orphan_scan_fixture(outputs_dir, 8003)
    other_feature = _write_orphan_scan_fixture(outputs_dir, 8004)
    owner_item_path = _write_orphan_scan_fixture(outputs_dir, 8005)
    repo = VNAssetPacksRepository.initialized(chacha_db)
    repo.update_item_storage(
        asset_with_generated_file.item_id, storage_ref=owner_item_path,
        generated_file_id=asset_with_generated_file.file_id, mime_type="image/png",
        bytes=len(PNG_BYTES), width=None, height=None,
    )
    for file_id, user_id, storage_path, deleted in (
        (901, 43, orphan, False),
        (902, USER_ID, trashed.replace("/", "\\"), True),
        (903, USER_ID, other_feature, False),
    ):
        fake_generated_files_repo.records[file_id] = {
            "id": file_id, "user_id": user_id, "source_feature": "image_generation",
            "storage_path": storage_path, "is_deleted": deleted,
        }
    symlink = (outputs_dir / orphan).with_name("vn_asset_8006_20251001_120000_abcdef012345.png")
    outside = tmp_path / "elsewhere.png"
    outside.write_bytes(PNG_BYTES)
    symlink.symlink_to(outside)
    endpoint = "/api/v1/vn/vn-assets/storage/orphans"

    findings: list[dict[str, Any]] = []
    for offset, next_offset in ((0, 2), (2, 4), (4, None)):
        response = client.get(endpoint, params={"source": "files", "offset": offset, "limit": 2})
        assert response.status_code == 200
        assert response.json()["next_offset"] == next_offset
        findings.extend(response.json()["findings"])

    assert [(row["kind"], row["storage_ref"], row["bytes"]) for row in findings] == [
        ("unregistered_bytes", orphan, len(PNG_BYTES)),
    ]
    assert all((outputs_dir / path).is_file() for path in [orphan, trashed, other_feature, owner_item_path])
    assert fake_generated_files_repo.hard_deleted_ids == []


def test_orphan_report_separates_missing_and_orphaned_registrations(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    outputs_dir: Path,
    character_id: int,
) -> None:
    ago = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    files = fake_generated_files_repo.records
    files[700]["created_at"] = ago
    (outputs_dir / files[700]["storage_path"]).unlink()
    orphan = _write_orphan_scan_fixture(outputs_dir, 8001)
    runtime = _write_orphan_scan_fixture(outputs_dir, 8002)
    for file_id, item_id, path in ((701, 8001, orphan), (702, 8002, runtime)):
        files[file_id] = {**files[700], "id": file_id, "source_ref": f"vn_asset_item:{item_id}", "storage_path": path}
    scripts = VNScriptsRepository.initialized(chacha_db)
    script = scripts.create_script(
        owner_user_id=USER_ID, title="Published route", primary_asset_pack_id=asset_with_generated_file.pack_id,
        policy_profile_id="local_default", generation_profile_id="story_default", status="published",
    )
    scripts.create_manifest_snapshot(
        owner_user_id=USER_ID, script_id=script["id"], asset_pack_id=asset_with_generated_file.pack_id, version_id=1,
        manifest={"assets": {"sprites": [{"generated_file_id": 702}]}}, manifest_hash="runtime-file",
    )
    repo = VNAssetPacksRepository.initialized(chacha_db)
    missing = repo.create_item(
        pack_id=asset_with_generated_file.pack_id, slot_id=asset_with_generated_file.slot_id,
        variant_index=1, generated_file_id=799,
    )
    trashed = repo.create_item(
        pack_id=asset_with_generated_file.pack_id, slot_id=asset_with_generated_file.slot_id,
        variant_index=2, generated_file_id=703,
    )
    files[703] = {**files[700], "id": 703, "source_ref": f"vn_asset_item:{trashed['id']}", "is_deleted": True}
    foreign = VNAssetPackService(chacha_db, owner_user_id=43).create_pack(
        VNAssetPackCreate(title="Other owner's pack", primary_character_id=character_id),
    )
    foreign_slot = repo.create_slot(pack_id=foreign.id, asset_type="sprite", slot_key="foreign")
    foreign_item = repo.create_item(pack_id=foreign.id, slot_id=foreign_slot["id"], generated_file_id=798)
    with chacha_db.transaction() as conn:
        conn.execute(
            "UPDATE vn_asset_items SET updated_at = ? WHERE id IN (?, ?, ?)",
            (ago, missing["id"], trashed["id"], foreign_item["id"]),
        )
    endpoint = "/api/v1/vn/vn-assets/storage/orphans"
    registrations = client.get(endpoint, params={"source": "registrations"})
    items = client.get(endpoint, params={"source": "items"})

    assert registrations.status_code == items.status_code == 200
    assert [(row["kind"], row["generated_file_id"]) for row in registrations.json()["findings"]] == [
        ("missing_bytes", 700), ("unreferenced_registration", 701),
    ]
    assert [(row["kind"], row["item_id"]) for row in items.json()["findings"]] == [
        ("missing_registration", missing["id"]),
    ]
    assert (outputs_dir / orphan).exists() and (outputs_dir / runtime).exists()
    assert set(files) == {700, 701, 702, 703}
    assert client.get(endpoint, params={"limit": 101}).status_code == 422
    assert client.get(endpoint, params={"offset": 2**63}).status_code == 422


def test_orphan_report_distinguishes_replaced_files_from_unfinished_item_bindings(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    outputs_dir: Path,
) -> None:
    repo = VNAssetPacksRepository.initialized(chacha_db)
    bound_item = asset_with_generated_file.item_id
    repo.update_item_storage(
        bound_item, generated_file_id=asset_with_generated_file.file_id, storage_ref="vn_assets/fixture.png",
        mime_type="image/png", width=None, height=None, bytes=len(PNG_BYTES),
    )
    replaced_path = _write_orphan_scan_fixture(outputs_dir, bound_item)
    pending = repo.create_item(
        pack_id=asset_with_generated_file.pack_id, slot_id=asset_with_generated_file.slot_id, variant_index=1,
    )
    pending_path = _write_orphan_scan_fixture(outputs_dir, pending["id"])
    published_path = _write_orphan_scan_fixture(outputs_dir, 8001)
    scripts = VNScriptsRepository.initialized(chacha_db)
    script = scripts.create_script(
        owner_user_id=USER_ID, title="Published route", primary_asset_pack_id=asset_with_generated_file.pack_id,
        policy_profile_id="local_default", generation_profile_id="story_default", status="published",
    )
    scripts.create_manifest_snapshot(
        owner_user_id=USER_ID, script_id=script["id"], asset_pack_id=asset_with_generated_file.pack_id,
        version_id=1, manifest={"assets": {"sprites": [{"storage_ref": published_path}]}}, manifest_hash="runtime-path",
    )
    play_path = _write_orphan_scan_fixture(outputs_dir, 8002)
    play = VNPlayRepository.initialized(chacha_db)
    session = play.create_session(
        owner_user_id=USER_ID, mode="freeform", title="Published scene",
        primary_character_id=repo.get_pack(asset_with_generated_file.pack_id)["primary_character_id"],
        vn_asset_pack_id=asset_with_generated_file.pack_id,
    )
    play.append_event(
        session_id=session["id"], owner_user_id=USER_ID, event_type="scene_updated",
        event_payload={"assets": [{"storage_ref": play_path}]},
    )

    response = client.get("/api/v1/vn/vn-assets/storage/orphans", params={"source": "files"})

    assert response.status_code == 200
    assert [row["storage_ref"] for row in response.json()["findings"]] == [replaced_path]
    assert (outputs_dir / pending_path).exists()
    assert (outputs_dir / published_path).exists()
    assert (outputs_dir / play_path).exists()


def test_orphan_report_defers_during_active_owner_storage_work(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    character_id: int,
) -> None:
    repo = VNAssetPacksRepository.initialized(chacha_db)
    other_pack = VNAssetPackService(chacha_db, owner_user_id=43).create_pack(
        VNAssetPackCreate(title="Other owner's pack", primary_character_id=character_id),
    )
    repo.create_batch(pack_id=other_pack.id, requested_by_user_id=43, status="processing")
    endpoint = "/api/v1/vn/vn-assets/storage/orphans"
    assert client.get(endpoint, params={"source": "files"}).json()["scan_deferred"] is False

    repo.create_batch(
        pack_id=asset_with_generated_file.pack_id, requested_by_user_id=USER_ID, status="enqueued",
    )

    response = client.get(endpoint, params={"source": "files"})

    assert response.status_code == 200
    assert response.json()["scan_deferred"] is True
    assert response.json()["findings"] == []


def test_storage_reports_use_scoped_jobs_for_bound_portability_activity(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    character_id: int,
) -> None:
    repo = VNAssetPacksRepository.initialized(chacha_db)
    other_pack = VNAssetPackService(chacha_db, owner_user_id=USER_ID).create_pack(
        VNAssetPackCreate(title="Second pack", primary_character_id=character_id),
    )
    jobs: list[dict[str, Any]] = []

    def list_jobs(*, owner_user_id: str, domain: str, job_type: str, status: str, limit: int) -> list[dict[str, Any]]:
        assert owner_user_id == str(USER_ID) and domain == "vn_assets"
        return [job for job in jobs if job["job_type"] == job_type and job["status"] == status][:limit]

    client.app.dependency_overrides[vn_assets_endpoint._job_manager] = lambda: SimpleNamespace(list_jobs=list_jobs)
    first_pack = asset_with_generated_file.pack_id
    repo.create_portability_job(
        owner_user_id=USER_ID, job_id="17", operation="export", status="processing", stage="archive", pack_id=first_pack,
    )
    root = "/api/v1/vn/vn-assets"
    assert client.get(f"{root}/storage/orphans").json()["scan_deferred"] is False

    jobs.append({
        "job_type": "vn_pack_import_commit", "status": "queued",
        "payload": {"target_mode": "update_existing", "target_pack_id": other_pack.id},
    })
    first = client.post(f"{root}/packs/{first_pack}/cleanup", json={"retention_only": True})
    second = client.post(f"{root}/packs/{other_pack.id}/cleanup", json={"retention_only": True})

    assert first.json()["retention_deferred"] is False
    assert second.json()["retention_deferred"] is True
    assert client.get(f"{root}/storage/orphans").json()["scan_deferred"] is True


def test_cleanup_endpoint_replays_same_idempotency_key_and_conflicts_on_different_payload(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    service.review_item(
        asset_with_generated_file.item_id,
        VNAssetReviewRequest(review_status="hidden"),
    )
    payload = {
        "dry_run": False,
        "statuses": ["hidden"],
        "item_ids": [asset_with_generated_file.item_id],
        "confirmation_text": "private-confirmation-input",
        "idempotency_key": "cleanup-pack-1",
    }

    first = client.post(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/cleanup",
        json=payload,
    )
    replay = client.post(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/cleanup",
        json=payload,
    )
    conflict = client.post(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/cleanup",
        json={**payload, "statuses": ["rejected"]},
    )

    assert first.status_code == 200
    assert replay.status_code == 200
    assert replay.json() == first.json()
    assert fake_generated_files_repo.hard_deleted_ids == [asset_with_generated_file.file_id]
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "idempotency_key_conflict"
    assert first.json()["unlinked_file_ids"] == [asset_with_generated_file.file_id]
    history = client.get(f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/cleanup/history")
    assert history.status_code == 200
    entry, = history.json()["entries"]
    assert entry["id"] == first.json()["audit_id"]
    assert entry["owner_user_id"] == USER_ID
    assert entry["pack_id"] == asset_with_generated_file.pack_id
    assert entry["status"] == "completed"
    assert entry["selection"] == {
        "statuses": ["hidden"], "item_ids": [asset_with_generated_file.item_id],
        "include_approved": False, "item_ids_truncated": False,
    }
    assert entry["result"] == first.json()
    assert "cleanup-pack-1" not in history.text
    assert "private-confirmation-input" not in history.text
    assert "vn_assets/fixture.png" not in history.text


def test_cleanup_history_pages_legacy_receipts_and_protects_archived_pack(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
) -> None:
    repo = VNAssetPacksRepository.initialized(chacha_db)
    pack_id = asset_with_generated_file.pack_id
    payload_hash = canonical_payload_hash({
        "pack_id": pack_id,
        "request": VNAssetCleanupRequest(dry_run=False).model_dump(
            mode="json", exclude={"idempotency_key", "retention_only"},
        ),
    })
    receipts = ((USER_ID, "legacy-older", 1), (43, "other-owner", 9), (USER_ID, "legacy-newest", 2))
    for owner, key, deleted in receipts:
        repo.create_idempotency_record(
            owner_user_id=owner, scope="vn_asset_cleanup", resource_id=f"pack:{pack_id}",
            idempotency_key=key, payload_hash=payload_hash, response={"dry_run": False, "files_deleted": deleted},
        )
    repo.soft_delete_pack(pack_id)
    cleanup_endpoint = f"/api/v1/vn/vn-assets/packs/{pack_id}/cleanup"
    endpoint = f"{cleanup_endpoint}/history"

    first = client.get(endpoint, params={"limit": 1})
    assert first.status_code == 200
    newer, = first.json()["entries"]
    assert first.json()["next_before_id"] == newer["id"]
    assert newer["selection"] is None
    assert newer["result"]["files_deleted"] == 2
    second = client.get(endpoint, params={"limit": 1, "before_id": newer["id"]})
    assert second.status_code == 200
    older, = second.json()["entries"]
    assert older["id"] < newer["id"] and older["owner_user_id"] == USER_ID
    assert second.json()["next_before_id"] is None

    replay = client.post(cleanup_endpoint, json={"dry_run": False, "idempotency_key": "legacy-newest"})
    assert replay.status_code == 200
    assert replay.json()["files_deleted"] == 2
    assert fake_generated_files_repo.hard_deleted_ids == []

    async def other_user() -> User:
        return User(id=43, username="other-owner")

    client.app.dependency_overrides[get_request_user] = other_user
    assert client.get(endpoint).status_code == 404


def test_cleanup_history_shows_claim_interrupted_before_first_checkpoint(
    client: TestClient, chacha_db: CharactersRAGDB, asset_with_generated_file: SimpleNamespace,
) -> None:
    repo = VNAssetPacksRepository.initialized(chacha_db)
    pack_id = asset_with_generated_file.pack_id
    key = "interrupted-before-planning"
    request = VNAssetCleanupRequest(dry_run=False, idempotency_key=key)
    payload_hash = canonical_payload_hash({
        "pack_id": pack_id,
        "request": request.model_dump(mode="json", exclude={"idempotency_key", "retention_only"}),
    })
    receipt, claimed = repo.claim_idempotency_record(
        owner_user_id=USER_ID, scope="vn_asset_cleanup", resource_id=f"pack:{pack_id}",
        idempotency_key=key, payload_hash=payload_hash,
    )
    assert claimed
    endpoint = f"/api/v1/vn/vn-assets/packs/{pack_id}/cleanup"

    history = client.get(f"{endpoint}/history")

    assert history.status_code == 200
    entry, = history.json()["entries"]
    assert entry["id"] == receipt["id"]
    assert entry["status"] == "in_progress"
    assert entry["result"] is None and entry["selection"] is None
    replay = client.post(endpoint, json=request.model_dump(mode="json"))
    assert replay.status_code == 409
    assert replay.json()["detail"]["code"] == "idempotency_key_in_progress"


@pytest.mark.parametrize("auth_kind", ["user", "api_key"])
def test_cleanup_history_enforces_per_user_rate_limit(
    client: TestClient,
    asset_with_generated_file: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    auth_kind: str,
) -> None:
    """Cleanup history populates request auth before applying its per-user catalog rate limit."""
    from tldw_Server_API.app.api.v1.API_Deps import auth_deps
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal

    async def authenticated_user(request: Request) -> User:
        request.state.user_id = USER_ID
        request.state.auth = AuthContext(principal=AuthPrincipal(kind=auth_kind, user_id=USER_ID))
        return User(id=USER_ID, username="vn-storage-user")

    async def _fetchone(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _fetchall(*_args: Any, **_kwargs: Any) -> list[Any]:
        return []

    async def no_custom_limits() -> SimpleNamespace:
        return SimpleNamespace(pool=True, fetchone=_fetchone, fetchall=_fetchall)

    calls: list[dict[str, Any]] = []

    def deny_token(**kwargs: Any) -> tuple[bool, int]:
        calls.append(kwargs)
        return False, 30

    monkeypatch.setattr(auth_deps, "_consume_auth_deps_fallback_rate_token", deny_token)
    client.app.dependency_overrides[get_request_user] = authenticated_user
    client.app.dependency_overrides[auth_deps.get_db_pool] = no_custom_limits

    response = client.get(
        f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/cleanup/history"
    )

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "30"
    assert len(calls) == 1
    assert calls[0]["dependency"] == "rbac_rate_limit:vn_assets.cleanup_history"
    assert calls[0]["identifier"] == f"user:{USER_ID}:vn_assets.cleanup_history"
    assert calls[0]["limit"] > 0
    assert calls[0]["burst"] > 0


def test_cleanup_rejected_confirmation_leaves_no_history_entry(
    client: TestClient, asset_with_generated_file: SimpleNamespace,
) -> None:
    endpoint = f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/cleanup"
    result = client.post(endpoint, json={
        "dry_run": False,
        "statuses": ["approved"],
        "include_approved": True,
        "idempotency_key": "missing-confirmation",
    })

    assert result.status_code == 400
    assert result.json()["detail"] == "cleanup_confirmation_required"
    assert client.get(f"{endpoint}/history").json()["entries"] == []


def test_cleanup_audit_bounds_retained_selection_without_limiting_cleanup(
    client: TestClient, chacha_db: CharactersRAGDB, asset_with_generated_file: SimpleNamespace,
) -> None:
    repo = VNAssetPacksRepository.initialized(chacha_db)
    item = asset_with_generated_file
    repo.update_item_review(item.item_id, review_status="hidden", preferred=False)
    endpoint = f"/api/v1/vn/vn-assets/packs/{item.pack_id}/cleanup"
    other_ids = list(range(1001, 1301))

    response = client.post(endpoint, json={
        "dry_run": False,
        "idempotency_key": "large-selection",
        "statuses": ["rejected"],
        "item_statuses": ["hidden", "hidden"],
        "item_ids": [*other_ids, item.item_id],
    })

    assert response.status_code == 200
    assert response.json()["removed_item_ids"] == [item.item_id]
    entry, = client.get(f"{endpoint}/history").json()["entries"]
    assert entry["selection"] == {
        "statuses": ["hidden"], "item_ids": other_ids,
        "include_approved": False, "item_ids_truncated": True,
    }


@pytest.mark.parametrize("failure_stage", ["resolve_path", "unlink"])
def test_cleanup_audit_preserves_partial_effects_and_replays_the_failure(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    outputs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    repo = VNAssetPacksRepository.initialized(chacha_db)
    pack_id = asset_with_generated_file.pack_id
    first_id = asset_with_generated_file.item_id
    first_file_id = asset_with_generated_file.file_id
    second_file_id = first_file_id + 1
    second_path = "vn_assets/second.png"
    second = repo.create_item(
        pack_id=pack_id, slot_id=asset_with_generated_file.slot_id, variant_index=1,
        generated_file_id=second_file_id, mime_type="image/png",
    )
    for item_id in (first_id, second["id"]):
        repo.update_item_review(item_id, review_status="rejected", preferred=False)
    (outputs_dir / second_path).write_bytes(PNG_BYTES)
    fake_generated_files_repo.records[second_file_id] = {
        **fake_generated_files_repo.records[first_file_id],
        "id": second_file_id, "source_ref": f"vn_asset_item:{second['id']}", "storage_path": second_path,
    }
    function_name = {
        "resolve_path": "resolve_vn_asset_storage_path", "unlink": "unlink_vn_asset_storage_file",
    }[failure_stage]
    operate_on_file = getattr(vn_asset_service, function_name)
    attempted_paths = []

    def fail_second_file(*, user_id: int, storage_path: str) -> Any:
        attempted_paths.append(storage_path)
        if storage_path == second_path:
            raise OSError("private error details")
        return operate_on_file(user_id=user_id, storage_path=storage_path)

    monkeypatch.setattr(vn_asset_service, function_name, fail_second_file)
    endpoint = f"/api/v1/vn/vn-assets/packs/{pack_id}/cleanup"
    payload = {"dry_run": False, "idempotency_key": "partial-cleanup"}

    response = client.post(endpoint, json=payload)
    replay = client.post(endpoint, json=payload)

    assert response.status_code == replay.status_code == 200
    result = response.json()
    assert result == replay.json()
    removed_item_ids = [first_id, second["id"]] if failure_stage == "unlink" else [first_id]
    unregistered_file_ids = [first_file_id, second_file_id] if failure_stage == "unlink" else [first_file_id]
    assert result["files_deleted"] == len(unregistered_file_ids)
    assert result["unregistered_file_ids"] == unregistered_file_ids
    assert result["removed_item_ids"] == removed_item_ids
    assert result["unlinked_file_ids"] == [first_file_id]
    assert result["failed_step"] == {"item_id": second["id"], "file_id": second_file_id, "stage": failure_stage}
    assert fake_generated_files_repo.hard_deleted_ids == unregistered_file_ids
    assert len(attempted_paths) == 2
    assert (outputs_dir / second_path).exists()
    history = client.get(f"{endpoint}/history")
    entry, = history.json()["entries"]
    assert entry["status"] == "partial_failure" and entry["result"] == result
    assert "private error details" not in history.text and second_path not in history.text


@pytest.mark.parametrize("failed_checkpoint", [2, 3])
def test_cleanup_audit_retains_started_claim_when_checkpoint_write_fails(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    monkeypatch: pytest.MonkeyPatch,
    failed_checkpoint: int,
) -> None:
    repo = VNAssetPacksRepository.initialized(chacha_db)
    item_id = asset_with_generated_file.item_id
    file_id = asset_with_generated_file.file_id
    repo.update_item_review(item_id, review_status="rejected", preferred=False)
    save = VNAssetPacksRepository.save_cleanup_checkpoint
    count = 0

    def fail_checkpoint(repository: VNAssetPacksRepository, **kwargs: Any) -> None:
        nonlocal count
        count += 1
        if count == failed_checkpoint:
            raise OSError("audit write interrupted")
        save(repository, **kwargs)

    monkeypatch.setattr(VNAssetPacksRepository, "save_cleanup_checkpoint", fail_checkpoint)
    endpoint = f"/api/v1/vn/vn-assets/packs/{asset_with_generated_file.pack_id}/cleanup"
    payload = {"dry_run": False, "idempotency_key": "interrupted-cleanup"}
    with pytest.raises(OSError, match="audit write interrupted"):
        client.post(endpoint, json=payload)

    entry, = client.get(f"{endpoint}/history").json()["entries"]
    assert entry["status"] == "in_progress"
    assert entry["result"]["removed_item_ids"] == []
    assert entry["active_file"] == ({"item_id": item_id, "file_id": file_id} if failed_checkpoint == 3 else None)
    retry = client.post(endpoint, json=payload)
    assert retry.status_code == 409
    assert retry.json()["detail"]["code"] == "idempotency_key_in_progress"
    assert fake_generated_files_repo.hard_deleted_ids == ([file_id] if failed_checkpoint == 3 else [])


def test_upload_endpoint_creates_draft_uploaded_item(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    outputs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Storage import generated_file_helpers

    fake_service = FakeStorageService()
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    pack = service.create_pack(VNAssetPackCreate(title="Upload Pack", primary_character_id=character_id))
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]

    async def fake_get_storage_service() -> FakeStorageService:
        return fake_service

    monkeypatch.setattr(generated_file_helpers, "get_storage_service", fake_get_storage_service)

    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack.id}/items/upload",
        data={
            "slot_id": str(slot.id),
            "variant_index": "0",
            "idempotency_key": "upload-create-1",
        },
        files={"file": ("sprite.png", VALID_PNG_BYTES, "image/png")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["pack_id"] == pack.id
    assert body["slot_id"] == slot.id
    assert body["variant_index"] == 0
    assert body["review_status"] == "draft"
    assert body["source"] == "uploaded"
    assert body["generated_file_id"] == 901
    assert body["width"] == 1
    assert body["height"] == 1
    assert fake_service.calls[0]["source_feature"] == "vn_assets"
    assert fake_service.calls[0]["source_ref"] == f"vn_asset_item:{body['id']}"
    assert (outputs_dir / fake_service.calls[0]["storage_path"]).read_bytes() == VALID_PNG_BYTES


def test_upload_endpoint_replays_same_idempotency_key_and_conflicts_on_different_file(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    outputs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Storage import generated_file_helpers

    fake_service = FakeStorageService()
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    pack = service.create_pack(VNAssetPackCreate(title="Upload Pack", primary_character_id=character_id))
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]

    async def fake_get_storage_service() -> FakeStorageService:
        return fake_service

    monkeypatch.setattr(generated_file_helpers, "get_storage_service", fake_get_storage_service)

    first = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack.id}/items/upload",
        data={"slot_id": str(slot.id), "variant_index": "0", "idempotency_key": "upload-item-1"},
        files={"file": ("sprite.png", VALID_PNG_BYTES, "image/png")},
    )
    replay = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack.id}/items/upload",
        data={"slot_id": str(slot.id), "variant_index": "0", "idempotency_key": "upload-item-1"},
        files={"file": ("sprite.png", VALID_PNG_BYTES, "image/png")},
    )
    conflict = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack.id}/items/upload",
        data={"slot_id": str(slot.id), "variant_index": "0", "idempotency_key": "upload-item-1"},
        files={"file": ("sprite.png", VALID_PNG_BYTES + b"changed", "image/png")},
    )

    assert first.status_code == 201
    assert replay.status_code == 201
    assert replay.json() == first.json()
    assert len(fake_service.calls) == 1
    assert len(service.repo.list_items(pack.id)) == 1
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "idempotency_key_conflict"


def test_upload_endpoint_in_progress_key_does_not_release_existing_claim(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    pack = service.create_pack(VNAssetPackCreate(title="Upload Pack", primary_character_id=character_id))
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]
    idempotency_key = "upload-in-progress"
    payload_hash = canonical_multipart_payload_hash(
        {
            "pack_id": pack.id,
            "slot_id": slot.id,
            "variant_index": 0,
        },
        file_sha256=hashlib.sha256(VALID_PNG_BYTES).hexdigest(),
        file_size=len(VALID_PNG_BYTES),
        filename="sprite.png",
        content_type="image/png",
    )
    service.repo.claim_idempotency_record(
        owner_user_id=USER_ID,
        scope="vn_asset_item_upload",
        resource_id=f"pack:{pack.id}:slot:{slot.id}",
        idempotency_key=idempotency_key,
        payload_hash=payload_hash,
    )

    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack.id}/items/upload",
        data={"slot_id": str(slot.id), "variant_index": "0", "idempotency_key": idempotency_key},
        files={"file": ("sprite.png", VALID_PNG_BYTES, "image/png")},
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "idempotency_key_in_progress"
    record = service.repo.get_idempotency_record(
        owner_user_id=USER_ID,
        scope="vn_asset_item_upload",
        resource_id=f"pack:{pack.id}:slot:{slot.id}",
        idempotency_key=idempotency_key,
    )
    assert record is not None
    assert record["status"] == "in_progress"
    assert service.repo.list_items(pack.id) == []


def test_upload_endpoint_requires_idempotency_key(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    pack = service.create_pack(VNAssetPackCreate(title="Upload Pack", primary_character_id=character_id))
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]

    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack.id}/items/upload",
        data={"slot_id": str(slot.id), "variant_index": "0"},
        files={"file": ("sprite.png", VALID_PNG_BYTES, "image/png")},
    )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "idempotency_key_required"


def test_upload_endpoint_rejects_oversized_asset_before_storage_registration(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    pack = service.create_pack(VNAssetPackCreate(title="Upload Pack", primary_character_id=character_id))
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]

    monkeypatch.setattr(
        vn_assets_endpoint,
        "_get_vn_asset_upload_max_bytes",
        lambda: len(VALID_PNG_BYTES) - 1,
        raising=False,
    )

    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack.id}/items/upload",
        data={
            "slot_id": str(slot.id),
            "variant_index": "0",
            "idempotency_key": "upload-too-large-1",
        },
        files={"file": ("sprite.png", VALID_PNG_BYTES, "image/png")},
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "vn_asset_upload_too_large"
    assert service.repo.list_items(pack.id) == []


@pytest.mark.parametrize("variant_index", [-1, 1])
def test_upload_endpoint_rejects_invalid_variant_index(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    outputs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant_index: int,
) -> None:
    from tldw_Server_API.app.core.Storage import generated_file_helpers

    fake_service = FakeStorageService()
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    pack = service.create_pack(VNAssetPackCreate(title="Upload Pack", primary_character_id=character_id))
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]

    async def fake_get_storage_service() -> FakeStorageService:
        return fake_service

    monkeypatch.setattr(generated_file_helpers, "get_storage_service", fake_get_storage_service)

    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack.id}/items/upload",
        data={
            "slot_id": str(slot.id),
            "variant_index": str(variant_index),
            "idempotency_key": f"upload-invalid-variant-{variant_index}",
        },
        files={"file": ("sprite.png", VALID_PNG_BYTES, "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "invalid_variant_index"
    assert service.repo.list_items(pack.id) == []
    assert fake_service.calls == []
    assert list(outputs_dir.glob("**/*")) == []


@pytest.mark.asyncio
async def test_upload_item_rolls_back_item_when_storage_registration_fails(
    chacha_db: CharactersRAGDB,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Storage import generated_file_helpers

    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    pack = service.create_pack(VNAssetPackCreate(title="Upload Pack", primary_character_id=character_id))
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]

    async def fail_register(**_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("storage registration failed")

    monkeypatch.setattr(
        generated_file_helpers,
        "save_and_register_vn_asset_image",
        fail_register,
    )

    with pytest.raises(RuntimeError, match="storage registration failed"):
        await service.upload_item(
            pack.id,
            slot_id=slot.id,
            image_bytes=VALID_PNG_BYTES,
            mime_type="image/png",
            variant_index=0,
        )

    assert service.repo.list_items(pack.id) == []


@pytest.mark.asyncio
async def test_cleanup_deletes_item_before_unlinking_file(
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.VN_Assets import service as service_module

    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    service.review_item(
        asset_with_generated_file.item_id,
        VNAssetReviewRequest(review_status="rejected"),
    )
    unlink_calls: list[str] = []

    def fake_unlink_vn_asset_storage_file(*, user_id: int, storage_path: str) -> bool:
        item = service.repo.get_item(asset_with_generated_file.item_id)
        assert item is None
        unlink_calls.append(storage_path)
        return True

    monkeypatch.setattr(
        service_module,
        "unlink_vn_asset_storage_file",
        fake_unlink_vn_asset_storage_file,
    )

    response = await service.cleanup_pack(
        asset_with_generated_file.pack_id,
        VNAssetCleanupRequest(dry_run=False, statuses=["rejected"]),
        files_repo=fake_generated_files_repo,
    )

    assert response.files_deleted == 1
    assert unlink_calls == ["vn_assets/fixture.png"]
    assert service.repo.get_item(asset_with_generated_file.item_id) is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cleanup_completed_v1_preserves_ledger_and_removes_file(
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    outputs_dir: Path,
) -> None:
    """Remove completed V1 storage while preserving a deletion receipt and counters.

    Args:
        chacha_db: Isolated native VN database.
        asset_with_generated_file: Owned asset and registered file identity.
        fake_generated_files_repo: Public storage boundary used by this control.
        outputs_dir: Private physical file root.

    Returns:
        None; asserts deletion, exact retained identity and unchanged counters.
    """
    asset = asset_with_generated_file
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    batch = service.repo.create_batch(
        pack_id=asset.pack_id, requested_by_user_id=USER_ID, total_variants=1,
        recipes=[{"slot_id": asset.slot_id, "variant_index": 0, "recipe": {"prompt": "frozen"}}],
    )
    service.repo.delete_item(asset.item_id)
    reserved = service.repo.reserve_variant_item(
        batch_id=batch["id"], slot_id=asset.slot_id, variant_index=0,
        item_fields={"pack_id": asset.pack_id, "generated_file_id": asset.file_id, "mime_type": "image/png"},
    )
    asset = SimpleNamespace(**{**vars(asset), "item_id": reserved["id"]})
    fake_generated_files_repo.records[asset.file_id]["source_ref"] = f"vn_asset_item:{asset.item_id}"
    service.repo.complete_variant(
        batch_id=batch["id"], slot_id=asset.slot_id, variant_index=0, item_id=asset.item_id,
    )
    service.review_item(asset.item_id, VNAssetReviewRequest(review_status="rejected"))
    before_recipe = service.repo.get_variant_outcome(batch["id"], asset.slot_id, 0)
    before_batch = service.repo.get_batch(batch["id"])
    unregistered: list[int] = []

    async def unregister(file_id: int, *, hard_delete: bool) -> bool:
        assert hard_delete is True
        unregistered.append(file_id)
        return await fake_generated_files_repo.hard_delete_file(file_id)

    response = await service.cleanup_pack(
        asset.pack_id, VNAssetCleanupRequest(dry_run=False, statuses=["rejected"]),
        files_repo=fake_generated_files_repo, unregister_generated_file=unregister,
    )

    assert response.removed_item_ids == [asset.item_id]
    assert response.files_deleted == 1
    assert response.reclaimed_bytes == len(PNG_BYTES)
    assert service.repo.get_item(asset.item_id) is None
    assert fake_generated_files_repo.records == {}
    assert unregistered == [asset.file_id]
    assert not (outputs_dir / "vn_assets/fixture.png").exists()
    after_recipe = service.repo.get_variant_outcome(batch["id"], asset.slot_id, 0)
    assert after_recipe == {**before_recipe, "item_id": None, "deleted_item_json": after_recipe["deleted_item_json"]}
    assert json.loads(after_recipe["deleted_item_json"]) == {
        "batch_id": batch["id"], "generated_file_id": asset.file_id, "id": asset.item_id,
        "owner_user_id": USER_ID, "pack_id": asset.pack_id, "slot_id": asset.slot_id, "variant_index": 0,
    }
    assert service.repo.get_batch(batch["id"]) == before_batch


@pytest.mark.asyncio
async def test_cleanup_offloads_storage_unlink_to_thread(
    chacha_db: CharactersRAGDB,
    asset_with_generated_file: SimpleNamespace,
    fake_generated_files_repo: FakeGeneratedFilesRepo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.VN_Assets import service as service_module

    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    service.review_item(
        asset_with_generated_file.item_id,
        VNAssetReviewRequest(review_status="rejected"),
    )
    to_thread_calls: list[Any] = []

    class FakeAsyncio:
        async def to_thread(self, func: Any, /, *args: Any, **kwargs: Any) -> Any:
            to_thread_calls.append(func)
            return func(*args, **kwargs)

        async def gather(self, *awaitables: Any) -> list[Any]:
            return list(await real_asyncio.gather(*awaitables))

    monkeypatch.setattr(service_module, "asyncio", FakeAsyncio(), raising=False)

    response = await service.cleanup_pack(
        asset_with_generated_file.pack_id,
        VNAssetCleanupRequest(dry_run=False, statuses=["rejected"]),
        files_repo=fake_generated_files_repo,
    )

    assert response.files_deleted == 1
    assert service_module.unlink_vn_asset_storage_file in to_thread_calls


def _retry_after_restart(client, chacha_db, monkeypatch):
    """Use a fresh database handle after waiting out the storage lease."""
    from tldw_Server_API.app.core.DB_Management._vn_asset_corruption_test_support import expire_storage_claims

    restarted = CharactersRAGDB(str(chacha_db.db_path), client_id="vn-storage-restart")
    monkeypatch.setitem(client.app.dependency_overrides, get_chacha_db_for_user, lambda: restarted)
    expire_storage_claims(VNAssetPacksRepository.initialized(restarted))
    return restarted


@pytest.mark.parametrize("interrupted", ["claim", "registration", "attachment", "publication"])
def test_upload_restart_reuses_the_durable_item(client, chacha_db, character_id, outputs_dir, monkeypatch, interrupted):
    """Even an interruption after registration replays through the original source reference."""
    from tldw_Server_API.app.core.Storage import generated_file_helpers

    storage = FakeStorageService()
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    pack = service.create_pack(VNAssetPackCreate(title="Upload Pack", primary_character_id=character_id))
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]

    async def storage_service():
        return storage

    monkeypatch.setattr(generated_file_helpers, "get_storage_service", storage_service)

    def submit(image=VALID_PNG_BYTES):
        return client.post(
            f"/api/v1/vn/vn-assets/packs/{pack.id}/items/upload",
            data={"slot_id": str(slot.id), "idempotency_key": "same-upload"},
            files={"file": ("sprite.png", image, "image/png")},
        )

    class Interrupted(BaseException):
        """Bypass the ordinary error path just like a terminated process."""

    original = VNAssetPackService.upload_item
    register = storage.register_generated_file
    attach = VNAssetPacksRepository.update_item_storage

    async def stop_upload(*args, **kwargs):
        if interrupted == "publication":
            await original(*args, **kwargs)
        raise Interrupted("process interrupted")

    async def stop_registration(**kwargs):
        await register(**kwargs)
        raise Interrupted("process interrupted")

    def stop_attachment(*args, **kwargs):
        attach(*args, **kwargs)
        raise Interrupted("process interrupted")

    with monkeypatch.context() as fault:
        if interrupted == "registration":
            fault.setattr(storage, "register_generated_file", stop_registration)
        elif interrupted == "attachment":
            fault.setattr(VNAssetPacksRepository, "update_item_storage", stop_attachment)
        else:
            fault.setattr(VNAssetPackService, "upload_item", stop_upload)
        with pytest.raises(Interrupted, match="process interrupted"):
            submit()

    if interrupted != "publication":
        assert submit().status_code == 409
    restarted = _retry_after_restart(client, chacha_db, monkeypatch)
    try:
        result = submit()
        assert result.status_code == 201, result.text
        assert submit().json() == result.json()
        assert submit(VALID_PNG_BYTES + b"changed").json()["detail"]["code"] == "idempotency_key_conflict"
        assert len(storage.calls) == 1
        assert len(service.repo.list_items(pack.id)) == 1
        assert storage.calls[0]["source_ref"] == f"vn_asset_item:{result.json()['id']}"
    finally:
        restarted.close_connection()


@pytest.mark.parametrize("interrupted", ["planned", "published"])
def test_cleanup_restart_replays_original_selection(
    client, chacha_db, asset_with_generated_file, fake_generated_files_repo, monkeypatch, interrupted
):
    """Resume before deletion or finalize the last confirmed result without repeating it."""
    item = asset_with_generated_file
    repo = VNAssetPacksRepository.initialized(chacha_db)
    repo.update_item_review(item.item_id, review_status="rejected", preferred=False)
    endpoint = f"/api/v1/vn/vn-assets/packs/{item.pack_id}/cleanup"
    payload = {"dry_run": False, "idempotency_key": "cleanup-restart"}
    save = VNAssetPacksRepository.save_cleanup_checkpoint

    def stop(repository, **kwargs):
        if kwargs["complete"] or (interrupted == "planned" and kwargs["snapshot"]["_cleanup_audit"]["active_file"]):
            raise OSError("process interrupted")
        save(repository, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(VNAssetPacksRepository, "save_cleanup_checkpoint", stop)
        with pytest.raises(OSError, match="process interrupted"):
            client.post(endpoint, json=payload)
    assert client.post(endpoint, json=payload).status_code == 409
    # A later rejected item was never selected by this operation.
    added = repo.create_item(
        pack_id=item.pack_id, slot_id=item.slot_id, variant_index=1, generated_file_id=701, mime_type="image/png"
    )
    repo.update_item_review(added["id"], review_status="rejected", preferred=False)
    fake_generated_files_repo.records[701] = {
        "id": 701,
        "user_id": USER_ID,
        "source_feature": "vn_assets",
        "source_ref": f"vn_asset_item:{added['id']}",
        "is_deleted": False,
    }
    restarted = _retry_after_restart(client, chacha_db, monkeypatch)
    try:
        result = client.post(endpoint, json=payload)
        assert result.status_code == 200, result.text
        assert client.post(endpoint, json=payload).json() == result.json()
        assert result.json()["removed_item_ids"] == [item.item_id]
        assert result.json()["unregistered_file_ids"] == [item.file_id]
        assert result.json()["unlinked_file_ids"] == [item.file_id]
        assert result.json()["failed_step"] is None
        assert repo.get_item(added["id"]) is not None
        assert fake_generated_files_repo.hard_deleted_ids == [item.file_id]
    finally:
        restarted.close_connection()


@pytest.mark.parametrize("scope", ["vn_asset_item_upload", "vn_asset_cleanup"])
def test_storage_takeover_fences_expired_holder(chacha_db, scope):
    """A late holder cannot delete, publish or checkpoint a successor's receipt."""
    from uuid import uuid4

    from tldw_Server_API.app.core.DB_Management._vn_asset_corruption_test_support import expire_storage_claims

    original_token = uuid4().hex
    next_token = uuid4().hex
    first = VNAssetPacksRepository.initialized(chacha_db)
    db = CharactersRAGDB(str(chacha_db.db_path), client_id="vn-storage-successor")
    try:
        second = VNAssetPacksRepository.initialized(db)
        resource = {"owner_user_id": USER_ID, "scope": scope, "resource_id": "pack:1"}
        key = {**resource, "idempotency_key": "shared-key"}
        original, claimed = first.claim_idempotency_record(**key, payload_hash="selected", storage_token=original_token)
        assert claimed
        _, early = second.claim_idempotency_record(**key, payload_hash="selected", storage_token=next_token)
        assert not early
        expire_storage_claims(second)
        with pytest.raises(ValueError, match="idempotency_key_conflict"):
            second.claim_idempotency_record(**key, payload_hash="other", storage_token=next_token)
        successor, claimed = second.claim_idempotency_record(**key, payload_hash="selected", storage_token=next_token)
        assert claimed and successor["id"] == original["id"]
        if scope == "vn_asset_item_upload":
            with second.storage_transaction(**resource, storage_token=next_token) as progress:
                progress["item_id"] = 1
            first.retry_upload_attachment(
                owner_user_id=USER_ID, resource_id=resource["resource_id"], storage_token=original_token,
            )
        first.release_idempotency_claim(**key, storage_token=original_token)
        with pytest.raises(ValueError, match="idempotency_key_in_progress"):
            with first.storage_transaction(**resource, storage_token=original_token):
                pytest.fail("superseded operation was admitted")
        with pytest.raises(ValueError, match="idempotency_key_in_progress"):
            first.complete_idempotency_record(**key, payload_hash="selected", response={"stale": True})
        if scope == "vn_asset_cleanup":
            with pytest.raises(ValueError, match="idempotency_key_in_progress"):
                first.save_cleanup_checkpoint(
                    audit_id=original["id"],
                    owner_user_id=USER_ID,
                    pack_id=1,
                    storage_token=original_token,
                    snapshot={"stale": True},
                    complete=True,
                )
        active = second.get_idempotency_record(**key)
        assert active["storage_token"] == next_token and active["status"] == "in_progress"
        assert json.loads(active["response_json"]) == {}
    finally:
        db.close_connection()


def test_cleanup_unknown_unregister_replays_partial_without_second_delete(
    client, chacha_db, asset_with_generated_file, fake_generated_files_repo, monkeypatch
):
    """Do not infer permission to repeat an uncertain destructive external operation."""
    item = asset_with_generated_file
    repo = VNAssetPacksRepository.initialized(chacha_db)
    repo.update_item_review(item.item_id, review_status="rejected", preferred=False)
    endpoint = f"/api/v1/vn/vn-assets/packs/{item.pack_id}/cleanup"
    payload = {"dry_run": False, "idempotency_key": "interrupted-unregister"}

    class Interrupted(BaseException):
        """Stop before the remote call can communicate a result."""

    async def interrupt(file_id):
        fake_generated_files_repo.hard_deleted_ids.append(file_id)
        raise Interrupted

    with monkeypatch.context() as fault:
        fault.setattr(fake_generated_files_repo, "hard_delete_file", interrupt)
        with pytest.raises(Interrupted):
            client.post(endpoint, json=payload)

    restarted = _retry_after_restart(client, chacha_db, monkeypatch)
    try:
        result = client.post(endpoint, json=payload)
        assert result.status_code == 200, result.text
        assert result.json()["failed_step"] == {"file_id": item.file_id, "item_id": item.item_id, "stage": "unregister"}
        assert client.post(endpoint, json=payload).json() == result.json()
        assert fake_generated_files_repo.hard_deleted_ids == [item.file_id]
    finally:
        restarted.close_connection()


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("kind", ["sprite", "depth_companion"])
def test_upload_derived_asset(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    outputs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    restart: bool,
    request: pytest.FixtureRequest,
) -> None:
    """Derived images retain their metadata and require their own review."""
    from io import BytesIO

    from PIL import Image

    from tldw_Server_API.app.core.Storage import generated_file_helpers
    from tldw_Server_API.app.core.VN_Assets.vn_asset_schemas import VNAssetSlotCreate

    fake = FakeStorageService()

    async def storage() -> FakeStorageService:
        return fake

    monkeypatch.setattr(generated_file_helpers, "get_storage_service", storage)
    service = VNAssetPackService(chacha_db, owner_user_id=USER_ID)
    pack = service.create_pack(VNAssetPackCreate(title="Derived", primary_character_id=character_id))
    bg = service.create_slot(pack.id, VNAssetSlotCreate(asset_type="background", slot_key="background.day"))
    parent = service.repo.create_item(
        pack_id=pack.id,
        slot_id=bg.id,
        width=8,
        height=8,
        review_status="approved",
    )
    slot = service.create_slot(
        pack.id,
        VNAssetSlotCreate(
            asset_type=kind,
            slot_key=f"{kind}.day",
            depends_on_slot_id=bg.id if kind == "depth_companion" else None,
        ),
    )
    image = Image.new("RGB", (8, 8), "white")
    image.paste("black", (2, 2, 6, 6))
    image.putpixel((3, 3), (255, 255, 255))
    image.putpixel((2, 2), (255, 255, 255))
    buf = BytesIO()
    image.save(buf, "PNG")
    url = f"/api/v1/vn/vn-assets/packs/{pack.id}/items/upload"
    data = {"slot_id": slot.id, "idempotency_key": "derive"}
    files = {"file": ("source.png", buf.getvalue(), "image/png")}
    if kind == "depth_companion":
        data["parent_item_id"] = parent["id"]
        bad = client.post(url, data=data, files={"file": ("small.png", VALID_PNG_BYTES, "image/png")})
        assert bad.status_code == 400
        assert not fake.calls
    else:
        data["sprite_cutout"] = "true"
    if restart:
        class Interrupted(BaseException):
            """Simulate an interruption after registration but before attachment."""

        def interrupt(*args: Any, **kwargs: Any) -> None:
            raise Interrupted

        with monkeypatch.context() as fault:
            fault.setattr(VNAssetPacksRepository, "update_item_storage", interrupt)
            with pytest.raises(Interrupted):
                client.post(url, data=data, files=files)
        restarted = _retry_after_restart(client, chacha_db, monkeypatch)
        request.addfinalizer(restarted.close_connection)

    response = client.post(url, data=data, files=files)
    assert response.status_code == 201, response.text
    body = response.json()
    assert client.post(url, data=data, files=files).json()["id"] == body["id"]
    assert len(fake.calls) == 1
    assert len(service.repo.list_items(pack.id)) == 2
    assert body["review_status"] == "draft"
    if kind == "sprite":
        assert body["has_alpha"] and body["trim_status"] == "processed"
        assert body["crop_box"] == {"x": 2, "y": 2, "width": 4, "height": 4}
        with Image.open(outputs_dir / fake.calls[0]["storage_path"]) as result:
            assert result.size == (4, 4)
            assert result.getpixel((0, 0))[3] == 0
            assert result.getpixel((1, 1)) == (255, 255, 255, 255)
        data.pop("sprite_cutout")
    else:
        assert (body["parent_item_id"], body["depth_kind"]) == (parent["id"], "uploaded")
        data.pop("parent_item_id")
    assert client.post(url, data=data, files=files).status_code == 409
