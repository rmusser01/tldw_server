import sqlite3
from collections.abc import Generator, Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import vn_assets as vn_assets_endpoint
from tldw_Server_API.app.api.v1.endpoints.vn_assets import router as vn_assets_router
from tldw_Server_API.app.services import storage_quota_service
from tldw_Server_API.app.api.v1.schemas.vn_asset_schemas import (
    VNAssetBulkReviewRequest,
    VNAssetCleanupRequest,
    VNAssetGenerationRequest,
    VNAssetPackCreate,
    VNAssetPackUpdate,
    VNAssetPromptPreviewRequest,
    VNAssetReviewRequest,
    VNAssetSlotCreate,
    VNAssetSlotUpdate,
)
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.DB_Management.vn_asset_constants import (
    ERROR_ITEM_LIMIT_EXCEEDED,
    ERROR_SLOT_VARIANT_LIMIT_EXCEEDED,
)
from tldw_Server_API.app.core.VN_Assets.matrix import expand_starter_matrix
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService


@pytest.fixture
def chacha_db(tmp_path) -> Generator[CharactersRAGDB, None, None]:
    database = CharactersRAGDB(str(tmp_path / "ChaChaNotes.db"), client_id="vn-assets-api-test-client")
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
def service(chacha_db: CharactersRAGDB) -> VNAssetPackService:
    return VNAssetPackService(chacha_db, owner_user_id=42)


@pytest.fixture
def current_user_id() -> dict[str, int]:
    return {"value": 42}


@pytest.fixture
def client(
    chacha_db: CharactersRAGDB,
    current_user_id: dict[str, int],
) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(vn_assets_router, prefix="/api/v1/vn")

    async def override_user() -> User:
        user_id = current_user_id["value"]
        return User(id=user_id, username=f"user-{user_id}")

    async def override_chacha_db() -> CharactersRAGDB:
        return chacha_db

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_chacha_db_for_user] = override_chacha_db

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def auth_headers() -> dict[str, str]:
    return {}


@pytest.fixture
def pack_with_items(
    chacha_db: CharactersRAGDB,
    service: VNAssetPackService,
    character_id: int,
) -> SimpleNamespace:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    slot = service.create_slot(pack.id, VNAssetSlotCreate(asset_type="background", slot_key="background.fixture"))
    repo = VNAssetPacksRepository.initialized(chacha_db)
    approved_item = repo.create_item(
        pack_id=pack.id,
        slot_id=slot.id,
        variant_index=0,
        generated_file_id=1001,
        mime_type="image/png",
    )
    draft_item = repo.create_item(pack_id=pack.id, slot_id=slot.id, variant_index=1)
    service.review_item(approved_item["id"], VNAssetReviewRequest(review_status="approved"))

    return SimpleNamespace(
        id=pack.id,
        slot_id=slot.id,
        approved_item_id=approved_item["id"],
        draft_item_id=draft_item["id"],
    )


@pytest.fixture
def runtime_file(
    client: TestClient,
    pack_with_items: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> SimpleNamespace:
    path = tmp_path / "fixture.png"
    Image.new("RGB", (1, 1)).save(path)
    record = {
        "id": 1001,
        "user_id": 42,
        "storage_path": path.name,
        "mime_type": "image/png",
        "file_size_bytes": path.stat().st_size,
        "source_feature": "vn_assets",
        "source_ref": f"vn_asset_item:{pack_with_items.approved_item_id}",
        "is_deleted": False,
    }
    records = {1001: record}

    async def get_files_by_ids(file_ids: list[int]) -> list[dict]:
        return [records[file_id] for file_id in file_ids if file_id in records]

    client.app.dependency_overrides[vn_assets_endpoint._runtime_file_records_loader] = lambda: get_files_by_ids
    monkeypatch.setattr(DatabasePaths, "get_user_outputs_dir", staticmethod(lambda user_id: tmp_path))
    return SimpleNamespace(path=path, record=record, records=records, load_records=get_files_by_ids)


def test_create_pack_endpoint_returns_pack(
    client: TestClient,
    auth_headers: dict[str, str],
    character_id: int,
) -> None:
    response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={"title": "Starter", "primary_character_id": character_id},
        headers=auth_headers,
    )

    assert response.status_code == 201
    assert response.json()["primary_character_id"] == character_id


@pytest.mark.parametrize(
    ("override", "configured", "expected_backend", "expected_status"),
    [
        (None, True, "swarmui", "configured"),
        ("openrouter", False, "openrouter", "missing_configuration"),
        ("disabled", True, None, "unavailable"),
        ("custom", True, "custom", "unknown"),
    ],
)
def test_generation_preflight_reports_effective_configuration(
    client: TestClient,
    service: VNAssetPackService,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
    override: str | None,
    configured: bool,
    expected_backend: str | None,
    expected_status: str,
) -> None:
    """Expose effective backend diagnostics without creating generation batches."""
    from tldw_Server_API.app.core.VN_Assets import preflight

    monkeypatch.setattr(
        preflight,
        "get_registry",
        lambda: SimpleNamespace(
            resolve_backend=lambda name: None if name == "disabled" else name or "swarmui",
        ),
    )
    monkeypatch.setattr(
        preflight,
        "list_image_models_for_catalog",
        lambda: [{"name": name, "is_configured": configured} for name in ("swarmui", "openrouter")],
    )
    monkeypatch.setenv("VN_ASSET_JOBS_WORKER_ENABLED", "false")
    monkeypatch.setenv("VN_ASSET_GENERATION_JOBS_WORKER_ENABLED", "false")
    pack = service.create_pack(
        VNAssetPackCreate(
            title="Preflight",
            primary_character_id=character_id,
            default_backend="swarmui",
        )
    )
    slot = service.create_slot(
        pack.id,
        VNAssetSlotCreate(
            asset_type="sprite",
            slot_key="neutral",
            backend_override=override,
        ),
    )

    response = client.get(f"/api/v1/vn/vn-assets/packs/{pack.id}/generation/preflight")

    assert response.status_code == 200
    data = response.json()
    assert data["scope"] == "api_process_configuration"
    assert data["worker_health"] == "unknown"
    assert data["slots"][0]["slot_id"] == slot.id
    assert data["slots"][0]["backend"] == expected_backend
    assert data["slots"][0]["status"] == expected_status
    assert data["warnings"]
    assert service.repo.list_batches(pack.id) == []


def test_generation_preflight_uses_server_default_without_claiming_worker_health(
    client: TestClient,
    service: VNAssetPackService,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep local worker configuration distinct from actual worker health."""
    from tldw_Server_API.app.core.VN_Assets import preflight

    monkeypatch.setattr(
        preflight,
        "get_registry",
        lambda: SimpleNamespace(
            resolve_backend=lambda name: name or "swarmui",
        ),
    )
    monkeypatch.setattr(
        preflight,
        "list_image_models_for_catalog",
        lambda: [
            {"name": "swarmui", "is_configured": True},
        ],
    )
    monkeypatch.setenv("VN_ASSET_JOBS_WORKER_ENABLED", "true")
    monkeypatch.setenv("VN_ASSET_GENERATION_JOBS_WORKER_ENABLED", "true")
    pack = service.create_pack(VNAssetPackCreate(title="Default", primary_character_id=character_id))
    service.create_slot(pack.id, VNAssetSlotCreate(asset_type="sprite", slot_key="neutral"))
    data = client.get(f"/api/v1/vn/vn-assets/packs/{pack.id}/generation/preflight").json()
    assert data["slots"][0]["backend"] == "swarmui"
    assert data["worker_health"] == "unknown"
    assert data["local_workers_enabled"] is True


@pytest.mark.parametrize("partial_estimate", [False, True])
def test_generation_preflight_reports_owned_storage_and_advisory_estimate(
    client: TestClient,
    service: VNAssetPackService,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
    partial_estimate: bool,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(
            title="Storage preflight",
            primary_character_id=character_id,
            default_dimensions={"width": "320", "height": 256},
        ),
    )
    slot = service.create_slot(
        pack.id, VNAssetSlotCreate(asset_type="sprite", slot_key="neutral", variant_count=2, width=640),
    )
    service.create_slot(
        pack.id,
        VNAssetSlotCreate(asset_type="sprite", slot_key="happy", variant_count=1, width=60000 if partial_estimate else None),
    )
    rows = [
        service.repo.create_item(pack_id=pack.id, slot_id=slot.id, variant_index=index, generated_file_id=file_id)
        for index, file_id in enumerate([101, 101, 102, 103, 104, 105])
    ]
    service.repo.update_item_review(rows[1]["id"], review_status="approved")
    registered_files = []
    for row, size in zip([rows[index] for index in [0, 2, 3, 4]], [100, 250, 800, 900], strict=True):
        registered_files.append({
            "id": row["generated_file_id"],
            "user_id": 43 if row is rows[3] else 42,
            "source_feature": "vn_assets",
            "source_ref": f"vn_asset_item:{row['id']}",
            "is_deleted": row is rows[4],
            "file_size_bytes": size,
        })
    files = SimpleNamespace(get_files_by_ids=AsyncMock(return_value=registered_files))
    quota = AsyncMock(return_value=(False, {}))
    storage = AsyncMock(
        return_value=SimpleNamespace(get_generated_files_repo=AsyncMock(return_value=files), check_combined_quota=quota),
    )
    monkeypatch.setattr(storage_quota_service, "get_storage_service", storage)

    response = client.get(f"/api/v1/vn/vn-assets/packs/{pack.id}/generation/preflight")

    assert response.status_code == 200
    estimate = 2 * 640 * 256 * 4 + (0 if partial_estimate else 320 * 256 * 4)
    assert response.json()["storage"] == {
        "registered_bytes": 350,
        "approved_bytes": 100,
        "estimated_output_bytes": estimate,
        "unknown_output_count": int(partial_estimate),
        "estimate_fits_quota": None if partial_estimate else False,
    }
    files.get_files_by_ids.assert_awaited_once_with([101, 102, 103, 104, 105])
    if partial_estimate:
        quota.assert_not_awaited()
    else:
        quota.assert_awaited_once_with(42, estimate)
    assert service.repo.list_batches(pack.id) == []


def test_generation_preflight_keeps_estimate_when_storage_is_unavailable(
    client: TestClient, service: VNAssetPackService, character_id: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack = service.create_pack(VNAssetPackCreate(title="Estimate only", primary_character_id=character_id))
    slot = service.create_slot(
        pack.id, VNAssetSlotCreate(asset_type="sprite", slot_key="neutral", width=320, height=256, variant_count=1),
    )
    service.repo.create_item(pack_id=pack.id, slot_id=slot.id, generated_file_id=101)
    monkeypatch.setattr(storage_quota_service, "get_storage_service", AsyncMock(side_effect=OSError("unavailable")))

    response = client.get(f"/api/v1/vn/vn-assets/packs/{pack.id}/generation/preflight")

    assert response.status_code == 200
    assert response.json()["slots"][0]["slot_id"] == slot.id
    assert response.json()["storage"] == {
        "registered_bytes": None,
        "approved_bytes": None,
        "estimated_output_bytes": 320 * 256 * 4,
        "unknown_output_count": 0,
        "estimate_fits_quota": None,
    }


def test_generation_preflight_checks_ownership_before_reading_configuration(
    client: TestClient,
    service: VNAssetPackService,
    character_id: int,
    current_user_id: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject another owner's pack before inspecting image configuration."""
    from tldw_Server_API.app.core.VN_Assets import preflight
    from unittest.mock import Mock

    registry = Mock()
    monkeypatch.setattr(preflight, "get_registry", registry)
    storage = AsyncMock()
    monkeypatch.setattr(storage_quota_service, "get_storage_service", storage)
    pack = service.create_pack(VNAssetPackCreate(title="Private", primary_character_id=character_id))
    current_user_id["value"] = 43
    response = client.get(f"/api/v1/vn/vn-assets/packs/{pack.id}/generation/preflight")
    assert response.status_code == 404
    registry.assert_not_called()
    storage.assert_not_awaited()


@pytest.mark.parametrize("auth_kind", ["user", "api_key"])
def test_generation_preflight_returns_retry_guidance_when_rate_limited(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    auth_kind: str,
) -> None:
    """Both authentication kinds receive the public rate-limit recovery response."""
    from unittest.mock import AsyncMock, Mock

    from tldw_Server_API.app.api.v1.API_Deps import auth_deps
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal

    async def authenticated_user(request: Request) -> User:
        """Match the request identity populated by production authentication."""
        request.state.user_id = 42
        request.state.auth = AuthContext(principal=AuthPrincipal(kind=auth_kind, user_id=42))
        return User(id=42, username="user-42")

    async def no_custom_limits() -> SimpleNamespace:
        """Use catalog defaults without accessing an authentication database."""
        return SimpleNamespace(pool=True, fetchone=AsyncMock(return_value=None), fetchall=AsyncMock(return_value=[]))

    consume = Mock(return_value=(False, 30))
    monkeypatch.setattr(auth_deps, "_consume_auth_deps_fallback_rate_token", consume)
    client.app.dependency_overrides[get_request_user] = authenticated_user
    client.app.dependency_overrides[auth_deps.get_db_pool] = no_custom_limits

    response = client.get("/api/v1/vn/vn-assets/packs/7/generation/preflight")

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "30"


def test_old_top_level_vn_assets_route_is_absent(client: TestClient) -> None:
    response = client.get("/api/v1/vn-assets/packs")

    assert response.status_code == 404


def test_starter_matrices_endpoint_declares_response_model() -> None:
    route = next(
        route
        for route in vn_assets_router.routes
        if getattr(route, "path", "") == "/vn-assets/starter-matrices"
    )

    assert getattr(route, "response_model", None) is not None
    assert route.response_model.__name__ == "VNAssetStarterMatricesResponse"


def test_slot_create_and_update_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        VNAssetSlotCreate(
            asset_type="sprite",
            slot_key="sprite.primary",
            unsupported_field=True,
        )

    with pytest.raises(ValidationError):
        VNAssetSlotUpdate(unsupported_field=True)


@pytest.mark.parametrize("variant_count", [True, 1.0, "1"])
def test_create_pack_rejects_coerced_starter_variant_count(
    client: TestClient,
    auth_headers: dict[str, str],
    character_id: int,
    variant_count: object,
) -> None:
    response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={
            "title": "Starter",
            "primary_character_id": character_id,
            "apply_starter_matrix": True,
            "starter_matrix_variant_count": variant_count,
        },
        headers=auth_headers,
    )

    assert response.status_code == 422


def test_manifest_endpoint_omits_unapproved_items(
    client: TestClient,
    auth_headers: dict[str, str],
    pack_with_items: SimpleNamespace,
    runtime_file: SimpleNamespace,
) -> None:
    runtime_file.record.pop("file_size_bytes")
    runtime_file.record.pop("mime_type")
    response = client.get(
        f"/api/v1/vn/vn-assets/packs/{pack_with_items.id}/manifest",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["schema_version"] == "vn_asset_manifest.v1"
    item_ids = [
        item["item_id"]
        for collection in response.json()["assets"].values()
        for item in collection
    ]
    assert pack_with_items.approved_item_id in item_ids
    assert pack_with_items.draft_item_id not in item_ids


@pytest.mark.parametrize(("problem", "expected_code"), [
    ("unregistered", "vn_asset_registration_unavailable"),
    ("foreign_owner", "vn_asset_registration_unavailable"),
    ("wrong_source", "vn_asset_registration_unavailable"),
    ("deleted", "vn_asset_registration_unavailable"),
    ("missing_bytes", "vn_asset_content_not_found"),
    ("truncated", "vn_asset_content_size_mismatch"),
    ("invalid_mime", "vn_asset_content_metadata_invalid"),
    ("policy", "policy_blocked"),
])
def test_manifest_and_readiness_report_invalid_approved_files(
    client: TestClient,
    pack_with_items: SimpleNamespace,
    runtime_file: SimpleNamespace,
    problem: str,
    expected_code: str,
) -> None:
    if problem == "unregistered":
        runtime_file.records.clear()
    elif problem == "missing_bytes":
        runtime_file.path.unlink()
    elif problem == "truncated":
        runtime_file.path.write_bytes(b"truncated")
    else:
        field, value = {
            "foreign_owner": ("user_id", 7),
            "wrong_source": ("source_ref", "vn_asset_item:9999"),
            "deleted": ("is_deleted", True),
            "invalid_mime": ("mime_type", "text/plain"),
            "policy": ("policy_blocked", True),
        }[problem]
        runtime_file.record[field] = value

    base = f"/api/v1/vn/vn-assets/packs/{pack_with_items.id}"
    item_id = pack_with_items.approved_item_id
    manifest = client.get(f"{base}/manifest")
    readiness = client.get(f"{base}/readiness")

    assert manifest.status_code == 409
    assert manifest.json()["detail"]["code"] == "vn_asset_runtime_integrity_failed"
    assert manifest.json()["detail"]["details"]["issues"] == [{"item_id": item_id, "code": expected_code}]
    assert readiness.status_code == 200
    assert readiness.json()["ready"] is False
    assert f"{expected_code}:{item_id}" in readiness.json()["errors"]


def test_readiness_uses_same_metadata_snapshot_for_slots_and_file_validation(
    client: TestClient,
    service: VNAssetPackService,
    pack_with_items: SimpleNamespace,
    runtime_file: SimpleNamespace,
) -> None:
    service.review_item(pack_with_items.draft_item_id, VNAssetReviewRequest(review_status="rejected"))
    load_records = runtime_file.load_records

    async def reject_after_fetch(file_ids: list[int]) -> list[dict]:
        records = await load_records(file_ids)
        service.review_item(pack_with_items.approved_item_id, VNAssetReviewRequest(review_status="rejected"))
        return records

    client.app.dependency_overrides[vn_assets_endpoint._runtime_file_records_loader] = lambda: reject_after_fetch
    url = f"/api/v1/vn/vn-assets/packs/{pack_with_items.id}/readiness"

    first = client.get(url)
    subsequent = client.get(url)

    assert first.status_code == 200
    assert first.json()["ready"] is True
    assert subsequent.json()["ready"] is False
    assert f"required_slot_not_ready:{pack_with_items.slot_id}" in subsequent.json()["errors"]


def test_readiness_requires_an_emitted_asset_for_required_depth_slot(
    client: TestClient,
    service: VNAssetPackService,
    pack_with_items: SimpleNamespace,
    runtime_file: SimpleNamespace,
) -> None:
    service.review_item(pack_with_items.draft_item_id, VNAssetReviewRequest(review_status="rejected"))
    depth = service.create_slot(pack_with_items.id, VNAssetSlotCreate(
        asset_type="depth_companion", slot_key="depth.fixture", depends_on_slot_id=pack_with_items.slot_id,
    ))
    service.repo.create_item(
        pack_id=pack_with_items.id, slot_id=depth.id, review_status="approved",
        parent_item_id=pack_with_items.draft_item_id, generated_file_id=1002,
    )

    base = f"/api/v1/vn/vn-assets/packs/{pack_with_items.id}"
    readiness = client.get(f"{base}/readiness")

    assert readiness.status_code == 200
    assert readiness.json()["ready"] is False
    assert readiness.json()["errors"] == [f"required_slot_not_ready:{depth.id}"]
    assert client.get(f"{base}/manifest").json()["assets"]["depth_companions"] == []


def test_approval_rejects_items_without_runtime_files_before_updating_review_state(
    client: TestClient, service: VNAssetPackService, pack_with_items: SimpleNamespace, runtime_file: SimpleNamespace,
) -> None:
    pack_id = pack_with_items.id
    invalid_id = pack_with_items.draft_item_id
    valid_id = pack_with_items.approved_item_id
    service.review_item(valid_id, VNAssetReviewRequest(review_status="rejected"))
    items_url = f"/api/v1/vn/vn-assets/packs/{pack_id}/items"

    single = client.patch(f"{items_url}/{invalid_id}/review", json={"review_status": "approved"})
    bulk = client.post(
        f"{items_url}/bulk-review", json={"item_ids": [valid_id, invalid_id], "review_status": "approved"},
    )

    for response in (single, bulk):
        assert response.status_code == 409
        assert response.json()["detail"]["details"]["issues"] == [
            {"item_id": invalid_id, "code": "vn_asset_registration_unavailable"},
        ]
    assert service.get_item_for_pack(pack_id, valid_id).review_status == "rejected"
    assert service.get_item_for_pack(pack_id, invalid_id).review_status == "draft"

    approved = client.patch(f"{items_url}/{valid_id}/review", json={"review_status": "approved"})
    assert approved.status_code == 200
    assert approved.json()["review_status"] == "approved"


@pytest.mark.parametrize("bulk", [False, True])
def test_approval_rejects_storage_changed_during_validation(
    client: TestClient,
    service: VNAssetPackService,
    pack_with_items: SimpleNamespace,
    runtime_file: SimpleNamespace,
    bulk: bool,
) -> None:
    pack_id = pack_with_items.id
    valid_id = pack_with_items.approved_item_id
    changed_id = pack_with_items.draft_item_id
    service.review_item(valid_id, VNAssetReviewRequest(review_status="rejected"))

    def attach_file(file_id: int) -> None:
        service.repo.update_item_storage(
            changed_id, generated_file_id=file_id, storage_ref=runtime_file.path.name, mime_type="image/png",
            width=1, height=1, bytes=runtime_file.path.stat().st_size, backend_metadata=None,
        )

    attach_file(1002)
    runtime_file.records[1002] = {**runtime_file.record, "id": 1002, "source_ref": f"vn_asset_item:{changed_id}"}
    load_records = runtime_file.load_records

    async def replace_after_fetch(file_ids: list[int]) -> list[dict]:
        records = await load_records(file_ids)
        attach_file(1003)
        return records

    client.app.dependency_overrides[vn_assets_endpoint._runtime_file_records_loader] = lambda: replace_after_fetch
    base = f"/api/v1/vn/vn-assets/packs/{pack_id}/items"
    if bulk:
        response = client.post(
            f"{base}/bulk-review", json={"item_ids": [valid_id, changed_id], "review_status": "approved"},
        )
    else:
        response = client.patch(f"{base}/{changed_id}/review", json={"review_status": "approved"})

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "vn_asset_approval_asset_changed"
    assert response.json()["detail"]["details"]["item_id"] == changed_id
    assert service.get_item_for_pack(pack_id, valid_id).review_status == "rejected"
    assert service.get_item_for_pack(pack_id, changed_id).review_status == "draft"


def test_preferred_endpoint_requires_existing_approved_item(
    client: TestClient,
    auth_headers: dict[str, str],
    pack_with_items: SimpleNamespace,
) -> None:
    draft_response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_with_items.id}/items/{pack_with_items.draft_item_id}/preferred",
        headers=auth_headers,
    )
    approved_response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_with_items.id}/items/{pack_with_items.approved_item_id}/preferred",
        headers=auth_headers,
    )

    assert draft_response.status_code == 400
    assert draft_response.json()["detail"] == "preferred_item_must_be_approved"
    assert approved_response.status_code == 200
    assert approved_response.json()["preferred"] is True


def test_pack_endpoints_deny_cross_user_access(
    client: TestClient,
    auth_headers: dict[str, str],
    current_user_id: dict[str, int],
    character_id: int,
) -> None:
    create_response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={"title": "Starter", "primary_character_id": character_id},
        headers=auth_headers,
    )
    pack_id = create_response.json()["id"]

    current_user_id["value"] = 7

    assert client.get(f"/api/v1/vn/vn-assets/packs/{pack_id}", headers=auth_headers).status_code == 404
    assert client.get(f"/api/v1/vn/vn-assets/packs/{pack_id}/manifest", headers=auth_headers).status_code == 404
    assert client.patch(
        f"/api/v1/vn/vn-assets/packs/{pack_id}",
        json={"title": "Not Mine"},
        headers=auth_headers,
    ).status_code == 404
    assert client.delete(f"/api/v1/vn/vn-assets/packs/{pack_id}", headers=auth_headers).status_code == 404


def test_validation_limit_errors_map_to_400(
    client: TestClient,
    auth_headers: dict[str, str],
    character_id: int,
) -> None:
    create_response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={"title": "Starter", "primary_character_id": character_id},
        headers=auth_headers,
    )
    pack_id = create_response.json()["id"]

    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/matrix/apply",
        json={"matrix_key": "starter", "overrides": {"variant_count": 7}},
        headers=auth_headers,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == ERROR_SLOT_VARIANT_LIMIT_EXCEEDED


def test_delete_parent_slot_with_dependents_returns_controlled_conflict(
    client: TestClient,
    auth_headers: dict[str, str],
    character_id: int,
) -> None:
    pack_response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={"title": "Starter", "primary_character_id": character_id},
        headers=auth_headers,
    )
    pack_id = pack_response.json()["id"]
    matrix_response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/matrix/apply",
        json={"matrix_key": "starter", "overrides": {"variant_count": 1}},
        headers=auth_headers,
    )
    slots = matrix_response.json()
    dependent_slot = next(slot for slot in slots if slot["depends_on_slot_id"] is not None)
    parent_slot_id = dependent_slot["depends_on_slot_id"]

    response = client.delete(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots/{parent_slot_id}",
        headers=auth_headers,
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "slot_has_dependents"


def test_duplicate_slot_key_update_returns_controlled_conflict(
    client: TestClient,
    auth_headers: dict[str, str],
    character_id: int,
) -> None:
    pack_response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={"title": "Starter", "primary_character_id": character_id},
        headers=auth_headers,
    )
    pack_id = pack_response.json()["id"]
    first = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots",
        json={"asset_type": "sprite", "slot_key": "sprite.first"},
        headers=auth_headers,
    ).json()
    second = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots",
        json={"asset_type": "sprite", "slot_key": "sprite.second"},
        headers=auth_headers,
    ).json()

    response = client.patch(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots/{second['id']}",
        json={"slot_key": first["slot_key"]},
        headers=auth_headers,
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "slot_already_exists"


@pytest.mark.parametrize("variant_count", [True, 1.0, "1"])
def test_slot_endpoints_reject_coerced_variant_counts(
    client: TestClient,
    auth_headers: dict[str, str],
    character_id: int,
    variant_count: object,
) -> None:
    pack_response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={"title": "Starter", "primary_character_id": character_id},
        headers=auth_headers,
    )
    pack_id = pack_response.json()["id"]
    slot = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots",
        json={"asset_type": "sprite", "slot_key": "sprite.valid"},
        headers=auth_headers,
    ).json()

    create_response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots",
        json={
            "asset_type": "sprite",
            "slot_key": f"sprite.invalid.{type(variant_count).__name__}",
            "variant_count": variant_count,
        },
        headers=auth_headers,
    )
    update_response = client.patch(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots/{slot['id']}",
        json={"variant_count": variant_count},
        headers=auth_headers,
    )

    assert create_response.status_code == 422
    assert update_response.status_code == 422


def test_slot_dependency_update_rejects_self_and_cycles(
    client: TestClient,
    auth_headers: dict[str, str],
    character_id: int,
) -> None:
    pack_response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={"title": "Starter", "primary_character_id": character_id},
        headers=auth_headers,
    )
    pack_id = pack_response.json()["id"]
    first = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots",
        json={"asset_type": "background", "slot_key": "background.first"},
        headers=auth_headers,
    ).json()
    second = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots",
        json={
            "asset_type": "depth_companion",
            "slot_key": "depth.first",
            "depends_on_slot_id": first["id"],
            "required_for_runtime": False,
            "variant_count": 0,
        },
        headers=auth_headers,
    ).json()

    self_response = client.patch(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots/{first['id']}",
        json={"depends_on_slot_id": first["id"]},
        headers=auth_headers,
    )
    cycle_response = client.patch(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots/{first['id']}",
        json={"depends_on_slot_id": second["id"]},
        headers=auth_headers,
    )

    assert self_response.status_code == 400
    assert self_response.json()["detail"] == "slot_dependency_self"
    assert cycle_response.status_code == 400
    assert cycle_response.json()["detail"] == "slot_dependency_cycle"


def test_prompt_preview_rejects_unknown_budget_keys(
    client: TestClient,
    auth_headers: dict[str, str],
    character_id: int,
) -> None:
    pack_response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={"title": "Starter", "primary_character_id": character_id},
        headers=auth_headers,
    )
    pack_id = pack_response.json()["id"]
    slot = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots",
        json={"asset_type": "sprite", "slot_key": "sprite.first"},
        headers=auth_headers,
    ).json()

    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/prompt-preview",
        json={"slot_id": slot["id"], "budgets": {"unknown": 10}},
        headers=auth_headers,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "invalid_prompt_budget"


def test_prompt_preview_combines_pack_and_slot_negative_prompts(
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(
            title="Preview Pack",
            primary_character_id=character_id,
            negative_prompt="low quality",
        )
    )
    slot = service.create_slot(
        pack.id,
        VNAssetSlotCreate(
            asset_type="sprite",
            slot_key="sprite.first",
            negative_prompt_template="extra fingers",
        ),
    )

    preview = service.preview_prompt(pack.id, VNAssetPromptPreviewRequest(slot_id=slot.id))

    assert "low quality" in preview.negative_prompt
    assert "extra fingers" in preview.negative_prompt
    assert "Negative prompt:" not in preview.prompt


@pytest.mark.parametrize("budget_value", [True, 1.0, "1"])
def test_prompt_preview_rejects_coerced_budget_values(
    client: TestClient,
    auth_headers: dict[str, str],
    character_id: int,
    budget_value: object,
) -> None:
    pack_response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={"title": "Starter", "primary_character_id": character_id},
        headers=auth_headers,
    )
    pack_id = pack_response.json()["id"]
    slot = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/slots",
        json={"asset_type": "sprite", "slot_key": "sprite.first"},
        headers=auth_headers,
    ).json()

    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/prompt-preview",
        json={"slot_id": slot["id"], "budgets": {"total": budget_value}},
        headers=auth_headers,
    )

    assert response.status_code == 422


@pytest.mark.parametrize("variant_count", [None, {}, [], "many", 1.5, 6.9])
def test_matrix_apply_rejects_malformed_variant_count(
    client: TestClient,
    auth_headers: dict[str, str],
    character_id: int,
    variant_count: object,
) -> None:
    pack_response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={"title": "Starter", "primary_character_id": character_id},
        headers=auth_headers,
    )
    pack_id = pack_response.json()["id"]

    response = client.post(
        f"/api/v1/vn/vn-assets/packs/{pack_id}/matrix/apply",
        json={"matrix_key": "starter", "overrides": {"variant_count": variant_count}},
        headers=auth_headers,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "invalid_matrix_variant_count"


def test_generation_budget_rejects_malformed_planned_output_count(
    client: TestClient,
    auth_headers: dict[str, str],
    character_id: int,
) -> None:
    create_response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={
            "title": "Starter",
            "primary_character_id": character_id,
            "generation_budget": {"planned_output_count": {}},
        },
        headers=auth_headers,
    )
    pack_response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={"title": "Starter", "primary_character_id": character_id},
        headers=auth_headers,
    )
    pack_id = pack_response.json()["id"]
    update_response = client.patch(
        f"/api/v1/vn/vn-assets/packs/{pack_id}",
        json={"generation_budget": {"planned_output_count": []}},
        headers=auth_headers,
    )

    assert create_response.status_code == 400
    assert create_response.json()["detail"] == "invalid_generation_budget"
    assert update_response.status_code == 400
    assert update_response.json()["detail"] == "invalid_generation_budget"


def test_generation_budget_rejects_float_planned_output_count(
    client: TestClient,
    auth_headers: dict[str, str],
    character_id: int,
) -> None:
    create_response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={
            "title": "Starter",
            "primary_character_id": character_id,
            "generation_budget": {"planned_output_count": 300.9},
        },
        headers=auth_headers,
    )
    pack_response = client.post(
        "/api/v1/vn/vn-assets/packs",
        json={"title": "Starter", "primary_character_id": character_id},
        headers=auth_headers,
    )
    pack_id = pack_response.json()["id"]
    update_response = client.patch(
        f"/api/v1/vn/vn-assets/packs/{pack_id}",
        json={"generation_budget": {"planned_output_count": 300.9}},
        headers=auth_headers,
    )

    assert create_response.status_code == 400
    assert create_response.json()["detail"] == "invalid_generation_budget"
    assert update_response.status_code == 400
    assert update_response.json()["detail"] == "invalid_generation_budget"


def test_service_creates_pack_from_existing_character(
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(
            title="Starter Pack",
            primary_character_id=character_id,
            description="Base VN assets",
            style_prompt="watercolor",
        )
    )

    assert pack.id > 0
    assert pack.owner_user_id == 42
    assert pack.title == "Starter Pack"
    assert pack.primary_character_id == character_id
    assert pack.style_prompt == "watercolor"
    assert pack.planned_output_count == 0


def test_service_rejects_missing_character(service: VNAssetPackService) -> None:
    with pytest.raises(ValueError, match="primary_character_not_found"):
        service.create_pack(
            VNAssetPackCreate(title="Missing Character Pack", primary_character_id=9999)
        )


def test_apply_starter_matrix_returns_slots_and_estimated_planned_count(
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )

    slots = service.apply_matrix(pack.id, "starter", {"variant_count": 2})
    refreshed = service.get_pack(pack.id)

    assert len(slots) == 8
    assert refreshed.planned_output_count == 12
    assert all(slot.pack_id == pack.id for slot in slots)
    assert any(slot.asset_type == "depth_companion" and slot.variant_count == 0 for slot in slots)


def test_patch_slot_variant_count_within_default_max(
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]

    updated = service.update_slot(slot.id, VNAssetSlotUpdate(variant_count=6))

    assert updated.variant_count == 6
    assert service.get_pack(pack.id).planned_output_count == 11


def test_direct_slot_update_rejects_self_and_cyclic_dependencies(
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    parent = service.create_slot(
        pack.id,
        VNAssetSlotCreate(asset_type="background", slot_key="background.parent"),
    )
    child = service.create_slot(
        pack.id,
        VNAssetSlotCreate(
            asset_type="depth_companion",
            slot_key="depth.parent",
            depends_on_slot_id=parent.id,
            required_for_runtime=False,
            variant_count=0,
        ),
    )

    with pytest.raises(ValueError, match="slot_dependency_self"):
        service.update_slot(parent.id, VNAssetSlotUpdate(depends_on_slot_id=parent.id))
    with pytest.raises(ValueError, match="slot_dependency_cycle"):
        service.update_slot(parent.id, VNAssetSlotUpdate(depends_on_slot_id=child.id))


def test_service_rejects_pack_over_300_planned_generated_items(
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    service = VNAssetPackService(chacha_db, owner_user_id=42, item_limit=5)
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )

    with pytest.raises(ValueError, match=ERROR_ITEM_LIMIT_EXCEEDED):
        service.apply_matrix(pack.id, "starter", {"variant_count": 1})


def test_service_rejects_matrix_over_slot_variant_limit(
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )

    with pytest.raises(ValueError, match=ERROR_SLOT_VARIANT_LIMIT_EXCEEDED):
        service.apply_matrix(pack.id, "starter", {"variant_count": 7})


def test_create_pack_rejects_generation_budget_over_limit_without_partial_pack(
    service: VNAssetPackService,
    character_id: int,
) -> None:
    with pytest.raises(ValueError, match=ERROR_ITEM_LIMIT_EXCEEDED):
        service.create_pack(
            VNAssetPackCreate(
                title="Too Large",
                primary_character_id=character_id,
                generation_budget={"planned_output_count": 301},
            )
        )

    assert service.list_packs() == []


def test_create_pack_with_starter_matrix_rejects_over_limit_without_partial_pack(
    service: VNAssetPackService,
    character_id: int,
) -> None:
    with pytest.raises(ValidationError):
        VNAssetPackCreate(
            title="Too Large",
            primary_character_id=character_id,
            apply_starter_matrix=True,
            starter_matrix_variant_count=7,
        )

    assert service.list_packs() == []


def test_slot_update_rejects_variant_count_over_default_slot_max() -> None:
    with pytest.raises(ValidationError):
        VNAssetSlotUpdate(variant_count=7)


def test_review_transitions_support_approved_rejected_and_hidden(
    chacha_db: CharactersRAGDB,
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]
    repo = VNAssetPacksRepository.initialized(chacha_db)
    approved_item = repo.create_item(pack_id=pack.id, slot_id=slot.id, variant_index=0)
    rejected_item = repo.create_item(pack_id=pack.id, slot_id=slot.id, variant_index=1)
    hidden_item = repo.create_item(pack_id=pack.id, slot_id=slot.id, variant_index=2)

    assert service.review_item(approved_item["id"], VNAssetReviewRequest(review_status="approved")).review_status == "approved"
    assert service.review_item(rejected_item["id"], VNAssetReviewRequest(review_status="rejected")).review_status == "rejected"
    assert service.review_item(hidden_item["id"], VNAssetReviewRequest(review_status="hidden")).review_status == "hidden"
    assert service.review_item(hidden_item["id"], VNAssetReviewRequest(review_status="draft")).review_status == "draft"


def test_review_request_rejects_unknown_status() -> None:
    with pytest.raises(ValidationError):
        VNAssetReviewRequest(review_status="pending")


def test_review_preferred_requires_approved_status_and_clears_slot_siblings(
    chacha_db: CharactersRAGDB,
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]
    repo = VNAssetPacksRepository.initialized(chacha_db)
    first_item = repo.create_item(pack_id=pack.id, slot_id=slot.id, variant_index=0)
    second_item = repo.create_item(pack_id=pack.id, slot_id=slot.id, variant_index=1)

    with pytest.raises(ValueError, match="preferred_item_must_be_approved"):
        service.review_item(
            first_item["id"],
            VNAssetReviewRequest(review_status="rejected", preferred=True),
        )

    first_review = service.review_item(
        first_item["id"],
        VNAssetReviewRequest(review_status="approved", preferred=True),
    )
    second_review = service.review_item(
        second_item["id"],
        VNAssetReviewRequest(review_status="approved", preferred=True),
    )

    assert first_review.preferred is True
    assert second_review.preferred is True
    assert repo.get_item(first_item["id"])["preferred"] == 0
    assert repo.get_item(second_item["id"])["preferred"] == 1


def test_repository_create_item_enforces_pack_slot_and_preferred_invariants(
    chacha_db: CharactersRAGDB,
    service: VNAssetPackService,
    character_id: int,
) -> None:
    first_pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    first_slot = service.apply_matrix(first_pack.id, "starter", {"variant_count": 1})[0]
    second_pack = service.create_pack(
        VNAssetPackCreate(title="Other Pack", primary_character_id=character_id)
    )
    repo = VNAssetPacksRepository.initialized(chacha_db)

    with pytest.raises(ValueError, match="slot_not_in_pack"):
        repo.create_item(pack_id=second_pack.id, slot_id=first_slot.id, variant_index=0)

    with pytest.raises(ValueError, match="preferred_item_must_be_approved"):
        repo.create_item(
            pack_id=first_pack.id,
            slot_id=first_slot.id,
            variant_index=0,
            preferred=True,
        )

    first_item = repo.create_item(
        pack_id=first_pack.id,
        slot_id=first_slot.id,
        variant_index=0,
        review_status="approved",
        preferred=True,
    )
    second_item = repo.create_item(
        pack_id=first_pack.id,
        slot_id=first_slot.id,
        variant_index=1,
        review_status="approved",
        preferred=True,
    )

    assert repo.get_item(first_item["id"])["preferred"] == 0
    assert repo.get_item(second_item["id"])["preferred"] == 1


def test_pack_update_rejects_direct_status_write() -> None:
    with pytest.raises(ValidationError):
        VNAssetPackUpdate(status="ready")


@pytest.mark.parametrize("variant_count", [True, 1.0, "1"])
def test_generation_request_rejects_coerced_variant_count(variant_count: object) -> None:
    with pytest.raises(ValidationError):
        VNAssetGenerationRequest(variant_count=variant_count)


@pytest.mark.parametrize("budget_value", [True, 1.0, "1"])
def test_prompt_preview_request_rejects_coerced_budget_values(budget_value: object) -> None:
    with pytest.raises(ValidationError):
        VNAssetPromptPreviewRequest(slot_id=1, budgets={"total": budget_value})


def test_manifest_returns_approved_only_items(
    chacha_db: CharactersRAGDB,
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]
    repo = VNAssetPacksRepository.initialized(chacha_db)
    approved_item = repo.create_item(
        pack_id=pack.id,
        slot_id=slot.id,
        variant_index=0,
        generated_file_id=1001,
        mime_type="image/png",
    )
    draft_item = repo.create_item(pack_id=pack.id, slot_id=slot.id, variant_index=1)
    service.review_item(approved_item["id"], VNAssetReviewRequest(review_status="approved"))

    manifest = service.build_manifest(pack.id)

    asset_ids = [
        item["item_id"]
        for collection in manifest.assets.values()
        for item in collection
    ]
    assert asset_ids == [approved_item["id"]]
    assert draft_item["id"] not in asset_ids


def test_readiness_treats_optional_failures_as_warnings_not_blocking_errors(
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    slots = service.apply_matrix(pack.id, "starter", {"variant_count": 1})
    optional_slot = next(slot for slot in slots if slot.required_for_runtime is False)
    required_slot = next(slot for slot in slots if slot.required_for_runtime is True)
    service.update_slot(optional_slot.id, VNAssetSlotUpdate(status="failed", last_error="depth failed"))
    service.update_slot(required_slot.id, VNAssetSlotUpdate(status="approved"))

    readiness = service.get_readiness(pack.id)

    assert readiness.ready is False
    assert f"optional_slot_failed:{optional_slot.id}" in readiness.warnings
    assert f"required_slot_not_ready:{optional_slot.id}" not in readiness.errors


def test_pack_update_enforces_item_limit_when_slots_exist(
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    service.apply_matrix(pack.id, "starter", {"variant_count": 1})

    with pytest.raises(ValueError, match=ERROR_ITEM_LIMIT_EXCEEDED):
        service.update_pack(
            pack.id,
            VNAssetPackUpdate(generation_budget={"planned_output_count": 301}),
        )


def test_apply_matrix_preflights_duplicate_slot_keys_without_partial_writes(
    chacha_db: CharactersRAGDB,
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    duplicate_depth_slot = next(
        slot
        for slot in expand_starter_matrix(primary_character_id=character_id, variant_count=1)
        if slot.depends_on_slot_key is not None
    )
    repo = VNAssetPacksRepository.initialized(chacha_db)
    repo.create_slot(
        pack_id=pack.id,
        asset_type=duplicate_depth_slot.asset_type,
        slot_key=duplicate_depth_slot.slot_key,
        labels=duplicate_depth_slot.labels,
        variant_count=duplicate_depth_slot.variant_count,
        required_for_runtime=duplicate_depth_slot.required_for_runtime,
    )

    with pytest.raises(ValueError, match="slot_already_exists"):
        service.apply_matrix(pack.id, "starter", {"variant_count": 1})

    slot_keys = [slot["slot_key"] for slot in repo.list_slots(pack.id)]
    assert slot_keys == [duplicate_depth_slot.slot_key]


def test_apply_matrix_rolls_back_when_later_slot_insert_fails(
    chacha_db: CharactersRAGDB,
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    failing_slot_key = f"cg.{character_id}.opening"
    conn = chacha_db.get_connection()
    conn.execute(
        f"""
        CREATE TRIGGER vn_asset_test_fail_cg_insert
        BEFORE INSERT ON vn_asset_slots
        WHEN NEW.slot_key = '{failing_slot_key}'
        BEGIN
            SELECT RAISE(ABORT, 'forced_matrix_failure');
        END
        """
    )

    try:
        with pytest.raises(sqlite3.IntegrityError, match="forced_matrix_failure"):
            service.apply_matrix(pack.id, "starter", {"variant_count": 1})
    finally:
        conn.execute("DROP TRIGGER IF EXISTS vn_asset_test_fail_cg_insert")

    assert failing_slot_key not in {slot["slot_key"] for slot in service.repo.list_slots(pack.id)}
    assert service.repo.list_slots(pack.id) == []


def test_service_scopes_pack_access_to_owner(
    chacha_db: CharactersRAGDB,
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    other_service = VNAssetPackService(chacha_db, owner_user_id=7)

    assert other_service.list_packs() == []
    with pytest.raises(ValueError, match="pack_not_found"):
        other_service.get_pack(pack.id)
    with pytest.raises(ValueError, match="pack_not_found"):
        other_service.update_pack(pack.id, VNAssetPackUpdate(title="Not Mine"))
    with pytest.raises(ValueError, match="pack_not_found"):
        other_service.soft_delete_pack(pack.id)


def test_service_rejects_cross_owner_slot_and_item_updates(
    chacha_db: CharactersRAGDB,
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]
    repo = VNAssetPacksRepository.initialized(chacha_db)
    item = repo.create_item(pack_id=pack.id, slot_id=slot.id, variant_index=0)
    other_service = VNAssetPackService(chacha_db, owner_user_id=7)

    with pytest.raises(ValueError, match="slot_not_found"):
        other_service.update_slot(slot.id, VNAssetSlotUpdate(variant_count=2))
    with pytest.raises(ValueError, match="item_not_found"):
        other_service.review_item(
            item["id"],
            VNAssetReviewRequest(review_status="approved"),
        )


def test_bulk_review_validates_all_items_before_mutating(
    chacha_db: CharactersRAGDB,
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]
    repo = VNAssetPacksRepository.initialized(chacha_db)
    item = repo.create_item(pack_id=pack.id, slot_id=slot.id, variant_index=0)

    with pytest.raises(ValueError, match="item_not_found"):
        service.bulk_review_items(
            VNAssetBulkReviewRequest(
                item_ids=[item["id"], item["id"] + 9999],
                review_status="approved",
            )
        )

    assert repo.get_item(item["id"])["review_status"] == "draft"


def test_stale_approved_slot_status_does_not_make_pack_ready(
    service: VNAssetPackService,
    character_id: int,
) -> None:
    pack = service.create_pack(
        VNAssetPackCreate(title="Starter Pack", primary_character_id=character_id)
    )
    slot = service.apply_matrix(pack.id, "starter", {"variant_count": 1})[0]
    service.update_slot(slot.id, VNAssetSlotUpdate(status="approved"))

    readiness = service.get_readiness(pack.id)

    assert readiness.ready is False
    assert f"required_slot_not_ready:{slot.id}" in readiness.errors


def test_cleanup_request_requires_explicit_approved_opt_in() -> None:
    request = VNAssetCleanupRequest()

    assert request.dry_run is True
    assert request.include_approved is False
    assert request.confirmation_text is None
    assert request.confirmation_token is None


def test_cast_pack_manifest_reports_each_missing_actor(
    client: TestClient, auth_headers: dict[str, str], character_id: int, chacha_db: CharactersRAGDB,
) -> None:
    """Report both neutral actors and every shared starter asset awaiting approval."""
    guest = chacha_db.add_character_card({"name": "Jules", "description": "Guest"})
    cast = {"lead": character_id, "guest": guest}
    url = "/api/v1/vn/vn-assets/packs"
    response = client.post(url, headers=auth_headers, json={
        "title": "Duo", "primary_character_id": character_id, "cast": cast, "apply_starter_matrix": True,
    })
    assert response.status_code == 201
    assert response.json()["cast"] == cast
    manifest = client.get(f"{url}/{response.json()['id']}/manifest", headers=auth_headers)
    assert manifest.status_code == 200
    assert manifest.json()["member_keys"] == ["lead", "guest"]
    missing = manifest.json()["missing_required"]
    assert len(missing) == 5
    for row in missing:
        assert row["reason"] == "no_approved_item"
        expected_fields = {"slot_key", "reason"}
        if row["slot_key"].startswith("sprite."):
            expected_fields.add("member_key")
        assert row.keys() == expected_fields
    assert {row["slot_key"]: row.get("member_key") for row in missing} == {
        f"background.{character_id}.exterior": None,
        f"background.{character_id}.interior": None,
        f"cg.{character_id}.opening": None,
        "sprite.guest.neutral": "guest",
        "sprite.lead.neutral": "lead",
    }


def test_operations_denies_non_admin_before_loading_files(client, monkeypatch):
    """An ordinary pack owner must not see system-wide queue state."""
    def forbidden():
        pytest.fail("file lookup before administrator authorization")

    client.app.dependency_overrides[vn_assets_endpoint._generated_files_repo] = forbidden
    assert client.get("/api/v1/vn/vn-assets/operations").status_code == 403


def test_operations_scopes_storage_and_filters_internal_fields(client, monkeypatch):
    """Only operator-safe projections leave the API."""
    client.app.dependency_overrides[get_request_user] = lambda: User(id=42, username="operator", is_admin=True)
    client.app.dependency_overrides[vn_assets_endpoint._generated_files_repo] = lambda: "registry"

    async def storage(service, files_repo):
        assert service.owner_user_id == 42 and files_repo == "registry"
        return {
            "file_count": 1, "registered_bytes": 12,
            "by_review_status": {"approved": {"registered_bytes": 12, "file_count": 1}},
            "cleanup_history": [{"audit_id": 1, "pack_id": 7, "updated_at": "2026-12-19T00:00:00Z",
                                 "status": "completed", "files_deleted": 2, "reclaimed_bytes": 4,
                                 "blocked_count": 0, "path": "PRIVATE"}],
        }

    workers = AsyncMock(return_value={"queues": [
        {"queue": "vn-assets", "queued": 3, "active": 1, "failed": 0,
         "health": "recent", "diagnostic": None, "prompt": "PRIVATE"},
    ]})
    monkeypatch.setattr(vn_assets_endpoint, "worker_diagnostics", workers)
    monkeypatch.setattr(vn_assets_endpoint, "storage_diagnostics", storage)
    response = client.get("/api/v1/vn/vn-assets/operations")
    assert response.status_code == 200
    assert response.json()["queues"][0]["queued"] == 3
    assert response.json()["cleanup_history"][0]["files_deleted"] == 2
    assert "PRIVATE" not in response.text
