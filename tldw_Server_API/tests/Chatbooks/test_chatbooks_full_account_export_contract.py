import base64
import json
import zipfile
from collections.abc import AsyncIterator
from contextlib import ExitStack
from datetime import datetime
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import chatbooks as chatbooks_endpoints
from tldw_Server_API.app.api.v1.schemas.chatbook_schemas import CreateChatbookRequest
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Chat.document_generator import (
    DocumentGeneratorService,
)
from tldw_Server_API.app.core.Chat.document_generator import (
    DocumentType as GeneratedDocumentType,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_account_inventory import ACCOUNT_DATA_INVENTORY
from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
    FULL_ACCOUNT_EXPORT_MODE,
    ChatbookContent,
    ChatbookManifest,
    ChatbookVersion,
    ConflictResolution,
    ContentItem,
    ContentType,
    ExportJob,
    ExportStatus,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.Chatbooks.exceptions import ExportError
from tldw_Server_API.app.core.Chatbooks.services.jobs_worker import ChatbooksJobError, _handle_export
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

pytestmark = pytest.mark.integration


@pytest.fixture
async def full_account_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fresh_services) -> AsyncIterator[str]:
    """Seed the profile required by a full export in a private AuthNZ database."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    reset_settings()  # the removed pool reset also dropped the cached settings
    pool = await get_db_pool()
    await create_authnz_test_user(
        pool,
        user_id=1,
        username="account-export",
        email="account-export@example.test",
    )
    yield "account-export@example.test"


class _DummyAuditService:
    async def log_event(self, *args, **kwargs) -> None:
        return None


async def _override_user() -> User:
    return User(id=1, username="tester", email=None, is_active=True)


class _CaptureExportService:
    db = None

    def __init__(self) -> None:
        self.calls = []

    async def create_chatbook(self, **kwargs):
        self.calls.append(kwargs)
        return True, "queued", "job-1"


@pytest.fixture
def export_client(monkeypatch):
    service = _CaptureExportService()
    app = FastAPI()
    app.include_router(chatbooks_endpoints.router, prefix="/api/v1")
    app.dependency_overrides[chatbooks_endpoints.get_chatbook_service] = lambda: service
    app.dependency_overrides[chatbooks_endpoints.get_request_user] = _override_user
    app.dependency_overrides[chatbooks_endpoints.get_audit_service_for_user] = lambda: _DummyAuditService()
    return TestClient(app), service


def _payload(**overrides):
    payload = {
        "name": "Account export",
        "description": "Contract check",
        "async_mode": True,
    }
    payload.update(overrides)
    return payload


def _seed_owned_media_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    user_root = DatabasePaths.resolve_user_base_directory(1)
    user_root.mkdir(parents=True, exist_ok=True)
    media_db = create_media_database("1", db_path=str(user_root / DatabasePaths.MEDIA_DB_NAME))
    media_id, _media_uuid, _message = media_db.add_media_with_keywords(
        url="https://example.test/source.txt",
        title="Stored media",
        media_type="document",
        content="stored media body",
        keywords=[],
    )
    artifact_bytes = b"account-owned stored media bytes"
    artifact_path = user_root / "stored_media" / "source.txt"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_bytes(artifact_bytes)
    media_db.insert_media_file(
        media_id=int(media_id),
        file_type="original",
        storage_path="stored_media/source.txt",
        original_filename="source.txt",
        file_size=len(artifact_bytes),
        mime_type="text/plain",
        checksum="sha256:test",
    )
    return media_id, artifact_bytes


def _seed_unresolved_media_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    user_root = DatabasePaths.resolve_user_base_directory(1)
    user_root.mkdir(parents=True, exist_ok=True)
    media_db = create_media_database("1", db_path=str(user_root / DatabasePaths.MEDIA_DB_NAME))
    media_id, _media_uuid, _message = media_db.add_media_with_keywords(
        url="https://example.test/pointer-only",
        title="Pointer media",
        media_type="document",
        content="pointer body",
        keywords=[],
    )
    for index in range(2):
        media_db.insert_media_file(
            media_id=int(media_id),
            file_type=f"derived-{index}",
            storage_path=f"missing_media/artifact-{index}.bin",
            original_filename=f"artifact-{index}.bin",
            file_size=32 + index,
            mime_type="application/octet-stream",
            checksum=f"sha256:missing-{index}",
        )
    return media_id


def test_create_chatbook_schema_allows_omitted_content_selections():
    request = CreateChatbookRequest(name="backup", description="all")

    assert request.content_selections is None


def test_create_chatbook_schema_treats_empty_content_selections_as_full_account():
    request = CreateChatbookRequest(name="backup", description="all", content_selections={})

    assert request.content_selections == {}


@pytest.mark.parametrize("body", [_payload(), _payload(content_selections={})])
def test_export_endpoint_passes_full_account_marker_for_omitted_or_empty_selections(export_client, body):
    client, service = export_client

    response = client.post("/api/v1/chatbooks/export", json=body)

    assert response.status_code == 200
    assert service.calls[-1]["content_selections"] is None


def test_export_endpoint_preserves_explicit_allowlist_with_empty_arrays(export_client):
    client, service = export_client

    response = client.post(
        "/api/v1/chatbooks/export",
        json=_payload(content_selections={"conversation": ["conv-1"], "note": []}),
    )

    assert response.status_code == 200
    assert service.calls[-1]["content_selections"] == {
        ContentType.CONVERSATION: ["conv-1"],
        ContentType.NOTE: [],
    }


@pytest.mark.asyncio
async def test_service_rejects_zero_item_allowlist_before_creating_archive(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = CharactersRAGDB(db_path=str(tmp_path / "chatbooks.db"), client_id="chatbooks-contract")
    service = ChatbookService(user_id=1, db=db, user_id_int=1)

    called = False

    async def _unexpected_archive_creation(*args, **kwargs):
        nonlocal called
        called = True
        return True, "created", str(Path("empty.chatbook"))

    monkeypatch.setattr(service, "_create_chatbook_sync_wrapper", _unexpected_archive_creation)

    success, message, result = await service.create_chatbook(
        name="empty",
        description="empty allowlist",
        content_selections={ContentType.CONVERSATION: []},
        async_mode=False,
    )

    assert success is False
    assert result is None
    assert called is False
    assert "allowlist" in message.lower()


@pytest.mark.asyncio
async def test_full_account_export_expands_to_existing_content_and_manifest_summary(
    tmp_path, monkeypatch, full_account_user
):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    secret_user_id = "SECRET_USER_ID_SHOULD_NOT_APPEAR"
    db = CharactersRAGDB(db_path=str(tmp_path / "chatbooks.db"), client_id="chatbooks-contract")
    note_id = db.add_note(title="Full Account Note", content="exported body")
    service = ChatbookService(user_id=secret_user_id, db=db, user_id_int=1)

    success, message, file_path = await service.create_chatbook(
        name="full account",
        description="full account archive",
        content_selections=None,
        format_version=ChatbookVersion.V1_1,
        async_mode=False,
    )

    assert success is True, message
    assert file_path is not None
    with zipfile.ZipFile(file_path) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json"))
        profile = json.loads(zf.read("json/account_profile.json"))

    note_path = f"content/notes/note_{note_id}.md"
    assert note_path in names
    assert any(item["type"] == "note" and item["file_path"] == note_path for item in manifest["content_items"])
    assert {row["category"] for row in manifest["account_inventory"]} == {
        row.category for row in ACCOUNT_DATA_INVENTORY
    }
    summary = manifest["account_inventory_summary"]
    assert summary["counts"]["notes"] == 1
    assert summary["counts"]["media_pointers"] == 0
    assert summary["pointer_only_count"] == 0
    assert summary["sensitive_category_count"] >= 1
    assert summary["warning_count"] >= 1
    assert summary["archive_size_bytes"] == Path(file_path).stat().st_size
    assert summary["post_write_verification"] is True
    assert service.build_export_job_metadata(file_path)["post_write_verification"] is True
    assert manifest["statistics"]["notes"] == 1
    assert manifest["statistics"]["account_profiles"] == 1
    assert profile["profile"]["identity.email"] == full_account_user
    assert secret_user_id not in json.dumps(manifest)


def test_completed_export_api_timestamps_include_explicit_timezone(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = CharactersRAGDB(db_path=str(tmp_path / "chatbooks.db"), client_id="chatbooks-timezone")
    service = ChatbookService(user_id=1, db=db, user_id_int=1)
    job = ExportJob(
        job_id="timezone-job",
        user_id=service.user_id,
        status=ExportStatus.COMPLETED,
        chatbook_name="Timezone export",
    )
    job.started_at = job.created_at
    job.completed_at = job.created_at
    service._save_export_job(job)

    app = FastAPI()
    app.include_router(chatbooks_endpoints.router, prefix="/api/v1")
    app.dependency_overrides[chatbooks_endpoints.get_chatbook_service] = lambda: service
    app.dependency_overrides[chatbooks_endpoints.get_request_user] = _override_user

    response = TestClient(app).get(f"/api/v1/chatbooks/export/jobs/{job.job_id}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["progress_percentage"] == 100
    assert payload["total_items"] == 0
    assert payload["processed_items"] == 0
    for field in ("created_at", "started_at", "completed_at"):
        timestamp = payload[field]
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        assert parsed.tzinfo is not None, f"{field} was timezone-naive: {timestamp}"


@pytest.mark.asyncio
async def test_full_account_character_image_round_trips_with_complete_manifest(
    tmp_path, monkeypatch, full_account_user
):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    image = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0X8AAAAASUVORK5CYII="
    )
    db = CharactersRAGDB(db_path=str(tmp_path / "source.db"), client_id="image-source")
    character_id = db.add_character_card({"name": "Image character", "image": image})
    service = ChatbookService(user_id="1", db=db, user_id_int=1)

    success, message, archive_path = await service.create_chatbook(
        name="image account",
        description="image account",
        content_selections=None,
        format_version=ChatbookVersion.V1_1,
        async_mode=False,
    )

    assert success is True, message
    with zipfile.ZipFile(archive_path) as archive:
        manifest = ChatbookManifest.from_dict(json.loads(archive.read("manifest.json")))
        character_path = f"content/characters/character_{character_id}.json"
        payload = json.loads(archive.read(character_path))
    assert manifest.total_characters == 2  # Account export also includes the seeded default character.
    assert any(item.file_path == character_path for item in manifest.content_items)
    assert payload["image_encoding"] == "base64"
    restored_db = CharactersRAGDB(db_path=str(tmp_path / "destination.db"), client_id="1", owner_user_id="1")
    restored_service = ChatbookService(user_id="1", db=restored_db, user_id_int=1)
    import_path = restored_service.import_dir / "image-restore.chatbook"
    import_path.write_bytes(Path(archive_path).read_bytes())

    success, message, result = await restored_service.import_chatbook(
        str(import_path),
        content_selections={ContentType.CHARACTER: [str(character_id)]},
        conflict_resolution=ConflictResolution.SKIP,
        async_mode=False,
        admission=restored_db.capture_chat_write_admission(),
    )

    assert success is True, message
    assert result["imported_items"]["character"] == 1
    assert restored_db.get_character_card_by_name("Image character")["image"] == image


@pytest.mark.parametrize(
    ("version", "storage"),
    [
        (ChatbookVersion.V1, "sqlite"),
        (ChatbookVersion.V1_1, "sqlite"),
        pytest.param(ChatbookVersion.V1_1, "postgres", marks=pytest.mark.postgres),
    ],
)
def test_mounted_portrait_and_plain_character_round_trip(
    export_client, tmp_path, monkeypatch, version, storage, request
):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    client, _ = export_client
    client.app.add_middleware(ChaChaOperationMiddleware)
    del client.app.dependency_overrides[chatbooks_endpoints.get_chatbook_service]
    database_dep = chatbooks_endpoints.get_chacha_db
    backend = request.getfixturevalue("pg_restricted_backend") if storage == "postgres" else None
    with ExitStack() as cleanup, scoped_context(user_id=1, is_admin=False):
        source = CharactersRAGDB(tmp_path / "source.db", client_id="1", owner_user_id="1", backend=backend)
        destination = CharactersRAGDB(tmp_path / "destination.db", client_id="1", owner_user_id="1")
        cleanup.callback(source.close_all_connections)
        cleanup.callback(destination.close_all_connections)
        source.add_keyword("Portraits")
        assert source.count_chatbook_scope_category("tags_categories_relationships") == 1  # nosec B101
        images = {"Illustrated": b"\x00\xff\xc2", "Plain": None}
        ids = [
            str(source.add_character_card({"name": name, "description": "Résumé", "image": image}))
            for name, image in images.items()
        ]
        if storage == "sqlite" and version is ChatbookVersion.V1_1:
            # Older PostgreSQL drivers expose bytea as a memoryview; exercise both shapes on CI.
            get_card = source.get_character_card_by_id

            def get_card_with_byte_view(identifier):
                card = get_card(identifier)
                if card and card["image"] is not None:
                    card["image"] = memoryview(card["image"])
                return card

            monkeypatch.setattr(source, "get_character_card_by_id", get_card_with_byte_view)
        client.app.dependency_overrides[database_dep] = lambda: source
        created = client.post(
            "/api/v1/chatbooks/export",
            json=_payload(
                content_selections={"character": ids},
                async_mode=False,
                format_version=version.value,
            ),
        )
        created.raise_for_status()
        download = client.get(created.json()["download_url"])
        download.raise_for_status()
        with zipfile.ZipFile(BytesIO(download.content)) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            members = {entry["file_path"] for entry in manifest["content_items"]}
            assert members == {f"content/characters/character_{identifier}.json" for identifier in ids}  # nosec B101
            assert members == {path for path in archive.namelist() if path.startswith("content/characters/")}  # nosec B101
            if version is ChatbookVersion.V1_1:
                assert members <= {entry["path"] for entry in manifest["file_inventory"]}  # nosec B101
            for member in members:
                card = json.loads(archive.read(member))
                assert card["description"] == "Résumé"  # nosec B101
                if card["image"] is not None:
                    assert base64.b64decode(card["image"], validate=True) == images[card["name"]]  # nosec B101

        client.app.dependency_overrides[database_dep] = lambda: destination

        async def capture_admission(_owner, db):
            return db.capture_chat_write_admission()

        monkeypatch.setattr(chatbooks_endpoints, "capture_owner_chat_write_admission", capture_admission)
        restored = client.post(
            "/api/v1/chatbooks/import",
            files={"file": ("cards.chatbook", download.content)},
            data={"async_mode": "false", "prefix_imported": "false"},
        )
        restored.raise_for_status()
        assert restored.json()["imported_items"] == {"character": 2}  # nosec B101
        for name, image in images.items():
            card = destination.get_character_card_by_name(name)
            assert (card["description"], card["image"]) == ("Résumé", image)  # nosec B101


@pytest.mark.parametrize(
    ("raw_size", "error"),
    [
        (3 * 1024**2 // 4 + 1, "portrait"),
        (3 * 1024**2 // 4, "character record"),
    ],
)
def test_oversize_portrait_fails_before_staging_a_character(tmp_path, monkeypatch, raw_size, error):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("CHATBOOKS_MAX_FILE_IN_ARCHIVE_MB", "1")
    db = CharactersRAGDB(tmp_path / "source.db", client_id="1")
    try:
        # Check both the encoded portrait alone and the complete JSON member at the boundary.
        identifier = db.add_character_card({"name": "Too large", "image": bytes(raw_size)})
        service = ChatbookService(user_id="1", db=db, user_id_int=1)
        manifest = ChatbookManifest(ChatbookVersion.V1, "Oversize", "")
        with pytest.raises(ExportError, match=f"(?i){error}"):
            service._collect_characters([str(identifier)], tmp_path, manifest, ChatbookContent())
        assert not manifest.content_items  # nosec B101
        assert not list((tmp_path / "content").rglob("*.json"))  # nosec B101
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
async def test_character_serialization_failure_marks_job_failed_without_archive(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = CharactersRAGDB(db_path=str(tmp_path / "source.db"), client_id="unsupported-source")
    character_id = db.add_character_card({"name": "Unsupported character"})
    original_get = db.get_character_card_by_id

    def unsupported_character(identifier):
        character = original_get(identifier)
        character["extensions"] = {"unsupported": object()}
        return character

    monkeypatch.setattr(db, "get_character_card_by_id", unsupported_character)
    service = ChatbookService(user_id="1", db=db, user_id_int=1)
    job = ExportJob("unsupported-export", "1", ExportStatus.PENDING, "unsupported export")
    service._save_export_job(job)

    await service._create_chatbook_job_async(
        job.job_id,
        job.chatbook_name,
        "unsupported data",
        {ContentType.CHARACTER: [str(character_id)]},
        None,
        False,
        "compressed",
        False,
        True,
        [],
        [],
    )

    completed = service._get_export_job(job.job_id)
    assert completed.status is ExportStatus.FAILED
    assert completed.output_path is None
    assert not list(service.export_dir.glob("*.chatbook"))


@pytest.mark.asyncio
async def test_failed_character_export_does_not_leave_partial_files(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = CharactersRAGDB(db_path=str(tmp_path / "source.db"), client_id="unsupported-source")
    character_id = db.add_character_card({"name": "Unsupported character"})
    original_get = db.get_character_card_by_id

    def unsupported_character(identifier):
        character = original_get(identifier)
        character["extensions"] = {"unsupported": object()}
        return character

    monkeypatch.setattr(db, "get_character_card_by_id", unsupported_character)
    service = ChatbookService(user_id="1", db=db, user_id_int=1)

    success, message, output_path = await service.create_chatbook(
        name="unsupported",
        description="unsupported",
        content_selections={ContentType.CHARACTER: [str(character_id)]},
        format_version=ChatbookVersion.V1_1,
        async_mode=False,
    )

    assert success is False
    assert "collecting character" in message
    assert output_path is None
    assert not list(service.temp_dir.rglob("*.json"))
    assert not list(service.export_dir.glob("*.chatbook"))


@pytest.mark.parametrize(
    "image_payload",
    [
        {"image_encoding": "future", "image": "YQ=="},
        {"image_encoding": "base64", "image": "!invalid!"},
        {"image_encoding": "base64", "image": None},
    ],
)
@pytest.mark.asyncio
async def test_character_import_rejects_invalid_binary_encoding_before_insert(tmp_path, monkeypatch, image_payload):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = CharactersRAGDB(db_path=str(tmp_path / "destination.db"), client_id="1", owner_user_id="1")
    service = ChatbookService(user_id="1", db=db, user_id_int=1)
    character_path = "content/characters/character_1.json"
    manifest = ChatbookManifest(ChatbookVersion.V1, "invalid", "invalid")
    manifest.total_characters = 1
    manifest.content_items = [ContentItem("1", ContentType.CHARACTER, "Invalid image", file_path=character_path)]
    archive_path = service.import_dir / "invalid-image.chatbook"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest.to_dict()))
        archive.writestr(character_path, json.dumps({"name": "Invalid image", **image_payload}))

    success, _message, result = await service.import_chatbook(
        str(archive_path),
        content_selections={ContentType.CHARACTER: ["1"]},
        conflict_resolution=ConflictResolution.SKIP,
        async_mode=False,
        admission=db.capture_chat_write_admission(),
    )

    assert success is False
    assert result["imported_items"] == {}
    assert any("Error importing character" in warning for warning in result["warnings"])
    assert db.get_character_card_by_name("Invalid image") is None


@pytest.mark.asyncio
async def test_full_account_export_includes_generated_documents_even_when_option_is_false(
    tmp_path, monkeypatch, full_account_user
):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = CharactersRAGDB(db_path=str(tmp_path / "chatbooks.db"), client_id="chatbooks-contract")
    doc_service = DocumentGeneratorService(db, user_id="1")
    document_id = doc_service._save_generated_document(
        conversation_id=None,
        document_type=GeneratedDocumentType.SUMMARY,
        title="Generated summary",
        content="Generated account-owned content",
        provider="test-provider",
        model="test-model",
        generation_time_ms=25,
        token_count=8,
    )
    service = ChatbookService(user_id="doc-user", db=db, user_id_int=1)

    success, message, file_path = await service.create_chatbook(
        name="full generated account",
        description="full account archive with generated documents",
        content_selections=None,
        include_generated_content=False,
        format_version=ChatbookVersion.V1_1,
        async_mode=False,
    )

    assert success is True, message
    assert file_path is not None
    with zipfile.ZipFile(file_path) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json"))

    document_path = f"content/generated_documents/document_{document_id}.json"
    assert document_path in names
    assert manifest["configuration"]["include_generated_content"] is True
    assert manifest["account_inventory_summary"]["counts"]["generated_documents"] == 1


@pytest.mark.asyncio
async def test_full_account_export_bundles_owned_media_artifact_bytes(tmp_path, monkeypatch, full_account_user):
    media_id, artifact_bytes = _seed_owned_media_artifact(tmp_path, monkeypatch)
    db = CharactersRAGDB(db_path=str(tmp_path / "chatbooks.db"), client_id="chatbooks-contract")
    service = ChatbookService(user_id="media-user", db=db, user_id_int=1)

    success, message, file_path = await service.create_chatbook(
        name="full media account",
        description="full account archive with stored media",
        content_selections=None,
        format_version=ChatbookVersion.V1_1,
        async_mode=False,
    )

    assert success is True, message
    assert file_path is not None
    with zipfile.ZipFile(file_path) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json"))
        media_payload = json.loads(zf.read(f"content/media/media_{media_id}.json"))
        stored_artifact = media_payload["stored_artifacts"][0]
        archived_artifact_path = stored_artifact["archive_path"]
        archived_artifact_bytes = zf.read(archived_artifact_path)

    assert f"content/media/media_{media_id}.json" in names
    assert archived_artifact_path in names
    assert archived_artifact_bytes == artifact_bytes
    assert stored_artifact["bundled"] is True
    assert stored_artifact["pointer_only"] is False
    assert "storage_path" not in stored_artifact
    summary = manifest["account_inventory_summary"]
    assert summary["counts"]["media_records"] == 1
    assert summary["counts"]["media_stored_artifacts"] == 1
    assert summary["counts"]["media_pointers"] == 1


@pytest.mark.asyncio
async def test_full_account_export_reports_each_unresolved_media_artifact_pointer(
    tmp_path, monkeypatch, full_account_user
):
    media_id = _seed_unresolved_media_artifacts(tmp_path, monkeypatch)
    db = CharactersRAGDB(db_path=str(tmp_path / "chatbooks.db"), client_id="chatbooks-contract")
    service = ChatbookService(user_id="media-user", db=db, user_id_int=1)

    success, message, file_path = await service.create_chatbook(
        name="full pointer account",
        description="full account archive with unresolved stored artifacts",
        content_selections=None,
        format_version=ChatbookVersion.V1_1,
        async_mode=False,
    )

    assert success is True, message
    assert file_path is not None
    with zipfile.ZipFile(file_path) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        media_payload = json.loads(zf.read(f"content/media/media_{media_id}.json"))

    assert len(media_payload["stored_artifacts"]) == 2
    assert all(artifact["pointer_only"] is True for artifact in media_payload["stored_artifacts"])
    assert all("archive_path" not in artifact for artifact in media_payload["stored_artifacts"])
    assert all("storage_path" not in artifact for artifact in media_payload["stored_artifacts"])
    summary = manifest["account_inventory_summary"]
    assert summary["counts"]["media_pointers"] == 3
    assert summary["pointer_only_count"] == 3
    assert any(
        "2 stored media artifact pointer(s)" in warning
        for warning in summary["warnings"]
    )
    assert summary["warning_count"] == len(summary["warnings"])


@pytest.mark.asyncio
async def test_explicit_media_export_respects_include_media_false(tmp_path, monkeypatch):
    media_id, _artifact_bytes = _seed_owned_media_artifact(tmp_path, monkeypatch)
    db = CharactersRAGDB(db_path=str(tmp_path / "chatbooks.db"), client_id="chatbooks-contract")
    service = ChatbookService(user_id="media-user", db=db, user_id_int=1)

    success, message, file_path = await service.create_chatbook(
        name="metadata only media",
        description="explicit media archive without stored bytes",
        content_selections={ContentType.MEDIA: [str(media_id)]},
        include_media=False,
        format_version=ChatbookVersion.V1_1,
        async_mode=False,
    )

    assert success is True, message
    assert file_path is not None
    with zipfile.ZipFile(file_path) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json"))
        media_payload = json.loads(zf.read(f"content/media/media_{media_id}.json"))

    assert not any(name.startswith("content/media/files/") for name in names)
    assert media_payload["stored_artifacts"] == []
    assert manifest["account_inventory_summary"]["counts"]["media_stored_artifacts"] == 0


def test_full_account_explainer_session_listing_pages_all_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    user_root = DatabasePaths.resolve_user_base_directory(1)
    user_root.mkdir(parents=True, exist_ok=True)
    (user_root / DatabasePaths.EXPLAINER_DB_NAME).touch()
    db = CharactersRAGDB(db_path=str(tmp_path / "chatbooks.db"), client_id="chatbooks-contract")
    service = ChatbookService(user_id="1", db=db, user_id_int=1)
    offsets_seen = []

    class _Repo:
        def list_session_summaries(self, *, owner_user_id, limit, offset, include_archived=False):
            del owner_user_id, include_archived
            offsets_seen.append(offset)
            total = 250
            end = min(offset + limit, total)
            return [SimpleNamespace(id=f"session-{index}") for index in range(offset, end)], total

    monkeypatch.setattr(service, "_get_explainer_repo", lambda: _Repo())

    session_ids = service._list_all_explainer_session_ids()

    assert len(session_ids) == 250
    assert session_ids[0] == "session-0"
    assert session_ids[-1] == "session-249"
    assert offsets_seen == [0, 100, 200]


@pytest.mark.asyncio
async def test_service_async_payload_preserves_full_account_selection_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    db = CharactersRAGDB(db_path=str(tmp_path / "chatbooks.db"), client_id="chatbooks-contract")
    service = ChatbookService(user_id=1, db=db, user_id_int=1)
    captured_payload = {}

    def _capture_create_job(_self, **kwargs):
        captured_payload.update(kwargs["payload"])
        return {"uuid": "core-job-123"}

    monkeypatch.setattr(service, "_save_export_job_with_quota", lambda _job, _limits=None: None)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Jobs.manager.JobManager.create_job",
        _capture_create_job,
    )

    success, _message, _job_id = await service.create_chatbook(
        name="full account",
        description="async marker",
        content_selections=None,
        format_version=ChatbookVersion.V1,
        async_mode=True,
    )

    assert success is True
    assert captured_payload["selection_mode"] == FULL_ACCOUNT_EXPORT_MODE
    assert captured_payload["content_selections"] is None


@pytest.mark.asyncio
async def test_jobs_worker_preserves_full_account_mode_for_archive_creation():
    captured_kwargs = {}

    class _Service:
        def _claim_export_job(self, _job_id):
            return True

        async def _create_chatbook_sync_wrapper(self, **kwargs):
            captured_kwargs.update(kwargs)
            return True, "ok", "export.chatbook"

        def _get_export_job(self, _job_id):
            return None

    await _handle_export(
        _Service(),
        {
            "name": "full account queued",
            "description": "queued",
            "selection_mode": FULL_ACCOUNT_EXPORT_MODE,
            "content_selections": None,
        },
        "job-1",
    )

    assert captured_kwargs["selection_mode"] == FULL_ACCOUNT_EXPORT_MODE
    assert captured_kwargs["content_selections"] is None


@pytest.mark.asyncio
async def test_jobs_worker_treats_legacy_empty_mapping_payload_as_full_account():
    captured_kwargs = {}

    class _Service:
        def _claim_export_job(self, _job_id):
            return True

        async def _create_chatbook_sync_wrapper(self, **kwargs):
            captured_kwargs.update(kwargs)
            return True, "ok", "export.chatbook"

        def _get_export_job(self, _job_id):
            return None

    await _handle_export(
        _Service(),
        {
            "name": "legacy full account queued",
            "description": "queued",
            "content_selections": {},
        },
        "job-1",
    )

    assert captured_kwargs["selection_mode"] == FULL_ACCOUNT_EXPORT_MODE
    assert captured_kwargs["content_selections"] is None


@pytest.mark.asyncio
async def test_jobs_worker_marks_export_job_failed_for_zero_item_allowlist():
    saved_jobs = []
    export_job = ExportJob(
        job_id="job-1",
        user_id="user-1",
        status=ExportStatus.IN_PROGRESS,
        chatbook_name="empty allowlist",
    )

    class _Service:
        def _claim_export_job(self, _job_id):
            return True

        def _get_export_job(self, _job_id):
            return export_job

        def _save_export_job(self, job):
            saved_jobs.append(job)

    with pytest.raises(ChatbooksJobError, match="allowlist") as exc_info:
        await _handle_export(
            _Service(),
            {
                "name": "empty allowlist",
                "description": "queued",
                "selection_mode": "allowlist",
                "content_selections": {"conversation": []},
            },
            "job-1",
        )

    assert exc_info.value.retryable is False
    assert len(saved_jobs) == 1
    assert saved_jobs[0].status is ExportStatus.FAILED
    assert saved_jobs[0].completed_at is not None
    assert "allowlist" in saved_jobs[0].error_message


@pytest.mark.asyncio
async def test_full_account_scope_tag_count_matches_export(tmp_path, monkeypatch, full_account_user):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "content"))
    with ExitStack() as cleanup:
        db = CharactersRAGDB(db_path=str(DatabasePaths.get_chacha_db_path(1)), client_id="1")
        cleanup.callback(db.close_connection)
        assert db.add_keyword("s02-roundtrip-tag") is not None  # nosec B101 -- Pytest behavior assertion.
        service = ChatbookService(user_id="1", db=db, user_id_int=1)
        scope = {row["category"]: row for row in service.get_full_account_export_scope()["categories"]}
        success, message, archive_path = await service.create_chatbook(
            name="S02 tag scope",
            description="Exact scope count",
            format_version=ChatbookVersion.V1_1,
            content_selections=None,
            async_mode=False,
        )
        assert success, message  # nosec B101 -- Pytest behavior assertion.
        with zipfile.ZipFile(archive_path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
        assert manifest["account_inventory_summary"]["counts"]["tags_categories_relationships"] == 1  # nosec B101 -- Pytest behavior assertion.
        assert scope["tags_categories_relationships"]["count"] == 1  # nosec B101 -- Pytest behavior assertion.
        assert scope["tags_categories_relationships"]["restore_status"] == "non_restorable"  # nosec B101 -- Pytest behavior assertion.
        assert scope["tags_categories_relationships"]["warning"]  # nosec B101 -- Pytest behavior assertion.


@pytest.mark.asyncio
@pytest.mark.parametrize("row_counts", [(3,), (0,), (2, 0)])
async def test_full_account_scope_embedding_collection_count_matches_export(
    tmp_path,
    monkeypatch,
    full_account_user,
    row_counts,
):
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "content"))
    with ExitStack() as cleanup:
        db = CharactersRAGDB(db_path=str(DatabasePaths.get_chacha_db_path(1)), client_id="1")
        cleanup.callback(db.close_connection)
        chroma = ChromaDBManager(
            user_id="1",
            user_embedding_config={
                "USER_DB_BASE_DIR": str(DatabasePaths.get_user_db_base_dir()),
                "chroma_client_settings": {"backend": "persistent", "anonymized_telemetry": False},
            },
        )
        cleanup.callback(chroma.close)
        for index, count in enumerate(row_counts):
            collection = chroma.get_or_create_collection(collection_name=f"s02-scope-{index}")
            if count:
                collection.add(
                    ids=[f"row-{i}" for i in range(count)],
                    documents=[f"Rowan fact {i}" for i in range(count)],
                    embeddings=[[float(i), 1.0] for i in range(count)],
                )
        assert (chroma.user_chroma_path / "chroma.sqlite3").is_file()  # nosec B101 -- Pytest behavior assertion.
        service = ChatbookService(user_id="1", db=db, user_id_int=1)
        service._chroma_manager = chroma
        scope = {row["category"]: row for row in service.get_full_account_export_scope()["categories"]}
        success, message, archive_path = await service.create_chatbook(
            name="S02 embedding scope",
            description="Collection units",
            format_version=ChatbookVersion.V1_1,
            content_selections=None,
            include_embeddings=True,
            async_mode=False,
        )
        assert success, message  # nosec B101 -- Pytest behavior assertion.
        with zipfile.ZipFile(archive_path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
        assert manifest["account_inventory_summary"]["counts"]["embeddings"] == len(row_counts)  # nosec B101 -- Pytest behavior assertion.
        assert scope["embeddings"]["count"] == len(row_counts)  # nosec B101 -- Pytest behavior assertion.


@pytest.mark.asyncio
async def test_full_account_scope_counts_media_vectors_without_chroma(tmp_path, monkeypatch, full_account_user):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "content"))
    with ExitStack() as cleanup:
        db = CharactersRAGDB(db_path=str(DatabasePaths.get_chacha_db_path(1)), client_id="1")
        cleanup.callback(db.close_connection)
        media_db = create_media_database("1", db_path=str(DatabasePaths.get_media_db_path(1)))
        cleanup.callback(media_db.close_connection)
        for index in range(2):
            media_id, _, _ = media_db.add_media_with_keywords(
                url=f"https://example.test/s02-vector-{index}",
                title=f"S02 vector source {index}",
                media_type="document",
                content="Rowan Observatory uses Selene.",
                keywords=[],
                owner_user_id=1,
            )
            if index == 0:
                media_db.set_media_vector_embedding(int(media_id), bytes.fromhex("0000803f00000000"))
        service = ChatbookService(user_id="1", db=db, user_id_int=1)
        service._media_db = media_db
        scope = {row["category"]: row for row in service.get_full_account_export_scope()["categories"]}
        success, message, archive_path = await service.create_chatbook(
            name="S02 media vectors",
            description="Media vector units",
            format_version=ChatbookVersion.V1_1,
            content_selections=None,
            include_embeddings=True,
            async_mode=False,
        )
        assert success, message  # nosec B101 -- Pytest behavior assertion.
        with zipfile.ZipFile(archive_path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
        assert manifest["account_inventory_summary"]["counts"]["embeddings"] == 1  # nosec B101 -- Pytest behavior assertion.
        assert scope["embeddings"]["count"] == 1  # nosec B101 -- Pytest behavior assertion.
