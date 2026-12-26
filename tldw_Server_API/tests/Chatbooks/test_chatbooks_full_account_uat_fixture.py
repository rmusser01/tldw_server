from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.notifications import router as notifications_router
from tldw_Server_API.app.core.AuthNZ.jwt_service import create_access_token
from tldw_Server_API.app.core.Utils.app_services import app_services

pytestmark = pytest.mark.integration


SCRIPT_PATH = (
    Path(__file__).resolve().parents[3]
    / "Helper_Scripts"
    / "Testing-related"
    / "chatbooks_full_account_uat_fixture.py"
)

_NOTIFICATION_ENDPOINTS = (
    ("GET", "/api/v1/notifications", None),
    ("GET", "/api/v1/notifications/unread-count", None),
    ("GET", "/api/v1/notifications/preferences", None),
    ("GET", "/api/v1/notifications/stream", None),
    ("POST", "/api/v1/notifications/mark-read", {"ids": [999_999]}),
    ("POST", "/api/v1/notifications/999999/dismiss", None),
    ("POST", "/api/v1/notifications/999999/snooze", {"minutes": 15}),
    ("DELETE", "/api/v1/notifications/999999/snooze", None),
    ("PATCH", "/api/v1/notifications/preferences", {"reminder_enabled": False}),
)


@pytest.fixture(autouse=True)
def _use_native_account_chroma(monkeypatch: pytest.MonkeyPatch) -> None:
    """Account backups exercise persistent collections across fixture phases."""
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")


def _load_fixture_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("chatbooks_full_account_uat_fixture", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load fixture helper: {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _effective_auth_state(fixture: ModuleType, user_id: int) -> tuple[list[str], list[str]]:
    repo = fixture.AuthnzRbacRepo(
        client_id=f"chatbooks_full_account_uat_test_{id(fixture)}_{user_id}"
    )
    roles = sorted(str(row["name"]) for row in repo.get_user_roles(user_id))
    permissions = sorted(str(name) for name in repo.get_effective_permissions(user_id))
    return roles, permissions


def _notification_auth_client(user_id: int, role: str = "user") -> tuple[TestClient, dict[str, str]]:
    app_services().jwt_service = None
    access_token = create_access_token(user_id, "chatbooks-backup-source", role)
    app = FastAPI()
    app.include_router(notifications_router, prefix="/api/v1")
    return TestClient(app), {"Authorization": f"Bearer {access_token}"}


@pytest.mark.asyncio
async def test_prepare_fails_when_user_lacks_effective_notification_permission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _load_fixture_module()
    real_rbac_repo = fixture.AuthnzRbacRepo

    class _MissingNotificationPermissionRepo:
        def __init__(self, *, client_id: str) -> None:  # noqa: ARG002
            pass

        def get_effective_permissions(self, user_id: int) -> list[str]:  # noqa: ARG002
            return ["notifications.read"]

    monkeypatch.setattr(fixture, "AuthnzRbacRepo", _MissingNotificationPermissionRepo, raising=False)

    with pytest.raises(
        RuntimeError,
        match=r"missing required notification permissions: notifications\.control",
    ):
        await fixture.prepare(tmp_path)

    monkeypatch.setattr(fixture, "AuthnzRbacRepo", real_rbac_repo)
    roles, _ = _effective_auth_state(fixture, 1)
    assert roles == ["user"]


@pytest.mark.asyncio
async def test_prepare_and_reset_create_separate_source_and_empty_destination(tmp_path: Path) -> None:
    fixture = _load_fixture_module()

    prepared = await fixture.prepare(tmp_path)
    archive_path = Path(prepared["archive_path"])
    expected_path = Path(prepared["expected_path"])
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    roles, permissions = _effective_auth_state(fixture, int(prepared["source_user_id"]))

    assert archive_path == tmp_path / "source" / "full-account.chatbook"
    assert archive_path.is_file()
    assert expected_path == tmp_path / "expected.json"
    assert expected["source_user_id"] != expected["destination_user_id"]
    assert expected["media"]["artifact_sha256"]
    assert expected["embeddings"]["collection_ids"]
    assert expected["embeddings"]["row_count"] == len(expected["embeddings"]["rows"])
    assert set(expected["account_inventory"]["source_counts"]) == {
        row.category for row in fixture.ACCOUNT_DATA_INVENTORY
    }
    assert roles == ["user"]
    assert {"notifications.read", "notifications.control"}.issubset(permissions)

    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("manifest.json"))
        profile_payload = json.loads(archive.read("json/account_profile.json"))
        settings_payload = json.loads(archive.read("json/account_settings.json"))
        archived_media = archive.read(expected["media"]["archive_path"])
        archived_files = {
            name: archive.read(name)
            for name in names
            if not name.endswith("/")
        }

    assert profile_payload["schema_version"] == "1.0"
    assert profile_payload["profile"]["identity.email"] == expected["profile"]["identity.email"]
    assert settings_payload["schema_version"] == "1.0"
    assert settings_payload["overrides"] == expected["settings"]
    inventory_paths = {entry["path"] for entry in manifest["file_inventory"]}
    assert "json/account_profile.json" in inventory_paths
    assert "json/account_settings.json" in inventory_paths
    assert manifest["account_inventory_summary"]["counts"]["account_profiles"] == 1
    assert manifest["account_inventory_summary"]["counts"]["account_settings"] == 1
    assert expected["profile"]["identity.email"] not in json.dumps(manifest)
    source_password_hash = fixture._fixture_password_hash("chatbooks-backup-source").encode()
    assert all(source_password_hash not in data for data in archived_files.values())
    assert all(str(tmp_path).encode() not in data for data in archived_files.values())
    assert expected["media"]["archive_path"] in names
    assert fixture.sha256_bytes(archived_media) == expected["media"]["artifact_sha256"]

    reset = await fixture.reset_destination(tmp_path)
    destination_roles, destination_permissions = _effective_auth_state(
        fixture,
        int(reset["destination_user_id"]),
    )

    assert reset["destination_user_id"] == expected["destination_user_id"]
    assert reset["counts"] == expected["account_inventory"]["clean_destination_counts"]
    assert reset["counts"]["account_profile"] == 1
    assert reset["counts"]["account_settings"] == 1
    assert reset["counts"]["characters"] == 1
    assert all(
        count == 0
        for category, count in reset["counts"].items()
        if category not in {"account_profile", "account_settings", "characters"}
    )
    assert destination_roles == ["user"]
    assert {"notifications.read", "notifications.control"}.issubset(destination_permissions)
    assert archive_path.is_file(), "reset-destination must not move or copy the source archive"
    with pytest.raises(fixture.FixtureVerificationError, match="destination"):
        await fixture.verify(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["ndarray", "list"])
async def test_fixture_round_trip_verifies_full_inventory_and_exact_embeddings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
) -> None:
    import numpy as np
    from chromadb.api.models.Collection import Collection

    storage_root = tmp_path / "configured-blob-storage"
    monkeypatch.setenv("FILE_STORAGE_PATH", str(storage_root))
    fixture = _load_fixture_module()
    native_shapes = []
    original_get = Collection.get

    def read(collection, *args, **kwargs):
        result = original_get(collection, *args, **kwargs)
        matrix = result.get("embeddings")
        if collection.name == fixture.COLLECTION_NAME and matrix is not None and len(matrix):
            assert isinstance(matrix, np.ndarray)
            native_shapes.append(matrix.shape)
            if legacy:
                result["embeddings"] = matrix.tolist()
        return result

    monkeypatch.setattr(Collection, "get", read)
    prepared = await fixture.prepare(tmp_path)
    expected = json.loads(Path(prepared["expected_path"]).read_text(encoding="utf-8"))
    await fixture.reset_destination(tmp_path)

    imported = await fixture.import_archive(tmp_path, prepared["archive_path"])
    verified = await fixture.verify(tmp_path)

    assert imported["success"] is True
    assert verified["profile"] == {"identity.email": fixture.DESTINATION_EMAIL}
    assert verified["settings"] == expected["settings"]
    assert verified["characters"] == [
        {"name": character["name"]} for character in expected["characters"]
    ]
    assert verified["account_inventory_counts"] == expected["account_inventory"]["source_counts"]
    artifact_path = Path(verified["media"]["artifact_path"])
    assert artifact_path.is_relative_to(storage_root / str(expected["destination_user_id"]))
    original_bytes = artifact_path.read_bytes()
    artifact_path.write_bytes(b"tampered stored media")
    try:
        with pytest.raises(fixture.FixtureVerificationError, match="artifact SHA-256 does not match"):
            await fixture.verify(tmp_path)
    finally:
        artifact_path.write_bytes(original_bytes)
    artifact_path.unlink()
    try:
        with pytest.raises(fixture.FixtureVerificationError, match="artifact path is invalid"):
            await fixture.verify(tmp_path)
    finally:
        artifact_path.write_bytes(original_bytes)
    destination_db = fixture.create_media_database(
        str(expected["destination_user_id"]),
        db_path=str(fixture.DatabasePaths.get_media_db_path(expected["destination_user_id"])),
    )
    destination_media = fixture.get_media_by_title(destination_db, expected["media"]["title"])
    assert (len(fixture.COLLECTION_IDS), len(fixture.COLLECTION_EMBEDDINGS[0])) in native_shapes
    expected_rows = [
        {
            **row,
            "metadata": {
                **row["metadata"],
                "media_id": int(destination_media["id"]),
                "media_uuid": str(destination_media["uuid"]),
            },
        }
        for row in expected["embeddings"]["rows"]
    ]
    assert verified["embeddings"] == {
        "collection_name": expected["embeddings"]["collection_name"],
        "collection_ids": expected["embeddings"]["collection_ids"],
        "row_count": expected["embeddings"]["row_count"],
        "rows": expected_rows,
    }

    service = fixture._new_chatbook_service(int(expected["destination_user_id"]))
    collection = service._get_chroma_manager().get_collection(expected["embeddings"]["collection_name"])
    collection.update(
        ids=[expected_rows[0]["id"]],
        metadatas=[
            {**expected_rows[0]["metadata"], "media_uuid": expected["embeddings"]["rows"][0]["metadata"]["media_uuid"]}
        ],
    )
    with pytest.raises(fixture.FixtureVerificationError, match="destination embedding vectors and metadata"):
        await fixture.verify(tmp_path)


def test_fixture_uses_public_media_vector_operation() -> None:
    source = SCRIPT_PATH.read_text(encoding="utf-8")

    assert "media_db.set_media_vector_embedding(" in source
    assert "UPDATE Media" not in source


@pytest.mark.asyncio
async def test_archive_restores_only_reported_embedding_prefix(tmp_path, monkeypatch):
    fixture = _load_fixture_module()
    monkeypatch.setenv("CHATBOOKS_EMBEDDING_EXPORT_MAX_CHUNKS", "1")
    prepared = await fixture.prepare(tmp_path)
    expected = json.loads(Path(prepared["expected_path"]).read_text(encoding="utf-8"))
    with zipfile.ZipFile(prepared["archive_path"]) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        payload = json.loads(archive.read(expected["embeddings"]["archive_path"]))
    truncation = manifest["truncation"]["embeddings"]
    assert truncation["truncated"] and payload["truncated"]
    assert (truncation["exported_count"], truncation["total_count"]) == (1, 2)
    assert fixture.COLLECTION_NAME in truncation["collection_ids"]
    [chunk] = payload["chunks"]
    source_row = next(row for row in expected["embeddings"]["rows"] if row["id"] == chunk["id"])
    assert chunk["embedding"] == pytest.approx(source_row["embedding"])

    await fixture.reset_destination(tmp_path)
    imported = await fixture.import_archive(tmp_path, prepared["archive_path"])
    assert imported["success"]
    service = fixture._new_chatbook_service(int(expected["destination_user_id"]))
    collection = service._get_chroma_manager().get_collection(fixture.COLLECTION_NAME)
    restored = collection.get(include=["embeddings", "documents"])
    assert restored["ids"] == [chunk["id"]]
    assert restored["documents"] == [chunk["document"]]
    assert restored["embeddings"].shape == (1, len(chunk["embedding"]))
    assert restored["embeddings"][0].tolist() == pytest.approx(chunk["embedding"])


@pytest.mark.asyncio
async def test_prepared_standard_user_authorizes_every_notification_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _load_fixture_module()
    prepared = await fixture.prepare(tmp_path)
    source_user_id = int(prepared["source_user_id"])
    monkeypatch.setenv("NOTIFICATIONS_STREAM_POLL_SEC", "0.01")
    monkeypatch.setenv("NOTIFICATIONS_STREAM_HEARTBEAT_SEC", "0.05")
    monkeypatch.setenv("NOTIFICATIONS_STREAM_MAX_DURATION_SEC", "0.05")

    client, headers = _notification_auth_client(source_user_id)
    with client:
        responses = [
            client.request(method, path, json=payload, headers=headers)
            for method, path, payload in _NOTIFICATION_ENDPOINTS
        ]

    assert all(response.status_code not in {401, 403} for response in responses)


@pytest.mark.asyncio
async def test_prepared_user_explicit_notification_deny_takes_precedence(tmp_path: Path) -> None:
    fixture = _load_fixture_module()
    prepared = await fixture.prepare(tmp_path)
    source_user_id = int(prepared["source_user_id"])
    auth_db = tmp_path / "source" / "users.db"

    with sqlite3.connect(auth_db) as conn:
        conn.execute(
            """
            INSERT INTO user_permissions (user_id, permission_id, granted)
            SELECT ?, id, 0
            FROM permissions
            WHERE name = 'notifications.control'
            """,
            (source_user_id,),
        )
        conn.commit()

    roles, permissions = _effective_auth_state(fixture, source_user_id)

    assert roles == ["user"]
    assert "notifications.read" in permissions
    assert "notifications.control" not in permissions

    client, headers = _notification_auth_client(source_user_id)
    with client:
        assert client.get("/api/v1/notifications", headers=headers).status_code == 200
        assert client.get(
            "/api/v1/notifications/unread-count",
            headers=headers,
        ).status_code == 200
        assert client.post(
            "/api/v1/notifications/mark-read",
            json={"ids": [999_999]},
            headers=headers,
        ).status_code == 403


@pytest.mark.asyncio
async def test_prepared_user_restricted_custom_role_has_no_notification_access(
    tmp_path: Path,
) -> None:
    fixture = _load_fixture_module()
    prepared = await fixture.prepare(tmp_path)
    source_user_id = int(prepared["source_user_id"])
    auth_db = tmp_path / "source" / "users.db"

    with sqlite3.connect(auth_db) as conn:
        restricted_role_id = conn.execute(
            """
            INSERT INTO roles (name, description, is_system)
            VALUES ('notification-restricted', 'UAT role without notification access', 0)
            RETURNING id
            """
        ).fetchone()[0]
        conn.execute("DELETE FROM user_roles WHERE user_id = ?", (source_user_id,))
        conn.execute(
            "INSERT INTO user_roles (user_id, role_id) VALUES (?, ?)",
            (source_user_id, restricted_role_id),
        )
        conn.commit()

    roles, permissions = _effective_auth_state(fixture, source_user_id)

    assert roles == ["notification-restricted"]
    assert "notifications.read" not in permissions
    assert "notifications.control" not in permissions

    client, headers = _notification_auth_client(source_user_id, role="notification-restricted")
    with client:
        responses = [
            client.request(method, path, json=payload, headers=headers)
            for method, path, payload in _NOTIFICATION_ENDPOINTS
        ]

    assert all(response.status_code == 403 for response in responses)
