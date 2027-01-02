"""Per-user backups select only the authorized destination, regardless of the archived owner."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import Audit_DB_Deps
from tldw_Server_API.app.api.v1.endpoints.admin import admin_bundle_ops as routes
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
from tldw_Server_API.app.core.exceptions import InvalidBackupUserIdError
from tldw_Server_API.app.services import admin_bundle_service as bundles
from tldw_Server_API.app.services import admin_data_ops_service as backups
from tldw_Server_API.app.services import admin_scope_service as scope
from tldw_Server_API.tests.Admin.test_backup_storage_scope import read_marker, seed_sqlite

pytestmark = pytest.mark.integration
URL = "/api/v1/admin/backups/bundles"


class _AuditRecorder:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def log_event(self, **kwargs: Any) -> None:
        self.events.append(kwargs)


@pytest.fixture
def audit_recorder() -> _AuditRecorder:
    return _AuditRecorder()


@pytest.fixture
def client(backup_workspace, monkeypatch, audit_recorder):
    root = backup_workspace
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("JWT_SECRET_KEY", secrets.token_urlsafe(48))
    monkeypatch.setenv("SINGLE_USER_FIXED_ID", "41")
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.delenv("CONTENT_DB_MODE", raising=False)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{root / 'auth.db'}")
    reset_settings()
    assert get_settings().AUTH_MODE == "multi_user"
    for name in ("auth", "41", "7", "8", "9"):
        seed_sqlite(root / f"{name}.db", name)
    monkeypatch.setitem(backups.DATASET_DB_RESOLVERS, "media", lambda owner: root / f"{owner}.db")
    monkeypatch.setattr(bundles, "_rate_limit_windows", {})

    async def _get_audit_service(_actor_id: int) -> _AuditRecorder:
        return audit_recorder

    monkeypatch.setattr(Audit_DB_Deps, "get_or_create_audit_service_for_user_id", _get_audit_service)

    async def scope_roles(user_id: int, **_kwargs: Any) -> tuple[dict[int, str], dict[int, str]]:
        if user_id == 10:
            return ({100: "admin"}, {})
        return ({100: "member"} if user_id in {7, 8} else {200: "member"}, {})

    monkeypatch.setattr(scope, "active_admin_scope_roles", scope_roles)
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1/admin")
    app.dependency_overrides[routes.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=10, roles=["org_admin"], is_admin=True
    )
    try:
        with TestClient(app) as http:
            yield http
    finally:
        reset_settings()


def export_zip(client, body):
    result = client.post(URL, json=body)
    assert result.status_code == 200, result.text
    item = result.json()["item"]
    return Path(bundles.get_bundle_path(item["bundle_id"])).read_bytes(), item


@pytest.mark.parametrize("datasets", [None, [], ["media"], ["authnz", " MEDIA "]])
def test_implicit_multi_user_export_refused_before_snapshot(client, monkeypatch, datasets):
    snapshots = []
    monkeypatch.setattr(bundles, "create_backup_snapshot", lambda **kw: snapshots.append(kw))
    response = client.post(URL, json={"datasets": datasets})
    assert snapshots == []
    assert (response.status_code, response.json()["detail"]) == (400, "user_id_required")


@pytest.mark.parametrize("dry_run", [False, True])
def test_upload_never_infers_target_from_fixed_id_or_manifest(client, monkeypatch, dry_run):
    archive, _ = export_zip(client, {"datasets": ["media", "authnz"], "user_id": 7})
    snapshots = []
    monkeypatch.setattr(bundles, "create_backup_snapshot", lambda **kw: snapshots.append(kw))
    response = client.post(URL + "/import", params={"dry_run": dry_run}, files={"file": ("backup.zip", archive)})
    assert snapshots == []
    assert (response.status_code, response.json()["detail"]) == (400, "user_id_required")


def test_mixed_bundle_retargets_only_authorized_user(client, backup_workspace, audit_recorder):
    archive, item = export_zip(client, {"datasets": ["authnz", "media"], "user_id": 7})
    assert item["user_id"] == 7
    replacement = backup_workspace / "new-auth.db"
    seed_sqlite(replacement, "changed")
    replacement.replace(backup_workspace / "auth.db")
    response = client.post(URL + "/import", params={"user_id": 8}, files={"file": ("backup.zip", archive)})
    assert response.status_code == 200, response.text
    assert response.json()["datasets_restored"] == ["authnz", "media"]
    for name, marker in (("auth", "auth"), ("41", "41"), ("8", "7"), ("7", "7")):
        assert read_marker(backup_workspace / f"{name}.db") == [{"marker": marker}]
    assert audit_recorder.events[-1]["metadata"]["user_id"] == 8


def test_unauthorized_explicit_target_is_refused_for_export_and_import(client, backup_workspace):
    archive, _ = export_zip(client, {"datasets": ["media"], "user_id": 7})
    response = client.post(URL, json={"datasets": ["media"], "user_id": 9})
    assert response.status_code == 403
    response = client.post(URL + "/import", params={"user_id": 9}, files={"file": ("backup.zip", archive)})
    assert response.status_code == 403
    assert read_marker(backup_workspace / "9.db") == [{"marker": "9"}]


def test_authnz_only_needs_no_user(client):
    archive, item = export_zip(client, {"datasets": ["authnz"]})
    assert item["user_id"] is None
    response = client.post(URL + "/import", files={"file": ("backup.zip", archive)})
    assert response.status_code == 200, response.text
    assert response.json()["datasets_restored"] == ["authnz"]


def test_single_user_routes_use_configured_account_and_record_restore_target(client, monkeypatch, audit_recorder):
    monkeypatch.setenv("AUTH_MODE", "single_user")
    reset_settings()
    client.app.dependency_overrides[routes.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=41, roles=["admin"], is_admin=True
    )
    archive, item = export_zip(client, {"datasets": ["media"]})
    assert item["user_id"] == 41
    response = client.post(URL + "/import", files={"file": ("backup.zip", archive)})
    assert response.status_code == 200, response.text
    assert response.json()["datasets_restored"] == ["media"]
    assert audit_recorder.events[-1]["metadata"]["user_id"] == 41


@pytest.mark.parametrize("dataset", sorted(backups.DATASET_DB_RESOLVERS))
def test_raw_multi_user_snapshots_cannot_resolve_a_missing_owner(client, backup_workspace, dataset, monkeypatch):
    seen: list[int] = []

    def _record_resolver(owner: int) -> Path:
        seen.append(owner)
        return backup_workspace / f"{owner}.db"

    monkeypatch.setitem(backups.DATASET_DB_RESOLVERS, dataset, _record_resolver)
    with pytest.raises(InvalidBackupUserIdError, match="user_id_required"):
        backups._resolve_dataset_db_path(dataset, None)
    assert seen == []
    resolved_path, resolved_owner = backups._resolve_dataset_db_path(dataset, 7)
    assert resolved_owner == 7
    assert resolved_path == str(backup_workspace / "7.db")
    assert seen == [7]


@pytest.mark.parametrize("bad_id", [0, -2, True])
def test_invalid_export_target_cannot_select_a_different_account(client, bad_id, monkeypatch):
    monkeypatch.setattr(scope, "is_platform_admin", lambda _principal: True)
    snapshots = []
    monkeypatch.setattr(bundles, "create_backup_snapshot", lambda **kw: snapshots.append(kw))
    response = client.post(URL, json={"user_id": bad_id, "datasets": ["media"]})
    assert snapshots == []
    assert response.status_code == 422


@pytest.mark.parametrize("bad_id", [0, -2])
def test_invalid_import_target_is_rejected_before_processing(client, bad_id):
    response = client.post(URL + "/import", params={"user_id": bad_id}, files={"file": ("backup.zip", b"")})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any("user_id" in str(err.get("loc", ())) for err in detail)


def test_global_export_cannot_be_labelled_as_one_users_archive(client):
    _, item = export_zip(client, {"datasets": ["authnz"], "user_id": 7})
    assert item["user_id"] is None
