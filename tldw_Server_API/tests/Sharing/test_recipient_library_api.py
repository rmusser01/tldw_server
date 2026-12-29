"""Two authenticated fixture identities exercise the normal recipient library APIs."""

from __future__ import annotations

import json
import secrets
import zipfile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps as db_deps
from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import chatbooks, sharing
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


@pytest.fixture
def library_clients(repo, monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    dbs = {i: CharactersRAGDB(str(tmp_path / f"{i}.db"), client_id=f"account-{i}") for i in (1, 2)}
    dbs[1].workspace_store.upsert_workspace("reading-room", "Owner reading room")
    dbs[2].workspace_store.upsert_workspace("private", "Recipient's original")
    service = ChatbookService(1, dbs[1], user_id_int=1)
    archive = service.export_dir / "selected.chatbook"
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr(
            "manifest.json",
            json.dumps(
                {
                    "version": "1.0",
                    "name": "Owner reading selections",
                    "description": "Material from the owner",
                    "created_at": "2026-01-01T00:00:00",
                    "updated_at": "2026-01-01T00:00:00",
                    "content_items": [],
                    "configuration": {},
                    "statistics": {},
                    "metadata": {"private_key_name": "omit-me"},
                }
            ),
        )
    job_id, *_ = chatbooks._persist_completed_sync_export_job(service, "1", "Reading selections", archive)

    async def by_id(user_id, client_id=None):
        return dbs[user_id]

    async def pool():
        return repo.db_pool

    # The endpoint builds its repository from the AuthNZ pool; audit writes are logged, not asserted.
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.database.get_db_pool", pool)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.db_path_utils.DatabasePaths.get_shared_audit_db_path",
        lambda: tmp_path / "audit_shared.db",
    )
    monkeypatch.setattr(db_deps, "get_chacha_db_for_user_id", by_id)
    monkeypatch.setattr(db_deps, "get_chacha_db_for_owner", by_id)
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo

    async def owner_profile(_self, uid):
        return await repo.db_pool.fetchone("SELECT id, username FROM users WHERE id=?", (uid,))

    monkeypatch.setattr(AuthnzUsersRepo, "get_user_by_id", owner_profile)

    def client(uid, permissions=("sharing.read",)):
        app = FastAPI()
        app.include_router(sharing.router, prefix="/api/v1")
        app.dependency_overrides[auth_deps.get_request_user] = lambda: User(id=uid, username=f"user-{uid}")
        app.dependency_overrides[auth_deps.get_auth_principal] = lambda: AuthPrincipal(
            kind="user", user_id=uid, permissions=list(permissions)
        )
        return TestClient(app)

    return client, job_id, archive


@pytest.fixture
def anonymous_client():
    """Preview links without the signed-in clients' dependency overrides or IP quota."""
    app = FastAPI()
    app.include_router(sharing.router, prefix="/api/v1")
    return TestClient(app, client=("192.0.2.16", 50000))


@pytest.mark.parametrize("kind", ["workspace", "chatbook"])
def test_protected_import_reopens_live_owner_content_and_revocation_closes_it(kind, library_clients, anonymous_client):
    client, book, archive = library_clients
    owner, recipient, other = client(1), client(2), client(3)
    prefix = "/api/v1/sharing"
    credentials = {"password": secrets.token_urlsafe(12)}
    issued = owner.post(
        prefix + "/tokens",
        json={
            "resource_type": kind,
            "resource_id": "reading-room" if kind == "workspace" else book,
            "max_uses": 1,
            "allow_clone": False,
            **credentials,
        },
    )
    assert issued.status_code == 200, issued.text
    token = issued.json()
    public = prefix + "/public/" + token["raw_token"]
    assert anonymous_client.get(public).json()["is_password_protected"] is True
    verified = anonymous_client.post(public + "/verify", json=credentials)
    assert verified.status_code == 200
    assert verified.json()["verified"] is True

    url = public + "/import"
    assert recipient.post(url).status_code == 403
    assert recipient.post(url, json={"password": "wrong"}).status_code == 403
    assert recipient.post(url, json={}).status_code == 403
    assert client(2, permissions=()).post(url, json=credentials).status_code == 403
    assert recipient.post(url, json=credentials).status_code == 200
    assert recipient.post(url, json=credentials).status_code == 200
    assert other.post(url, json=credentials).status_code == 404
    assert other.post(url, json={}).status_code == 404
    if kind == "workspace":
        listing = prefix + "/shared-with-me"
        [row] = recipient.get(listing).json()["items"]
        assert row["workspace_name"] == "Owner reading room" and row["allow_clone"] is False
        open_url = listing + "/" + str(row["share_id"]) + "/workspace"
        opened = recipient.get(open_url)
        assert opened.status_code == 200, opened.text
        assert "Owner reading room" in opened.text and "Recipient's original" not in opened.text
    else:
        listing = prefix + "/linked-chatbooks"
        [row] = recipient.get(listing).json()["items"]
        assert row["name"] == "Reading selections"
        open_url = listing + "/" + str(row["link_id"]) + "/preview"
        opened = recipient.get(open_url)
        assert opened.status_code == 200, opened.text
        assert opened.json()["name"] == "Owner reading selections"
        assert "omit-me" not in opened.text and str(archive) not in opened.text
    assert client(2, permissions=()).get(open_url).status_code == 403
    assert client(2, permissions=()).get(listing).status_code == 403
    assert other.get(open_url).status_code == 404
    assert other.get(listing).json()["items"] == []
    assert owner.delete(prefix + "/tokens/" + str(token["id"])).status_code == 200
    assert recipient.get(listing).json()["items"] == []
    assert recipient.get(open_url).status_code == 404
    assert recipient.post(url, json=credentials).status_code == 404


def test_verification_does_not_authorize_another_link_or_survive_expiry(library_clients, anonymous_client, sharing_db):
    client, book, _ = library_clients
    owner, recipient = client(1), client(2)
    api = "/api/v1/sharing"
    credentials = {"password": secrets.token_urlsafe(12)}
    workspace = owner.post(
        api + "/tokens", json={"resource_type": "workspace", "resource_id": "reading-room", **credentials}
    ).json()
    chatbook = owner.post(
        api + "/tokens",
        json={"resource_type": "chatbook", "resource_id": book, "password": secrets.token_urlsafe(12)},
    ).json()
    public = api + "/public/" + workspace["raw_token"]
    assert anonymous_client.post(public + "/verify", json=credentials).status_code == 200
    other = api + "/public/" + chatbook["raw_token"]
    assert recipient.post(other + "/import", json=credentials).status_code == 403

    sharing_db.execute("UPDATE share_tokens SET expires_at = ? WHERE id = ?", ("2020-01-01T00:00:00Z", workspace["id"]))
    sharing_db.commit()
    assert recipient.post(public + "/import", json=credentials).status_code == 404
    tokens = owner.get(api + "/tokens").json()["tokens"]
    assert {item["id"]: item["use_count"] for item in tokens} == {workspace["id"]: 0, chatbook["id"]: 0}


def test_legacy_chatbook_filename_link_disappears_when_the_owner_removes_the_archive(library_clients):
    client, _book, archive = library_clients
    owner, recipient = client(1), client(2)
    api = "/api/v1/sharing"
    created = owner.post(api + "/tokens", json={"resource_type": "chatbook", "resource_id": archive.stem})
    assert created.status_code == 200, created.text
    assert recipient.post(api + "/public/" + created.json()["raw_token"] + "/import", json={}).status_code == 200
    [entry] = recipient.get(api + "/linked-chatbooks").json()["items"]
    preview = api + "/linked-chatbooks/" + str(entry["link_id"]) + "/preview"
    assert recipient.get(preview).status_code == 200
    archive.unlink()
    assert recipient.get(api + "/linked-chatbooks").json()["items"] == []
    assert recipient.get(preview).status_code == 404


def test_removed_owner_export_cannot_consume_the_only_use_before_a_recipient_opens_it(library_clients):
    client, book, archive = library_clients
    owner, recipient = client(1), client(2)
    api = "/api/v1/sharing"
    token = owner.post(api + "/tokens", json={"resource_type": "chatbook", "resource_id": book, "max_uses": 1}).json()
    archive.unlink()
    assert recipient.post(api + "/public/" + token["raw_token"] + "/import", json={}).status_code == 404
    assert owner.get(api + "/tokens").json()["tokens"][0]["use_count"] == 0
