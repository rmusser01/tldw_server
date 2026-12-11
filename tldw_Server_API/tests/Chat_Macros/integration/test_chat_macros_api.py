from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
import pytest_asyncio
from fastapi import Request
from fastapi.testclient import TestClient

os.environ.setdefault("MINIMAL_TEST_APP", "1")
os.environ.setdefault("TEST_MODE", "1")

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import try_get_job_manager
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.tests.chat_macros_test_helpers import FakeJobManager

pytestmark = pytest.mark.integration

PREFIX = "/api/v1/chat/macros"
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import sqlite_receipt_setup as sqlite_receipt_setup


@dataclass(slots=True)
class MacroApiClient:
    client: TestClient
    db: CharactersRAGDB
    user_base: Path


@pytest_asyncio.fixture()
async def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sqlite_receipt_setup) -> Iterator[MacroApiClient]:
    from tldw_Server_API.app.main import app as fastapi_app

    user_id = sqlite_receipt_setup["user_id"]
    db = sqlite_receipt_setup["db"]
    user_base = DatabasePaths.get_user_base_directory(user_id)
    principal = AuthPrincipal(
        kind="user",
        user_id=user_id,
        username="macro-api-user",
        roles=["user"],
        permissions=["chat.macros.read", "chat.macros.write"],
        subject=f"user:{user_id}",
        token_type="access",
    )

    async def override_principal(request: Request) -> AuthPrincipal:
        request.state.auth = AuthContext(principal=principal)
        request.state.user_id = user_id
        return principal

    def override_chacha_db() -> CharactersRAGDB:
        return db

    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", staticmethod(lambda uid: user_base))
    fastapi_app.dependency_overrides[auth_deps.get_auth_principal] = override_principal
    fastapi_app.dependency_overrides[get_chacha_db_for_user] = override_chacha_db

    try:
        with TestClient(fastapi_app) as client:
            yield MacroApiClient(client=client, db=db, user_base=user_base)
    finally:
        fastapi_app.dependency_overrides.pop(auth_deps.get_auth_principal, None)
        fastapi_app.dependency_overrides.pop(get_chacha_db_for_user, None)
        db.close_connection()


def _macro_yaml(name: str = "daily_digest", command: str | None = None) -> str:
    return (
        "schema_version: 1\n"
        f"name: {name}\n"
        f"command: {command or name}\n"
        "description: Test macro.\n"
        "steps:\n"
        "  - id: prompt\n"
        "    type: prompt\n"
        "    output: answer\n"
        "    prompt: Say hi.\n"
    )


def test_list_get_and_settings_round_trip(api_client: MacroApiClient):
    response = api_client.client.get(PREFIX)
    assert response.status_code == 200, response.text
    body = response.json()
    wrapup = next(item for item in body["macros"] if item["name"] == "wrapup")
    assert wrapup["command"] == "wrapup"
    assert wrapup["source"] == "builtin"
    assert wrapup["immutable"] is True
    assert wrapup["validation_status"] == "valid"
    assert wrapup["validation_error"] is None

    detail = api_client.client.get(f"{PREFIX}/wrapup")
    assert detail.status_code == 200, detail.text
    assert detail.json()["definition"]["name"] == "wrapup"
    assert "schema_version: 1" in detail.json()["raw"]

    settings = api_client.client.get(f"{PREFIX}/settings")
    assert settings.status_code == 200, settings.text
    assert "default" in settings.json()["settings"]["output_profiles"]

    updated = api_client.client.put(
        f"{PREFIX}/settings",
        json={
            "settings": {
                "future_authoring": {"options": ["keep"]},
                "output_profiles": {
                    "compact": {
                        "format": "single_response",
                        "sections": ["summary"],
                        "section_titles": {"summary": "Executive brief"},
                    }
                }
            }
        },
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["settings"]["output_profiles"]["compact"]["format"] == "single_response"
    assert updated.json()["settings"]["output_profiles"]["compact"]["section_titles"] == {
        "summary": "Executive brief"
    }
    assert updated.json()["settings"]["future_authoring"] == {"options": ["keep"]}

    persisted = api_client.client.get(f"{PREFIX}/settings")
    assert persisted.status_code == 200, persisted.text
    assert persisted.json()["settings"]["output_profiles"]["compact"]["section_titles"] == {
        "summary": "Executive brief"
    }
    assert persisted.json()["settings"]["future_authoring"] == {"options": ["keep"]}


def test_macro_crud_validate_and_clone(api_client: MacroApiClient):
    invalid = api_client.client.post(
        f"{PREFIX}/validate",
        json={
            "raw": (
                "schema_version: 1\n"
                "name: bad\n"
                "command: bad\n"
                "permissions:\n"
                "  tool_calls: [web]\n"
                "steps: []\n"
            )
        },
    )
    assert invalid.status_code == 200, invalid.text
    assert invalid.json()["valid"] is False
    assert "tool_calls" in invalid.json()["error"]

    created = api_client.client.post(
        PREFIX,
        json={"name": "daily_digest", "raw": _macro_yaml(), "supporting_files": {"notes.txt": "alpha"}},
    )
    assert created.status_code == 201, created.text
    assert created.json()["summary"]["source"] == "user"
    assert created.json()["supporting_files"] == {"notes.txt": "alpha"}

    updated = api_client.client.put(
        f"{PREFIX}/daily_digest",
        json={"raw": _macro_yaml("daily_digest", "team_digest")},
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["summary"]["command"] == "team_digest"

    deleted = api_client.client.delete(f"{PREFIX}/daily_digest")
    assert deleted.status_code == 204, deleted.text
    missing = api_client.client.get(f"{PREFIX}/daily_digest")
    assert missing.status_code == 404

    cloned = api_client.client.post(f"{PREFIX}/wrapup/clone", json={"name": "my_wrapup", "command": "my_wrapup"})
    assert cloned.status_code == 201, cloned.text
    assert cloned.json()["summary"]["name"] == "my_wrapup"
    assert cloned.json()["definition"]["command"] == "my_wrapup"


def test_macro_api_rejects_mismatched_create_name(api_client: MacroApiClient) -> None:
    """A rejected create exposes neither conflicting name through the API."""
    rejected_create = api_client.client.post(
        PREFIX,
        json={"name": "daily_digest", "raw": _macro_yaml("other_name")},
    )

    assert rejected_create.status_code == 400, rejected_create.text
    assert "must match" in rejected_create.json()["detail"]
    assert api_client.client.get(f"{PREFIX}/daily_digest").status_code == 404
    assert api_client.client.get(f"{PREFIX}/other_name").status_code == 404


def test_macro_api_rejects_definition_rename(api_client: MacroApiClient) -> None:
    """A rejected update preserves the original source and public identity."""
    original_raw = _macro_yaml("daily_digest")
    created = api_client.client.post(PREFIX, json={"name": "daily_digest", "raw": original_raw})
    assert created.status_code == 201, created.text

    rejected_update = api_client.client.put(
        f"{PREFIX}/daily_digest",
        json={"raw": _macro_yaml("renamed")},
    )

    assert rejected_update.status_code == 400, rejected_update.text
    assert "must match" in rejected_update.json()["detail"]
    original = api_client.client.get(f"{PREFIX}/daily_digest")
    assert original.status_code == 200, original.text
    assert original.json()["raw"] == original_raw
    assert api_client.client.get(f"{PREFIX}/renamed").status_code == 404


def test_profile_only_update_preserves_recent_toggle(api_client: MacroApiClient) -> None:
    """Saving a profile draft cannot revert toggles changed since it opened."""
    original = api_client.client.get(f"{PREFIX}/settings").json()["settings"]
    disabled = api_client.client.put(f"{PREFIX}/wrapup", json={"enabled": False})
    assert disabled.status_code == 200, disabled.text
    profiles = original["output_profiles"]
    profiles["default"]["section_titles"] = {"summary": "  Brief  "}
    saved = api_client.client.put(f"{PREFIX}/settings/output-profiles", json={"output_profiles": profiles})
    assert saved.status_code == 200, saved.text
    persisted = api_client.client.get(f"{PREFIX}/settings").json()["settings"]
    assert persisted["disabled_builtins"] == ["wrapup"]
    assert persisted["output_profiles"]["default"]["section_titles"] == {"summary": "Brief"}


@pytest.mark.parametrize(
    "profile",
    [
        {"sections": []},
        {"sections": ["summary"], "section_titles": {"summary": " \t "}},
        {"sections": ["summary"], "section_titles": {"summary": "Brief\n# Injected"}},
    ],
)
@pytest.mark.parametrize("profile_only", [False, True])
def test_settings_api_rejects_unrenderable_profiles(
    api_client: MacroApiClient,
    profile: dict,
    profile_only: bool,
) -> None:
    """Both settings operations reject invalid profiles without persisting them."""
    original = api_client.client.get(f"{PREFIX}/settings").json()
    body = {"output_profiles": {"default": profile}}
    url = f"{PREFIX}/settings/output-profiles" if profile_only else f"{PREFIX}/settings"
    response = api_client.client.put(url, json=body if profile_only else {"settings": body})
    assert response.status_code == 400, response.text
    assert api_client.client.get(f"{PREFIX}/settings").json() == original


def test_update_macro_enabled_state_without_replacing_definition(api_client: MacroApiClient):
    disabled_builtin = api_client.client.put(f"{PREFIX}/wrapup", json={"enabled": False})
    assert disabled_builtin.status_code == 200, disabled_builtin.text
    assert disabled_builtin.json()["summary"]["enabled"] is False
    assert disabled_builtin.json()["definition"]["name"] == "wrapup"

    enabled_builtin = api_client.client.put(f"{PREFIX}/wrapup", json={"enabled": True})
    assert enabled_builtin.status_code == 200, enabled_builtin.text
    assert enabled_builtin.json()["summary"]["enabled"] is True

    original_raw = _macro_yaml()
    created = api_client.client.post(
        PREFIX,
        json={"name": "daily_digest", "raw": original_raw},
    )
    assert created.status_code == 201, created.text

    disabled_user = api_client.client.put(f"{PREFIX}/daily_digest", json={"enabled": False})
    assert disabled_user.status_code == 200, disabled_user.text
    assert disabled_user.json()["summary"]["enabled"] is False
    assert disabled_user.json()["definition"]["command"] == "daily_digest"
    assert disabled_user.json()["raw"] == original_raw


def test_run_detail_and_cancel(api_client: MacroApiClient):
    defaulted = api_client.client.post(
        f"{PREFIX}/run",
        json={
            "macro_name": "wrapup",
            "args": {"question": ["Check fallback profile"]},
            "mode": "background",
            "output_profile": "missing_profile",
        },
    )
    assert defaulted.status_code == 202, defaulted.text
    defaulted_detail = api_client.client.get(f"{PREFIX}/runs/{defaulted.json()['run_id']}")
    assert defaulted_detail.status_code == 200, defaulted_detail.text
    assert defaulted_detail.json()["run"]["output_profile"] == "default"
    assert defaulted_detail.json()["run"]["normalized_args"]["output_profile"] == "default"

    created = api_client.client.post(
        f"{PREFIX}/run",
        json={
            "macro_name": "wrapup",
            "args": {"question": ["Check blockers"]},
            "mode": "background",
            "surface": "chat",
            "conversation_id": "conv-1",
            "output_profile": "default",
            "context_snapshot": {
                "messages": [
                    {"role": "user", "content": "token=secret-value summarize this"}
                ],
                "authorization": "Bearer secret-value",
                "unexpected": "discard me",
            },
            "model_selection": {
                "api_provider": "openai",
                "model": "gpt-test",
                "api_key": "sk-secret123456",
            },
        },
    )
    assert created.status_code == 202, created.text
    run = created.json()
    assert run["status"] == "pending"
    assert run["run_id"]
    assert run["detail_url"].endswith(f"/runs/{run['run_id']}")

    stored_run = ChatMacroRepository(api_client.db).get_run(run["run_id"])
    assert stored_run is not None
    assert stored_run.context_snapshot["messages"][0]["excerpt"] == "token=[redacted] summarize this"
    assert "authorization" not in stored_run.context_snapshot
    assert "unexpected" not in stored_run.context_snapshot
    assert stored_run.model_selection == {"api_provider": "openai", "model": "gpt-test"}

    repo = ChatMacroRepository(api_client.db)
    repo.upsert_branch(
        run["run_id"],
        step_id="summary",
        label="Summary",
        status="failed",
        error_code="provider_error",
        error_message="provider failed with api_key=sk-secret123456",
    )
    repo.upsert_branch(
        run["run_id"],
        step_id="decisions",
        label="Decisions",
        status="failed",
        error_code="provider_error",
        error_message='Authorization: Bearer bearer-secret x-api-key: AIzaSecret {"api_key":"json-secret"} token: raw-token',
    )

    detail = api_client.client.get(f"{PREFIX}/runs/{run['run_id']}")
    assert detail.status_code == 200, detail.text
    detail_body = detail.json()
    assert detail_body["run"]["normalized_args"]["question"] == ["Check blockers"]
    errors = [branch["error"] for branch in detail_body["branches"]]
    assert {branch["error_code"] for branch in detail_body["branches"]} == {"provider_error"}
    for secret in ("sk-secret", "bearer-secret", "AIzaSecret", "json-secret", "raw-token"):
        assert all(secret not in error for error in errors)

    cancelled = api_client.client.post(f"{PREFIX}/runs/{run['run_id']}/cancel")
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["status"] == "cancel_requested"
    assert cancelled.json()["cancel_requested_at"]


def test_run_rejects_unimplemented_foreground_mode(api_client: MacroApiClient) -> None:
    response = api_client.client.post(
        f"{PREFIX}/run",
        json={"macro_name": "wrapup", "mode": "foreground"},
    )

    assert response.status_code == 422


def test_run_endpoint_enqueues_background_job(api_client: MacroApiClient):
    from tldw_Server_API.app.main import app as fastapi_app

    job_manager = FakeJobManager()
    fastapi_app.dependency_overrides[try_get_job_manager] = lambda: job_manager
    try:
        created = api_client.client.post(
            f"{PREFIX}/run",
            json={
                "macro_name": "wrapup",
                "args": {"question": ["Check blockers"]},
                "mode": "background",
                "surface": "chat",
                "conversation_id": "conv-1",
                "output_profile": "default",
                "context_snapshot": {"message_count": 3},
            },
        )
    finally:
        fastapi_app.dependency_overrides.pop(try_get_job_manager, None)

    assert created.status_code == 202, created.text
    run = created.json()
    assert len(job_manager.created) == 1
    queued = job_manager.created[0]
    assert queued["domain"] == "chat_macros"
    assert queued["queue"] == "default"
    assert queued["job_type"] == "chat_macro_run"
    assert queued["owner_user_id"] == api_client.db.client_id
    assert queued["payload"]["macro_run_id"] == run["run_id"]
    stored = ChatMacroRepository(api_client.db).get_run(run["run_id"])
    assert queued["payload"] == {"macro_run_id": run["run_id"], "chat_admission_json": stored.chat_admission_json}
    assert stored.normalized_args["question"] == ["Check blockers"]
    assert "chat_admission_json" not in created.text


def test_run_endpoint_returns_503_when_jobs_manager_is_unavailable(api_client: MacroApiClient):
    from tldw_Server_API.app.main import app as fastapi_app

    fastapi_app.dependency_overrides[try_get_job_manager] = lambda: None
    try:
        created = api_client.client.post(
            f"{PREFIX}/run",
            json={
                "macro_name": "wrapup",
                "args": {"question": ["Check blockers"]},
                "mode": "background",
                "surface": "chat",
                "conversation_id": "conv-1",
                "output_profile": "default",
            },
        )
    finally:
        fastapi_app.dependency_overrides.pop(try_get_job_manager, None)

    assert created.status_code == 503, created.text
    assert created.json()["detail"] == "Jobs manager unavailable."


def test_rest_original_precedes_held_macro_lookup(api_client, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tldw_Server_API.app.core.Chat_Macros.service import ChatMacrosService

    entered, release = threading.Event(), threading.Event()
    captured = []
    actual_capture = api_client.db.capture_chat_write_admission
    actual_lookup = ChatMacrosService.get_macro

    def capture():
        original = actual_capture()
        captured.append(original)
        return original

    def lookup(self, name):
        entered.set()
        assert release.wait(timeout=10)
        return actual_lookup(self, name)

    monkeypatch.setattr(api_client.db, "capture_chat_write_admission", capture)
    monkeypatch.setattr(ChatMacrosService, "get_macro", lookup)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(api_client.client.post, f"{PREFIX}/run", json={"macro_name": "wrapup"})
        try:
            assert entered.wait(timeout=10)
            assert len(captured) == 1
            with api_client.db.transaction() as conn:
                closed = api_client.db.native_owners.close_admission(
                    api_client.db.client_id, expected_epoch=captured[0].epoch, conn=conn
                )
                api_client.db.native_owners.reopen_admission(api_client.db.client_id, closed_epoch=closed, conn=conn)
        finally:
            release.set()
        response = future.result(timeout=10)
    assert response.status_code == 409, response.text
    assert len(captured) == 1
    assert api_client.db.execute_query("SELECT COUNT(*) FROM chat_macro_runs").fetchone()[0] == 0


def test_erased_public_detail_is_minimal_and_authored_macro_survives(api_client):
    from tldw_Server_API.app.core.Chat_Macros.service import ChatMacrosService
    from tldw_Server_API.app.core.Chat_Macros.storage import ChatMacroStorage

    db = api_client.db
    repository = ChatMacroRepository(db)
    service = ChatMacrosService(
        user_id=db.client_id, repository=repository, storage=ChatMacroStorage(api_client.user_base)
    )
    authored = service.create_macro("daily_digest", _macro_yaml())
    repository.save_settings(db.client_id, {"authored": "keep"})
    original = db.capture_chat_write_admission()
    run = repository.create_run(
        user_id=db.client_id,
        macro_name="private",
        macro_command="private",
        normalized_args={"private": "question"},
        admission=original,
    )
    repository.upsert_branch(run.run_id, step_id="one", output_text="private")
    repository.store_final_output(run.run_id, final_output="private", final_output_format="markdown")
    with db.transaction() as conn:
        closed = db.native_owners.close_admission(db.client_id, expected_epoch=original.epoch, conn=conn)
        repository.mark_run_erased(run.run_id, closed_epoch=closed, conn=conn)
        db.native_owners.reopen_admission(db.client_id, closed_epoch=closed, conn=conn)
    response = api_client.client.get(f"{PREFIX}/runs/{run.run_id}")
    assert response.status_code == 200, response.text
    assert response.json()["run"]["status"] == "cancelled"
    assert response.json()["branches"] == []
    assert "private" not in response.text
    assert "chat_admission_json" not in response.text
    assert "erased_epoch" not in response.text
    assert service.get_macro("daily_digest").digest == authored.digest
    assert repository.get_settings(db.client_id) == {"authored": "keep"}


@pytest.mark.parametrize("damage", ["table", "guard"])
def test_rest_dependency_preserves_native_availability_refusal(api_client: MacroApiClient, monkeypatch, damage):
    """Actual dependency failures stay bounded before route preparation or enqueue."""
    from tldw_Server_API.app.core.Chat_Macros.service import ChatMacrosService

    manager = FakeJobManager()
    app = api_client.client.app
    app.dependency_overrides[try_get_job_manager] = lambda: manager
    actual_lookup = ChatMacrosService.get_macro
    looked_up = []

    def lookup(self, name):
        looked_up.append(name)
        return actual_lookup(self, name)

    monkeypatch.setattr(ChatMacrosService, "get_macro", lookup)
    with api_client.db.transaction() as conn:
        if damage == "table":
            conn.execute("DROP TABLE chat_macro_run_branches")
            conn.execute("DROP TABLE chat_macro_runs")
        else:
            conn.execute("DROP TRIGGER chat_macro_identity_guard")
    # The fixture already owns the app lifespan; this transport only makes requests.
    transport = TestClient(app, raise_server_exceptions=False)
    try:
        response = transport.post(f"{PREFIX}/run", json={"macro_name": "wrapup", "mode": "background"})
        assert response.status_code == 409, response.text
        assert "native_owner_macro_catalog_invalid" in response.text
        assert looked_up == []
        assert manager.created == []
    finally:
        transport.close()
        app.dependency_overrides.pop(try_get_job_manager, None)


def test_legacy_macro_detail_is_owned_and_display_only_before_erasure(api_client, monkeypatch):
    monkeypatch.delenv("CHAT_ERASURE_ENABLED", raising=False)
    db = api_client.db
    with db.transaction() as conn:
        conn.executemany(
            "INSERT INTO chat_macro_runs(run_id,user_id,macro_name,macro_command,status,final_output) "
            "VALUES (?,?,'archived','archived','completed',?)",
            [("legacy-owned", db.client_id, "Saved summary"), ("legacy-foreign", "999999", "Other owner")],
        )
        conn.execute(
            "INSERT INTO chat_macro_run_branches(branch_id,run_id,step_id,output_text) "
            "VALUES ('legacy-step','legacy-owned','summary','Saved branch')"
        )

    route = f"{PREFIX}/runs/legacy-owned"
    response = api_client.client.get(route)
    assert response.status_code == 200, response.text
    assert response.json()["run"]["final_output"] == "Saved summary"
    assert response.json()["branches"][0]["output"] == "Saved branch"
    assert api_client.client.get(f"{PREFIX}/runs/legacy-foreign").status_code == 404
    assert api_client.client.post(f"{route}/cancel").status_code == 409

    monkeypatch.setenv("CHAT_ERASURE_ENABLED", "true")
    assert api_client.client.get(route).status_code == 409
    monkeypatch.delenv("CHAT_ERASURE_ENABLED")

    token = db.capture_chat_write_admission()
    with db.transaction() as conn:
        db.native_owners.acknowledge_writer_cutover(
            owner_namespace_id=token.owner_namespace_id, expected_epoch=token.epoch, protocol_version=1, conn=conn,
        )
    assert api_client.client.get(route).status_code == 409
    with db.transaction() as conn:
        closed = db.native_owners.close_admission(db.client_id, expected_epoch=token.epoch, conn=conn)
    assert api_client.client.get(route).status_code == 409
    with db.transaction() as conn:
        db.native_owners.reopen_admission(db.client_id, closed_epoch=closed, conn=conn)
    assert api_client.client.get(route).status_code == 409
