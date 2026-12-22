from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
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
TEST_USER_ID = 4242


@dataclass(slots=True)
class MacroApiClient:
    client: TestClient
    db: CharactersRAGDB
    user_base: Path


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[MacroApiClient]:
    from tldw_Server_API.app.main import app as fastapi_app

    user_base = tmp_path / "user_databases" / str(TEST_USER_ID)
    user_base.mkdir(parents=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))

    db = CharactersRAGDB(db_path=user_base / "ChaChaNotes.db", client_id="chat_macros_api_test")
    principal = AuthPrincipal(
        kind="user",
        user_id=TEST_USER_ID,
        username="macro-api-user",
        roles=["user"],
        permissions=["chat.macros.read", "chat.macros.write"],
        subject=f"user:{TEST_USER_ID}",
        token_type="access",
    )

    async def override_principal(request: Request) -> AuthPrincipal:
        request.state.auth = AuthContext(principal=principal)
        request.state.user_id = TEST_USER_ID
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
    assert queued["owner_user_id"] == str(TEST_USER_ID)
    assert queued["payload"]["macro_run_id"] == run["run_id"]
    assert queued["payload"]["user_id"] == str(TEST_USER_ID)
    assert queued["payload"]["macro_digest"]
    assert queued["payload"]["normalized_args"] == {
        "preset": "general",
        "keep_forks": False,
        "mode": "background",
        "output_profile": "default",
        "include_branches": False,
        "question": ["Check blockers"],
    }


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


def test_rest_and_slash_admission_freeze_retention_and_verified_source_cut(
    api_client: MacroApiClient,
    tmp_path: Path,
) -> None:
    import json
    from datetime import datetime, timezone

    from tldw_Server_API.app.api.v1.API_Deps.Chat_Macros_Deps import try_get_acp_linked_store
    from tldw_Server_API.app.core.Chat.chat_request_schemas import ChatCompletionRequest
    from tldw_Server_API.app.core.Chat.completion_macros import _create_chat_macro_run_payload
    from tldw_Server_API.app.core.Chat_Macros.service import ChatMacrosService
    from tldw_Server_API.app.core.Chat_Macros.storage import ChatMacroStorage
    from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
    from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
    from tldw_Server_API.app.main import app as fastapi_app

    acp_db = ACPSessionsDB(db_path=str(tmp_path / "api_acp.db"))
    try:
        stamp = datetime.now(timezone.utc).isoformat()
        acp_db.register_session("acp-src-1", user_id=TEST_USER_ID, agent_type="custom", name="src")
        conn = acp_db._get_conn()
        conn.execute(
            "UPDATE sessions SET linked_conversation_activity_at = ?, message_count = 1 WHERE session_id = 'acp-src-1'",
            (stamp,),
        )
        conn.execute(
            "INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data) "
            "VALUES ('acp-src-1', 0, 'user', 'Seed prompt', ?, ?)",
            (stamp, json.dumps({"role": "user", "content": "Seed prompt"})),
        )
        conn.commit()
        linked_store = ACPLinkedStore(acp_db)
        job_manager = FakeJobManager()

        # Enable user retention preference to verify explicit false beats user default.
        pref = api_client.client.put(
            f"{PREFIX}/settings",
            json={"settings": {"retain_scratch_branches": True}},
        )
        assert pref.status_code == 200, pref.text
        assert pref.json()["settings"]["retain_scratch_branches"] is True

        fastapi_app.dependency_overrides[try_get_acp_linked_store] = lambda: linked_store
        fastapi_app.dependency_overrides[try_get_job_manager] = lambda: job_manager
        try:
            omitted_resp = api_client.client.post(
                f"{PREFIX}/run",
                json={
                    "macro_name": "wrapup",
                    "acp_session_id": "acp-src-1",
                    "context_snapshot": {
                        "source_cut": {"session_id": "browser-spoof", "message_index": 9, "fingerprint": "spoof"},
                        "acp": {"forkable": True, "resumable": True},
                    },
                },
            )
            assert omitted_resp.status_code == 202, omitted_resp.text

            explicit_false_resp = api_client.client.post(
                f"{PREFIX}/run",
                json={
                    "macro_name": "wrapup",
                    "args": {"keep_forks": False},
                    "acp_session_id": "acp-src-1",
                },
            )
            assert explicit_false_resp.status_code == 202, explicit_false_resp.text
        finally:
            fastapi_app.dependency_overrides.pop(try_get_acp_linked_store, None)
            fastapi_app.dependency_overrides.pop(try_get_job_manager, None)

        repo = ChatMacroRepository(api_client.db)
        omitted_run = repo.get_run(omitted_resp.json()["run_id"])
        explicit_false_run = repo.get_run(explicit_false_resp.json()["run_id"])
        assert omitted_run is not None and omitted_run.context_snapshot is not None
        assert explicit_false_run is not None and explicit_false_run.context_snapshot is not None

        assert omitted_run.context_snapshot["retention_intent"] is True
        assert omitted_run.context_snapshot["retention_source"] == "user"
        assert omitted_run.context_snapshot["supplied_args"] == []
        assert omitted_run.context_snapshot["source_cut"]["session_id"] == "acp-src-1"
        assert omitted_run.context_snapshot["source_cut"]["message_index"] == 0

        assert explicit_false_run.context_snapshot["retention_intent"] is False
        assert explicit_false_run.context_snapshot["retention_source"] == "explicit"
        assert explicit_false_run.context_snapshot["supplied_args"] == ["keep_forks"]

        # Slash-command admission freezes presence, user preference, and verified SourceCut too.
        service = ChatMacrosService(
            user_id=str(TEST_USER_ID),
            storage=ChatMacroStorage(api_client.user_base),
            repository=repo,
        )
        item = service.get_macro("wrapup")
        req = ChatCompletionRequest.model_validate(
            {
                "model": "gpt-test",
                "messages": [{"role": "user", "content": "/wrapup --keep-forks=false"}],
                "acp_session_id": "acp-src-1",
            }
        )
        slash_payload = _create_chat_macro_run_payload(
            request_data=req,
            service=service,
            item=item,
            raw_args="--keep-forks=false",
            selected_provider="openai",
            selected_model="gpt-test",
            job_manager=job_manager,
            acp_linked_store=linked_store,
        )
        slash_run_id = slash_payload["choices"][0]["message"]["metadata"]["chat_macro"]["run_id"]
        slash_run = repo.get_run(slash_run_id)
        assert slash_run is not None and slash_run.context_snapshot is not None
        assert slash_run.context_snapshot["retention_intent"] is False
        assert slash_run.context_snapshot["retention_source"] == "explicit"
        assert slash_run.context_snapshot["supplied_args"] == ["keep_forks"]
        assert slash_run.context_snapshot["source_cut"]["session_id"] == "acp-src-1"

        # Editing user preference afterwards must NOT mutate queued runs.
        api_client.client.put(f"{PREFIX}/settings", json={"settings": {"retain_scratch_branches": False}})
        assert repo.get_run(omitted_run.run_id).context_snapshot["retention_intent"] is True
        assert repo.get_run(omitted_run.run_id).context_snapshot["retention_source"] == "user"

        # Non-string acp_session_id fails cleanly with HTTP 400 / MacroValidationError; blank normalizes to None.
        from tldw_Server_API.app.core.Chat_Macros.exceptions import MacroValidationError

        fastapi_app.dependency_overrides[try_get_acp_linked_store] = lambda: linked_store
        fastapi_app.dependency_overrides[try_get_job_manager] = lambda: job_manager
        try:
            bad_ctx_resp = api_client.client.post(
                f"{PREFIX}/run",
                json={"macro_name": "wrapup", "context_snapshot": {"acp_session_id": 123}},
            )
            assert bad_ctx_resp.status_code == 400, bad_ctx_resp.text

            blank_resp = api_client.client.post(
                f"{PREFIX}/run",
                json={"macro_name": "wrapup", "acp_session_id": "   "},
            )
            assert blank_resp.status_code == 202, blank_resp.text
            blank_run = repo.get_run(blank_resp.json()["run_id"])
            assert blank_run is not None and blank_run.context_snapshot is not None
            assert blank_run.acp_session_id is None
            assert blank_run.context_snapshot["acp_session_id"] is None
            assert "source_cut_error" not in blank_run.context_snapshot["acp"]
        finally:
            fastapi_app.dependency_overrides.pop(try_get_acp_linked_store, None)
            fastapi_app.dependency_overrides.pop(try_get_job_manager, None)

        bad_slash_req = ChatCompletionRequest.model_validate(
            {
                "model": "gpt-test",
                "messages": [{"role": "user", "content": "/wrapup"}],
                "acp_session_id": {"bad": 1},
            }
        )
        with pytest.raises(MacroValidationError, match="string"):
            _create_chat_macro_run_payload(
                request_data=bad_slash_req,
                service=service,
                item=item,
                raw_args="",
                selected_provider="openai",
                selected_model="gpt-test",
                job_manager=job_manager,
                acp_linked_store=linked_store,
            )
    finally:
        acp_db.close()
