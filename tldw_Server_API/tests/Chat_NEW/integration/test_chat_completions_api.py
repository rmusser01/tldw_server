"""
Integration tests for the /chat/completions API endpoint.

Tests the full request/response flow with real database and minimal mocking.
Only external LLM APIs are mocked to avoid actual API calls.
"""

import asyncio
import configparser
import json
import os
from pathlib import Path
from typing import Any

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import DEFAULT_CHARACTER_NAME, get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import try_get_job_manager
from tldw_Server_API.app.core.Chat_Macros.branch_runner import ChatMacroLLMBranchRunner
from tldw_Server_API.app.core.Chat_Macros.context_snapshot import snapshot_from_mapping
from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
from tldw_Server_API.app.core.Chat_Macros.service import ChatMacrosService
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.chat_macros_test_helpers import FakeJobManager


def _install_isolated_chat_db(
    test_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> CharactersRAGDB:
    """Install a real per-user database for durable chat-macro acceptance checks."""
    user_base = tmp_path / "user_databases" / "1"
    user_base.mkdir(parents=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    db = CharactersRAGDB(db_path=user_base / "ChaChaNotes.db", client_id="chat_macros_chat_test")
    test_client.app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    return db


def _message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


# ========================================================================
# Basic Endpoint Tests
# ========================================================================

class TestChatCompletionsEndpoint:
    """Test the /v1/chat/completions endpoint."""

    @pytest.mark.integration
    @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="Requires OPENAI_API_KEY for real integration test")
    def test_basic_completion_request(self, test_client, auth_headers):
        """Test basic chat completion request - REAL API CALL."""

        response = test_client.post(
            "/api/v1/chat/completions",
            json={
                "model": "gpt-5-mini",
                "messages": [{"role": "user", "content": "Hello"}]
            },
            headers=auth_headers
        )

        # Debug output if test fails
        if response.status_code != status.HTTP_200_OK:
            print(f"\nResponse status: {response.status_code}")
            print(f"Response body: {response.json()}")
            print(f"OPENAI_API_KEY env: {os.getenv('OPENAI_API_KEY', 'NOT SET')[:10]}..." if os.getenv('OPENAI_API_KEY') else "OPENAI_API_KEY: NOT SET")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["id"]
        assert data["object"] == "chat.completion"
        assert data["choices"][0]["message"]["content"]

    @pytest.mark.integration
    @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="Requires OPENAI_API_KEY for real integration test")
    def test_multi_turn_conversation(self, test_client, auth_headers):
        """Test multi-turn conversation handling - REAL API CALL."""

        response = test_client.post(
            "/api/v1/chat/completions",
            json={
                "model": "gpt-5-mini",
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "What is 2+2?"},
                    {"role": "assistant", "content": "2+2 equals 4."},
                    {"role": "user", "content": "What about 3+3?"}
                ]
            },
            headers=auth_headers
        )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["choices"][0]["message"]["role"] == "assistant"

    @pytest.mark.integration
    def test_missing_auth_header(self, test_client):
        """Test request without authentication header."""
        response = test_client.post(
            "/api/v1/chat/completions",
            json={
                "model": "gpt-5-mini",
                "messages": [{"role": "user", "content": "Hello"}]
            }
        )

        # Depending on auth configuration, might be 401 or allowed
        assert response.status_code in [status.HTTP_200_OK, status.HTTP_401_UNAUTHORIZED]

    @pytest.mark.integration
    def test_invalid_request_body(self, test_client, auth_headers):
        """Test request with invalid body."""
        response = test_client.post(
            "/api/v1/chat/completions",
            json={
                "invalid_field": "value"
            },
            headers=auth_headers
        )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    @pytest.mark.integration
    def test_empty_messages_list(self, test_client, auth_headers):
        """Test request with empty messages list."""
        response = test_client.post(
            "/api/v1/chat/completions",
            json={
                "model": "gpt-5-mini",
                "messages": []
            },
            headers=auth_headers
        )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    @pytest.mark.integration
    def test_time_slash_command_still_injects_and_calls_provider(self, monkeypatch, test_client, auth_headers):
        monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
        monkeypatch.setenv("CHAT_COMMAND_INJECTION_MODE", "system")
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

        from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

        captured = {"messages": None, "kwargs": None}

        def fake_call(**kwargs):
            captured["kwargs"] = kwargs
            captured["messages"] = kwargs.get("messages_payload")
            return {"choices": [{"message": {"role": "assistant", "content": "provider ok"}}]}

        monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", fake_call)

        response = test_client.post(
            "/api/v1/chat/completions",
            json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "/time"}]},
            headers=auth_headers,
        )

        assert response.status_code == status.HTTP_200_OK, response.text
        messages = captured["messages"] or []
        system_text = "\n".join(
            [_message_text(message) for message in messages if message.get("role") == "system"]
            + [str((captured["kwargs"] or {}).get("system_message") or "")]
        )
        assert "[/time]" in system_text

    @pytest.mark.integration
    def test_wrapup_macro_short_circuits_provider(self, monkeypatch, test_client, auth_headers, tmp_path):
        monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
        db = _install_isolated_chat_db(test_client, tmp_path, monkeypatch)
        job_manager = FakeJobManager()
        test_client.app.dependency_overrides[try_get_job_manager] = lambda: job_manager

        from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

        def fail_call(**_kwargs):
            raise AssertionError("provider path should not be called for chat macros")

        monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", fail_call)

        try:
            response = test_client.post(
                "/api/v1/chat/completions",
                json={
                    "model": "openai/gpt-4o-mini",
                    "messages": [{"role": "user", "content": '/wrapup --question "What changed?"'}],
                    "stream": False,
                },
                headers=auth_headers,
            )

            assert response.status_code == status.HTTP_200_OK, response.text
            body = response.json()
            message = body["choices"][0]["message"]
            macro_meta = message["metadata"]["chat_macro"]
            assert message["role"] == "assistant"
            assert macro_meta["command"] == "wrapup"
            assert macro_meta["status"] == "pending"
            assert macro_meta["detail_url"].endswith(f"/runs/{macro_meta['run_id']}")

            run = ChatMacroRepository(db).get_run(macro_meta["run_id"])
            assert run is not None
            assert run.macro_command == "wrapup"
            assert run.normalized_args["question"] == ["What changed?"]
            assert [message["excerpt"] for message in run.context_snapshot["messages"]] == [
                '/wrapup --question "What changed?"'
            ]
            assert run.context_snapshot["model_selection"] == {
                "api_provider": "openai",
                "model": "gpt-4o-mini",
            }
            assert len(job_manager.created) == 1
            queued = job_manager.created[0]
            assert queued["domain"] == "chat_macros"
            assert queued["job_type"] == "chat_macro_run"
            assert queued["payload"]["macro_run_id"] == macro_meta["run_id"]
            assert queued["payload"]["normalized_args"]["question"] == ["What changed?"]
        finally:
            test_client.app.dependency_overrides.pop(get_chacha_db_for_user, None)
            test_client.app.dependency_overrides.pop(try_get_job_manager, None)
            db.close_all_connections()

    @pytest.mark.integration
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("request_model", [None, "   ", "explicit-model"])
    @pytest.mark.parametrize("default_source", ["environment", "chat-config", "administrator"])
    def test_queued_macro_preserves_request_time_model_after_default_changes(
        self,
        monkeypatch: pytest.MonkeyPatch,
        test_client: TestClient,
        auth_headers: dict[str, str],
        tmp_path: Path,
        streaming: bool,
        request_model: str | None,
        default_source: str,
    ) -> None:
        """Queued branches use the persisted effective model, including omitted defaults."""
        from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

        monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
        monkeypatch.delenv("DEFAULT_MODEL_LOCAL_LLM", raising=False)
        config = configparser.ConfigParser()
        administrator: dict[str, str | None] = {"model": None}
        monkeypatch.setattr(chat_endpoint, "_config", config)
        monkeypatch.setattr("tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides.get_override_default_model", lambda _provider: administrator["model"])
        monkeypatch.setattr(chat_endpoint, "get_llm_provider_override", lambda _provider: None)
        if default_source == "environment":
            monkeypatch.setenv("DEFAULT_MODEL_LOCAL_LLM", "request-time-model")
        elif default_source == "chat-config":
            config["Chat-Module"] = {"default_model_local_llm": "request-time-model"}
        else:
            administrator["model"] = "request-time-model"

        db = _install_isolated_chat_db(test_client, tmp_path, monkeypatch)
        job_manager = FakeJobManager()
        test_client.app.dependency_overrides[try_get_job_manager] = lambda: job_manager
        expected_model = "explicit-model" if request_model == "explicit-model" else "request-time-model"

        async def model_echo(**kwargs: Any) -> dict[str, Any]:
            """Return the selected model as the provider's observable branch response."""
            return {"choices": [{"message": {"content": kwargs.get("model", "later-model")}}]}

        try:
            response = test_client.post(
                "/api/v1/chat/completions",
                json={
                    "api_provider": "local-llm",
                    "model": request_model,
                    "messages": [{"role": "user", "content": "/wrapup"}],
                    "stream": streaming,
                },
                headers=auth_headers,
            )
            assert response.status_code == status.HTTP_200_OK, response.text
            if streaming:
                frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
                assert frames[-1] == "[DONE]"
                body = json.loads(frames[0])
                message = body["choices"][0]["delta"]
            else:
                body = response.json()
                message = body["choices"][0]["message"]
            run_id = message["metadata"]["chat_macro"]["run_id"]

            # Change every possible request-time source before reading/executing the run.
            monkeypatch.setenv("DEFAULT_MODEL_LOCAL_LLM", "later-model")
            config["Chat-Module"] = {"default_model_local_llm": "later-model"}
            administrator["model"] = "later-model"
            run = ChatMacroRepository(db).get_run(run_id)
            assert run is not None
            assert run.model_selection == {"api_provider": "local-llm", "model": expected_model}
            assert run.context_snapshot["model_selection"] == run.model_selection
            assert body["model"] == expected_model
            result = asyncio.run(
                ChatMacroLLMBranchRunner(chat_call=model_echo).run_branch(
                    prompt="Summarize the conversation.",
                    snapshot=snapshot_from_mapping(run.context_snapshot),
                    model_selection=run.model_selection,
                )
            )
            assert result.text == expected_model
        finally:
            test_client.app.dependency_overrides.pop(get_chacha_db_for_user, None)
            test_client.app.dependency_overrides.pop(try_get_job_manager, None)
            db.close_all_connections()

    @pytest.mark.integration
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("request_model", [None, "   "])
    def test_macro_without_configured_model_rejected_before_persistence(
        self,
        monkeypatch: pytest.MonkeyPatch,
        test_client: TestClient,
        auth_headers: dict[str, str],
        tmp_path: Path,
        streaming: bool,
        request_model: str | None,
    ) -> None:
        """A macro without an execution model returns 400 without creating queued work."""
        from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

        monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
        monkeypatch.setattr(chat_endpoint, "_get_default_model_for_provider_name", lambda _provider: None)
        db = _install_isolated_chat_db(test_client, tmp_path, monkeypatch)
        job_manager = FakeJobManager()
        test_client.app.dependency_overrides[try_get_job_manager] = lambda: job_manager
        try:
            response = test_client.post(
                "/api/v1/chat/completions",
                json={
                    "api_provider": "local-llm",
                    "model": request_model,
                    "messages": [{"role": "user", "content": "/wrapup"}],
                    "stream": streaming,
                },
                headers=auth_headers,
            )
            assert response.status_code == status.HTTP_400_BAD_REQUEST, response.text
            assert "Model is required" in response.json()["detail"]
            assert db.execute_query("SELECT COUNT(*) FROM chat_macro_runs").fetchone()[0] == 0
            assert job_manager.created == []
        finally:
            test_client.app.dependency_overrides.pop(get_chacha_db_for_user, None)
            test_client.app.dependency_overrides.pop(try_get_job_manager, None)
            db.close_all_connections()

    @pytest.mark.integration
    def test_wrapup_macro_stream_request_returns_openai_sse_status(
        self,
        monkeypatch,
        test_client,
        auth_headers,
        tmp_path,
    ):
        monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
        db = _install_isolated_chat_db(test_client, tmp_path, monkeypatch)
        job_manager = FakeJobManager()
        test_client.app.dependency_overrides[try_get_job_manager] = lambda: job_manager

        from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

        def fail_call(**_kwargs):
            raise AssertionError("provider path should not be called for streaming chat macros")

        monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", fail_call)

        try:
            response = test_client.post(
                "/api/v1/chat/completions",
                json={
                    "model": "openai/gpt-4o-mini",
                    "messages": [{"role": "user", "content": "/wrapup"}],
                    "stream": True,
                },
                headers=auth_headers,
            )

            assert response.status_code == status.HTTP_200_OK, response.text
            assert response.headers["content-type"].startswith("text/event-stream")
            assert "no-transform" in response.headers["cache-control"]  # nosec B101: SSE must not be buffered by proxy compression.
            frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
            assert frames[-1] == "[DONE]"
            import json

            first_chunk = json.loads(frames[0])
            assert first_chunk["object"] == "chat.completion.chunk"
            delta = first_chunk["choices"][0]["delta"]
            macro_meta = delta["metadata"]["chat_macro"]
            assert "Started /wrapup" in delta["content"]
            assert macro_meta["command"] == "wrapup"
            assert macro_meta["status"] == "pending"
            assert len(job_manager.created) == 1
            assert job_manager.created[0]["payload"]["macro_run_id"] == macro_meta["run_id"]
        finally:
            test_client.app.dependency_overrides.pop(get_chacha_db_for_user, None)
            test_client.app.dependency_overrides.pop(try_get_job_manager, None)
            db.close_all_connections()

    @pytest.mark.integration
    def test_wrapup_macro_jobs_unavailable_returns_chat_visible_error(
        self,
        monkeypatch,
        test_client,
        auth_headers,
        tmp_path,
    ):
        monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
        db = _install_isolated_chat_db(test_client, tmp_path, monkeypatch)
        test_client.app.dependency_overrides[try_get_job_manager] = lambda: None

        from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

        def fail_call(**_kwargs):
            raise AssertionError("provider path should not receive failed macro invocations")

        monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", fail_call)

        try:
            response = test_client.post(
                "/api/v1/chat/completions",
                json={
                    "model": "openai/gpt-4o-mini",
                    "messages": [{"role": "user", "content": "/wrapup"}],
                    "stream": False,
                },
                headers=auth_headers,
            )

            assert response.status_code == status.HTTP_200_OK, response.text
            message = response.json()["choices"][0]["message"]
            macro_meta = message["metadata"]["chat_macro"]
            assert "Could not run /wrapup: Jobs manager unavailable." in message["content"]
            assert macro_meta["status"] == "error"
            assert macro_meta["error_code"] == "jobs_unavailable"
        finally:
            test_client.app.dependency_overrides.pop(get_chacha_db_for_user, None)
            test_client.app.dependency_overrides.pop(try_get_job_manager, None)
            db.close_all_connections()

    @pytest.mark.integration
    def test_wrapup_macro_discovery_failure_falls_through_to_provider(
        self,
        monkeypatch,
        test_client,
        auth_headers,
        tmp_path,
    ):
        monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
        db = _install_isolated_chat_db(test_client, tmp_path, monkeypatch)

        calls = []

        def fake_call(**kwargs):
            calls.append(kwargs)
            return {"choices": [{"message": {"role": "assistant", "content": "provider fallback"}}]}

        def fail_list(_service):
            raise RuntimeError("api_key=secret should not leak")

        monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", fake_call)
        monkeypatch.setattr(ChatMacrosService, "list_macros", fail_list)

        try:
            response = test_client.post(
                "/api/v1/chat/completions",
                json={
                    "model": "openai/gpt-4o-mini",
                    "messages": [{"role": "user", "content": "/wrapup"}],
                    "stream": False,
                },
                headers=auth_headers,
            )

            assert response.status_code == status.HTTP_200_OK, response.text
            assert calls
            message = response.json()["choices"][0]["message"]
            assert message["content"] == "provider fallback"
            assert "metadata" not in message
        finally:
            test_client.app.dependency_overrides.pop(get_chacha_db_for_user, None)
            db.close_all_connections()

    @pytest.mark.integration
    def test_wrapup_macro_rate_limit_denial_does_not_create_run(
        self,
        monkeypatch,
        test_client,
        auth_headers,
        tmp_path,
    ):
        monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
        db = _install_isolated_chat_db(test_client, tmp_path, monkeypatch)

        from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

        class DenyLimiter:
            config = type("Config", (), {"per_user_rpm": 1})()

            async def check_rate_limit(self, **_kwargs):
                return False, "macro test limit"

        def fail_call(**_kwargs):
            raise AssertionError("provider path should not be called when macro start is rate-limited")

        monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", fail_call)
        monkeypatch.setattr("tldw_Server_API.app.core.Chat.rate_limiter.get_rate_limiter", lambda: DenyLimiter())

        try:
            response = test_client.post(
                "/api/v1/chat/completions",
                json={
                    "model": "openai/gpt-4o-mini",
                    "messages": [{"role": "user", "content": "/wrapup"}],
                    "stream": False,
                },
                headers=auth_headers,
            )

            assert response.status_code == status.HTTP_429_TOO_MANY_REQUESTS, response.text
            with db.transaction() as conn:
                count = conn.execute("SELECT COUNT(*) FROM chat_macro_runs").fetchone()[0]
            assert count == 0
        finally:
            test_client.app.dependency_overrides.pop(get_chacha_db_for_user, None)
            db.close_all_connections()

    @pytest.mark.integration
    def test_wrapup_macro_invalid_args_returns_chat_visible_error(
        self,
        monkeypatch,
        test_client,
        auth_headers,
        tmp_path,
    ):
        monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
        db = _install_isolated_chat_db(test_client, tmp_path, monkeypatch)

        from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

        def fail_call(**_kwargs):
            raise AssertionError("provider path should not be called for invalid chat macros")

        monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", fail_call)

        try:
            response = test_client.post(
                "/api/v1/chat/completions",
                json={
                    "model": "openai/gpt-4o-mini",
                    "messages": [{"role": "user", "content": "/wrapup --not-a-real-arg value"}],
                    "stream": False,
                },
                headers=auth_headers,
            )

            assert response.status_code == status.HTTP_200_OK, response.text
            message = response.json()["choices"][0]["message"]
            macro_meta = message["metadata"]["chat_macro"]
            assert "Could not run /wrapup" in message["content"]
            assert macro_meta["status"] == "error"
            assert macro_meta["error_code"] == "validation_error"
            assert "run_id" not in macro_meta
        finally:
            test_client.app.dependency_overrides.pop(get_chacha_db_for_user, None)
            db.close_all_connections()

    @pytest.mark.integration
    def test_unknown_slash_candidate_preserves_provider_flow(self, monkeypatch, test_client, auth_headers):
        monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

        from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

        calls = []

        def fake_call(**kwargs):
            calls.append(kwargs)
            return {"choices": [{"message": {"role": "assistant", "content": "provider fallback"}}]}

        monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", fake_call)

        response = test_client.post(
            "/api/v1/chat/completions",
            json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "/not_a_macro"}]},
            headers=auth_headers,
        )

        assert response.status_code == status.HTTP_200_OK, response.text
        assert calls
        assert response.json()["choices"][0]["message"]["content"] == "provider fallback"

# ========================================================================
# Provider Routing Tests
# ========================================================================

class TestProviderRouting:
    """Test routing to different LLM providers."""

    @pytest.mark.integration
    @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="Requires OPENAI_API_KEY for real integration test")
    def test_openai_provider_routing(self, test_client, auth_headers):
        """Test routing to OpenAI provider - REAL API CALL."""

        response = test_client.post(
            "/api/v1/chat/completions",
            json={
                "api_provider": "openai",
                "model": "gpt-5-mini",
                "messages": [{"role": "user", "content": "Test"}]
            },
            headers=auth_headers
        )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "choices" in data

    @pytest.mark.integration
    @pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="Requires ANTHROPIC_API_KEY for real integration test")
    def test_anthropic_provider_routing(self, test_client, auth_headers):
        """Test routing to Anthropic provider - REAL API CALL."""

        response = test_client.post(
            "/api/v1/chat/completions",
            json={
                "api_provider": "anthropic",
                "model": "claude-sonnet-4-20250514",
                "messages": [{"role": "user", "content": "Test"}]
            },
            headers=auth_headers
        )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "choices" in data

    @pytest.mark.integration
    @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="Requires OPENAI_API_KEY for real integration test")
    def test_default_provider_fallback(self, test_client, auth_headers):
        """Test fallback to default provider when not specified - REAL API CALL."""

        response = test_client.post(
            "/api/v1/chat/completions",
            json={
                "model": "gpt-5-mini",
                "messages": [{"role": "user", "content": "Test"}]
            },
            headers=auth_headers
        )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "choices" in data

# ========================================================================
# Database Integration Tests
# ========================================================================

class TestDatabaseIntegration:
    """Test database persistence and retrieval."""

    @pytest.mark.integration
    @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="Requires OPENAI_API_KEY for real integration test")
    def test_conversation_saved_to_database(self, test_client, populated_chacha_db, auth_headers):
        """Test that conversations are saved to database with real provider."""

        # Override dependency to use our test database on the client app instance
        from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user

        def override_get_db():

            return populated_chacha_db

        test_client.app.dependency_overrides[get_chacha_db_for_user] = override_get_db

        try:
            response = test_client.post(
                "/api/v1/chat/completions",
                json={
                    "model": "gpt-5-mini",
                    "messages": [{"role": "user", "content": "Save this message"}]
                },
                headers=auth_headers
            )

            assert response.status_code == status.HTTP_200_OK

            # Check database for saved conversation
            # Get the default character first
            characters = populated_chacha_db.list_character_cards()
            default_char = next((c for c in characters if c['name'] == DEFAULT_CHARACTER_NAME), None)
            assert default_char is not None

            # Get conversations for the character
            conversations = populated_chacha_db.get_conversations_for_character(default_char['id'])
            assert len(conversations) > 0

        finally:
            # Clean up dependency override
            test_client.app.dependency_overrides.pop(get_chacha_db_for_user, None)

    @pytest.mark.integration
    def test_message_history_retrieval(self, test_client, populated_chacha_db, auth_headers):
        """Test retrieving conversation history."""
        from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user

        def override_get_db():

            return populated_chacha_db

        test_client.app.dependency_overrides[get_chacha_db_for_user] = override_get_db

        try:
            # Get the character from populated DB
            characters = populated_chacha_db.list_character_cards()
            assert len(characters) > 0

            # Find the default character owned by the populated fixture.
            test_char = next(
                (c for c in characters
                 if c['name'] == DEFAULT_CHARACTER_NAME and c['client_id'] == populated_chacha_db.client_id),
                None,
            )
            assert test_char is not None, f"Could not find test character '{DEFAULT_CHARACTER_NAME}'"

            conversations = populated_chacha_db.get_conversations_for_character(test_char["id"])
            assert len(conversations) > 0

            first_conv = conversations[0]
            messages = populated_chacha_db.get_messages_for_conversation(first_conv["id"])
            assert len(messages) > 0

        finally:
            test_client.app.dependency_overrides.pop(get_chacha_db_for_user, None)

# ========================================================================
# Error Handling Tests
# ========================================================================

class TestErrorHandling:
    """Test error handling in the API."""

    @pytest.mark.integration
    def test_rate_limit_error_handling(self, test_client, auth_headers, monkeypatch):
        """Test rate limit with deterministic TEST_MODE chat limits (per-user RPM=2)."""
        monkeypatch.setenv("TEST_MODE", "true")
        monkeypatch.setenv("RG_ENABLED", "0")
        monkeypatch.setenv("TEST_CHAT_PER_USER_RPM", "2")
        monkeypatch.setenv("TEST_CHAT_PER_CONVERSATION_RPM", "2")
        monkeypatch.setenv("TEST_CHAT_GLOBAL_RPM", "10")
        monkeypatch.setenv("TEST_CHAT_TOKENS_PER_MINUTE", "1000")
        monkeypatch.delenv("TEST_CHAT_BURST_MULTIPLIER", raising=False)
        from tldw_Server_API.app.core.Chat.rate_limiter import initialize_rate_limiter
        initialize_rate_limiter()

        statuses = []
        for i in range(4):
            resp = test_client.post(
                "/api/v1/chat/completions",
                json={
                    "model": "gpt-5-mini",
                    "messages": [{"role": "user", "content": f"Ping {i}"}]
                },
                headers=auth_headers
            )
            statuses.append(resp.status_code)
        assert 429 in statuses

    @pytest.mark.integration
    def test_auth_error_handling(self, credentialed_test_client, auth_headers):
        """Test handling of authentication errors by forcing provider to raise ChatAuthenticationError."""
        from unittest.mock import patch

        from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAuthenticationError
        def raise_auth(*args, **kwargs):
            raise ChatAuthenticationError("Invalid API key", provider="openai")
        with patch("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", new=raise_auth):
            response = credentialed_test_client.post(
                "/api/v1/chat/completions",
                json={
                    "model": "gpt-5-mini",
                    "messages": [{"role": "user", "content": "Test"}]
                },
                headers=auth_headers
            )
            # Provider authentication is a downstream failure, not client auth.
            assert response.status_code == status.HTTP_502_BAD_GATEWAY
            data = response.json()
            assert data["detail"]["error_code"] == "provider_authentication_failed"
            assert "Invalid API key" not in response.text

    @pytest.mark.unit
    def test_general_error_handling(self, credentialed_test_client, auth_headers):
        """Test handling of general errors by forcing provider call to raise."""
        from unittest.mock import patch
        def boom(*args, **kwargs):
            raise Exception("Unexpected error")
        with patch("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", new=boom):
            response = credentialed_test_client.post(
                "/api/v1/chat/completions",
                json={
                    "model": "gpt-5-mini",
                    "messages": [{"role": "user", "content": "Test"}]
                },
                headers=auth_headers
            )
            assert response.status_code == status.HTTP_502_BAD_GATEWAY
            data = response.json()
            assert data["detail"] == "The chat service provider is currently unavailable."
            assert "Unexpected error" not in response.text

# ========================================================================
# Request Queue Admission (queued execution disabled)
# ========================================================================


class _BaseQueueStub:
    """Common helpers for queue stubs used in integration tests."""

    def __init__(self):

        self.enqueue_calls = 0

    def is_running(self) -> bool:

        return True


class _InactiveQueueStub(_BaseQueueStub):
    def __init__(self):
        super().__init__()
        self._running = False

    def is_running(self) -> bool:

        return False

    async def enqueue(self, *args, **kwargs):
        raise AssertionError("enqueue should not be called when queue is inactive")


class _ActiveQueueStub(_BaseQueueStub):
    def __init__(self, *, fail_with: Exception | None = None):
        super().__init__()
        self._running = True
        self._fail_with = fail_with

    class _ResolvedAdmission:
        """Simple awaitable that completes immediately."""

        __slots__ = ()

        def __await__(self):

            return iter(())

    async def enqueue(self, *args, **kwargs):
        self.enqueue_calls += 1
        if self._fail_with is not None:
            raise self._fail_with

        return self._ResolvedAdmission()


class TestRequestQueueAdmission:
    """Validate queue gating behaviour when queued execution is disabled."""

    @pytest.mark.integration
    def test_inactive_queue_is_bypassed(
        self,
        credentialed_test_client,
        auth_headers,
        monkeypatch,
    ):
        """Requests skip enqueue when queue reports inactive state."""
        from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

        queue_stub = _InactiveQueueStub()
        monkeypatch.setattr("tldw_Server_API.app.core.Chat.request_queue.get_request_queue", lambda: queue_stub)
        monkeypatch.setattr(chat_endpoint, "QUEUED_EXECUTION", False, raising=False)

        response = credentialed_test_client.post(
            "/api/v1/chat/completions",
            json={
                "model": "gpt-5-mini",
                "messages": [{"role": "user", "content": "Ensure inactive queue is ignored"}],
            },
            headers=auth_headers,
        )

        assert response.status_code == status.HTTP_200_OK
        assert queue_stub.enqueue_calls == 0

    @pytest.mark.integration
    def test_active_queue_admission(
        self,
        credentialed_test_client,
        auth_headers,
        monkeypatch,
    ):
        """Active queue gates admission without delaying the response."""
        from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

        queue_stub = _ActiveQueueStub()
        monkeypatch.setattr("tldw_Server_API.app.core.Chat.request_queue.get_request_queue", lambda: queue_stub)
        monkeypatch.setattr(chat_endpoint, "QUEUED_EXECUTION", False, raising=False)

        response = credentialed_test_client.post(
            "/api/v1/chat/completions",
            json={
                "model": "gpt-5-mini",
                "messages": [{"role": "user", "content": "Trigger queue gating"}],
            },
            headers=auth_headers,
        )

        assert response.status_code == status.HTTP_200_OK
        assert queue_stub.enqueue_calls == 1

    @pytest.mark.integration
    def test_queue_admission_failure_returns_503(self, test_client, auth_headers, monkeypatch):
        """Unexpected queue failures surface as 503 to the client."""
        from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

        queue_stub = _ActiveQueueStub(fail_with=RuntimeError("boom"))
        monkeypatch.setattr("tldw_Server_API.app.core.Chat.request_queue.get_request_queue", lambda: queue_stub)
        monkeypatch.setattr(chat_endpoint, "QUEUED_EXECUTION", False, raising=False)

        response = test_client.post(
            "/api/v1/chat/completions",
            json={
                "model": "gpt-5-mini",
                "messages": [{"role": "user", "content": "Failure path"}],
            },
            headers=auth_headers,
        )

        assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE

# ========================================================================
# Streaming Tests
# ========================================================================

class TestStreamingResponses:
    """Test streaming response functionality."""

    @pytest.mark.integration
    @pytest.mark.streaming
    @pytest.mark.asyncio
    @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="Requires OPENAI_API_KEY for real integration test")
    async def test_streaming_response(self, async_client, auth_headers):
        """Test streaming chat completion - REAL API CALL."""
        async with async_client.stream(
                "POST",
                "/api/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Stream this"}],
                    "stream": True
                },
                headers=auth_headers
            ) as response:
                # Debug: print error if request failed
                if response.status_code != status.HTTP_200_OK:
                    error_text = await response.aread()
                    print(f"\nStreaming test error response: {error_text.decode() if error_text else 'No response body'}")
                assert response.status_code == status.HTTP_200_OK

                chunks = []
                async for chunk in response.aiter_text():
                    if chunk:
                        chunks.append(chunk)

                assert len(chunks) > 0
                # Should receive SSE formatted chunks
                assert any("data:" in chunk for chunk in chunks)

# ========================================================================
# Parameter Validation Tests
# ========================================================================

class TestParameterValidation:
    """Test parameter validation and constraints."""

    @pytest.mark.integration
    @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="Requires OPENAI_API_KEY for real integration test")
    def test_temperature_bounds(self, test_client, auth_headers):
        """Test temperature parameter bounds - REAL API CALL."""

        # Valid temperature
        response = test_client.post(
            "/api/v1/chat/completions",
            json={
                "model": "gpt-5-mini",
                "messages": [{"role": "user", "content": "Test"}],
                "temperature": 1.5
            },
            headers=auth_headers
        )
        assert response.status_code == status.HTTP_200_OK

        # Invalid temperature (too high)
        response = test_client.post(
            "/api/v1/chat/completions",
            json={
                "model": "gpt-5-mini",
                "messages": [{"role": "user", "content": "Test"}],
                "temperature": 2.5
            },
            headers=auth_headers
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    @pytest.mark.integration
    @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="Requires OPENAI_API_KEY for real integration test")
    def test_max_tokens_validation(self, test_client, auth_headers):
        """Test max_tokens parameter validation - REAL API CALL."""

        # Valid max_tokens
        response = test_client.post(
            "/api/v1/chat/completions",
            json={
                "model": "gpt-5-mini",
                "messages": [{"role": "user", "content": "Test"}],
                "max_tokens": 100
            },
            headers=auth_headers
        )
        assert response.status_code == status.HTTP_200_OK

        # Invalid max_tokens (negative)
        response = test_client.post(
            "/api/v1/chat/completions",
            json={
                "model": "gpt-5-mini",
                "messages": [{"role": "user", "content": "Test"}],
                "max_tokens": -1
            },
            headers=auth_headers
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


@pytest.mark.integration
@pytest.mark.parametrize("window, stream, source_length, prompt, completion_cap, expected_status, error_code", [
    (1_000_000, False, 1_405_967, "", None, 200, None),
    (1_000_000, True, 1_405_967, "", None, 200, None),
    (16_384, True, 1_405_967, "", None, 413, "media_analysis_context_too_large"),
    (1_000_000, True, 0, "", None, 422, "media_analysis_no_content"),
    (1_000_000, False, 100, "/time", None, 200, None),
    (16_384, False, 100, "", 32_768, 413, "media_analysis_context_too_large"),
    (2_048, False, 100, "", 32, 200, None),
])
def test_saved_media_analysis_dispatches_the_whole_book_only_when_it_fits(
    monkeypatch, test_client, auth_headers, window, stream, source_length, prompt, completion_cap, expected_status, error_code
):
    from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
    from tldw_Server_API.app.core.Chat import chat_service, completion_execution, rate_limiter

    token_cap = 1 if error_code == "media_analysis_context_too_large" else 1_000_000
    monkeypatch.setattr(rate_limiter.get_rate_limiter().config, "per_user_tokens_per_minute", token_cap)
    text = "x" * source_length
    dispatched = []
    execute_completion = completion_execution.execute_chat_completion

    async def execute_without_fallback(state, *args, **kwargs):
        assert not state.allow_provider_fallback_for_request
        return await execute_completion(state, *args, **kwargs)

    async def media_db(_request, current_user):
        assert current_user.id == 1
        yield object()

    def call_provider(**kwargs):
        dispatched.extend(kwargs["messages_payload"])
        if stream:
            return iter([
                'data: {"choices":[{"delta":{"content":"book analyzed"}}]}\n\n',
                "data: [DONE]\n\n",
            ])
        return {"choices": [{"message": {"role": "assistant", "content": "book analyzed"}}]}

    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
    monkeypatch.setenv("CHAT_COMMAND_INJECTION_MODE", "system")
    monkeypatch.setattr(chat_endpoint, "ENABLE_PROVIDER_FALLBACK", True)
    monkeypatch.setattr(chat_endpoint, "_should_enforce_strict_model_selection", lambda: False)
    monkeypatch.setattr(completion_execution, "execute_chat_completion", execute_without_fallback)
    monkeypatch.setattr(chat_endpoint, "get_media_db_for_user", media_db)
    monkeypatch.setattr(chat_endpoint, "read_saved_media_text", lambda _db, media_id, **_kwargs: text if media_id == 42 else "")
    monkeypatch.setattr(chat_endpoint, "resolve_model_context_window", lambda *_args: window)
    monkeypatch.setattr(chat_service, "perform_chat_api_call", call_provider)
    monkeypatch.setattr(chat_endpoint, "perform_chat_api_call", call_provider)

    response = test_client.post(
        "/api/v1/chat/completions/media/42",
        headers=auth_headers,
        json={
            "model": "openai/gpt-4o-mini", "stream": stream,
            "messages": [{"role": "user", "content": prompt}],
            **({"max_completion_tokens": completion_cap} if completion_cap is not None else {}),
        },
    )
    assert response.status_code == expected_status, response.text
    if expected_status == 200:
        assert _message_text(dispatched[-1]) == (f"{prompt}\n\n{text}" if prompt else text)
        metadata = (
            json.loads(response.text.splitlines()[0].removeprefix("data: "))
            if stream else response.json()
        )
        assert metadata["tldw_media_source_sha256"] == chat_endpoint.media_source_sha256(text)
    else:
        assert response.json()["detail"]["code"] == error_code
        assert dispatched == []


@pytest.mark.integration
@pytest.mark.parametrize("store_unavailable", [False, True])
def test_saved_media_analysis_resolves_the_default_model_once(
    monkeypatch, test_client, auth_headers, store_unavailable
):
    from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
    from tldw_Server_API.app.core.Chat import chat_service

    lookups = []
    checked_models = []

    async def media_db(_request, _user):
        yield object()

    def default_model(provider):
        lookups.append(provider)
        if store_unavailable:
            raise chat_endpoint.ByokResolutionError("credential_store_unavailable", provider)
        return "gpt-4o-mini"

    def context_window(provider, model):
        checked_models.append((provider, model))
        return 1_000_000

    def call_provider(**kwargs):
        assert kwargs["model"] == "gpt-4o-mini"
        return {"choices": [{"message": {"role": "assistant", "content": "analysis"}}]}

    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setattr(chat_endpoint, "get_media_db_for_user", media_db)
    monkeypatch.setattr(chat_endpoint, "read_saved_media_text", lambda *_args, **_kwargs: "saved text")
    monkeypatch.setattr(chat_endpoint, "_get_default_model_for_provider_name", default_model)
    monkeypatch.setattr(chat_endpoint, "resolve_model_context_window", context_window)
    monkeypatch.setattr(chat_endpoint, "perform_chat_api_call", call_provider)
    monkeypatch.setattr(chat_service, "perform_chat_api_call", call_provider)

    response = test_client.post(
        "/api/v1/chat/completions/media/42",
        headers=auth_headers,
        json={"api_provider": "openai", "messages": [{"role": "user", "content": "Summarize"}]},
    )
    if store_unavailable:
        assert response.status_code == 503, response.text
        assert response.json()["detail"]["error_code"] == "credential_store_unavailable"
        assert checked_models == []
    else:
        assert response.status_code == 200, response.text
        assert checked_models == [("openai", "gpt-4o-mini")]
    assert lookups == ["openai"]


@pytest.fixture
def saved_media_boundary(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
    from tldw_Server_API.app.core.Chat import chat_service

    text = "Stored source for analysis."
    lookups = []
    dispatched = []
    checked = []

    async def media_db(_request, current_user):
        assert current_user.id == 1
        yield object()

    def read_source(_db, media_id, *, owner_user_id):
        lookups.append((media_id, owner_user_id))
        return text

    def context_window(provider, model):
        checked.append((provider, model))
        return 16_384

    def call_provider(**kwargs):
        dispatched.append((kwargs["api_endpoint"], kwargs["model"], kwargs["messages_payload"]))
        if kwargs.get("streaming") or kwargs.get("stream"):
            forged = {
                "tldw_media_source_sha256": "0" * 64,
                "choices": [{"delta": {"content": "Analysis"}}],
            }
            return iter(["data: " + json.dumps(forged) + "\n\n", "data: [DONE]\n\n"])
        return "Analysis"

    monkeypatch.setattr(chat_endpoint, "get_media_db_for_user", media_db)
    monkeypatch.setattr(chat_endpoint, "read_saved_media_text", read_source)
    monkeypatch.setattr(chat_endpoint, "resolve_model_context_window", context_window)
    monkeypatch.setattr(chat_endpoint, "_should_enforce_strict_model_selection", lambda: False)
    monkeypatch.setattr(chat_endpoint, "perform_chat_api_call", call_provider)
    monkeypatch.setattr(chat_service, "perform_chat_api_call", call_provider)
    return text, lookups, dispatched, checked


def test_saved_media_analysis_does_not_call_auto_router(
    monkeypatch, credentialed_test_client, auth_headers, saved_media_boundary
):
    from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

    routed = []

    async def route(*args, **kwargs):
        routed.append(True)
        return None, {}

    monkeypatch.setattr(chat_endpoint, "_resolve_auto_chat_routing_decision", route)
    response = credentialed_test_client.post(
        "/api/v1/chat/completions/media/42",
        headers=auth_headers,
        json={"model": " AUTO ", "messages": [{"role": "user", "content": "Summarize"}]},
    )
    assert response.status_code == 400, response.text
    assert routed == []
    assert saved_media_boundary[1:] == ([], [], [])


def test_saved_media_analysis_refuses_alternate_provider_models(
    monkeypatch, credentialed_test_client, auth_headers, saved_media_boundary
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-openrouter-key")
    response = credentialed_test_client.post(
        "/api/v1/chat/completions/media/42",
        headers=auth_headers,
        json={
            "api_provider": "openrouter",
            "model": "openai/gpt-4o-mini",
            "extra_body": {"models": ["openai/other-model"]},
            "messages": [{"role": "user", "content": "Summarize"}],
        },
    )

    assert response.status_code == 400, response.text
    assert response.json()["detail"]["code"] == "media_analysis_explicit_model_required"
    assert saved_media_boundary[1:] == ([], [], [])


def test_saved_media_analysis_dispatches_the_same_provider_it_checked(
    monkeypatch, credentialed_test_client, auth_headers, saved_media_boundary
):
    from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
    from tldw_Server_API.app.core.Chat import chat_service

    monkeypatch.setattr(chat_endpoint, "ALLOW_AUTOSWITCH_TO_OPENAI", True)
    monkeypatch.setattr(chat_endpoint, "resolve_provider_api_key", lambda *args, **kwargs: ("fixture-key", {}))
    monkeypatch.setattr(chat_endpoint, "_get_default_model_for_provider_name", lambda _provider: "fixture-local-default")
    monkeypatch.setattr(
        chat_service, "resolve_provider_and_model", lambda **_kwargs: ("local-llm", "", "local-llm", "", {})
    )
    monkeypatch.setenv("CHAT_FORCE_NORMALIZE_STRING_RESPONSES", "true")
    response = credentialed_test_client.post(
        "/api/v1/chat/completions/media/42",
        headers=auth_headers,
        json={"messages": [{"role": "user", "content": "Summarize"}]},
    )
    assert response.status_code == 200, response.text
    _, lookups, dispatched, checked = saved_media_boundary
    assert lookups == [(42, 1)]
    assert checked == [("local-llm", "fixture-local-default")]
    assert [(provider, model) for provider, model, _ in dispatched] == checked


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_saved_media_analysis_emits_one_server_owned_source_hash(
    monkeypatch, credentialed_test_client, auth_headers, saved_media_boundary, stream
):
    from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint

    monkeypatch.setenv("CHAT_FORCE_NORMALIZE_STRING_RESPONSES", "false")
    response = credentialed_test_client.post(
        "/api/v1/chat/completions/media/42",
        headers=auth_headers,
        json={
            "model": "openai/gpt-4o-mini",
            "stream": stream,
            "messages": [{"role": "user", "content": "Summarize"}],
        },
    )
    assert response.status_code == 200, response.text
    text, lookups, dispatched, _ = saved_media_boundary
    frames = (
        [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ] if stream else [response.json()]
    )
    assert [frame["tldw_media_source_sha256"] for frame in frames if "tldw_media_source_sha256" in frame] == [
        chat_endpoint.media_source_sha256(text)
    ]
    choices = [choice for frame in frames for choice in frame.get("choices", [])]
    assert any((choice.get("delta") or choice.get("message") or {}).get("content") == "Analysis" for choice in choices)
    assert lookups == [(42, 1)]
    assert len(dispatched) == 1
    assert _message_text(dispatched[0][2][-1]) == "Summarize\n\n" + text


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("outcome", ["admitted", "context-too-large", "queue-refused"])
def test_saved_media_analysis_gates_real_queue_before_provider(
    monkeypatch, credentialed_test_client, auth_headers, saved_media_boundary, stream, outcome
):
    from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
    from tldw_Server_API.app.core.Chat import chat_service, request_queue

    text, _, dispatched, _ = saved_media_boundary
    client = credentialed_test_client
    queue = request_queue.RequestQueue(max_queue_size=2, max_concurrent=1, timeout=5)
    enqueue = queue.enqueue
    estimates = []
    expanded_estimates = []

    async def observe_enqueue(*args, **kwargs):
        estimates.append(kwargs["estimated_tokens"])
        if outcome == "queue-refused":
            raise ValueError("rate limit reached")
        return await enqueue(*args, **kwargs)

    estimate = chat_service.estimate_tokens_from_json

    def observe_estimate(request_json):
        tokens = estimate(request_json)
        prompt = json.loads(request_json)["messages"][-1]["content"]
        if prompt == "Summarize\n\n" + text:
            expanded_estimates.append(tokens)
        return tokens

    monkeypatch.setattr(queue, "enqueue", observe_enqueue)
    monkeypatch.setattr(chat_service, "estimate_tokens_from_json", observe_estimate)
    monkeypatch.setattr(request_queue, "_request_queue", queue)
    monkeypatch.setattr(chat_endpoint, "QUEUED_EXECUTION", True)
    if outcome == "context-too-large":
        monkeypatch.setattr(chat_endpoint, "resolve_model_context_window", lambda *_args: 1)
    monkeypatch.setenv("FORCE_CHAT_QUEUE_IN_TESTS", "1")
    client.portal.call(queue.start)
    try:
        response = client.post(
            "/api/v1/chat/completions/media/42",
            headers=auth_headers,
            json={
                "model": "openai/gpt-4o-mini",
                "stream": stream,
                "messages": [{"role": "user", "content": "Summarize"}],
            },
        )
    finally:
        client.portal.call(queue.stop)

    expected = {"admitted": 200, "context-too-large": 413, "queue-refused": 429}
    assert response.status_code == expected[outcome], response.text
    if outcome == "context-too-large":
        assert estimates == expanded_estimates == []
    else:
        assert estimates == expanded_estimates and len(estimates) == 1
    assert len(dispatched) == int(outcome == "admitted")
    if outcome != "admitted":
        assert "tldw_media_source_sha256" not in response.text
