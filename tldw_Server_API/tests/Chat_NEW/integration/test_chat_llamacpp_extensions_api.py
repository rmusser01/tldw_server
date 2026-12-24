"""Integration tests for llama.cpp chat-completions request extensions."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


def _fake_chat_response(content: str = "Mocked response") -> dict:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1,
        "model": "mock-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    }


@pytest.fixture
def post_completion(test_client, auth_headers, chacha_db, monkeypatch):
    """Submit an authenticated chat request against the real grammar store."""
    monkeypatch.setitem(test_client.app.dependency_overrides, get_chacha_db_for_user, lambda: chacha_db)

    def post(**grammar):
        return test_client.post(
            "/api/v1/chat/completions",
            json={
                "model": "llama.cpp/local-model",
                "messages": [{"role": "user", "content": "Reply with ok"}],
                "save_to_db": False,
                **grammar,
            },
            headers=auth_headers,
        )

    return post


@pytest.fixture
def provider_call(monkeypatch):
    """Observe dispatch at the gateway without invoking a live provider."""
    call = Mock(return_value=_fake_chat_response())
    monkeypatch.setattr("tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call", call)
    return call


def _save_grammar(db: CharactersRAGDB) -> str:
    return db.insert_chat_grammar({"name": "Saved output", "grammar_text": 'root ::= "ok"'})


@pytest.mark.parametrize("mode", ["library", "inline"])
def test_chat_completions_resolves_grammar_into_llamacpp_payload(post_completion, provider_call, chacha_db, mode):
    if mode == "library":
        response = post_completion(grammar_mode=mode, grammar_id=_save_grammar(chacha_db))
    else:
        response = post_completion(grammar_mode=mode, grammar_inline='root ::= "ok"')

    assert response.status_code == 200, response.text
    provider_call.assert_called_once()
    assert provider_call.call_args.kwargs["api_endpoint"] == "llama.cpp"
    assert provider_call.call_args.kwargs["extra_body"] == {"grammar": 'root ::= "ok"'}


@pytest.mark.parametrize("visibility", ["missing", "archived", "deleted", "other_owner"])
def test_unavailable_saved_grammar_rejected_before_dispatch(
    post_completion, provider_call, chacha_db, temp_db_path, visibility
):
    if visibility == "missing":
        grammar_id = "missing-grammar"
    elif visibility == "other_owner":
        other = CharactersRAGDB(db_path=str(temp_db_path), client_id="2", owner_user_id="2")
        try:
            grammar_id = _save_grammar(other)
            assert other.get_chat_grammar(grammar_id) is not None
        finally:
            other.close_all_connections()
    else:
        grammar_id = _save_grammar(chacha_db)
        if visibility == "archived":
            chacha_db.archive_chat_grammar(grammar_id, expected_version=1)
        else:
            assert chacha_db.delete_chat_grammar(grammar_id, expected_version=1)

    response = post_completion(grammar_mode="library", grammar_id=grammar_id)

    provider_call.assert_not_called()
    assert response.status_code == 400, response.text
    assert response.json() == {"detail": "Invalid request."}


def test_library_mode_without_id_fails_request_validation(post_completion, provider_call):
    response = post_completion(grammar_mode="library")

    provider_call.assert_not_called()
    assert response.status_code == 422, response.text
    assert "grammar_id" in response.text


def test_chat_completions_rejects_llamacpp_fields_for_resolved_non_llamacpp_provider(
    credentialed_test_client,
    auth_headers,
):
    response = credentialed_test_client.post(
        "/api/v1/chat/completions",
        json={
            "api_provider": "openai",
            "model": "llama.cpp/local-model",
            "messages": [{"role": "user", "content": "Reply with ok"}],
            "save_to_db": False,
            "grammar_mode": "inline",
            "grammar_inline": 'root ::= "ok"',
        },
        headers=auth_headers,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid request."


@pytest.mark.parametrize("removed", [False, True])
def test_chat_completions_refresh_params_reloads_saved_grammar_for_retry(
    post_completion, chacha_db, monkeypatch, removed
):
    grammar_id = _save_grammar(chacha_db)
    dispatched = []

    async def _fake_execute_non_stream_call(**kwargs):
        dispatched.append(kwargs["cleaned_args"]["extra_body"])
        if removed:
            assert chacha_db.delete_chat_grammar(grammar_id, expected_version=1)
        else:
            assert chacha_db.update_chat_grammar(grammar_id, {"grammar_text": 'root ::= "retry"'}, expected_version=1)
        refreshed_args, _ = await kwargs["refresh_provider_params"]("llama.cpp")
        dispatched.append(refreshed_args["extra_body"])
        return _fake_chat_response(content="Retry payload refreshed.")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.chat_service.execute_non_stream_call", _fake_execute_non_stream_call
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.provider_manager.get_provider_manager", lambda: None)

    response = post_completion(grammar_mode="library", grammar_id=grammar_id)

    if removed:
        assert response.status_code == 400, response.text
        assert response.json() == {"detail": "Invalid request."}
        assert dispatched == [{"grammar": 'root ::= "ok"'}]
    else:
        assert response.status_code == 200, response.text
        assert dispatched == [{"grammar": 'root ::= "ok"'}, {"grammar": 'root ::= "retry"'}]
