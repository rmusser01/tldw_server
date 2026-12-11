"""Verify native Kobold alternatives through the mounted OpenAI-compatible Chat route."""

import json

import httpx
import pytest

from tldw_Server_API.tests.Moderation.conftest import make_service as make_service


@pytest.mark.integration
@pytest.mark.parametrize(("stream", "blocked"), [(False, False), (True, False), (True, True)])
def test_native_choices_reach_mounted_chat_route(
    client_user_only, mock_chacha_db, make_service, monkeypatch, stream, blocked
):
    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
    from tldw_Server_API.app.core.LLM_Calls import gateway
    from tldw_Server_API.app.main import app

    make_service()  # A real per-request moderation policy redacts "secret" to "[X]".
    second = "forbidden" if blocked else "second secret"
    calls = []

    def fetch(*, method, url, json, **_kwargs):
        calls.append(json)
        return httpx.Response(
            200, json={"results": [{"text": "first"}, {"text": second}]}, request=httpx.Request(method, url)
        )

    monkeypatch.setitem(app.dependency_overrides, get_chacha_db_for_user, lambda: mock_chacha_db)
    monkeypatch.setattr(gateway._get_llm_registry().get_adapter("kobold"), "http_fetcher", fetch)
    csrf = client_user_only.get("/api/v1/health").cookies.get("csrf_token", "")
    response = client_user_only.post(
        "/api/v1/chat/completions",
        headers={"X-CSRF-Token": csrf},
        json={
            "api_provider": "kobold",
            "model": "kobold",
            "n": 2,
            "save_to_db": True,
            "stream": stream,
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    assert response.status_code == 200, response.text
    assert [call.get("n") for call in calls] == [2]
    if blocked:
        assert "forbidden" not in response.text
        assert "output_moderation_block" in response.text
        saved = (
            mock_chacha_db.get_connection()
            .execute("SELECT content FROM messages WHERE content LIKE 'first%' AND NOT deleted")
            .fetchall()
        )
        assert saved == []
        return
    if stream:
        frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
        assert frames[-1] == "[DONE]" and frames.count("[DONE]") == 1
        finishes = [c for raw in frames[:-1] for c in json.loads(raw).get("choices", []) if c.get("finish_reason")]
        assert [(c["index"], c["finish_reason"]) for c in finishes] == [(0, "stop"), (1, "stop")]
        choices = [
            choice
            for raw in frames[:-1]
            for choice in json.loads(raw).get("choices", [])
            if choice.get("delta", {}).get("content")
        ]
        assert [(c.get("index"), c["delta"]["content"]) for c in choices] == [(0, "first"), (1, "second [X]")], choices
    else:
        assert [(c["index"], c["message"]["content"]) for c in response.json()["choices"]] == [
            (0, "first"),
            (1, "second [X]"),
        ]
    assert "secret" not in response.text
    saved = (
        mock_chacha_db.get_connection()
        .execute("SELECT content FROM messages WHERE content LIKE 'first%' AND NOT deleted")
        .fetchall()
    )
    assert [row["content"] for row in saved] == ["first"]
