"""Study replies exercise real target resolution and Chat adapter dispatch."""

import asyncio
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from configparser import ConfigParser
from contextlib import closing
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.study_assistant_deps import get_study_assistant_guidance
from tldw_Server_API.app.api.v1.endpoints import flashcards, quizzes
from tldw_Server_API.app.core import config_llm_providers
from tldw_Server_API.app.core.AuthNZ import llm_provider_overrides as overrides
from tldw_Server_API.app.core.AuthNZ.byok_runtime import ByokResolutionError
from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.Chat import chat_target_resolution as targets
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.exceptions import (
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatProviderError,
    ChatRateLimitError,
)
from tldw_Server_API.app.core.Flashcards import study_assistant
from tldw_Server_API.app.core.LLM_Calls import adapter_registry, adapter_utils


@pytest.fixture
def provider_boundary(monkeypatch):
    """Replace config sources and terminal inference, retaining both real adapters' call boundaries."""
    state = SimpleNamespace(
        config={
            "llm_api_settings": {"default_api": "llama.cpp"},
            "llama_api": {"model": "fixture-default"},
            "openai_api": {"model": "remote-default", "api_key": "synthetic-test-key"},
        },
        parser=ConfigParser(),
        overrides={},
        calls=[],
        error=None,
        override_error=None,
        answer="Citrine meets Tuesday at 14:00.",
    )
    registry = adapter_registry.ChatProviderRegistry()

    class TerminalAdapter:
        async_chat_is_native = True

        def __init__(self, provider):
            self.provider = provider

        async def achat(self, request, **kwargs):
            state.calls.append((self.provider, request))
            if state.error is not None:
                raise state.error
            return {"choices": [{"message": {"role": "assistant", "content": state.answer}}]}

    monkeypatch.setattr(
        registry,
        "get_adapter",
        lambda provider: TerminalAdapter(provider) if provider in {"llama.cpp", "openai"} else None,
    )
    monkeypatch.setattr(adapter_registry, "get_registry", lambda: registry)
    monkeypatch.setattr(config_llm_providers, "load_and_log_configs", lambda: state.config)
    monkeypatch.setattr(adapter_utils, "ensure_app_config", lambda _config=None: state.config)

    def override_snapshot(provider):
        if state.override_error is not None:
            raise state.override_error
        return overrides.ProviderOverrideCallSnapshot(provider, state.overrides.get(provider))

    monkeypatch.setattr(overrides, "capture_provider_override_call_snapshot", override_snapshot)
    original_model_resolver = targets.get_default_model_for_provider
    monkeypatch.setattr(
        targets,
        "get_default_model_for_provider",
        lambda provider: original_model_resolver(
            provider,
            override_default_resolver=lambda name: (
                state.overrides[name].config.get("default_model") if name in state.overrides else None
            ),
            override_resolver=lambda name: state.overrides.get(name),
            config_loader=lambda: state.parser,
            provider_config_loader=lambda: state.config,
        ),
    )
    for name in ("DEFAULT_LLM_PROVIDER", "DEFAULT_MODEL_LLAMA_CPP", "DEFAULT_MODEL_OPENAI"):
        monkeypatch.delenv(name, raising=False)
    assert study_assistant.perform_chat_api_call_async is chat_service.perform_chat_api_call_async
    return state


def _context():
    return {
        "context_type": "flashcard",
        "flashcard": {"front": "When does Citrine meet?", "back": "Tuesday at 14:00."},
        "history": [{"role": "user", "content": "Keep the time exact."}],
    }


@pytest.mark.unit
def test_existing_study_argument_aliases_reach_the_real_chat_adapter(provider_boundary):
    result = asyncio.run(
        study_assistant.generate_study_assistant_reply(
            action="follow_up", context=_context(), message="Which day?", provider="llama.cpp", model="fixture-explicit"
        )
    )
    provider, request = provider_boundary.calls[0]
    assert (provider, request["model"]) == ("llama.cpp", "fixture-explicit")
    assert "focused study assistant" in request["system_message"]
    assert "Tuesday at 14:00" in request["messages"][0]["content"]
    assert "Keep the time exact." in request["messages"][0]["content"]
    assert request["messages"][0]["content"].endswith("Learner message: Which day?")
    assert (request["temperature"], request["max_tokens"]) == (0.3, 1000)
    assert result["assistant_text"] == "Citrine meets Tuesday at 14:00."


@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        (None, None, ("llama.cpp", "fixture-default")),
        ("llama.cpp", None, ("llama.cpp", "fixture-default")),
        (None, "fixture-explicit", ("llama.cpp", "fixture-explicit")),
        (None, "llama.cpp/fixture-qualified", ("llama.cpp", "fixture-qualified")),
        (" llamacpp ", " fixture-explicit ", ("llama.cpp", "fixture-explicit")),
        ("openai", "remote-explicit", ("openai", "remote-explicit")),
    ],
)
def test_study_uses_canonical_target_and_persists_resolved_identity(provider_boundary, provider, model, expected):
    result = asyncio.run(
        study_assistant.generate_study_assistant_reply(
            action="explain", context=_context(), provider=provider, model=model
        )
    )
    actual_provider, request = provider_boundary.calls[0]
    assert (actual_provider, request["model"]) == expected
    assert (result["provider"], result["model"]) == expected


@pytest.mark.unit
@pytest.mark.parametrize("source", ["admin_default", "allowed_model", "environment", "chat_config", "provider_config"])
def test_study_default_model_retains_server_precedence(provider_boundary, monkeypatch, source):
    state = provider_boundary
    state.parser["Chat-Module"] = {"default_model_llama_cpp": "chat-model"}
    if source in {"admin_default", "allowed_model", "environment"}:
        monkeypatch.setenv("DEFAULT_MODEL_LLAMA_CPP", "environment-model")
    if source in {"admin_default", "allowed_model"}:
        state.overrides["llama.cpp"] = overrides.LLMProviderOverride(
            provider="llama.cpp",
            allowed_models=["allowed-model", "admin-model"],
            config={"default_model": "admin-model"} if source == "admin_default" else {},
        )
    if source == "provider_config":
        state.parser.remove_section("Chat-Module")
    expected = {
        "admin_default": "admin-model",
        "allowed_model": "allowed-model",
        "environment": "environment-model",
        "chat_config": "chat-model",
        "provider_config": "fixture-default",
    }[source]
    result = asyncio.run(study_assistant.generate_study_assistant_reply(action="explain", context=_context()))
    assert provider_boundary.calls[0][1]["model"] == result["model"] == expected


@pytest.mark.unit
def test_fact_check_keeps_grounding_and_structured_result_through_real_adapter(provider_boundary):
    provider_boundary.answer = json.dumps(
        {"verdict": "incorrect", "corrections": ["Tuesday at 14:00."], "response_text": "Use Tuesday at 14:00."}
    )
    result = asyncio.run(
        study_assistant.generate_study_assistant_reply(
            action="fact_check", context=_context(), message="Monday?", provider="llama.cpp", model="fixture-explicit"
        )
    )
    request = provider_boundary.calls[0][1]
    assert "Return a JSON object" in request["system_message"]
    assert "Tuesday at 14:00" in request["messages"][0]["content"]
    assert result["assistant_text"] == "Use Tuesday at 14:00."
    assert result["structured_payload"]["verdict"] == "incorrect"
    assert result["structured_payload"]["corrections"] == ["Tuesday at 14:00."]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def study_database(request, tmp_path):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(tmp_path / "assistant-adapter.db", client_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.fixture(params=["flashcard", "quiz"])
def study_route(request, study_database, provider_boundary):
    db = study_database
    if request.param == "flashcard":
        card = db.flashcard_store.add_flashcard({"front": "When does Citrine meet?", "back": "Tuesday at 14:00."})
        path = f"/api/v1/flashcards/{card}/assistant"
    else:
        quiz = db.create_quiz(name="Citrine")
        question = db.create_question(
            quiz_id=quiz,
            question_type="multiple_choice",
            question_text="When does Citrine meet?",
            correct_answer=0,
            options=["Tuesday 14:00", "Monday 10:00"],
            explanation="Tuesday at 14:00.",
        )
        attempt = db.start_attempt(quiz)
        db.submit_attempt(int(attempt["id"]), answers=[{"question_id": question, "user_answer": 1}])
        path = f"/api/v1/quizzes/attempts/{attempt['id']}/questions/{question}/assistant"
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(flashcards.router, prefix="/api/v1")
    app.include_router(quizzes.router, prefix="/api/v1")
    app.dependency_overrides[flashcards.get_chacha_db_for_user] = lambda: db
    # The study-assistant routes depend on study_assistant_own_key, which resolves the user itself.
    app.dependency_overrides[flashcards.get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[get_study_assistant_guidance] = lambda: "Stay with the study context."
    with TestClient(app, raise_server_exceptions=False) as client:
        initial = client.get(path)
        assert initial.status_code == 200
        yield SimpleNamespace(client=client, path=path, initial=initial.json(), db=db)


@pytest.mark.integration
@pytest.mark.parametrize("use_defaults", [False, True], ids=["explicit", "defaults"])
def test_actual_study_response_and_reload_preserve_one_pair_and_timestamps(
    study_route, provider_boundary, use_defaults
):
    route = study_route
    payload = {
        "action": "follow_up",
        "message": "Which day and time?",
        "expected_thread_version": route.initial["thread"]["version"],
    }
    if not use_defaults:
        payload.update(provider="llama.cpp", model="fixture-explicit")
    response = route.client.post(route.path + "/respond", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["thread"]["id"] == route.initial["thread"]["id"]
    assert body["thread"]["message_count"] == 2
    assert len(provider_boundary.calls) == 1
    user, assistant = body["user_message"], body["assistant_message"]
    expected_model = "fixture-default" if use_defaults else "fixture-explicit"
    assert (user["provider"], user["model"]) == (payload.get("provider"), payload.get("model"))
    assert (assistant["provider"], assistant["model"]) == ("llama.cpp", expected_model)
    assert user["structured_payload"] == {"action": "follow_up"}
    assert assistant["structured_payload"] == body["structured_payload"] == {}
    assert user["context_snapshot"] == assistant["context_snapshot"] == body["context_snapshot"]
    reloaded = route.client.get(route.path).json()
    assert [row["id"] for row in reloaded["messages"]] == [body["user_message"]["id"], body["assistant_message"]["id"]]
    assert reloaded["messages"][-1]["content"] == "Citrine meets Tuesday at 14:00."
    assert all(isinstance(row["created_at"], str) for row in reloaded["messages"])


@pytest.mark.integration
@pytest.mark.parametrize(
    ("failure", "status"),
    [
        ("missing_model", 400),
        ("disabled", 400),
        ("forbidden_model", 400),
        ("unknown_provider", 400),
        ("policy_store_unavailable", 400),
        ("upstream", 502),
        ("rate_limit", 429),
        ("provider_auth", 400),
        ("bad_request", 400),
        ("unexpected", 502),
    ],
)
def test_study_failure_is_safe_and_preserves_existing_history(study_route, provider_boundary, failure, status):
    route = study_route
    state = provider_boundary
    thread = route.initial["thread"]
    prior = route.db.append_study_assistant_message(
        thread_id=thread["id"],
        role="user",
        action_type="freeform",
        input_modality="text",
        content="Retain this prior message",
    )
    payload = {"action": "follow_up", "message": "Which day?", "provider": "llama.cpp", "model": "fixture-explicit"}
    if failure == "missing_model":
        state.config["llama_api"] = {}
        payload.pop("model")
    elif failure == "disabled":
        state.overrides["llama.cpp"] = overrides.LLMProviderOverride(provider="llama.cpp", is_enabled=False)
    elif failure == "forbidden_model":
        state.overrides["llama.cpp"] = overrides.LLMProviderOverride(
            provider="llama.cpp", allowed_models=["allowed-model"]
        )
    elif failure == "unknown_provider":
        payload["provider"] = "not-a-provider"
    elif failure == "policy_store_unavailable":
        state.override_error = ByokResolutionError("credential_store_unavailable", "llama.cpp")
    elif failure == "upstream":
        state.error = ChatProviderError(message="upstream-secret-/private/provider", status_code=502)
    elif failure == "rate_limit":
        state.error = ChatRateLimitError(message="upstream-secret-/private/provider")
    elif failure == "provider_auth":
        state.error = ChatAuthenticationError(message="upstream-secret-/private/provider")
    elif failure == "bad_request":
        state.error = ChatBadRequestError(message="upstream-secret-/private/provider")
    else:
        state.error = RuntimeError("upstream-secret-/private/provider")
    response = route.client.post(route.path + "/respond", json=payload)
    assert response.status_code == status, response.text
    assert "upstream-secret" not in response.text
    assert isinstance(response.json()["detail"], str)
    assert response.json()["detail"].strip()
    if failure in {"missing_model", "disabled", "forbidden_model", "unknown_provider", "policy_store_unavailable"}:
        assert state.calls == []
    reloaded = route.client.get(route.path).json()
    assert [row["id"] for row in reloaded["messages"]] == [prior["id"]]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("stored", "api_key", "source"),
    [(True, "sk-users-own-key", "user"), (False, "synthetic-test-key", None)],
    ids=["own-key", "server-key"],
)
def test_a_reply_runs_on_the_users_stored_key_else_the_servers(
    study_route, provider_boundary, monkeypatch, stored, api_key, source
):
    """The reply's provider call carries a runtime-issued handle for the user's own key when they stored one;
    without one it keeps the server's key and no handle (TASK-15426)."""
    from tldw_Server_API.app.core.Usage import llm_quota_gate
    from tldw_Server_API.app.core.Usage.llm_call_context import call_credential_source
    from tldw_Server_API.tests.helpers.llm_quota import refuse_llm_calls, users_own_key

    if stored:
        users_own_key(monkeypatch, "openai")
        # Over the limit, so a call without the handle is refused at the call; the fixture's user override sets
        # no content scope, so the check is told the user.
        refuse_llm_calls(monkeypatch)
        monkeypatch.setattr(llm_quota_gate, "current_llm_user_id", lambda: 1)
    payload = {"action": "follow_up", "message": "Which day?", "provider": "openai", "model": "remote-explicit"}
    response = study_route.client.post(study_route.path + "/respond", json=payload)
    assert response.status_code == 200, response.text
    [(provider, request)] = provider_boundary.calls
    assert provider == "openai"
    assert (request["api_key"], call_credential_source(request)) == (api_key, source)


@pytest.mark.integration
def test_study_version_conflict_still_stops_before_dispatch_or_new_messages(study_route, provider_boundary):
    route = study_route
    prior = route.db.append_study_assistant_message(
        thread_id=route.initial["thread"]["id"],
        role="user",
        action_type="freeform",
        input_modality="text",
        content="Keep prior history",
    )
    response = route.client.post(
        route.path + "/respond",
        json={"action": "explain", "expected_thread_version": route.initial["thread"]["version"]},
    )
    assert response.status_code == 409
    assert provider_boundary.calls == []
    assert [row["id"] for row in route.client.get(route.path).json()["messages"]] == [prior["id"]]


@pytest.mark.integration
@pytest.mark.parametrize(("stored", "expected"), [(True, (200, 1)), (False, (400, 0))], ids=["own-key", "server-key"])
def test_a_model_off_the_allowlist_runs_only_on_the_users_own_key(
    study_route, provider_boundary, monkeypatch, stored, expected
):
    """TASK-15582: the study assistants hold the server's key to allowed_models and let the user's own key run a
    model off it."""
    from tldw_Server_API.tests.helpers.llm_quota import users_own_key

    if stored:
        users_own_key(monkeypatch, "openai")
    provider_boundary.overrides["openai"] = overrides.LLMProviderOverride(provider="openai", allowed_models=["gpt-allowed"])
    payload = {"action": "follow_up", "message": "Which day?", "provider": "openai", "model": "remote-explicit"}
    response = study_route.client.post(study_route.path + "/respond", json=payload)
    assert (response.status_code, len(provider_boundary.calls)) == expected


@pytest.mark.integration
def test_study_history_and_provider_use_the_latest_window(study_route, provider_boundary, monkeypatch):
    route = study_route
    thread_id = route.initial["thread"]["id"]
    with route.db.transaction():
        for index in range(1, 121):
            route.db.append_study_assistant_message(
                thread_id=thread_id,
                role="user",
                action_type="freeform",
                input_modality="text",
                content=f"history-{index:03}",
                structured_payload={"index": index},
            )
    expected = [f"history-{i:03}" for i in range(113, 121)]
    assert [m["content"] for m in route.db.list_study_assistant_messages(thread_id, limit=-1, offset=118)] == [
        "history-119",
        "history-120",
    ]
    assert route.db.list_study_assistant_messages(thread_id, limit=0, latest=True) == []
    decoded = []
    deserialize = route.db._deserialize_row_fields

    def observe_message(row, fields):
        if "structured_payload_json" in fields:
            decoded.append(row["content"])
        return deserialize(row, fields)

    monkeypatch.setattr(route.db, "_deserialize_row_fields", observe_message)
    read = route.client.get(route.path)
    assert read.status_code == 200
    assert sorted(decoded) == expected
    before_inference = []
    original = study_assistant.generate_study_assistant_reply

    async def observe_generation(**kwargs):
        connection = route.db.get_connection()
        if route.db.backend_type.value == "postgresql":
            before_inference.append(connection._connection.info.transaction_status.name)
        else:
            before_inference.append("ACTIVE" if connection.in_transaction else "IDLE")
        return await original(**kwargs)

    monkeypatch.setattr(study_assistant, "generate_study_assistant_reply", observe_generation)
    reply = route.client.post(route.path + "/respond", json={"action": "freeform", "message": "Next turn"})
    assert reply.status_code == 200, reply.text
    assert before_inference == ["IDLE"]
    assert [item["content"] for item in read.json()["messages"]] == expected
    prompt = provider_boundary.calls[0][1]["messages"][0]["content"]
    assert all(content in prompt for content in expected)
    assert "history-112" not in prompt
    saved = reply.json()
    assert [item["content"] for item in route.client.get(route.path).json()["messages"]] == [
        *expected[2:],
        "Next turn",
        saved["assistant_message"]["content"],
    ]


@pytest.mark.integration
def test_database_rejection_of_second_message_restores_turn_and_allows_retry(study_route):
    route = study_route
    thread_id = route.initial["thread"]["id"]
    route.db.append_study_assistant_message(
        thread_id=thread_id, role="assistant", action_type="freeform", input_modality="text", content="Previous answer"
    )
    before = route.client.get(route.path).json()
    with route.db.transaction() as conn:
        conn.execute(
            "CREATE UNIQUE INDEX test_one_assistant_message ON study_assistant_messages(thread_id) "
            "WHERE role = 'assistant'"
        )
    payload = {"action": "freeform", "message": "New question", "expected_thread_version": before["thread"]["version"]}
    rejected = route.client.post(route.path + "/respond", json=payload)
    assert rejected.status_code == 500
    assert rejected.json()["detail"] == "Failed to generate study assistant response"
    after = route.client.get(route.path).json()
    assert (after["messages"], after["thread"]) == (before["messages"], before["thread"])
    with route.db.transaction() as conn:
        conn.execute("DROP INDEX test_one_assistant_message")
    retry = route.client.post(route.path + "/respond", json=payload)
    assert retry.status_code == 200, retry.text
    assert retry.json()["thread"]["message_count"] == before["thread"]["message_count"] + 2
    assert retry.json()["thread"]["version"] == before["thread"]["version"] + 2


@pytest.mark.integration
@pytest.mark.parametrize("versioned", [False, True], ids=["unversioned", "versioned"])
def test_concurrent_public_replies_keep_messages_and_version_together(study_route, monkeypatch, versioned):
    route = study_route
    initial = route.initial["thread"]
    # Advance one millisecond per publication timestamp even on a fast native database.
    ticks = iter(range(1000))
    monkeypatch.setattr(route.db, "_get_current_utc_timestamp_iso", lambda: f"2026-01-01T00:00:00.{next(ticks):03}Z")
    first_user_written = threading.Event()
    second_in_provider = threading.Event()
    allow_second = threading.Event()
    second_generated = threading.Event()
    release_first = threading.Event()
    competing_thread_read = threading.Event()
    postgres = route.db.backend_type.value == "postgresql"
    if postgres:
        # Observe the second writer reaching the thread row while the first still holds it.
        wrapper = type(route.db.get_connection())
        execute = wrapper.execute

        def observe_thread_read(connection, query, params=None):
            if second_generated.is_set() and query.startswith("SELECT") and "FROM study_assistant_threads" in query:
                competing_thread_read.set()
            return execute(connection, query, params)

        monkeypatch.setattr(wrapper, "execute", observe_thread_read)
    original_append = route.db.append_study_assistant_message
    original_generate = study_assistant.generate_study_assistant_reply

    def pause_after_first_user(**kwargs):
        result = original_append(**kwargs)
        if kwargs["role"] == "user" and kwargs["content"] == "First question":
            first_user_written.set()
            if not release_first.wait(10):
                raise TimeoutError("Timed out waiting for the concurrent reader")
        return result

    async def record_generation(**kwargs):
        if kwargs["message"] == "Second question":
            second_in_provider.set()
            if not await asyncio.to_thread(allow_second.wait, 10):
                raise TimeoutError("Timed out waiting for the first request")
        result = await original_generate(**kwargs)
        if kwargs["message"] == "Second question":
            second_generated.set()
        return {**result, "assistant_text": "Reply to " + kwargs["message"]}

    monkeypatch.setattr(route.db, "append_study_assistant_message", pause_after_first_user)
    monkeypatch.setattr(study_assistant, "generate_study_assistant_reply", record_generation)

    def send(question):
        payload = {"action": "freeform", "message": question, "input_modality": "voice_transcript"}
        if versioned:
            payload["expected_thread_version"] = initial["version"]
        # Each request has its own event loop and PostgreSQL operation, like separate workers.
        with TestClient(route.client.app, raise_server_exceptions=False) as client:
            return client.post(route.path + "/respond", json=payload)

    with ThreadPoolExecutor(max_workers=2) as pool:
        second = pool.submit(send, "Second question")
        try:
            assert second_in_provider.wait(10)
            first = pool.submit(send, "First question")
            assert first_user_written.wait(10)
            during = route.client.get(route.path)
            allow_second.set()
            assert second_generated.wait(10)
            if postgres:
                assert competing_thread_read.wait(10)
        finally:
            allow_second.set()
            release_first.set()
        first_response, second_response = first.result(timeout=10), second.result(timeout=10)

    assert during.status_code == 200
    assert (during.json()["thread"], during.json()["messages"]) == (initial, [])
    assert first_response.status_code == 200, first_response.text
    assert second_response.status_code == (409 if versioned else 200), second_response.text
    responses = [first_response.json()]
    if versioned:
        assert second_response.json()["detail"] == "Study assistant thread version mismatch"
    else:
        responses.append(second_response.json())
    history = route.client.get(route.path).json()
    timestamps = [item["created_at"] for item in history["messages"]]
    assert timestamps == sorted(timestamps)
    assert [item["content"] for item in history["messages"]] == [
        item
        for question in ["First question", "Second question"][: len(responses)]
        for item in (question, "Reply to " + question)
    ]
    for index, body in enumerate(responses, start=1):
        assert (body["thread"]["message_count"], body["thread"]["version"]) == (
            2 * index,
            initial["version"] + 2 * index,
        )
        user, assistant = history["messages"][2 * index - 2 : 2 * index]
        assert (body["user_message"], body["assistant_message"]) == (user, assistant)
        assert (user["role"], user["input_modality"], assistant["role"], assistant["input_modality"]) == (
            "user",
            "voice_transcript",
            "assistant",
            "text",
        )


@pytest.mark.integration
def test_quiz_attempt_read_preserves_a_caller_owned_transaction(study_database):
    db = study_database
    quiz = db.create_quiz(name="Transaction owner")
    db.create_question(
        quiz_id=quiz, question_type="multiple_choice", question_text="One?", correct_answer=0, options=["Yes", "No"]
    )
    attempt_id = db.start_attempt(quiz)["id"]
    before = db.get_attempt(attempt_id)
    with pytest.raises(ValueError, match="roll back the caller"):
        with db.transaction() as conn:
            conn.execute("UPDATE quiz_attempts SET score = ? WHERE id = ?", (37, attempt_id))
            assert db.get_attempt(attempt_id)["score"] == 37
            raise ValueError("roll back the caller")
    assert db.get_attempt(attempt_id) == before


@pytest.mark.integration
@pytest.mark.parametrize("study_database", ["sqlite"], indirect=True)
def test_busy_writer_keeps_the_study_error_contract(study_route, monkeypatch):
    route = study_route
    original_generate = study_assistant.generate_study_assistant_reply

    async def limit_lock_wait(**kwargs):
        result = await original_generate(**kwargs)
        route.db.get_connection().execute("PRAGMA busy_timeout = 10")
        return result

    monkeypatch.setattr(study_assistant, "generate_study_assistant_reply", limit_lock_wait)
    with closing(sqlite3.connect(route.db.db_path_str)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        result = route.client.post(route.path + "/respond", json={"action": "freeform", "message": "New question"})
    assert result.status_code == 500
    assert result.headers["content-type"].startswith("application/json")
    assert result.json()["detail"] == "Failed to generate study assistant response"
    unchanged = route.client.get(route.path).json()
    assert (unchanged["messages"], unchanged["thread"]) == ([], route.initial["thread"])


@pytest.mark.integration
def test_failed_nested_turn_preserves_surrounding_caller_work(study_database):
    db = study_database
    card = db.flashcard_store.add_flashcard({"front": "First?", "back": "Previous answer"})
    thread_id = db.get_or_create_study_assistant_thread(context_type="flashcard", flashcard_uuid=card)["id"]
    with db.transaction() as conn:
        conn.execute(
            "CREATE UNIQUE INDEX test_one_answer ON study_assistant_messages(thread_id) WHERE role = 'assistant'"
        )
        previous = db.append_study_assistant_message(
            thread_id=thread_id,
            role="assistant",
            action_type="freeform",
            input_modality="text",
            content="Previous answer",
        )
        # The caller handles a failed turn and continues its own transaction.
        with pytest.raises(CharactersRAGDBError):
            db.append_study_assistant_turn(
                thread_id=thread_id,
                action="freeform",
                input_modality="text",
                user_content="Question to roll back",
                context_snapshot={},
                provider=None,
                model=None,
                expected_thread_version=None,
                reply={"assistant_text": "Rejected by the real index"},
            )
        following = db.append_study_assistant_message(
            thread_id=thread_id, role="user", action_type="freeform", input_modality="text", content="Retain this"
        )
    assert db.list_study_assistant_messages(thread_id) == [previous, following]
    thread = db.get_study_assistant_thread(thread_id)
    assert (thread["message_count"], thread["version"]) == (2, 3)


@pytest.mark.integration
@pytest.mark.parametrize("study_database", ["sqlite"], indirect=True)
def test_rejected_second_counter_update_is_a_conflict_without_partial_writes(study_route):
    route = study_route
    with route.db.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER test_decline_second_counter BEFORE UPDATE ON study_assistant_threads "
            "WHEN NEW.message_count = 2 BEGIN SELECT RAISE(IGNORE); END"
        )
    rejected = route.client.post(route.path + "/respond", json={"action": "freeform", "message": "One question"})
    assert rejected.status_code == 409
    assert rejected.json()["detail"] == "Study assistant thread version mismatch"
    view = route.client.get(route.path).json()
    assert (view["messages"], view["thread"]) == ([], route.initial["thread"])
