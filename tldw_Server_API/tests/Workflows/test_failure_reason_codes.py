import asyncio

import pytest

from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.exception_types import ModerationExecutionError
from tldw_Server_API.app.core.exceptions import ChatAuthenticationError, ChatConfigurationError, LLMPolicyRefusal
from tldw_Server_API.app.core.Workflows import engine as engine_mod
from tldw_Server_API.app.core.Workflows.failures import (
    _DEFINITION_REASONS,
    _NON_RETRIABLE_REASONS,
    _POLICY_REASONS,
    build_failure_envelope,
    is_retriable_reason,
    normalize_reason_code,
)
from tldw_Server_API.app.core.Workflows.investigation import _recommended_actions, build_run_investigation

pytestmark = pytest.mark.unit

_PROSE = "The provider rejected the credential while listing its models."


@pytest.mark.parametrize(
    "text, code",
    [
        ("download_failed: HTTP 500 from origin", "download_failed"),
        ("402: quota exceeded for model", "402"),
        ("rate_limited; retry after 30", "rate_limited"),
        ("runtime_error", "runtime_error"),
        ("assigned_to_required", "assigned_to_required"),
        ("deadline_exceeded", "deadline_exceeded"),
        ("capacity_exhausted", "capacity_exhausted"),
        ("timeout_exceeded after 30s", "timeout_exceeded"),
        (_PROSE, "runtime_error"),
        ("Could not reach http://host:8080: connection refused", "runtime_error"),
        ("https://api.example.com/v1 connection reset", "runtime_error"),
        ("Error while rendering the template", "runtime_error"),
        ("", ""),
    ],
)
def test_normalize_reason_code_keeps_codes_and_never_returns_prose(text, code):
    assert normalize_reason_code(text) == code
    assert normalize_reason_code(RuntimeError(text)) == code


def test_timeouts_map_to_timeout():
    assert normalize_reason_code(TimeoutError("Timed out waiting for the provider")) == "timeout"
    assert normalize_reason_code(asyncio.TimeoutError()) == "timeout"
    env = build_failure_envelope(asyncio.TimeoutError(), step_type="llm")
    assert (env.reason_code_core, env.category, env.retryable) == ("timeout", "timeout", True)


def test_every_known_code_normalizes_to_itself():
    codes = (
        _NON_RETRIABLE_REASONS
        | _POLICY_REASONS
        | _DEFINITION_REASONS
        | {"timeout", "runtime_error", "moderation_unavailable"}
    )
    for code in codes:
        assert normalize_reason_code(code) == code


def test_llm_policy_refusal_keeps_its_code():
    assert normalize_reason_code(LLMPolicyRefusal("400 refused")) == LLMPolicyRefusal.failure_code


def test_engine_reason_code_from_error_matches():
    assert engine_mod._reason_code_from_error(RuntimeError(_PROSE)) == "runtime_error"
    assert engine_mod._reason_code_from_error("download_failed: x") == "download_failed"
    assert engine_mod._reason_code_from_error(ModerationExecutionError("deadline_exceeded")) == "moderation_unavailable"


def test_prose_failure_is_retryable_and_categorised_runtime():
    env = build_failure_envelope(RuntimeError(_PROSE), step_type="llm")
    assert env.reason_code_core == "runtime_error"
    assert env.retryable is True
    assert env.category == "runtime"


@pytest.mark.asyncio
async def test_investigation_primary_failure_has_code_not_prose(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-prose-failure"
    db.create_run(
        run_id=run_id,
        tenant_id="default",
        user_id="1",
        inputs={},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={
            "name": "prose-failure",
            "version": 1,
            "steps": [{"id": "s1", "type": "prompt", "config": {"template": "ok"}}],
        },
    )

    async def _failing_adapter(_config, _context):
        raise RuntimeError(_PROSE)

    monkeypatch.setattr(engine_mod, "get_adapter", lambda _step_type: _failing_adapter)

    await engine_mod.WorkflowEngine(db).start_run(run_id)

    investigation = build_run_investigation(db, run_id=run_id)
    assert investigation["primary_failure"]["reason_code_core"] == "runtime_error"


_KEY_ACTION = "Add or update the model provider's API key, then run the workflow again."


def test_provider_auth_error_gets_credential_code():
    err = ChatAuthenticationError(provider="openai", message=_PROSE)
    assert normalize_reason_code(err) == "provider_credential_error"
    env = build_failure_envelope(err, step_type="llm")
    assert env.category == "credential"
    assert env.retryable is False
    assert env.retry_recommendation == "unsafe"


def test_missing_provider_key_gets_credential_code():
    err = ChatConfigurationError(provider="mistral", message="Mistral API Key required.")
    assert normalize_reason_code(err) == "provider_credential_error"
    err = ChatConfigurationError(message="x", error_code="missing_provider_credentials")
    assert normalize_reason_code(err) == "provider_credential_error"


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ChatConfigurationError(provider="mistral", message="Mistral API Key required."), True),
        (ChatConfigurationError(message="x", error_code="missing_provider_credentials"), True),
        (ChatConfigurationError(provider="x", message="LLM provider is required."), False),
        (ChatConfigurationError(message="API key store unreachable", error_code="credential_store_unavailable"), False),
        (ChatAuthenticationError(provider="openai", message=_PROSE), False),
        (ValueError("API key is required"), False),
    ],
    ids=["key-text", "error-code", "other-configuration", "unreadable-key-store", "rejected-key", "not-a-chat-error"],
)
def test_is_missing_credentials_error(error, expected):
    from tldw_Server_API.app.core.exceptions import is_missing_credentials_error

    assert is_missing_credentials_error(error) is expected


def test_other_configuration_error_keeps_its_code():
    err = ChatConfigurationError(provider="x", message="LLM provider is required.")
    assert normalize_reason_code(err) == "runtime_error"


def test_credential_store_error_is_not_matched_by_text():
    err = ChatConfigurationError(message="API key store unreachable", error_code="credential_store_unavailable")
    assert normalize_reason_code(err) != "provider_credential_error"


def test_flagged_stream_auth_error_still_gets_credential_code():
    # The OpenAI stream flags every 401, and workflows don't refresh credentials.
    err = ChatAuthenticationError(provider="openai", message=_PROSE)
    err.credential_refresh_retry_safe = True
    assert normalize_reason_code(err) == "provider_credential_error"
    assert is_retriable_reason(normalize_reason_code(err)) is False


def test_credential_failure_recommends_adding_the_key():
    failure = {"reason_code_core": "provider_credential_error", "retry_recommendation": "unsafe"}
    assert _recommended_actions(failure, []) == [_KEY_ACTION]


@pytest.mark.asyncio
async def test_investigation_reports_credential_code(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-credential-failure"
    db.create_run(
        run_id=run_id,
        tenant_id="default",
        user_id="1",
        inputs={},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={
            "name": "credential-failure",
            "version": 1,
            "steps": [{"id": "s1", "type": "prompt", "config": {"template": "ok"}}],
        },
    )

    async def _failing_adapter(_config, _context):
        raise ChatAuthenticationError(provider="openai", message=_PROSE)

    monkeypatch.setattr(engine_mod, "get_adapter", lambda _step_type: _failing_adapter)

    await engine_mod.WorkflowEngine(db).start_run(run_id)

    investigation = build_run_investigation(db, run_id=run_id)
    assert investigation["primary_failure"]["reason_code_core"] == "provider_credential_error"
    assert investigation["primary_failure"]["category"] == "credential"
    assert investigation["primary_failure"]["retryable"] is False
    assert len(investigation["attempts"]) == 1
    assert investigation["recommended_actions"][0] == _KEY_ACTION


@pytest.mark.asyncio
async def test_translate_without_a_key_fails_the_run_with_the_credential_code(tmp_path, monkeypatch):
    """A real translate step with no key fails once with the credential code, not with fallback text (TASK-16535.29)."""
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Workflows.adapters.llm import translate

    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-translate-without-key"
    db.create_run(
        run_id=run_id,
        tenant_id="default",
        user_id="1",
        inputs={},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={
            "name": "translate-without-key",
            "version": 1,
            "steps": [
                {
                    "id": "s1",
                    "type": "translate",
                    "retry": 2,
                    "config": {"input": "Bonjour", "target_lang": "en", "provider": "openai", "model": "gpt-4o-mini"},
                }
            ],
        },
    )
    chat_call = AsyncMock(side_effect=ChatConfigurationError(provider="openai", message="OpenAI API Key required."))
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call_async", chat_call)
    monkeypatch.setattr(translate, "is_test_mode", lambda: False)

    await engine_mod.WorkflowEngine(db).start_run(run_id)

    assert db.get_run(run_id).status == "failed"
    step = db.get_latest_step_run(run_id=run_id, step_id="s1")
    assert "fallback" not in (step.get("outputs_json") or "")
    investigation = build_run_investigation(db, run_id=run_id)
    assert investigation["primary_failure"]["reason_code_core"] == "provider_credential_error"
    assert investigation["primary_failure"]["retryable"] is False
    assert len(investigation["attempts"]) == 1
    assert chat_call.await_count == 1


@pytest.mark.asyncio
async def test_summarize_without_a_key_fails_the_run_with_the_credential_code(tmp_path, monkeypatch):
    """A real summarize step with no key fails once with the credential code, not an "Error:" output (TASK-16535.30)."""
    from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as sgl
    from tldw_Server_API.app.core.Workflows.adapters.content import summarize

    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-summarize-without-key"
    db.create_run(
        run_id=run_id,
        tenant_id="default",
        user_id="1",
        inputs={},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={
            "name": "summarize-without-key",
            "version": 1,
            "steps": [{"id": "s1", "type": "summarize", "retry": 2, "config": {"text": "Plants make sugar.", "api_name": "openai"}}],
        },
    )
    calls: list[dict] = []

    def chat(request, timeout=None):
        calls.append(request)
        raise ChatAuthenticationError(provider="openai", message=_PROSE)

    adapter = type("Adapter", (), {"chat": staticmethod(chat), "_use_native_http": lambda self: True})()
    monkeypatch.setenv("DEFAULT_MODEL_OPENAI", "m")
    monkeypatch.setattr(sgl, "get_registry", lambda: type("R", (), {"get_adapter": lambda self, _p: adapter})())
    monkeypatch.setattr(summarize, "is_test_mode", lambda: False)

    await engine_mod.WorkflowEngine(db).start_run(run_id)

    assert db.get_run(run_id).status == "failed"
    investigation = build_run_investigation(db, run_id=run_id)
    assert investigation["primary_failure"]["reason_code_core"] == "provider_credential_error"
    assert investigation["primary_failure"]["retryable"] is False
    assert len(investigation["attempts"]) == 1
    assert len(calls) == 1
