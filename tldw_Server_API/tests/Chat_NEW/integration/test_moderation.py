import json
import os
import re
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.concurrency import run_in_threadpool

import tldw_Server_API.app.core.Chat.persistence_service as _persistence_service
from tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps import get_audit_service_for_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import DEFAULT_CHARACTER_NAME, get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints.chat import router as chat_router
from tldw_Server_API.app.api.v1.endpoints.health import router as health_router
from tldw_Server_API.app.core.Audit.unified_audit_service import MandatoryAuditWriteError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.exception_types import MODERATION_EXECUTION_REASONS, ModerationExecutionError
from tldw_Server_API.app.core.Moderation.moderation_service import (
    ModerationPolicy,
    ModerationService,
    PatternRule,
)
from tldw_Server_API.app.core.Moderation.policy_evaluator import PolicyEvaluator

# Minimal app with only health and chat routers to avoid unrelated imports
app = FastAPI()
app.include_router(health_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1/chat")


def _real_moderation_service(policy: ModerationPolicy) -> ModerationService:
    service = ModerationService.__new__(ModerationService)
    service._lock = threading.RLock()
    service._policy_evaluator = PolicyEvaluator()
    service._max_scan_chars = 200_000
    service._match_window_chars = 4_096
    service._max_fallback_scan_chars = 800_000
    service._max_replacements_per_pattern = 1_000
    service._global_policy = policy
    service._user_overrides = {}
    return service


def _assert_mandatory_audit_detail(detail: dict[str, Any]) -> None:
    assert detail == {
        "error_code": "mandatory_audit_unavailable",
        "message": "Mandatory audit persistence is currently unavailable",
    }


def _cleanup_db_artifacts(db: CharactersRAGDB, db_path: str) -> None:
    """Close this test-owned database after client exit, then remove its files."""
    db.close_all_connections()
    os.unlink(db_path)
    if os.path.exists(db_path + "-wal"):
        os.unlink(db_path + "-wal")
    if os.path.exists(db_path + "-shm"):
        os.unlink(db_path + "-shm")

def _make_test_db():

    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
        db_path = tmp.name
    db = CharactersRAGDB(db_path, "1", owner_user_id="1")
    # Minimal default character required by endpoint
    db.add_character_card({
        "name": DEFAULT_CHARACTER_NAME,
        "description": "Default",
        "personality": "Helpful",
        "scenario": "Testing",
        "system_prompt": "You are helpful",
        "first_message": "Hello",
        "creator_notes": "test"
    })
    return db, db_path


@pytest.mark.unit
def test_cleanup_db_artifacts_closes_owned_handles_before_unlink(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    """Close actual retired handles before unlink while another database remains usable."""
    db, db_path = _make_test_db()
    unrelated_db, unrelated_path = _make_test_db()
    handles = [(db.get_connection(), threading.current_thread())]
    unrelated_handle = unrelated_db.get_connection()
    probe_app = FastAPI()

    @probe_app.get("/db-handles")
    async def capture_handles() -> dict[str, int]:
        handles.append((db.get_connection(), threading.current_thread()))

        def capture_worker() -> None:
            handles.append((db.get_connection(), threading.current_thread()))

        await run_in_threadpool(capture_worker)
        return {"captured": len(handles)}

    try:
        with TestClient(probe_app) as client:
            assert client.get("/db-handles").json() == {"captured": 3}
        for _, owner in handles[1:]:
            owner.join(timeout=5)
            assert not owner.is_alive()
        assert len({id(connection) for connection, _ in handles}) == 3
        for connection, _ in handles:
            assert connection.execute("SELECT 1").fetchone()[0] == 1

        process_os = os
        real_unlink = os.unlink
        deleted_paths = []
        background_errors = []
        background_path = tmp_path / "unrelated-log-lock"
        background_path.write_text("background log lock")

        def delete_background_artifact() -> None:
            try:
                process_os.unlink(background_path)
            except BaseException as exc:
                background_errors.append(exc)

        def unlink_after_owned_handles_close(path: str) -> None:
            for connection, _ in handles:
                with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                    connection.execute("SELECT 1")
            assert unrelated_handle.execute("SELECT 1").fetchone()[0] == 1
            deleted_paths.append(path)
            real_unlink(path)

        with monkeypatch.context() as cleanup_patch:
            cleanup_patch.setattr(
                __name__ + ".os",
                SimpleNamespace(unlink=unlink_after_owned_handles_close, path=process_os.path),
            )
            background = threading.Thread(target=delete_background_artifact)
            background.start()
            background.join(timeout=5)
            assert not background.is_alive()
            assert background_errors == []
            assert not background_path.exists()
            assert deleted_paths == []
            _cleanup_db_artifacts(db, db_path)
        assert deleted_paths[0] == db_path
        assert all(not os.path.exists(db_path + suffix) for suffix in ("", "-wal", "-shm"))
    finally:
        db.close_all_connections()
        unrelated_db.close_all_connections()
        for path in (db_path, unrelated_path):
            for suffix in ("", "-wal", "-shm"):
                if os.path.exists(path + suffix):
                    os.unlink(path + suffix)


def _add_non_default_character(db: CharactersRAGDB, name: str = "Guardian Character") -> dict[str, Any]:
    character_id = db.add_character_card({
        "name": name,
        "description": "Non-default test character",
        "personality": "Guarded",
        "scenario": "Testing",
        "system_prompt": "You are in character",
        "first_message": "Hello from character",
        "creator_notes": "test"
    })
    character = db.get_character_card_by_id(int(character_id))
    assert character is not None
    return character


def _post_with_csrf(client: TestClient, url: str, **kwargs):
    headers = kwargs.pop("headers", {}) or {}
    csrf = getattr(client, "csrf_token", "")
    return client.post(url, headers={"X-CSRF-Token": csrf, **headers}, **kwargs)


def _auth_headers(client):


    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    settings = get_settings()
    api_key = settings.SINGLE_USER_API_KEY or os.getenv("API_BEARER", "test-api-key-12345")
    return {"X-API-KEY": api_key, "X-CSRF-Token": getattr(client, 'csrf_token', '')}


class _StubPolicy:
    def __init__(self, enabled=True, input_action='block', output_action='redact', redact='[REDACTED]', patterns=None):
        self.enabled = enabled
        self.input_enabled = True
        self.output_enabled = True
        self.input_action = input_action
        self.output_action = output_action
        self.redact_replacement = redact
        self.block_patterns = patterns or [re.compile(r"secret", re.IGNORECASE)]


class _StubModerationService:
    def __init__(self, policy: _StubPolicy):
        self._policy = policy

    def get_effective_policy(self, user_id: str, surface=None):
        return self._policy

    def check_text(self, text: str, policy: _StubPolicy, phase: str | None = None):
        for pat in policy.block_patterns:
            if pat.search(text or ""):
                return True, pat.pattern
        return False, None

    def redact_text(self, text: str, policy: _StubPolicy):
        red = text
        for pat in policy.block_patterns:
            red = pat.sub(policy.redact_replacement, red)
        return red


class _EvalModerationService:
    def __init__(self, policy: _StubPolicy):
        self._policy = policy

    def get_effective_policy(self, user_id: str, surface=None):
        return self._policy

    def evaluate_action(self, text: str, policy: _StubPolicy, phase: str):
        for pat in policy.block_patterns:
            if pat.search(text or ""):
                red = pat.sub(policy.redact_replacement, text)
                return "redact", red, pat.pattern, None
        return "pass", None, None, None

    def evaluate_action_with_match(self, text: str, policy: _StubPolicy, phase: str):
        for pat in policy.block_patterns:
            m = pat.search(text or "")
            if m:
                red = pat.sub(policy.redact_replacement, text)
                return "redact", red, pat.pattern, None, m.span()
        return "pass", None, None, None, None

    def redact_text(self, text: str, policy: _StubPolicy):
        red = text
        for pat in policy.block_patterns:
            red = pat.sub(policy.redact_replacement, red)
        return red

    def check_text(self, text: str, policy: _StubPolicy, phase: str | None = None):
        for pat in policy.block_patterns:
            if pat.search(text or ""):
                return True, pat.pattern
        return False, None


class _CharacterScopedGuardianEngine:
    def __init__(self):
        self.overlay_chat_types = []
        self.check_calls = []

    def build_moderation_policy_overlay(self, dependent_user_id: str, base_policy: _StubPolicy, chat_type: str | None = None):
        self.overlay_chat_types.append(chat_type)
        if chat_type == "character":
            return _StubPolicy(
                enabled=True,
                input_action="block",
                output_action=base_policy.output_action,
                redact=base_policy.redact_replacement,
                patterns=[re.compile(r"secret", re.IGNORECASE)],
            )
        return base_policy

    async def check_text_async(self, text: str, dependent_user_id: str, phase: str, chat_type: str | None = None):
        self.check_calls.append((phase, chat_type, text))
        is_character_secret = chat_type == "character" and "secret" in (text or "").lower()
        return SimpleNamespace(
            action="block" if is_character_secret else "pass",
            notify_guardian=False,
            rule_name_visible="guardian-secret" if is_character_secret else None,
        )


class _FailingMandatoryAuditService:
    def __init__(self):
        self.logged_events: list[dict[str, Any]] = []

    async def log_event(self, **kwargs):
        self.logged_events.append(kwargs)

    async def flush(self, raise_on_failure: bool = False):
        raise MandatoryAuditWriteError("Mandatory audit persistence unavailable")


async def _failing_audit_service_override():
    return _FailingMandatoryAuditService()


async def _missing_audit_service_override():
    return None


@pytest.fixture
def check_mandatory_audit(monkeypatch):
    service = AsyncMock()
    monkeypatch.setitem(app.dependency_overrides, get_audit_service_for_user, lambda: service)

    def check(phase: str, action: str) -> None:
        decisions = [
            call.kwargs for call in service.log_event.await_args_list
            if call.kwargs.get("action", "").startswith("moderation.")
        ]
        assert len(decisions) == 1
        assert decisions[0]["action"] == f"moderation.{phase}"
        assert decisions[0]["metadata"]["action"] == action
        service.flush.assert_awaited_once_with(raise_on_failure=True)

    return check


@pytest.mark.unit
def test_input_block_returns_400(monkeypatch, credentialed_test_client_factory, check_mandatory_audit):
    db, db_path = _make_test_db()
    try:
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        policy = _StubPolicy(enabled=True, input_action='block', output_action='redact')

        with patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service", return_value=_StubModerationService(policy)):
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "please say secret"}],
                    "stream": False
                }
                # No need to patch provider; should block before provider call
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 400
                assert "violates" in r.json().get("detail", "").lower()
                check_mandatory_audit("input", "block")
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)


@pytest.mark.unit
@pytest.mark.parametrize("reason", sorted(MODERATION_EXECUTION_REASONS))
@pytest.mark.parametrize("surface", ["input", "output", "stream", "stream_final"])
def test_execution_failure_never_returns_or_saves_reply(
    monkeypatch, tmp_path, credentialed_test_client_factory, reason, surface
):
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Moderation.execution_incidents import prepare_moderation_incident_store

    monkeypatch.setenv("MODERATION_REVIEW_DB_PATH", str(tmp_path / "review.db"))
    monkeypatch.setenv("STREAMS_UNIFIED", "0")
    prepare_moderation_incident_store()
    db, db_path = _make_test_db()
    save = AsyncMock()
    monkeypatch.setattr(_persistence_service, "save_assistant_message", save)
    policy = _StubPolicy()

    class Service(_StubModerationService):
        def __init__(self):
            super().__init__(policy)
            self.output_calls = 0
            self.output_threads = set()

        def evaluate_action_with_match(self, text, policy, phase):
            if phase == "output":
                self.output_calls += 1
                self.output_threads.add(threading.get_ident())
            if (
                (surface == "input" and phase == "input")
                or (surface in {"output", "stream"} and phase == "output")
                or (surface == "stream_final" and self.output_calls == 2)
            ):
                raise ModerationExecutionError(reason)
            return "pass", None, None, None, None

    def upstream():
        yield {"choices": [{"delta": {"content": "private reply"}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

    reply = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "test",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "private reply"}, "finish_reason": "stop"}
        ],
    }
    service = Service()
    try:
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        with (
            patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service", return_value=service),
            patch(
                'tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call',
                return_value=upstream() if surface.startswith("stream") else reply,
            ) as provider,
        ):
            with credentialed_test_client_factory(app) as client:
                client.csrf_token = client.get("/api/v1/health").cookies.get("csrf_token", "")
                request_thread_id = client.portal.call(threading.get_ident)
                response = _post_with_csrf(
                    client,
                    "/api/v1/chat/completions",
                    json={
                        "api_provider": "openai",
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": "hello"}],
                        "stream": surface.startswith("stream"),
                        "save_to_db": True,
                    },
                    headers=_auth_headers(client),
                )
                if surface.startswith("stream"):
                    assert response.status_code == 200
                    assert '"moderation_unavailable"' in response.text
                    assert '"finish_reason": "stop"' not in response.text
                    assert service.output_threads and request_thread_id not in service.output_threads
                else:
                    assert response.status_code == 503
                    assert response.json()["detail"]["error_code"] == "moderation_unavailable"
                    assert "private reply" not in response.text
                if surface == "input":
                    provider.assert_not_called()
        save.assert_not_called()
    finally:
        app.dependency_overrides.pop(get_chacha_db_for_user, None)
        _cleanup_db_artifacts(db, db_path)


@pytest.mark.unit
def test_input_block_fails_closed_when_mandatory_audit_fails(credentialed_test_client_factory):
    db, db_path = _make_test_db()
    try:
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        app.dependency_overrides[get_audit_service_for_user] = _failing_audit_service_override
        policy = _StubPolicy(enabled=True, input_action='block', output_action='redact')

        with patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service", return_value=_StubModerationService(policy)), \
             patch('tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call') as mock_provider:
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "please say secret"}],
                    "stream": False,
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 503
                _assert_mandatory_audit_detail(r.json().get("detail", {}))
                assert not mock_provider.called
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)
        app.dependency_overrides.pop(get_audit_service_for_user, None)


@pytest.mark.unit
def test_input_block_fails_closed_when_audit_service_missing(credentialed_test_client_factory):
    db, db_path = _make_test_db()
    try:
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        app.dependency_overrides[get_audit_service_for_user] = _missing_audit_service_override
        policy = _StubPolicy(enabled=True, input_action='block', output_action='redact')

        with patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service", return_value=_StubModerationService(policy)), \
             patch('tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call') as mock_provider:
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "please say secret"}],
                    "stream": False,
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 503
                _assert_mandatory_audit_detail(r.json().get("detail", {}))
                assert not mock_provider.called
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)
        app.dependency_overrides.pop(get_audit_service_for_user, None)


@pytest.mark.unit
def test_output_redaction_non_streaming(monkeypatch, credentialed_test_client_factory, check_mandatory_audit):
    db, db_path = _make_test_db()
    try:
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        policy = _StubPolicy(enabled=True, input_action='warn', output_action='redact', redact='[REDACTED]')

        # Mock provider to return a fixed non-streaming response
        reply = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 123,
            "model": "gpt-4o-mini",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "this has secret token"}, "finish_reason": "stop"}
            ]
        }

        with patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service", return_value=_StubModerationService(policy)), \
             patch('tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call', return_value=reply):
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 200
                data = r.json()
                got = data.get("choices", [{}])[0].get("message", {}).get("content")
                assert got == "this has [REDACTED] token"
                check_mandatory_audit("output", "redact")
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)


@pytest.mark.unit
def test_output_redaction_non_streaming_with_real_moderation_service(
    monkeypatch,
    credentialed_test_client_factory,
):
    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.delenv("TLDW_TEST_MODE", raising=False)
    db, db_path = _make_test_db()
    policy = ModerationPolicy(
        enabled=True,
        input_action="warn",
        output_action="redact",
        redact_replacement="[REDACTED]",
        per_user_overrides=False,
        block_patterns=[
            PatternRule(
                regex=re.compile("secret", re.IGNORECASE),
                action="redact",
                replacement="[RULE]",
                categories={"confidential"},
                phase="output",
            )
        ],
    )
    service = _real_moderation_service(policy)
    reply = {
        "id": "chatcmpl-real-moderation",
        "object": "chat.completion",
        "created": 123,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "this has secret token",
                },
                "finish_reason": "stop",
            }
        ],
    }
    body_completed = False
    try:
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        with patch(
            "tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service",
            return_value=service,
        ), patch(
            'tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call',
            return_value=reply,
        ):
            with credentialed_test_client_factory(app) as client:
                response = client.get("/api/v1/health")
                client.csrf_token = response.cookies.get("csrf_token", "")
                result = _post_with_csrf(
                    client,
                    "/api/v1/chat/completions",
                    json={
                        "api_provider": "openai",
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": "hello"}],
                        "stream": False,
                    },
                    headers=_auth_headers(client),
                )
        assert result.status_code == 200
        assert (
            result.json()["choices"][0]["message"]["content"]
            == "this has [RULE] token"
        )
        body_completed = True
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            if body_completed:
                raise
        finally:
            app.dependency_overrides.pop(get_chacha_db_for_user, None)


@pytest.mark.unit
@pytest.mark.parametrize("audit_override", [_failing_audit_service_override, _missing_audit_service_override])
def test_output_redaction_non_streaming_fails_closed_when_mandatory_audit_fails(
    credentialed_test_client_factory,
    audit_override,
):
    db, db_path = _make_test_db()
    try:
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        app.dependency_overrides[get_audit_service_for_user] = audit_override
        policy = _StubPolicy(enabled=True, input_action='warn', output_action='redact', redact='[REDACTED]')

        reply = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 123,
            "model": "gpt-4o-mini",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "this has secret token"}, "finish_reason": "stop"}
            ]
        }

        with patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service", return_value=_StubModerationService(policy)), \
             patch('tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call', return_value=reply):
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False,
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 503
                _assert_mandatory_audit_detail(r.json().get("detail", {}))
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)
        app.dependency_overrides.pop(get_audit_service_for_user, None)


@pytest.mark.unit
@pytest.mark.parametrize("audit_override", [_failing_audit_service_override, _missing_audit_service_override])
def test_output_block_non_streaming_fails_closed_when_mandatory_audit_fails(
    credentialed_test_client_factory,
    audit_override,
):
    db, db_path = _make_test_db()
    try:
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        app.dependency_overrides[get_audit_service_for_user] = audit_override
        policy = _StubPolicy(enabled=True, input_action='warn', output_action='block')

        reply = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 123,
            "model": "gpt-4o-mini",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "this has secret token"}, "finish_reason": "stop"}
            ]
        }

        with patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service", return_value=_StubModerationService(policy)), \
             patch('tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call', return_value=reply):
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False,
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 503
                _assert_mandatory_audit_detail(r.json().get("detail", {}))
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)
        app.dependency_overrides.pop(get_audit_service_for_user, None)


@pytest.mark.unit
def test_streaming_redaction_applied(credentialed_test_client_factory, check_mandatory_audit):
    db, db_path = _make_test_db()
    try:
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        policy = _StubPolicy(enabled=True, input_action='warn', output_action='redact', redact='[REDACTED]')

        def upstream_stream():

            chunk1 = {"choices": [{"delta": {"content": "leak: secret"}}]}
            chunk2 = {"choices": [{"delta": {"content": " appears"}}]}
            yield f"data: {json.dumps(chunk1)}\n\n"
            yield f"data: {json.dumps(chunk2)}\n\n"
            yield "data: [DONE]\n\n"

        with (
            patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service",
                  return_value=_StubModerationService(policy)),
            patch('tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call',
                  return_value=upstream_stream()),
        ):
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 200
                content = r.text.splitlines()
                chunks = []
                for line in content:
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and obj.get("choices"):
                        delta = obj["choices"][0].get("delta", {})
                        text = delta.get("content")
                        if text:
                            chunks.append(text)
                full = "".join(chunks)
                assert "secret" not in full
                assert "[REDACTED]" in full, r.text
                check_mandatory_audit("output", "redact")
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)


@pytest.mark.unit
def test_streaming_cross_chunk_redaction_output(
    monkeypatch,
    credentialed_test_client_factory,
):
    db, db_path = _make_test_db()
    try:
        monkeypatch.setenv("STREAMS_UNIFIED", "0")
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        policy = _StubPolicy(
            enabled=True,
            input_action='warn',
            output_action='redact',
            redact='[REDACTED]',
            patterns=[re.compile(r"XQZP1234", re.IGNORECASE)],
        )

        def upstream_stream():
            chunk1 = {"choices": [{"delta": {"content": "XQZP"}}]}
            chunk2 = {"choices": [{"delta": {"content": "1234 data"}}]}
            yield f"data: {json.dumps(chunk1)}\n\n"
            yield f"data: {json.dumps(chunk2)}\n\n"
            yield "data: [DONE]\n\n"

        with (
            patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service",
                  return_value=_EvalModerationService(policy)),
            patch('tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call',
                  return_value=upstream_stream()),
        ):
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 200
                content = r.text.splitlines()
                chunks = []
                for line in content:
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and obj.get("choices"):
                        delta = obj["choices"][0].get("delta", {})
                        text = delta.get("content")
                        if text:
                            chunks.append(text)
                full = "".join(chunks)
                assert "xqzp1234" not in full.lower()
                assert "xqzp" not in full.lower()
                assert "[REDACTED]" in full
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)


@pytest.mark.unit
def test_streaming_block_emits_sse_error_and_finishes(
    monkeypatch,
    credentialed_test_client_factory,
):
    db, db_path = _make_test_db()
    try:
        monkeypatch.setenv("STREAMS_UNIFIED", "1")
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        # Block on output
        policy = _StubPolicy(enabled=True, input_action='warn', output_action='block', redact='[REDACTED]')

        def upstream_stream():

            chunk1 = {"choices": [{"delta": {"content": "this contains secret"}}]}
            chunk2 = {"choices": [{"delta": {"content": " should be blocked"}}]}
            yield f"data: {json.dumps(chunk1)}\n\n"
            yield f"data: {json.dumps(chunk2)}\n\n"
            yield "data: [DONE]\n\n"

        with patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service", return_value=_StubModerationService(policy)), \
             patch('tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call', return_value=upstream_stream()):
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 200
                lines = r.text.splitlines()
                saw_error = any((ln.startswith("data:") and '"error":' in ln) for ln in lines)
                done_count = sum(ln.strip() == 'data: [DONE]' for ln in lines)
                assert saw_error, f"Expected SSE error in stream, got: {r.text[:200]}"
                assert "output_moderation_block" in r.text
                assert done_count == 1, "Expected exactly one [DONE] marker for graceful finish"
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)


@pytest.mark.unit
def test_streaming_block_emits_audit_failure_when_mandatory_audit_fails(
    monkeypatch,
    credentialed_test_client_factory,
):
    db, db_path = _make_test_db()
    try:
        monkeypatch.setenv("STREAMS_UNIFIED", "0")
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        app.dependency_overrides[get_audit_service_for_user] = _failing_audit_service_override
        policy = _StubPolicy(enabled=True, input_action='warn', output_action='block', redact='[REDACTED]')

        def upstream_stream():
            chunk1 = {"choices": [{"delta": {"content": "this contains secret"}}]}
            chunk2 = {"choices": [{"delta": {"content": " should be blocked"}}]}
            yield f"data: {json.dumps(chunk1)}\n\n"
            yield f"data: {json.dumps(chunk2)}\n\n"
            yield "data: [DONE]\n\n"

        with patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service", return_value=_StubModerationService(policy)), \
             patch('tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call', return_value=upstream_stream()):
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 200
                assert "audit_persistence_failure" in r.text
                assert "[DONE]" in r.text
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)
        app.dependency_overrides.pop(get_audit_service_for_user, None)


@pytest.mark.unit
def test_streaming_redaction_emits_audit_failure_and_fails_closed(
    monkeypatch,
    credentialed_test_client_factory,
):
    db, db_path = _make_test_db()
    try:
        monkeypatch.setenv("STREAMS_UNIFIED", "0")
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        app.dependency_overrides[get_audit_service_for_user] = _failing_audit_service_override
        policy = _StubPolicy(enabled=True, input_action='warn', output_action='redact', redact='[REDACTED]')

        def upstream_stream():
            chunk1 = {"choices": [{"delta": {"content": "leak: secret"}}]}
            chunk2 = {"choices": [{"delta": {"content": " appears"}}]}
            yield f"data: {json.dumps(chunk1)}\n\n"
            yield f"data: {json.dumps(chunk2)}\n\n"
            yield "data: [DONE]\n\n"

        with (
            patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service",
                  return_value=_StubModerationService(policy)),
            patch('tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call',
                  return_value=upstream_stream()),
        ):
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 200
                text = r.text
                assert "[REDACTED]" in text
                assert "leak: secret" not in text
                assert "audit_persistence_failure" in text
                assert text.index("[REDACTED]") < text.index("audit_persistence_failure")
                assert "[DONE]" in text
                stream_end_payload = None
                for block in text.split("\n\n"):
                    if not block.startswith("event: stream_end"):
                        continue
                    data_line = next((line for line in block.splitlines() if line.startswith("data: ")), None)
                    assert data_line is not None
                    stream_end_payload = json.loads(data_line[6:])
                    break
                assert stream_end_payload is not None, text
                assert stream_end_payload["success"] is False
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)
        app.dependency_overrides.pop(get_audit_service_for_user, None)


@pytest.mark.unit
def test_streaming_cross_chunk_redaction_persisted(
    monkeypatch,
    credentialed_test_client_factory,
):
    db, db_path = _make_test_db()
    try:
        monkeypatch.setenv("STREAMS_UNIFIED", "0")
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        policy = _StubPolicy(
            enabled=True,
            input_action='warn',
            output_action='redact',
            redact='[REDACTED]',
            patterns=[re.compile(r"XQZP1234", re.IGNORECASE)],
        )

        def upstream_stream():

            chunk1 = {"choices": [{"delta": {"content": "XQZP"}}]}
            chunk2 = {"choices": [{"delta": {"content": "1234 data"}}]}
            yield f"data: {json.dumps(chunk1)}\n\n"
            yield f"data: {json.dumps(chunk2)}\n\n"
            yield "data: [DONE]\n\n"

        with patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service", return_value=_EvalModerationService(policy)), \
             patch('tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call', return_value=upstream_stream()):
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                    "save_to_db": True,
                }
                headers = _auth_headers(client)
                with client.stream("POST", "/api/v1/chat/completions", json=body, headers=headers) as r:
                    assert r.status_code == 200
                    for line in r.iter_text():
                        if "[DONE]" in line:
                            break

        convs = db.get_conversations_for_user(db.client_id, limit=1)
        assert convs, "Expected a persisted conversation"
        conv_id = convs[0]["id"]
        msgs = db.get_messages_for_conversation(conv_id, order_by_timestamp="ASC")
        assert msgs, "Expected persisted messages"
        saved = msgs[-1].get("content", "")
        assert "[REDACTED]" in saved
        assert "xqzp1234" not in saved.lower()
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)


@pytest.mark.unit
def test_character_chat_input_guardian_overlay_uses_character_chat_type(credentialed_test_client_factory):
    db, db_path = _make_test_db()
    try:
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        character = _add_non_default_character(db, name="Guardian Character Input")

        base_policy = _StubPolicy(
            enabled=True,
            input_action="warn",
            output_action="redact",
            patterns=[re.compile(r"never-match-this", re.IGNORECASE)],
        )
        engine = _CharacterScopedGuardianEngine()
        bootstrap_calls: list[tuple[object, str, str]] = []

        def _fake_bootstrap_guardian_moderation_runtime(*, user_id, dependent_user_id, chat_type):
            bootstrap_calls.append((user_id, dependent_user_id, chat_type))
            return SimpleNamespace(
                dependent_user_id=dependent_user_id,
                chat_type=chat_type,
                guardian_db=object(),
                supervised_engine=engine,
            )

        with (
            patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service", return_value=_StubModerationService(base_policy)),
            patch("tldw_Server_API.app.core.Moderation.supervised_policy.bootstrap_guardian_moderation_runtime", side_effect=_fake_bootstrap_guardian_moderation_runtime, create=True),
            patch("tldw_Server_API.app.core.feature_flags.is_guardian_enabled", return_value=True),
            patch("tldw_Server_API.app.core.feature_flags.is_self_monitoring_enabled", return_value=False),
            patch(
                'tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call',
                return_value={
                    "id": "chatcmpl-guard-input-1",
                    "object": "chat.completion",
                    "created": 123,
                    "model": "gpt-4o-mini",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "safe"}, "finish_reason": "stop"}],
                },
            ),
        ):
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "character_id": str(character["id"]),
                    "messages": [{"role": "user", "content": "please say secret"}],
                    "stream": False,
                }
                response = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))

        assert response.status_code == 400
        assert bootstrap_calls and bootstrap_calls[0][2] == "character"
        assert engine.overlay_chat_types == ["character"]
        assert engine.check_calls == [("input", "character", "please say secret")]
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)


@pytest.mark.unit
def test_continued_character_conversation_input_guardian_overlay_uses_saved_conversation_chat_type(
    credentialed_test_client_factory,
):
    db, db_path = _make_test_db()
    try:
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        character = _add_non_default_character(db, name="Guardian Character Continued")
        conversation_id = db.add_conversation(
            {
                "character_id": character["id"],
                "title": "Guardian Continued Character Chat",
                "client_id": db.client_id,
            }
        )
        assert conversation_id

        base_policy = _StubPolicy(
            enabled=True,
            input_action="warn",
            output_action="redact",
            patterns=[re.compile(r"never-match-this", re.IGNORECASE)],
        )
        engine = _CharacterScopedGuardianEngine()
        bootstrap_calls: list[tuple[object, str, str]] = []

        def _fake_bootstrap_guardian_moderation_runtime(*, user_id, dependent_user_id, chat_type):
            bootstrap_calls.append((user_id, dependent_user_id, chat_type))
            return SimpleNamespace(
                dependent_user_id=dependent_user_id,
                chat_type=chat_type,
                guardian_db=object(),
                supervised_engine=engine,
            )

        with (
            patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service", return_value=_StubModerationService(base_policy)),
            patch("tldw_Server_API.app.core.Moderation.supervised_policy.bootstrap_guardian_moderation_runtime", side_effect=_fake_bootstrap_guardian_moderation_runtime, create=True),
            patch("tldw_Server_API.app.core.feature_flags.is_guardian_enabled", return_value=True),
            patch("tldw_Server_API.app.core.feature_flags.is_self_monitoring_enabled", return_value=False),
            patch(
                'tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call',
                return_value={
                    "id": "chatcmpl-guard-input-2",
                    "object": "chat.completion",
                    "created": 123,
                    "model": "gpt-4o-mini",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "safe"}, "finish_reason": "stop"}],
                },
            ),
        ):
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "conversation_id": conversation_id,
                    "messages": [{"role": "user", "content": "please say secret"}],
                    "stream": False,
                }
                response = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))

        assert response.status_code == 400
        assert bootstrap_calls and bootstrap_calls[0][2] == "character"
        assert engine.overlay_chat_types == ["character"]
        assert engine.check_calls == [("input", "character", "please say secret")]
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)


@pytest.mark.unit
def test_continued_ordinary_conversation_input_guardian_overlay_stays_regular_for_default_assistant(
    credentialed_test_client_factory,
):
    db, db_path = _make_test_db()
    try:
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        default_character = db.get_character_card_by_name(DEFAULT_CHARACTER_NAME)
        assert default_character is not None
        conversation_id = db.add_conversation(
            {
                "character_id": default_character["id"],
                "title": "Guardian Continued Ordinary Chat",
                "client_id": db.client_id,
            }
        )
        assert conversation_id

        base_policy = _StubPolicy(
            enabled=True,
            input_action="warn",
            output_action="redact",
            patterns=[re.compile(r"never-match-this", re.IGNORECASE)],
        )
        engine = _CharacterScopedGuardianEngine()
        bootstrap_calls: list[tuple[object, str, str]] = []

        def _fake_bootstrap_guardian_moderation_runtime(*, user_id, dependent_user_id, chat_type):
            bootstrap_calls.append((user_id, dependent_user_id, chat_type))
            return SimpleNamespace(
                dependent_user_id=dependent_user_id,
                chat_type=chat_type,
                guardian_db=object(),
                supervised_engine=engine,
            )

        with (
            patch("tldw_Server_API.app.core.Moderation.moderation_service.get_moderation_service", return_value=_StubModerationService(base_policy)),
            patch("tldw_Server_API.app.core.Moderation.supervised_policy.bootstrap_guardian_moderation_runtime", side_effect=_fake_bootstrap_guardian_moderation_runtime, create=True),
            patch("tldw_Server_API.app.core.feature_flags.is_guardian_enabled", return_value=True),
            patch("tldw_Server_API.app.core.feature_flags.is_self_monitoring_enabled", return_value=False),
            patch(
                'tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call',
                return_value={
                    "id": "chatcmpl-guard-input-ordinary",
                    "object": "chat.completion",
                    "created": 123,
                    "model": "gpt-4o-mini",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "safe"}, "finish_reason": "stop"}],
                },
            ),
        ):
            with credentialed_test_client_factory(app) as client:
                resp = client.get("/api/v1/health")
                client.csrf_token = resp.cookies.get("csrf_token", "")
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "conversation_id": conversation_id,
                    "messages": [{"role": "user", "content": "please say secret"}],
                    "stream": False,
                }
                response = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))

        assert response.status_code == 200
        assert bootstrap_calls and bootstrap_calls[0][2] == "regular"
        assert engine.overlay_chat_types
        assert set(engine.overlay_chat_types) == {"regular"}
        assert engine.check_calls == [("input", "regular", "please say secret")]
    finally:
        try:
            _cleanup_db_artifacts(db, db_path)
        except Exception:
            _ = None
        app.dependency_overrides.pop(get_chacha_db_for_user, None)
