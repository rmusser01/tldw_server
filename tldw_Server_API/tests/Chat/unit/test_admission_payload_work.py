"""Bound message validation and serialization work without changing admission limits."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.Chat import chat_validators
from tldw_Server_API.app.core.Chat import completion_admission as admission
from tldw_Server_API.app.core.Chat.chat_request_schemas import ChatCompletionRequest

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def prepare(monkeypatch):
    """Run both validation phases with deterministic command output and no downstream I/O."""
    router = admission.command_router
    moderation = Mock()
    moderation.get_effective_policy.return_value = SimpleNamespace(enabled=True, input_enabled=True)
    monkeypatch.setattr(admission._moderation_service, "get_moderation_service", lambda: moderation)
    monkeypatch.setattr(admission, "write_mandatory_moderation_audit", AsyncMock())
    monkeypatch.setattr(admission, "_admit_chat_rate_limits", AsyncMock())
    monkeypatch.setattr(admission, "is_moderation_review_capture_enabled", lambda: False)
    dispatch = AsyncMock(return_value=SimpleNamespace(ok=True, content="response", metadata={}))
    monkeypatch.setattr(router, "async_dispatch_command", dispatch)
    monkeypatch.setattr(router, "build_injection_text", lambda name, text: text)
    validate = AsyncMock(wraps=admission.validate_request_payload)
    monkeypatch.setattr(admission, "validate_request_payload", validate)

    def make(text, *, enabled=False, mode="replace", blocked=False, multipart=False):
        monkeypatch.setattr(router, "commands_enabled", lambda: enabled)
        monkeypatch.setattr(router, "get_injection_mode", lambda: mode)
        moderation.evaluate_action.return_value = ("block" if blocked else "pass", None, None, None)
        content = text
        if multipart:
            content = [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}},
            ]
        return SimpleNamespace(
            request_data=ChatCompletionRequest(
                model="openai/gpt-4o-mini", messages=[{"role": "user", "content": content}]
            ),
            metrics=Mock(),
            current_user=SimpleNamespace(id=7),
            client_id="7",
            request=None,
            chat_db=None,
            user_base_dir=None,
            selected_provider="openai",
            selected_model="gpt-4o-mini",
            context=None,
            audit_service=None,
            media_analysis_id=None,
            enforce_image_size=True,
            max_image_bytes=3,
            validate=validate,
            dispatch=dispatch,
            moderation=moderation,
        )

    return make


async def admit(state):
    await admission.validate_chat_completion_request(state, SimpleNamespace())
    await admission.admit_chat_completion_request(
        state, prepare_saved_media_analysis=AsyncMock(), resolve_rate_limit_user_id=lambda: "7"
    )


@pytest.mark.parametrize("multipart", [False, True])
@pytest.mark.parametrize(
    "enabled,text,blocked,mode,checks",
    [
        (False, "/time", False, "system", 1),
        (True, "ordinary", False, "replace", 1),
        (True, "/time", True, "system", 1),
        (True, "/time", False, "replace", 2),
        (True, "/time with args", False, "preface", 2),
        (True, "/time", False, "system", 2),
    ],
)
async def test_check_each_message_version_once(prepare, enabled, text, blocked, mode, checks, multipart):
    state = prepare(text, enabled=enabled, mode=mode, blocked=blocked, multipart=multipart)
    await admit(state)
    assert state.dispatch.await_count == int(enabled and text.startswith("/"))
    if blocked:
        state.moderation.evaluate_action.assert_called_once()
    assert ("response" in json.dumps(json.loads(state.request_json)["messages"])) == (checks == 2)
    assert state.validate.await_count == checks
    assert state.metrics.metrics.validation_duration.record.call_count == checks


async def test_unicode_wire_size_without_encoding_a_second_buffer(prepare, monkeypatch):
    state = prepare("Ω 😀", multipart=True)
    encoded = Mock()

    class WireJSON(str):
        def encode(self, *args, **kwargs):
            encoded()
            return super().encode(*args, **kwargs)

    dump = Mock(side_effect=lambda obj: WireJSON(json.dumps(obj)))
    monkeypatch.setattr(admission, "json", SimpleNamespace(dumps=dump))
    await admit(state)
    wire = json.dumps(state.request_data.model_dump())
    assert state.request_json == wire
    state.metrics.metrics.request_size_bytes.record.assert_called_once_with(len(wire.encode("utf-8")))
    encoded.assert_not_called()
    dump.assert_called_once()


@pytest.mark.parametrize("delta", [0, -1])
async def test_total_limit_redacts_image_but_metric_includes_it(prepare, monkeypatch, delta):
    state = prepare("边界", multipart=True)
    raw = json.dumps(state.request_data.model_dump())
    limit = len(raw.replace("YWJj", "<redacted>")) + delta
    monkeypatch.setattr(chat_validators, "max_request_size_chars", lambda _: limit)
    if delta < 0:
        with pytest.raises(HTTPException) as error:
            await admit(state)
        assert error.value.status_code == 413
        assert error.value.detail == "Request payload too large."
    else:
        await admit(state)
    state.metrics.metrics.request_size_bytes.record.assert_called_once_with(len(raw.encode()))


@pytest.mark.parametrize("failure", ["image", "text", "injection", "count"])
async def test_reject_over_limit_with_correct_phase(prepare, monkeypatch, failure):
    state = prepare("/time", multipart=True, enabled=True, mode="system")
    state.max_image_bytes = 2 if failure == "image" else 3
    monkeypatch.setattr(admission.completion_settings, "MAX_TEXT_LENGTH", {"text": 4, "injection": 5}.get(failure, 8))
    monkeypatch.setattr(admission.completion_settings, "MAX_MESSAGES_PER_REQUEST", 1 if failure == "count" else 2)
    with pytest.raises(HTTPException) as error:
        await admit(state)
    assert error.value.status_code == 413
    phase = "payload" if failure in {"image", "text"} else "payload_post_injection"
    state.metrics.track_validation_failure.assert_called_once_with(phase, error.value.detail)


async def test_identical_replacement_does_not_repeat_message_checks(prepare):
    state = prepare("/time", enabled=True)
    state.dispatch.return_value.content = "/time"
    await admit(state)
    state.dispatch.assert_awaited_once()
    assert state.request_data.messages[0].content == "/time"
    assert state.validate.await_count == 1


async def test_injection_at_all_message_limits_is_accepted(prepare, monkeypatch):
    state = prepare("/time", multipart=True, enabled=True, mode="system")
    monkeypatch.setattr(admission.completion_settings, "MAX_TEXT_LENGTH", 8)
    monkeypatch.setattr(admission.completion_settings, "MAX_MESSAGES_PER_REQUEST", 2)
    monkeypatch.setattr(admission.completion_settings, "MAX_IMAGES_PER_REQUEST", 1)
    await admit(state)
    assert state.request_data.messages[-1].content == "response"
    assert state.validate.await_count == 2
