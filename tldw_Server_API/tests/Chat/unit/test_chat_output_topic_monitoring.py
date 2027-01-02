"""Visible Chat output is monitored even when output moderation is disabled."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from tldw_Server_API.app.core.Chat import chat_service, moderation_pipeline
from tldw_Server_API.app.core.Chat.response_processor import collect_non_stream_choices
from tldw_Server_API.app.core.Monitoring import topic_monitoring_service
from tldw_Server_API.app.core.Usage import usage_tracker

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def monitor(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Record the scheduling boundary without starting background alert delivery."""
    service = Mock(spec=topic_monitoring_service.TopicMonitoringService)
    monkeypatch.setattr(topic_monitoring_service, "get_topic_monitoring_service", lambda: service)
    return service


def _reply(*texts: str) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"} for text in texts]}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_topic_checks_on_both_reply_paths_without_output_moderation(
    monkeypatch: pytest.MonkeyPatch, monitor: Mock, stream: bool, enabled: bool
) -> None:
    monkeypatch.setattr(usage_tracker, "log_llm_usage", AsyncMock())
    monkeypatch.setattr(chat_service, "INJECT_ASSISTANT_NAME", False)
    policy = SimpleNamespace(enabled=enabled, output_enabled=False)
    moderation = SimpleNamespace(get_effective_policy=lambda *args, **kwargs: policy)
    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/v1/chat/completions"),
        headers={},
        state=SimpleNamespace(user_id=42, team_ids=["team"], org_ids=["org"], api_key_id=None),
    )
    args: dict[str, Any] = {
        "current_loop": asyncio.get_running_loop(),
        "cleaned_args": {"messages_payload": [], "api_endpoint": "openai", "streaming": stream},
        "selected_provider": "openai",
        "provider": "openai",
        "model": "gpt",
        "request_json": "{}",
        "request": request,
        "metrics": MagicMock(),
        "provider_manager": None,
        "templated_llm_payload": [],
        "should_persist": False,
        "final_conversation_id": "conversation",
        "character_card_for_context": None,
        "chat_db": None,
        "save_message_fn": AsyncMock(),
        "audit_service": None,
        "audit_context": None,
        "client_id": "fallback",
        "queue_execution_enabled": False,
        "enable_provider_fallback": False,
        "refresh_provider_params": lambda *_args, **_kwargs: ({}, None),
        "moderation_getter": lambda: moderation,
    }
    if stream:
        chunks = [
            'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"world"}}]}\n\n',
            "data: [DONE]\n\n",
        ]
        response = await chat_service.execute_streaming_call(**args, llm_call_func=lambda: iter(chunks))
        async for _ in response.body_iterator:
            pass
    else:
        await chat_service.execute_non_stream_call(**args, llm_call_func=lambda: _reply("Hello", "world"))

    calls = [call.kwargs for call in monitor.schedule_evaluate_and_alert.call_args_list]
    assert len(calls) == 2
    source_id = calls[0]["source_id"] if stream else "conversation"
    assert source_id
    for seq, call in enumerate(calls, 1):
        assert call == {
            "text": ("Hello", "world")[seq - 1],
            "user_id": "42",
            "source": "chat.output",
            "scope_type": "user",
            "scope_id": "42",
            "team_ids": ["team"],
            "org_ids": ["org"],
            "source_id": source_id,
            **({"chunk_id": f"{source_id}:{seq}", "chunk_seq": seq} if stream else {}),
        }


async def test_topic_check_uses_self_monitored_text_before_moderation_redaction(monitor: Mock) -> None:
    moderation = Mock()
    moderation.get_effective_policy.return_value = SimpleNamespace(
        enabled=True, output_enabled=True, output_action="redact"
    )
    moderation.evaluate_action_with_match.return_value = ("redact", None, None, None, None)
    moderation.redact_text.return_value = "final"
    self_monitor = Mock()
    self_monitor.check_text.return_value = SimpleNamespace(action="redact", redacted_text="self monitored")
    runtime = moderation_pipeline.OutputModerationRuntime(
        request=None,
        client_id="client",
        conversation_id="conversation",
        metrics=Mock(),
        moderation_getter=lambda: moderation,
        self_monitoring_service=self_monitor,
        topic_monitoring_getter=lambda: monitor,
    )
    result = await moderation_pipeline.apply_output_safety_to_choices(
        choices=collect_non_stream_choices(_reply("original")),
        fallback_content=None,
        fallback_content_text="",
        runtime=runtime,
    )
    assert result.content_to_save == "final"
    assert [call.kwargs["text"] for call in monitor.schedule_evaluate_and_alert.call_args_list] == ["self monitored"]


def _unmoderated_runtime(
    service: topic_monitoring_service.TopicMonitoringService | Mock,
) -> moderation_pipeline.OutputModerationRuntime:
    return moderation_pipeline.OutputModerationRuntime(
        request=None,
        client_id="client",
        conversation_id=None,
        metrics=Mock(),
        moderation_getter=lambda: SimpleNamespace(get_effective_policy=lambda *a, **kw: SimpleNamespace(enabled=False)),
        topic_monitoring_getter=lambda: service,
    )


@pytest.mark.parametrize("has_choices", [False, True])
async def test_skip_empty_output_and_monitor_plain_fallback(monitor: Mock, has_choices: bool) -> None:
    runtime = _unmoderated_runtime(monitor)
    await moderation_pipeline.apply_output_safety_to_choices(
        choices=collect_non_stream_choices(_reply("", "second", "")) if has_choices else [],
        fallback_content="plain",
        fallback_content_text="plain",
        runtime=runtime,
    )
    monitor.schedule_evaluate_and_alert.assert_called_once_with(
        user_id="client",
        text="second" if has_choices else "plain",
        source="chat.output",
        scope_type="user",
        scope_id="client",
        team_ids=None,
        org_ids=None,
        source_id=None,
    )


async def test_disabled_topic_service_does_not_evaluate_reply(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    watchlists_file = tmp_path / "watchlists.json"
    watchlists_file.write_text(
        '{"watchlists":[{"name":"w","enabled":true,"scope_type":"global","rules":[{"pattern":"Hello"}]}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(topic_monitoring_service, "load_and_log_configs", lambda: {"monitoring": {"enabled": False}})
    monkeypatch.setenv("MONITORING_ALERTS_DB", str(tmp_path / "alerts.db"))
    monkeypatch.setenv("MONITORING_WATCHLISTS_FILE", str(watchlists_file))
    service = topic_monitoring_service.TopicMonitoringService()
    assert any(wl.enabled for wl in service._watchlists.values())
    watchlists = Mock()
    monkeypatch.setattr(service, "_applicable_watchlists", watchlists)
    runtime = _unmoderated_runtime(service)
    result = await moderation_pipeline.apply_output_safety_to_choices(
        choices=collect_non_stream_choices(_reply("Hello")),
        fallback_content=None,
        fallback_content_text="",
        runtime=runtime,
    )
    assert result.content_to_save == "Hello"
    watchlists.assert_not_called()


async def test_saving_provider_reasoning_does_not_schedule_a_visible_reply(monitor: Mock) -> None:
    runtime = _unmoderated_runtime(monitor)
    runtime.require_policy_check = True
    assert await moderation_pipeline.approve_saved_moonshot_reasoning("internal", runtime) == "internal"
    monitor.schedule_evaluate_and_alert.assert_not_called()
