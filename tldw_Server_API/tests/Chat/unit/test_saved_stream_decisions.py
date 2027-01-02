"""Complete and partial Chat streams must save only the reviewed answer."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.Chat import (
    chat_service,
    moderation_pipeline,
    streaming_pipeline,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


def _moderator(action: str, evaluator: str = "evaluate_action_with_match") -> SimpleNamespace:
    """Resolve synthetic decisions without matching any real content."""
    policy = SimpleNamespace(
        enabled=True, output_enabled=True, output_action=action if evaluator == "legacy" else "pass"
    )
    moderator = SimpleNamespace(
        get_effective_policy=Mock(return_value=policy),
        check_text=Mock(return_value=(action != "pass", "safe excerpt")),
        redact_text=Mock(return_value="reviewed"),
        build_sanitized_snippet=Mock(return_value="safe excerpt"),
    )
    if evaluator != "legacy":
        replacement = "reviewed" if action == "redact" else None
        result: tuple[object, ...] = (action, replacement, None, "example")
        if evaluator == "evaluate_action_with_match":
            result += ((0, 1),)
        setattr(moderator, evaluator, Mock(return_value=result))
    return moderator


@pytest.fixture
def stream(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Record the side effects of the real completion and partial save callbacks."""
    capture = AsyncMock()
    dispatch = AsyncMock(return_value=SimpleNamespace(tool_messages=list, event_payload=dict))
    usage = AsyncMock()
    tasks = []
    monkeypatch.setattr(chat_service, "_capture_moderation_review_item_safely_async", capture)
    monkeypatch.setattr(chat_service, "should_run_legacy_tool_autoexec", lambda _: True)
    monkeypatch.setattr(streaming_pipeline._tool_auto_exec, "execute_assistant_tool_calls", dispatch)
    monkeypatch.setattr(chat_service, "_record_stream_usage", usage)
    monkeypatch.setattr(streaming_pipeline._llm_accounting, "submit_accounting", lambda record: tasks.append(record()))
    monkeypatch.setattr(chat_service, "_schedule_background_task", lambda work, **kwargs: tasks.append(work))
    return SimpleNamespace(
        capture=capture,
        dispatch=dispatch,
        usage=usage,
        tasks=tasks,
        chat_db=SimpleNamespace(),
        save_message_fn=AsyncMock(return_value="saved"),
        request=SimpleNamespace(state=SimpleNamespace(user_id=7)),
        cleaned_args={},
        selected_provider="openai",
        model="example",
        client_id="7",
        templated_llm_payload=[],
        llm_start_time=0,
        usage_credential_source=None,
        rg_commit_cb=None,
        stream_usage_recorded=False,
        keep_partial_replies=True,
        native_persistence=None,
        structured_request_context=None,
        self_monitoring_service=None,
        on_stream_full_reply=AsyncMock(),
        on_provider_output=None,
        on_success=None,
        metrics=Mock(),
        stream_metrics_recorded=False,
        provider_manager=None,
        run_first_metric_context=None,
        should_persist=True,
        final_conversation_id="conversation",
        character_card_for_context={},
        assistant_parent_message_id="parent",
        audit_service=AsyncMock(),
        audit_context=object(),
        loop_compat_enabled=False,
        stream_mod_state=dict.fromkeys(
            ("block_logged", "redact_logged", "block_capture_logged", "redact_capture_logged", "warn_capture_logged"),
            False,
        ),
    )


async def _complete(stream: SimpleNamespace, moderator: SimpleNamespace) -> None:
    stream.moderation_getter = lambda: moderator
    usage = object()
    await streaming_pipeline.save_callback(
        stream,
        "answer",
        [{"id": "example"}],
        None,
        generation={"finish_reason": "stop"},
        stream_usage=usage,
    )
    await asyncio.gather(*stream.tasks)
    stream.usage.assert_awaited_once()
    assert stream.usage.await_args.kwargs["stream_usage"] is usage


@pytest.mark.parametrize("evaluator", ["evaluate_action_with_match", "evaluate_action", "legacy"])
@pytest.mark.parametrize("action", ["pass", "block", "warn", "redact"])
async def test_final_decision_controls_save_review_and_dispatch(
    stream: SimpleNamespace, evaluator: str, action: str
) -> None:
    await _complete(stream, _moderator(action, evaluator))
    if action == "block":
        stream.dispatch.assert_not_awaited()
        stream.save_message_fn.assert_not_awaited()
        stream.on_stream_full_reply.assert_not_awaited()
    else:
        expected = "reviewed" if action == "redact" else "answer"
        stream.dispatch.assert_awaited_once()
        stream.save_message_fn.assert_awaited_once()
        payload = stream.save_message_fn.await_args.args[2]
        assert payload["content"] == expected
        assert payload["generation_metadata"]["finish_reason"] == "stop"
        assert payload["generation_metadata"]["model_id"] == "example"
        stream.on_stream_full_reply.assert_awaited_once_with(expected)
    if action == "pass":
        stream.capture.assert_not_awaited()
    else:
        stream.capture.assert_awaited_once()
        review = stream.capture.await_args.kwargs
        assert review["action"] == action
        assert review["excerpt"] == "safe excerpt"
        if evaluator != "legacy":
            assert review["category"] == "example"
    audits = [
        call.kwargs["metadata"]["action"]
        for call in stream.audit_service.log_event.await_args_list
        if call.kwargs["action"] == "moderation.output"
    ]
    assert audits == ([action] if action in ("block", "redact") else [])


@pytest.mark.parametrize("action", ["block", "redact", "warn"])
async def test_partial_save_obeys_final_decision(stream: SimpleNamespace, action: str) -> None:
    stream.moderation_getter = lambda: _moderator(action)
    result = await streaming_pipeline.partial_save_callback(stream, "answer", generation={})
    await asyncio.gather(*stream.tasks)
    if action == "block":
        assert result is None
        stream.save_message_fn.assert_not_awaited()
    else:
        assert result == "saved"
        assert stream.save_message_fn.await_args.args[2]["content"] == ("reviewed" if action == "redact" else "answer")
    stream.capture.assert_awaited_once()


@pytest.mark.parametrize("action", ["redact", "block"])
async def test_self_monitoring_precedes_final_review(stream: SimpleNamespace, action: str) -> None:
    stream.self_monitoring_service = SimpleNamespace(
        check_text=Mock(return_value=SimpleNamespace(action=action, redacted_text="first review"))
    )
    moderator = _moderator("pass")
    await _complete(stream, moderator)
    if action == "block":
        stream.dispatch.assert_not_awaited()
        stream.on_stream_full_reply.assert_not_awaited()
        stream.save_message_fn.assert_not_awaited()
    else:
        assert moderator.evaluate_action_with_match.call_args.args[0] == "first review"
        stream.on_stream_full_reply.assert_awaited_once_with("first review")
        assert stream.save_message_fn.await_args.args[2]["content"] == "first review"


async def test_chunk_audit_and_final_capture_are_independent(
    stream: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(moderation_pipeline._topic_monitoring_service, "get_topic_monitoring_service", lambda: None)
    stream.moderation = _moderator("redact")
    stream.eff_policy = stream.moderation.get_effective_policy()
    stream.req_user_id = 7
    stream.stream_buffer_limit = 0
    stream.stream_holdback = ""
    stream.mandatory_moderation_audit_tasks = []
    await moderation_pipeline._out_transform(stream, "fragment")
    await streaming_pipeline._await_mandatory_moderation_audits(stream)
    await _complete(stream, stream.moderation)
    stream.capture.assert_awaited_once()
    stream.metrics.track_moderation_output.assert_called_once()
    assert [call.kwargs["action"] for call in stream.audit_service.log_event.await_args_list].count(
        "moderation.output"
    ) == 1
    assert stream.save_message_fn.await_args.args[2]["content"] == "reviewed"


async def test_repeated_warning_is_captured_once(stream: SimpleNamespace) -> None:
    stream.moderation_getter = lambda: _moderator("warn")
    for _ in range(2):
        assert await moderation_pipeline._apply_stream_output_policies(stream, "answer") == ("answer", False)
    stream.capture.assert_awaited_once()


@pytest.mark.parametrize("evaluator", ["evaluate_action", "legacy"])
async def test_unavailable_replacement_does_not_save_original(stream: SimpleNamespace, evaluator: str) -> None:
    moderator = _moderator("redact", evaluator)
    if evaluator == "evaluate_action":
        moderator.evaluate_action.return_value = ("redact", None, None)
    moderator.redact_text.side_effect = RuntimeError("unavailable")
    await _complete(stream, moderator)
    stream.dispatch.assert_not_awaited()
    stream.save_message_fn.assert_not_awaited()
    stream.on_stream_full_reply.assert_not_awaited()


@pytest.mark.parametrize("audit_available", [True, False])
async def test_selected_redaction_requires_audit_before_save(stream: SimpleNamespace, audit_available: bool) -> None:
    stream.native_persistence = "selected_durable_text"
    stream.stream_usage_recorded = True
    stream.stream_usage_done = None
    stream.mandatory_moderation_audit_tasks = []
    stream.moderation_getter = lambda: _moderator("redact")
    if not audit_available:
        stream.audit_service.flush.side_effect = OSError("unavailable")
    completion = streaming_pipeline.save_callback(
        stream, "answer", None, None, generation={"generation_status": "complete", "finish_reason": "stop"}
    )
    if audit_available:
        await completion
        stream.on_stream_full_reply.assert_awaited_once_with("reviewed")
        stream.save_message_fn.assert_awaited_once()
        assert stream.save_message_fn.await_args.args[2]["content"] == "reviewed"
    else:
        with pytest.raises(streaming_pipeline.StopStreamWithError) as error:
            await completion
        assert error.value.error_type == "audit_persistence_failure"
        stream.save_message_fn.assert_not_awaited()
        stream.on_stream_full_reply.assert_not_awaited()
    stream.audit_service.flush.assert_awaited_once_with(raise_on_failure=True)
    stream.capture.assert_awaited_once()
