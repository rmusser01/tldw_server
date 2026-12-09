"""Unit tests for D03 retained thinking & run-bound provider continuation (ADR-138 / TASK-16041)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Chat.chat_service import (
    _format_selected_history_messages,
    _nonstream_generation_metadata,
)
from tldw_Server_API.app.core.Chat.native_fork_projection import (
    project_native_fork_context,
    project_native_fork_messages,
)
from tldw_Server_API.app.core.Chat.persistence_service import assistant_generation_extra
from tldw_Server_API.app.core.Chat.retained_thinking import (
    PROVIDER_CONTINUATION_KEY,
    RETAINED_THINKING_KEY,
    RetainedThinkingError,
    build_thinking_replay_fields,
    is_retained_thinking_replay_eligible,
    sanitize_provider_continuation,
    sanitize_retained_thinking,
    strip_run_bound_continuation,
    validate_provider_continuation,
    validate_retained_thinking,
)
from tldw_Server_API.app.core.Chat.streaming_utils import StreamingResponseHandler


def test_retained_thinking_sanitization_and_replay_eligibility() -> None:
    payload = {
        "blocks": [
            {"type": "thinking", "text": "Step 1: inspect graph", "signature": "sig_abc"},
            {"type": "redacted_thinking", "data": "opaque_cipher_blob"},
        ],
        "provider": "anthropic",
        "model_id": "claude-3-7-sonnet",
        "signature_intact": True,
    }
    validated = validate_retained_thinking(payload)
    assert validated["signature_intact"] is True
    assert len(validated["blocks"]) == 2

    # Same provider & model family -> eligible
    assert is_retained_thinking_replay_eligible(
        validated, target_provider="anthropic", target_model="anthropic/claude-3-7-sonnet:latest"
    )
    replay = build_thinking_replay_fields(
        validated, target_provider="anthropic", target_model="claude-3-7-sonnet"
    )
    assert replay["reasoning_content"] == "Step 1: inspect graph"
    assert len(replay["reasoning_details"]) == 2

    # Different provider -> never replayed
    assert not is_retained_thinking_replay_eligible(
        validated, target_provider="openai", target_model="claude-3-7-sonnet"
    )
    assert build_thinking_replay_fields(validated, target_provider="openai", target_model="gpt-5") == {}

    # Broken signature -> never replayed even on same provider
    broken = dict(validated, signature_intact=False)
    assert not is_retained_thinking_replay_eligible(
        broken, target_provider="anthropic", target_model="claude-3-7-sonnet"
    )

    # Missing signature_intact defaults False, unsigned blocks & missing model_id refused
    omitted = sanitize_retained_thinking(
        {
            "blocks": [{"type": "thinking", "text": "Edited text", "signature": "sig_abc"}],
            "provider": "anthropic",
            "model_id": "claude-3-7-sonnet",
        }
    )
    assert omitted is not None and omitted["signature_intact"] is False
    assert not is_retained_thinking_replay_eligible(
        omitted, target_provider="anthropic", target_model="claude-3-7-sonnet"
    )
    unsigned = {
        "blocks": [{"type": "thinking", "text": "No sig"}],
        "provider": "anthropic",
        "model_id": "claude-3-7-sonnet",
        "signature_intact": True,
    }
    assert not is_retained_thinking_replay_eligible(
        unsigned, target_provider="anthropic", target_model="claude-3-7-sonnet"
    )
    no_model = {
        "blocks": [{"type": "thinking", "text": "No model", "signature": "sig_1"}],
        "provider": "anthropic",
        "signature_intact": True,
    }
    assert not is_retained_thinking_replay_eligible(
        no_model, target_provider="anthropic", target_model="claude-3-7-sonnet"
    )


def test_provider_continuation_validation_and_stripping() -> None:
    cont = validate_provider_continuation(
        {"provider": "openai", "model_id": "gpt-5", "response_id": "resp_12345", "run_scoped": True}
    )
    assert cont["response_id"] == "resp_12345"
    assert cont["run_scoped"] is True

    with pytest.raises(RetainedThinkingError):
        validate_provider_continuation({"provider": "openai", "run_scoped": True})

    cleaned, stripped = strip_run_bound_continuation(
        {
            RETAINED_THINKING_KEY: {"blocks": [{"type": "reasoning", "text": "ok"}], "signature_intact": True},
            PROVIDER_CONTINUATION_KEY: cont,
        }
    )
    assert stripped is True
    assert PROVIDER_CONTINUATION_KEY not in cleaned
    assert RETAINED_THINKING_KEY in cleaned


def test_assistant_generation_extra_and_nonstream_extraction() -> None:
    choice = SimpleNamespace(
        choice={
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "Final answer",
                "thinking": "Checked invariants first.",
                "thinking_signature": "sig_1",
            },
        }
    )
    meta = _nonstream_generation_metadata(
        llm_response={"id": "resp_999", "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}},
        choice=choice,
        model="claude-3-7-sonnet",
        provider="anthropic",
    )
    assert RETAINED_THINKING_KEY in meta
    assert meta[RETAINED_THINKING_KEY]["blocks"][0]["signature"] == "sig_1"
    assert meta[PROVIDER_CONTINUATION_KEY]["response_id"] == "resp_999"

    extra = assistant_generation_extra({"role": "assistant", "generation_metadata": meta})
    assert extra[RETAINED_THINKING_KEY]["provider"] == "anthropic"
    assert extra[PROVIDER_CONTINUATION_KEY]["response_id"] == "resp_999"
    # User messages never receive generation/thinking metadata
    assert assistant_generation_extra({"role": "user", "generation_metadata": meta}) == {}


def test_streaming_handler_accumulates_thinking_and_continuation() -> None:
    handler = StreamingResponseHandler("conv-1", "o3-mini")
    handler._accumulate_thinking_delta({"reasoning_content": "First step. "})
    handler._accumulate_thinking_delta({"reasoning_content": "Second step."})
    handler._record_provider_continuation({"id": "resp_stream_7"})
    snap = handler.generation_snapshot()
    assert snap[RETAINED_THINKING_KEY]["blocks"] == [
        {"type": "reasoning", "text": "First step. Second step."}
    ]
    assert snap[PROVIDER_CONTINUATION_KEY]["response_id"] == "resp_stream_7"


def test_format_selected_history_replays_only_eligible_thinking() -> None:
    snapshot = SimpleNamespace(nodes=[{"id": "m1", "role": "assistant"}])
    content = [
        {
            "id": "m1",
            "message": "Done.",
            "images": [],
            "_message_version": 2,
            "extra_metadata": {
                "sender_role": "assistant",
                RETAINED_THINKING_KEY: {
                    "blocks": [{"type": "thinking", "text": "Deep plan", "signature": "sig_ok"}],
                    "provider": "anthropic",
                    "model_id": "claude-3-7-sonnet",
                    "signature_intact": True,
                },
                PROVIDER_CONTINUATION_KEY: {
                    "provider": "anthropic",
                    "response_id": "resp_run_1",
                    "run_scoped": True,
                },
            },
        }
    ]
    same = _format_selected_history_messages(
        snapshot,
        content,
        {"name": "Assistant"},
        target_provider="anthropic",
        target_model="claude-3-7-sonnet",
    )
    assert same[0]["reasoning_content"] == "Deep plan"
    assert same[0]["reasoning_details"][0]["signature"] == "sig_ok"
    assert PROVIDER_CONTINUATION_KEY not in same[0]

    cross = _format_selected_history_messages(
        snapshot,
        content,
        {"name": "Assistant"},
        target_provider="openai",
        target_model="gpt-5",
    )
    assert "reasoning_content" not in cross[0]
    assert "reasoning_details" not in cross[0]


def test_native_fork_projection_keeps_thinking_and_strips_continuation() -> None:
    state = {
        "conversation": {"scope_type": "global", "workspace_id": None},
        "settings": None,
        "settings_present": False,
        "behavior_snapshot": {"status": "missing"},
    }
    rows = [
        {
            "id": "m1",
            "revision": "rev-1",
            "settled": True,
            "role": "assistant",
            "message": "Answer",
            "images": [],
            "tool_calls": [],
            "extra_metadata": {
                "sender_role": "assistant",
                "generation_status": "complete",
                "provider": "anthropic",
                "model_id": "claude-3-7-sonnet",
                RETAINED_THINKING_KEY: {
                    "blocks": [{"type": "thinking", "text": "Internal plan", "signature": "sig_7"}],
                    "provider": "anthropic",
                    "model_id": "claude-3-7-sonnet",
                    "signature_intact": True,
                },
                PROVIDER_CONTINUATION_KEY: {
                    "provider": "anthropic",
                    "response_id": "resp_parent_only",
                    "run_scoped": True,
                },
            },
        }
    ]
    ctx = project_native_fork_context(state, rows, ())
    projected = project_native_fork_messages(rows, context=ctx)
    extra = projected[0]["extra_metadata"]
    assert RETAINED_THINKING_KEY in extra
    assert extra[RETAINED_THINKING_KEY]["blocks"][0]["text"] == "Internal plan"
    assert PROVIDER_CONTINUATION_KEY not in extra


@pytest.mark.asyncio
async def test_streaming_multi_chunk_thinking_with_trailing_signature_only_chunk_is_replay_eligible() -> None:
    """Anthropic/Claude streams send thinking deltas followed by a signature-only delta."""
    import json

    handler = StreamingResponseHandler("conv-sig-1", "claude-3-7-sonnet")

    async def _sse_chunks():
        frames = [
            {"choices": [{"index": 0, "delta": {"thinking": "Step 1: inspect graph. "}}]},
            {"choices": [{"index": 0, "delta": {"thinking": "Step 2: verify signature."}}]},
            {"choices": [{"index": 0, "delta": {"thinking": "", "signature": "sig_trail_abc123"}}]},
            {"choices": [{"index": 0, "delta": {"content": "Final answer."}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        for frame in frames:
            yield f"data: {json.dumps(frame)}\n\n"
        yield "data: [DONE]\n\n"

    async for _ in handler.safe_stream_generator(_sse_chunks()):
        pass

    snap = handler.generation_snapshot()
    assert RETAINED_THINKING_KEY in snap
    retained = snap[RETAINED_THINKING_KEY]
    assert len(retained["blocks"]) == 1
    assert retained["blocks"][0] == {
        "type": "thinking",
        "text": "Step 1: inspect graph. Step 2: verify signature.",
        "signature": "sig_trail_abc123",
    }
    assert retained["signature_intact"] is True
    assert isinstance(retained.get("integrity_digest"), str)
    assert len(retained["integrity_digest"]) == 64

    with_provider = {**retained, "provider": "anthropic"}
    assert is_retained_thinking_replay_eligible(
        with_provider,
        target_provider="anthropic",
        target_model="claude-3-7-sonnet",
    ) is True
    assert is_retained_thinking_replay_eligible(
        with_provider,
        target_provider="openai",
        target_model="gpt-5",
    ) is False
