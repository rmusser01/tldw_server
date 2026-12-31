"""Forensic audit Workstream A (TASK-18266) regression tests for LLM reasoning,
structured outputs, and adapter fidelity."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest

from tldw_Server_API.app.core.Chat.chat_request_schemas import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionRequest,
)
from tldw_Server_API.app.core.Chat.chat_service import (
    _tool_continuation_assistant_message,
    build_call_params_from_request,
)
from tldw_Server_API.app.core.Chat.prompt_cost_envelope import PromptCostEnvelope, PromptSegment
from tldw_Server_API.app.core.Chat.prompt_cost_guardrails import (
    PromptCostGuardrailConfig,
    evaluate_prompt_cost_guardrails,
)
from tldw_Server_API.app.core.Chat.response_processor import NonStreamChoice
from tldw_Server_API.app.core.Chat.retained_thinking import (
    RETAINED_THINKING_KEY,
    compute_thinking_blocks_digest,
)
from tldw_Server_API.app.core.exceptions import ChatBadRequestError
from tldw_Server_API.app.core.LLM_Calls import capability_registry as cr
from tldw_Server_API.app.core.LLM_Calls.commercial_model_defaults import (
    apply_commercial_output_default,
)
from tldw_Server_API.app.core.LLM_Calls.providers.anthropic_adapter import AnthropicAdapter
from tldw_Server_API.app.core.LLM_Calls.providers.deepseek_adapter import DeepSeekAdapter
from tldw_Server_API.app.core.LLM_Calls.providers.google_adapter import GoogleAdapter
from tldw_Server_API.app.core.LLM_Calls.providers.mistral_adapter import MistralAdapter
from tldw_Server_API.app.core.LLM_Calls.providers.moonshot_adapter import MoonshotAdapter
from tldw_Server_API.app.core.LLM_Calls.providers.openai_adapter import OpenAIAdapter
from tldw_Server_API.app.core.LLM_Calls.providers.qwen_adapter import QwenAdapter
from tldw_Server_API.app.core.LLM_Calls.structured_generation import (
    negotiate_structured_response_mode,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# P0-1: Top-level reasoning & sampling params + OpenAI reasoning_effort
# ---------------------------------------------------------------------------


def test_chat_completion_request_preserves_top_level_reasoning_and_sampling_params():
    assistant_msg = ChatCompletionAssistantMessageParam.model_validate(
        {
            "role": "assistant",
            "content": "Answer",
            "reasoning_content": "Step by step",
            "reasoning_details": [{"type": "thinking", "text": "Step by step", "signature": "sig-1"}],
        }
    )
    assert assistant_msg.reasoning_details == [
        {"type": "thinking", "text": "Step by step", "signature": "sig-1"}
    ]

    req = ChatCompletionRequest(
        model="qwen3.7-plus",
        api_provider="qwen",
        messages=[{"role": "user", "content": "Hello"}],
        reasoning_effort="high",
        thinking={"type": "enabled", "budget_tokens": 2048},
        reasoning={"effort": "high"},
        enable_thinking=True,
        chat_template_kwargs={"enable_thinking": True},
        top_k=40,
        min_p=0.05,
        repetition_penalty=1.1,
    )
    params = build_call_params_from_request(
        req,
        "qwen",
        "unit-key",
        [{"role": "user", "content": "Hello"}],
        None,
        app_config={},
    )
    assert params["reasoning_effort"] == "high"
    assert params["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert params["reasoning"] == {"effort": "high"}
    assert params["enable_thinking"] is True
    assert params["chat_template_kwargs"] == {"enable_thinking": True}
    assert params["top_k"] == 40
    assert params["min_p"] == 0.05
    assert params["repetition_penalty"] == 1.1


def test_capability_registry_allows_reasoning_and_sampling_extensions():
    assert cr.validate_payload("openai", {"model": "o3", "messages": [], "reasoning_effort": "high"})[
        "reasoning_effort"
    ] == "high"
    assert cr.validate_payload(
        "anthropic",
        {"model": "claude-sonnet-4-6", "messages": [], "thinking": {"type": "enabled", "budget_tokens": 2048}},
    )["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert cr.validate_payload(
        "deepseek",
        {"model": "deepseek-flash", "messages": [], "thinking": {"type": "enabled"}, "reasoning_effort": "medium"},
    )["thinking"] == {"type": "enabled"}
    assert cr.validate_payload(
        "openrouter",
        {"model": "openai/o3", "messages": [], "reasoning": {"effort": "high"}, "repetition_penalty": 1.05},
    )["reasoning"] == {"effort": "high"}
    qwen_validated = cr.validate_payload(
        "qwen",
        {
            "model": "qwen3.7-plus",
            "messages": [],
            "enable_thinking": True,
            "chat_template_kwargs": {"enable_thinking": True},
            "top_k": 20,
            "min_p": 0.1,
            "repetition_penalty": 1.1,
        },
    )
    assert qwen_validated["enable_thinking"] is True
    assert qwen_validated["chat_template_kwargs"] == {"enable_thinking": True}
    assert qwen_validated["top_k"] == 20
    assert qwen_validated["min_p"] == 0.1
    assert qwen_validated["repetition_penalty"] == 1.1

    # Existing restriction preserved: OpenAI still rejects top_k
    with pytest.raises(ChatBadRequestError):
        cr.validate_payload("openai", {"model": "gpt-4o", "messages": [], "top_k": 5})


def test_prompt_cost_guardrails_detects_reasoning_effort_in_extra_body():
    envelope = PromptCostEnvelope(
        fingerprint_version="v1",
        aggregate_fingerprint="fp-agg",
        total_estimated_tokens=10,
        message_count=1,
        segment_token_totals={"user": 10},
        segments=(PromptSegment(name="user", kind="user_turn", estimated_tokens=10, text_length=40, fingerprint="fp-1"),),
    )
    cfg = PromptCostGuardrailConfig(enabled=True, default_action="warn", warn_reasoning_efforts=("high", "xhigh"))

    dec_extra_effort = evaluate_prompt_cost_guardrails(
        envelope,
        request_options={"extra_body": {"reasoning_effort": "high"}},
        config=cfg,
    )
    assert dec_extra_effort.action == "warn"
    assert any(w.code == "reasoning_effort_risk" for w in dec_extra_effort.warnings)

    dec_extra_nested = evaluate_prompt_cost_guardrails(
        envelope,
        request_options={"extra_body": {"reasoning": {"effort": "xhigh"}}},
        config=cfg,
    )
    assert dec_extra_nested.action == "warn"
    assert any(w.code == "reasoning_effort_risk" for w in dec_extra_nested.warnings)


def test_openai_adapter_preserves_caller_reasoning_effort(monkeypatch):
    adapter = OpenAIAdapter()
    monkeypatch.setattr(adapter, "_validate_model_inventory", lambda *_args: None)

    base = {"base_url": "https://api.openai.com/v1", "model": "gpt-6-luna", "messages": []}
    default_payload = adapter._finalize_openai_payload(
        adapter._build_openai_payload(adapter._bind_request_credentials(base)),
        base,
    )
    assert default_payload["reasoning_effort"] == "none"

    top_level_req = {**base, "reasoning_effort": "high"}
    top_level_payload = adapter._finalize_openai_payload(
        adapter._build_openai_payload(adapter._bind_request_credentials(top_level_req)),
        top_level_req,
    )
    assert top_level_payload["reasoning_effort"] == "high"

    extra_req = {**base, "extra_body": {"reasoning_effort": "medium"}}
    extra_payload = adapter._finalize_openai_payload(
        adapter._build_openai_payload(adapter._bind_request_credentials(extra_req)),
        extra_req,
    )
    assert extra_payload["reasoning_effort"] == "medium"

    o3_req = {"base_url": "https://api.openai.com/v1", "model": "o3", "messages": [], "reasoning_effort": "high"}
    o3_payload = adapter._finalize_openai_payload(
        adapter._build_openai_payload(adapter._bind_request_credentials(o3_req)),
        o3_req,
    )
    assert o3_payload["reasoning_effort"] == "high"


# ---------------------------------------------------------------------------
# P0-2: Structured output json_schema negotiation without mocking capabilities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openai", "gpt-4o"),
        ("openai", "gpt-4o-mini"),
        ("openai", "gpt-6-luna"),
        ("openai", "o3"),
        ("openai", "o4-mini"),
        ("openai", "gpt-5"),
        ("openai", "gpt-5.1"),
        ("openai", "gpt-5.2"),
        ("vllm", "Qwen/Qwen2.5-7B-Instruct"),
        ("llama.cpp", "local-gguf"),
        ("custom-openai-api", "custom-model"),
        ("qwen", "qwen3.7-plus"),
        ("groq", "openai/gpt-oss-120b"),
        ("google", "gemini-3.5-flash-lite"),
        ("google", "gemini-2.5-pro"),
        ("google", "gemini-2.5-flash"),
        ("openrouter", "google/gemini-3.1-flash-lite"),
        ("mistral", "mistral-small-2603"),
        ("mistral", "mistral-large-latest"),
    ],
)
def test_structured_response_mode_preserves_json_schema_without_mocks(provider: str, model: str):
    requested = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer_schema",
            "schema": {"type": "object", "properties": {"answer": {"type": "string"}}},
        },
    }
    decision = negotiate_structured_response_mode(
        provider=provider,
        model=model,
        requested=requested,
    )
    assert decision.mode_used == "json_schema"
    assert decision.fallback_used is False
    assert decision.response_format is not None
    assert decision.response_format["type"] == "json_schema"


def test_google_adapter_maps_json_schema_to_response_json_schema():
    adapter = GoogleAdapter()
    schema = {
        "type": "object",
        "additionalProperties": False,
        "$defs": {
            "location": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            }
        },
        "properties": {"destination": {"$ref": "#/$defs/location"}},
        "required": ["destination"],
    }
    payload = adapter._build_payload(
        {
            "messages": [{"role": "user", "content": "Where?"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "loc", "schema": schema},
            },
        }
    )
    gc = payload["generationConfig"]
    assert gc["responseMimeType"] == "application/json"
    assert gc["responseJsonSchema"] == schema
    assert "responseSchema" not in gc


# ---------------------------------------------------------------------------
# P0-3: GoogleAdapter deep-merge generationConfig + thought separation
# ---------------------------------------------------------------------------


def test_google_adapter_deep_merges_extra_body_generation_config(monkeypatch):
    adapter = GoogleAdapter()
    monkeypatch.setattr(adapter, "_validate_model_inventory", lambda *_args: None)
    captured: dict = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}

    class _Client:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            captured["json"] = json
            return _Resp()

    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.providers.google_adapter.http_client_factory",
        lambda **_kw: _Client(),
    )

    adapter.chat(
        {
            "model": "gemini-2.5-pro",
            "api_key": "test-key",
            "messages": [{"role": "user", "content": "Think carefully"}],
            "temperature": 0.4,
            "max_tokens": 2048,
            "extra_body": {
                "generationConfig": {
                    "thinkingConfig": {"thinkingBudget": 1024, "includeThoughts": True},
                    "temperature": 0.9,
                }
            },
        }
    )
    gc = captured["json"]["generationConfig"]
    assert gc["thinkingConfig"] == {"thinkingBudget": 1024, "includeThoughts": True}
    # Explicit top-level request parameter wins over extra_body for the same leaf key
    assert gc["temperature"] == 0.4
    assert gc["maxOutputTokens"] == 2048


def test_google_adapter_separates_thought_parts_non_streaming_and_streaming():
    raw = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "internal thought", "thought": True},
                        {"text": "visible answer"},
                        {
                            "functionCall": {"name": "search", "args": {"q": "test"}},
                            "thoughtSignature": "sig-abc",
                        },
                    ]
                },
                "finishReason": "STOP",
            }
        ]
    }
    normalized = GoogleAdapter._normalize_to_openai_shape(raw)
    msg = normalized["choices"][0]["message"]
    assert msg["content"] == "visible answer"
    assert msg["reasoning_content"] == "internal thought"
    assert msg["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "sig-abc"}}

    stream_events = list(GoogleAdapter._stream_event_deltas(raw, {"tool_index": 0}))
    parsed = [json.loads(line[len("data: ") :]) for line in stream_events if line.startswith("data: ")]
    reasoning_deltas = [p["choices"][0]["delta"]["reasoning_content"] for p in parsed if "reasoning_content" in p["choices"][0]["delta"]]
    content_deltas = [p["choices"][0]["delta"]["content"] for p in parsed if "content" in p["choices"][0]["delta"]]
    assert reasoning_deltas == ["internal thought"]
    assert content_deltas == ["visible answer"]


# ---------------------------------------------------------------------------
# P0-4: AnthropicAdapter thinking/redacted_thinking/streaming/replay & max_tokens
# ---------------------------------------------------------------------------


def test_anthropic_adapter_extracts_thinking_and_redacted_thinking_non_streaming():
    raw = {
        "id": "msg_123",
        "type": "message",
        "model": "claude-sonnet-4-6",
        "stop_reason": "end_turn",
        "content": [
            {"type": "thinking", "thinking": "Let me reason.", "signature": "sig_xyz"},
            {"type": "redacted_thinking", "data": "opaque_blob_1"},
            {"type": "text", "text": "Final answer."},
        ],
        "usage": {"input_tokens": 10, "output_tokens": 20},
    }
    shaped = AnthropicAdapter._normalize_to_openai_shape(raw)
    msg = shaped["choices"][0]["message"]
    assert msg["content"] == "Final answer."
    assert msg["reasoning_content"] == "Let me reason."
    assert msg["reasoning_details"] == [
        {"type": "thinking", "text": "Let me reason.", "signature": "sig_xyz"},
        {"type": "redacted_thinking", "data": "opaque_blob_1"},
    ]


def test_anthropic_adapter_streams_thinking_and_signature_deltas(monkeypatch):
    sse_lines = [
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Step 1. "}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_1"}}',
        'data: {"type":"content_block_stop","index":0}',
        'data: {"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"enc_blob"}}',
        'data: {"type":"content_block_stop","index":1}',
        'data: {"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}',
        'data: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"Hello"}}',
        'data: {"type":"content_block_stop","index":2}',
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}',
    ]

    class _Resp:
        def raise_for_status(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_lines(self):
            return iter(sse_lines)

    class _Client:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def stream(self, *args, **kwargs):
            return _Resp()

    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.providers.anthropic_adapter.http_client_factory",
        lambda **_kw: _Client(),
    )
    adapter = AnthropicAdapter()
    monkeypatch.setattr(adapter, "_validate_model_inventory", lambda *_args: None)
    frames = list(
        adapter.stream(
            {
                "model": "claude-sonnet-4-6",
                "api_key": "test-key",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
    )
    payloads = [
        json.loads(f[len("data: ") :])
        for f in frames
        if f.startswith("data: ") and "[DONE]" not in f
    ]
    deltas = [p["choices"][0]["delta"] for p in payloads if p.get("choices")]
    assert any(d.get("reasoning_content") == "Step 1. " for d in deltas)
    assert any(
        isinstance(d.get("reasoning_details"), list)
        and d["reasoning_details"][0].get("signature") == "sig_1"
        for d in deltas
    )
    assert any(
        isinstance(d.get("reasoning_details"), list)
        and d["reasoning_details"][0].get("type") == "redacted_thinking"
        and d["reasoning_details"][0].get("data") == "enc_blob"
        for d in deltas
    )
    assert any(d.get("content") == "Hello" for d in deltas)


def test_anthropic_adapter_replays_thinking_strips_sampling_and_raises_max_tokens():
    adapter = AnthropicAdapter()
    # Default max_tokens should be 8192 (not 1024)
    default_payload = adapter._build_payload(
        {"model": "claude-3-5-sonnet", "messages": [{"role": "user", "content": "Hi"}]}
    )
    assert default_payload["max_tokens"] == 8192

    # extra_body["max_tokens"] wins when request["max_tokens"] is omitted
    extra_max_payload = adapter._build_payload(
        {
            "model": "claude-3-5-sonnet",
            "messages": [{"role": "user", "content": "Hi"}],
            "extra_body": {"max_tokens": 16000},
        }
    )
    assert extra_max_payload["max_tokens"] == 16000

    # Thinking enabled strips temperature/top_p/top_k and replays thinking/redacted_thinking blocks
    thinking_payload = adapter._build_payload(
        {
            "model": "claude-sonnet-4-6",
            "messages": [
                {"role": "user", "content": "Q1"},
                {
                    "role": "assistant",
                    "content": "A1",
                    "reasoning_details": [
                        {"type": "thinking", "text": "Thought 1", "signature": "sig_1"},
                        {"type": "redacted_thinking", "data": "blob_1"},
                    ],
                },
                {"role": "user", "content": "Q2"},
            ],
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
        }
    )
    assert thinking_payload["thinking"] == {"type": "enabled", "budget_tokens": 4096}
    assert "temperature" not in thinking_payload
    assert "top_p" not in thinking_payload
    assert "top_k" not in thinking_payload
    assistant_blocks = thinking_payload["messages"][1]["content"]
    assert assistant_blocks[0] == {"type": "thinking", "thinking": "Thought 1", "signature": "sig_1"}
    assert assistant_blocks[1] == {"type": "redacted_thinking", "data": "blob_1"}
    assert assistant_blocks[2] == {"type": "text", "text": "A1"}

    # Empty assistant text alongside thinking+tool_calls must not emit an empty text block,
    # and unsigned thinking blocks in reasoning_details must be skipped.
    tool_thinking_payload = adapter._build_payload(
        {
            "model": "claude-sonnet-4-6",
            "messages": [
                {"role": "user", "content": "Run tool"},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_details": [
                        {"type": "thinking", "text": "Unsigned thought"},
                        {"type": "thinking", "text": "Signed thought", "signature": "sig_2"},
                    ],
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{}"}}
                    ],
                },
            ],
            "thinking": {"type": "enabled", "budget_tokens": 2048},
        }
    )
    tool_blocks = tool_thinking_payload["messages"][1]["content"]
    assert [b["type"] for b in tool_blocks] == ["thinking", "tool_use"]
    assert tool_blocks[0] == {"type": "thinking", "thinking": "Signed thought", "signature": "sig_2"}


def test_reasoning_details_bounds_rejects_large_keys_and_excessive_key_counts():
    from pydantic import ValidationError
    from tldw_Server_API.app.core.Chat.chat_request_schemas import ChatCompletionAssistantMessageParam

    with pytest.raises(ValidationError):
        ChatCompletionAssistantMessageParam(role="assistant", reasoning_details=[{"k" * 40_000: 1}])
    with pytest.raises(ValidationError):
        ChatCompletionAssistantMessageParam(
            role="assistant",
            reasoning_details=[{f"k{i}": 1 for i in range(40)}],
        )


# ---------------------------------------------------------------------------
# P0-6: OpenAI reasoning models & commercial_model_defaults 4096 cap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["o1", "o1-preview", "o3", "o3-mini", "o4-mini", "gpt-5", "gpt-5-mini"])
def test_openai_reasoning_models_map_completion_tokens_and_strip_sampling(monkeypatch, model: str):
    adapter = OpenAIAdapter()
    monkeypatch.setattr(adapter, "_validate_model_inventory", lambda *_args: None)
    req = {
        "model": model,
        "base_url": "https://api.openai.com/v1",
        "messages": [{"role": "user", "content": "Solve"}],
        "max_tokens": 4096,
        "temperature": 0.7,
        "top_p": 0.9,
    }
    payload = adapter._finalize_openai_payload(adapter._build_openai_payload(req), req)
    assert payload["max_completion_tokens"] == 4096
    assert "max_tokens" not in payload
    assert "temperature" not in payload
    assert "top_p" not in payload


def test_openai_gpt5_allows_temperature_when_reasoning_effort_none():
    adapter = OpenAIAdapter()
    req = {
        "model": "gpt-5",
        "base_url": "https://api.openai.com/v1",
        "messages": [{"role": "user", "content": "Fast"}],
        "max_tokens": 1024,
        "temperature": 0.3,
        "top_p": 0.8,
        "reasoning_effort": "none",
    }
    payload = adapter._finalize_openai_payload(adapter._build_openai_payload(req), req)
    assert payload["max_completion_tokens"] == 1024
    assert payload["reasoning_effort"] == "none"
    assert payload["temperature"] == 0.3
    assert "top_p" not in payload


@pytest.mark.parametrize(
    ("provider", "section", "model"),
    [
        ("openai", "openai_api", "o3"),
        ("openai", "openai_api", "o4-mini"),
        ("openai", "openai_api", "gpt-5"),
        ("anthropic", "anthropic_api", "claude-opus-4-6"),
        ("deepseek", "deepseek_api", "deepseek-reasoner"),
        ("google", "google_api", "gemini-2.5-pro"),
    ],
)
def test_commercial_model_defaults_does_not_cap_known_reasoning_models_at_4096(
    provider: str, section: str, model: str
):
    req = {
        "model": model,
        "app_config": {section: {"max_tokens": None}},
    }
    apply_commercial_output_default(provider, req)
    assert "max_tokens" not in req


# ---------------------------------------------------------------------------
# P0-7 + P2-1: Numeric config string casting + Qwen/Moonshot system_message
# ---------------------------------------------------------------------------


def test_adapters_cast_numeric_config_strings():
    qwen_req = QwenAdapter()._apply_config_defaults(
        {
            "app_config": {
                "qwen_api": {
                    "temperature": "0.7",
                    "top_p": "0.95",
                    "max_tokens": "2048",
                    "seed": "42",
                    "n": "2",
                    "presence_penalty": "0.1",
                    "frequency_penalty": "0.2",
                }
            }
        }
    )
    assert qwen_req["temperature"] == 0.7 and isinstance(qwen_req["temperature"], float)
    assert qwen_req["top_p"] == 0.95 and isinstance(qwen_req["top_p"], float)
    assert qwen_req["max_tokens"] == 2048 and isinstance(qwen_req["max_tokens"], int)
    assert qwen_req["seed"] == 42 and isinstance(qwen_req["seed"], int)

    google_req = GoogleAdapter()._apply_config_defaults(
        {
            "app_config": {
                "google_api": {
                    "temperature": "0.6",
                    "top_p": "0.9",
                    "top_k": "32",
                    "max_output_tokens": "4096",
                    "candidate_count": "1",
                }
            }
        }
    )
    assert google_req["temperature"] == 0.6 and isinstance(google_req["temperature"], float)
    assert google_req["top_p"] == 0.9 and isinstance(google_req["top_p"], float)
    assert google_req["top_k"] == 32 and isinstance(google_req["top_k"], int)
    assert google_req["max_tokens"] == 4096 and isinstance(google_req["max_tokens"], int)
    assert google_req["n"] == 1 and isinstance(google_req["n"], int)

    mistral_req = MistralAdapter()._apply_config_defaults(
        {
            "app_config": {
                "mistral_api": {
                    "temperature": "0.5",
                    "top_p": "0.85",
                    "max_tokens": "1024",
                    "random_seed": "99",
                    "top_k": "50",
                }
            }
        }
    )
    assert mistral_req["temperature"] == 0.5 and isinstance(mistral_req["temperature"], float)
    assert mistral_req["top_p"] == 0.85 and isinstance(mistral_req["top_p"], float)
    assert mistral_req["max_tokens"] == 1024 and isinstance(mistral_req["max_tokens"], int)
    assert mistral_req["seed"] == 99 and isinstance(mistral_req["seed"], int)
    assert mistral_req["top_k"] == 50 and isinstance(mistral_req["top_k"], int)


def test_qwen_and_moonshot_preserve_system_message_with_existing_system(monkeypatch):
    qwen_payload = QwenAdapter()._build_payload(
        {
            "model": "qwen3.7-plus",
            "system_message": "Outer system instructions",
            "messages": [
                {"role": "system", "content": "Inner system note"},
                {"role": "user", "content": "Hello"},
            ],
        }
    )
    assert qwen_payload["messages"][0] == {"role": "system", "content": "Outer system instructions"}
    assert qwen_payload["messages"][1] == {"role": "system", "content": "Inner system note"}

    session = Mock()
    session.post.return_value.status_code = 200
    session.post.return_value.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.chat_calls.create_session_with_retries",
        lambda **_kw: session,
    )
    adapter = MoonshotAdapter()
    monkeypatch.setattr(adapter, "_validate_model_inventory", lambda *_args: None)
    adapter.chat(
        {
            "model": "moonshot-v1-8k",
            "api_key": "test-key",
            "system_message": "Outer Moonshot system",
            "messages": [
                {"role": "system", "content": "Inner Moonshot system"},
                {"role": "user", "content": "Hello"},
            ],
        }
    )
    sent_messages = session.post.call_args.kwargs["json"]["messages"]
    assert sent_messages[0] == {"role": "system", "content": "Outer Moonshot system"}
    assert sent_messages[1] == {"role": "system", "content": "Inner Moonshot system"}


# ---------------------------------------------------------------------------
# P1-1..P1-4, P2-2, P2-3: Additional Model Fidelity Fixes
# ---------------------------------------------------------------------------


def test_deepseek_adapter_preserves_top_level_thinking_with_tools():
    adapter = DeepSeekAdapter()
    payload = adapter._build_payload(
        {
            "model": "deepseek-flash",
            "base_url": "https://api.deepseek.com",
            "messages": [{"role": "user", "content": "Use tool"}],
            "tools": [{"type": "function", "function": {"name": "search", "parameters": {}}}],
            "thinking": {"type": "enabled"},
            "reasoning_effort": "high",
        }
    )
    assert payload["thinking"] == {"type": "enabled"}
    assert payload["reasoning_effort"] == "high"


@pytest.mark.parametrize("provider", ["moonshot", "deepseek", "qwen", "openrouter", "anthropic", "google"])
def test_tool_continuation_preserves_reasoning_for_all_reasoning_providers(provider: str):
    msg_payload = {
        "role": "assistant",
        "content": None,
        "reasoning_content": "I should call the tool.",
        "reasoning_details": [{"type": "thinking", "text": "I should call the tool.", "signature": "sig-1"}],
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
    }
    choice = NonStreamChoice(
        index=0,
        choice={"index": 0, "message": msg_payload, "finish_reason": "tool_calls"},
        message=msg_payload,
        content=None,
        content_text="",
        tool_calls=msg_payload["tool_calls"],
        function_call=None,
    )
    msg = _tool_continuation_assistant_message(
        choice,
        provider,
        content=None,
        tool_calls=choice.tool_calls,
        function_call=None,
    )
    assert msg["reasoning_content"] == "I should call the tool."
    assert msg["reasoning_details"] == [
        {"type": "thinking", "text": "I should call the tool.", "signature": "sig-1"}
    ]


def test_moderation_anthropic_stream_keeps_thinking_and_citations_when_unredacted():
    import re

    from tldw_Server_API.app.core.Moderation import gateway_hooks as hooks_mod
    from tldw_Server_API.app.core.Moderation.models import ModerationPolicy, PatternRule

    def _ev(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"

    policy = ModerationPolicy(
        enabled=True,
        input_enabled=False,
        output_enabled=True,
        categories_enabled=set(),
        block_patterns=[PatternRule(regex=re.compile(r"secret"), action="redact", replacement="[X]", phase="output")],
    )
    state = hooks_mod._AnthropicStreamState(policy, "messages", 1)
    # Clean text held back by sliding window must NOT drop thinking_delta/signature_delta.
    # citations_delta on the active held text block is buffered until clean release.
    clean_text = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello world"}}
    state.process(_ev("content_block_delta", clean_text), clean_text)

    thinking_ev = {"type": "content_block_delta", "index": 1, "delta": {"type": "thinking_delta", "thinking": "my plan"}}
    sig_ev = {"type": "content_block_delta", "index": 1, "delta": {"type": "signature_delta", "signature": "sig-ok"}}
    cite_ev = {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "citations_delta", "citation": {"type": "char_location", "cited_text": "hello"}},
    }
    assert len(state.process(_ev("content_block_delta", thinking_ev), thinking_ev)) == 1
    assert len(state.process(_ev("content_block_delta", sig_ev), sig_ev)) == 1
    # Buffered while block 0 is holding back text, then flushed cleanly on content_block_stop.
    assert state.process(_ev("content_block_delta", cite_ev), cite_ev) == []
    stop_ev = {"type": "content_block_stop", "index": 0}
    flushed = state.process(_ev("content_block_stop", stop_ev), stop_ev)
    assert any("hello world" in frame for frame in flushed)
    assert any("citations_delta" in frame and "hello" in frame for frame in flushed)

    # Split-secret case: citations_delta buffered during holdback MUST be dropped once redaction triggers.
    state_redacted = hooks_mod._AnthropicStreamState(policy, "messages", 1)
    part1 = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "the sec"}}
    part2 = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ret"}}
    secret_cite = {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "citations_delta", "citation": {"type": "char_location", "cited_text": "the secret"}},
    }
    state_redacted.process(_ev("content_block_delta", part1), part1)
    assert state_redacted.process(_ev("content_block_delta", secret_cite), secret_cite) == []
    state_redacted.process(_ev("content_block_delta", part2), part2)
    stop_out = state_redacted.process(_ev("content_block_stop", stop_ev), stop_ev)
    assert all("citations_delta" not in frame and "the secret" not in frame for frame in stop_out)
    assert state_redacted.process(_ev("content_block_delta", thinking_ev), thinking_ev) == []
    assert state_redacted.process(_ev("content_block_delta", sig_ev), sig_ev) == []
    assert state_redacted.process(_ev("content_block_delta", cite_ev), cite_ev) == []


@pytest.mark.asyncio
async def test_anthropic_messages_endpoint_and_translator_preserve_thinking():
    from tldw_Server_API.app.api.v1.endpoints.messages import _build_openai_call_params
    from tldw_Server_API.app.api.v1.schemas.anthropic_messages import AnthropicMessagesRequest
    from tldw_Server_API.app.core.Chat.anthropic_messages import (
        anthropic_messages_to_openai,
        openai_response_to_anthropic,
        openai_stream_to_anthropic,
    )

    req = AnthropicMessagesRequest(
        model="deepseek/deepseek-flash",
        messages=[
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Prior thought", "signature": "sig-0"},
                    {"type": "redacted_thinking", "data": "enc-0"},
                    {"type": "text", "text": "Prior reply"},
                ],
            },
            {"role": "user", "content": "Next"},
        ],
        thinking={"type": "enabled", "budget_tokens": 2048},
    )
    call_params = _build_openai_call_params(
        request_data=req,
        provider="deepseek",
        model="deepseek-flash",
        app_config={},
        api_key="test-key",
        credentials=SimpleNamespace(),
    )
    assert call_params["thinking"] == {"type": "enabled", "budget_tokens": 2048}

    openai_msgs, _ = anthropic_messages_to_openai(
        [m.model_dump(exclude_none=True) for m in req.messages], None
    )
    assert openai_msgs[1]["reasoning_content"] == "Prior thought"
    assert openai_msgs[1]["reasoning_details"] == [
        {"type": "thinking", "text": "Prior thought", "signature": "sig-0"},
        {"type": "redacted_thinking", "data": "enc-0"},
    ]

    # Non-streaming OpenAI -> Anthropic
    anth_resp = openai_response_to_anthropic(
        {
            "id": "cmpl-1",
            "model": "deepseek-flash",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "42",
                        "reasoning_content": "Computed 6*7",
                        "reasoning_details": [
                            {"type": "thinking", "text": "Computed 6*7", "signature": "sig-42"},
                        ],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10},
        },
        model="deepseek-flash",
    )
    assert anth_resp["content"][0] == {"type": "thinking", "thinking": "Computed 6*7", "signature": "sig-42"}
    assert anth_resp["content"][1] == {"type": "text", "text": "42"}

    # Streaming OpenAI -> Anthropic
    async def _stream():
        yield 'data: {"choices":[{"delta":{"reasoning_content":"Step A"},"finish_reason":null}]}\n\n'
        yield 'data: {"choices":[{"delta":{"content":"Answer"},"finish_reason":null}]}\n\n'
        yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'

    stream_text = "".join([c async for c in openai_stream_to_anthropic(_stream(), model="deepseek-flash")])
    assert '"type": "thinking"' in stream_text
    assert '"type": "thinking_delta"' in stream_text
    assert '"thinking": "Step A"' in stream_text
    assert '"type": "text_delta"' in stream_text


@pytest.mark.asyncio
async def test_history_context_replays_retained_thinking_for_normal_db_history():
    import asyncio

    from tldw_Server_API.app.core.Chat.history_context import build_context_and_messages

    blocks = [{"type": "thinking", "text": "Saved reasoning", "signature": "sig-db-1"}]
    retained = {
        "blocks": blocks,
        "provider": "anthropic",
        "model_id": "claude-sonnet-4-6",
        "signature_intact": True,
        "integrity_digest": compute_thinking_blocks_digest(blocks),
    }

    fake_db = MagicMock()
    fake_db.client_id = "user-1"
    fake_db.conversation_store._normalize_conversation_assistant_identity.return_value = (None, None, None, None)
    fake_db.get_conversation_by_id.return_value = {
        "id": "conv-1",
        "character_id": None,
        "client_id": "user-1",
        "assistant_kind": None,
        "assistant_id": None,
    }
    fake_db.get_messages_for_conversation.return_value = [
        {"id": "m1", "sender": "user", "content": "Question 1", "version": 1},
        {"id": "m2", "sender": "assistant", "content": "Answer 1", "version": 1},
    ]
    fake_db.get_message_metadata_map.return_value = {
        "m2": {"extra": {RETAINED_THINKING_KEY: retained}},
    }
    fake_db.get_message_metadata.side_effect = lambda msg_id: (
        {"extra": {RETAINED_THINKING_KEY: retained}} if msg_id == "m2" else {}
    )
    fake_db.get_message_images.return_value = []
    fake_db.get_character_card_by_name.return_value = None

    req = ChatCompletionRequest(
        api_provider="anthropic",
        model="claude-sonnet-4-6",
        conversation_id="conv-1",
        save_to_db=False,
        messages=[{"role": "user", "content": "Follow up"}],
    )
    metrics = MagicMock()
    _card, _cid, _conv_id, _created, llm_messages, _persist = await build_context_and_messages(
        chat_db=fake_db,
        request_data=req,
        loop=asyncio.get_running_loop(),
        metrics=metrics,
        default_save_to_db=False,
        final_conversation_id="conv-1",
        save_message_fn=MagicMock(),
        runtime_state={"resolved_target_provider": "anthropic", "resolved_target_model": "claude-sonnet-4-6"},
    )
    assistant_hist = next(m for m in llm_messages if m.get("role") == "assistant")
    assert assistant_hist["reasoning_content"] == "Saved reasoning"
    assert assistant_hist["reasoning_details"] == blocks


@pytest.mark.asyncio
async def test_llamacpp_strict_achat_preserves_top_k_and_min_p_and_kobold_default_max_length(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import provider_config_resolution
    from tldw_Server_API.app.core.LLM_Calls.capability_registry import ProviderCallPolicy
    from tldw_Server_API.app.core.LLM_Calls.providers import local_adapters
    from tldw_Server_API.app.core.Security.egress import ConfiguredEndpointScope

    scope = ConfiguredEndpointScope.from_url("http://127.0.0.1:8080/v1")
    endpoint = provider_config_resolution.TrustedProviderEndpoint(
        base_url="http://127.0.0.1:8080/v1",
        scope=scope,
    )
    monkeypatch.setattr(local_adapters, "resolve_trusted_provider_endpoint", lambda _name: endpoint)

    captured_llama: dict = {}

    class _FakeAsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    async def _fake_afetch(**kwargs):
        captured_llama.update(kwargs)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
            request=httpx.Request("POST", kwargs["url"]),
        )

    monkeypatch.setattr(local_adapters, "_hc_create_async_client", lambda **_kw: _FakeAsyncClient())
    monkeypatch.setattr(local_adapters, "_hc_afetch", _fake_afetch)

    adapter = local_adapters.LlamaCppAdapter()
    policy = ProviderCallPolicy(maximum_timeout_seconds=10.0, required_endpoint_scope=scope)
    await adapter.achat(
        {
            "model": "local-model",
            "messages": [{"role": "user", "content": "hi"}],
            "top_k": 40,
            "min_p": 0.05,
            "call_policy": policy,
        }
    )
    assert captured_llama["json"]["top_k"] == 40
    assert captured_llama["json"]["min_p"] == 0.05

    # Kobold fallback max_length default should be raised above 200
    kobold_captured: list[dict] = []

    def _kobold_fetch(*, method, url, json, **_kw):
        kobold_captured.append(json)
        return httpx.Response(200, json={"results": [{"text": "ok"}]}, request=httpx.Request(method, url))

    kobold_endpoint = provider_config_resolution.TrustedProviderEndpoint(
        base_url="http://127.0.0.1:5001/api/v1/generate",
        scope=ConfiguredEndpointScope.from_url("http://127.0.0.1:5001/api/v1/generate"),
    )
    monkeypatch.setattr(local_adapters, "resolve_trusted_provider_endpoint", lambda _name: kobold_endpoint)
    monkeypatch.setattr(local_adapters, "load_settings", lambda: {"kobold_api": {"api_ip": kobold_endpoint.base_url}})
    kobold_adapter = local_adapters.KoboldAdapter()
    kobold_adapter.http_fetcher = _kobold_fetch
    kobold_adapter.chat({"messages": [{"role": "user", "content": "Hello"}]})
    assert kobold_captured[0]["max_length"] >= 1024


def test_web_fallback_without_tiktoken_uses_char_approximation_for_ascii():
    from tldw_Server_API.app.core.RAG.rag_service.web_fallback import _truncate_content_by_tokens

    long_ascii = "word " * 200  # 1000 chars
    with patch.dict("sys.modules", {"tiktoken": None}):
        truncated = _truncate_content_by_tokens(long_ascii, max_tokens=100)
    # 100 tokens ~ 300 chars (not 100 bytes!)
    assert 250 <= len(truncated) <= 300
    assert truncated.endswith("...[truncated]")


def test_kokoro_chunk_config_uses_production_limits():
    from tldw_Server_API.app.core.TTS.adapters.kokoro_adapter import KokoroAdapter

    assert KokoroAdapter.CHUNK_CONFIG["target_min_tokens"] >= 100
    assert KokoroAdapter.CHUNK_CONFIG["target_max_tokens"] >= 250
    assert KokoroAdapter.CHUNK_CONFIG["absolute_max_tokens"] >= 400


def test_qwen2audio_max_new_tokens_configurable_with_higher_default(monkeypatch):
    import numpy as np

    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as atl

    captured_kwargs: list[dict] = []

    class _FakeModel:
        device = "cpu"

        def generate(self, **kwargs):
            captured_kwargs.append(kwargs)
            return [[1, 2, 3]]

    class _FakeProcessor:
        def __call__(self, **_kwargs):
            return {"input_ids": [1]}

        def decode(self, _ids, skip_special_tokens=True):
            return "Assistant: hello world"

    class _FakeTorch:
        class Tensor:
            pass

        @staticmethod
        def no_grad():
            class _Ctx:
                def __enter__(self):
                    return None

                def __exit__(self, *args):
                    return False

            return _Ctx()

    monkeypatch.setattr(atl, "_get_torch", lambda allow_import=True: _FakeTorch)
    monkeypatch.delenv("QWEN2AUDIO_MAX_NEW_TOKENS", raising=False)

    out = atl._transcribe_with_qwen2audio_components(
        np.zeros(1600, dtype=np.float32),
        16000,
        processor=_FakeProcessor(),
        model=_FakeModel(),
    )
    assert out == "hello world"
    assert captured_kwargs[-1]["max_new_tokens"] >= 1024

    atl._transcribe_with_qwen2audio_components(
        np.zeros(1600, dtype=np.float32),
        16000,
        processor=_FakeProcessor(),
        model=_FakeModel(),
        max_new_tokens=2048,
    )
    assert captured_kwargs[-1]["max_new_tokens"] == 2048


# ---------------------------------------------------------------------------
# Opus Review Follow-ups: Provider/Model Gating, Caps, Edge Cases (#1-#12)
# ---------------------------------------------------------------------------


def test_commercial_model_defaults_still_caps_unknown_model_at_4096():
    req = {
        "model": "unknown-custom-model-xyz",
        "app_config": {"openai_api": {"max_tokens": None}},
    }
    apply_commercial_output_default("openai", req)
    assert req["max_tokens"] == 4096


@pytest.mark.parametrize("provider", ["cohere", "huggingface", "mlx"])
def test_build_call_params_strips_unsupported_reasoning_fields_without_400(provider: str):
    req = ChatCompletionRequest(
        model="some-model",
        api_provider=provider,
        messages=[{"role": "user", "content": "Hello"}],
        reasoning_effort="high",
        thinking={"type": "enabled", "budget_tokens": 1024},
        reasoning={"effort": "high"},
        chat_template_kwargs={"enable_thinking": True},
        min_p=0.05,
    )
    params = build_call_params_from_request(
        req,
        provider,
        "unit-key",
        [{"role": "user", "content": "Hello"}],
        None,
        app_config={},
    )
    assert "reasoning_effort" not in params
    assert "thinking" not in params
    assert "reasoning" not in params
    assert "chat_template_kwargs" not in params
    assert "min_p" not in params
    # Payload passes capability validation cleanly without raising ChatBadRequestError
    adapter_req = {
        k: v
        for k, v in params.items()
        if not k.startswith("_") and k not in {"api_endpoint", "provider_api_key", "messages_payload"}
    }
    adapter_req["messages"] = params["messages_payload"]
    validated = cr.validate_payload(provider, adapter_req)
    assert "reasoning_effort" not in validated


@pytest.mark.parametrize("model", ["gpt-4o", "gpt-4.1", "gpt-4-turbo", "gpt-3.5-turbo", "gpt-5-chat-latest"])
def test_openai_non_reasoning_models_strip_reasoning_effort_and_reject_non_openai_fields(model: str):
    adapter = OpenAIAdapter()
    req = {
        "model": model,
        "base_url": "https://api.openai.com/v1",
        "messages": [{"role": "user", "content": "Hi"}],
        "reasoning_effort": "high",
        "thinking": {"type": "enabled"},
        "enable_thinking": True,
        "chat_template_kwargs": {"enable_thinking": True},
        "repetition_penalty": 1.1,
        "temperature": 0.4,
        "extra_body": {"reasoning_effort": "high"},
    }
    payload = adapter._finalize_openai_payload(adapter._build_openai_payload(req), req)
    assert "reasoning_effort" not in payload
    assert "thinking" not in payload
    assert "enable_thinking" not in payload
    assert "chat_template_kwargs" not in payload
    assert "repetition_penalty" not in payload
    assert payload["temperature"] == 0.4


@pytest.mark.parametrize("model", ["gpt-5.1", "gpt-5.2", "gpt-5.1-codex"])
def test_openai_gpt5_1_plus_preserves_temperature_unless_reasoning_effort_active(model: str):
    adapter = OpenAIAdapter()
    # Omitted reasoning_effort -> GPT-5.1+ defaults to no reasoning, keeps temperature
    omitted_req = {
        "model": model,
        "base_url": "https://api.openai.com/v1",
        "messages": [{"role": "user", "content": "Fast"}],
        "max_tokens": 512,
        "temperature": 0.4,
    }
    omitted_payload = adapter._finalize_openai_payload(adapter._build_openai_payload(omitted_req), omitted_req)
    assert omitted_payload["temperature"] == 0.4
    assert omitted_payload["max_completion_tokens"] == 512

    # Explicit reasoning_effort="none" -> keeps temperature
    none_req = {**omitted_req, "reasoning_effort": "none"}
    none_payload = adapter._finalize_openai_payload(adapter._build_openai_payload(none_req), none_req)
    assert none_payload["temperature"] == 0.4
    assert none_payload["reasoning_effort"] == "none"

    # Explicit non-"none" reasoning_effort -> strips incompatible temperature != 1.0
    high_req = {**omitted_req, "reasoning_effort": "high"}
    high_payload = adapter._finalize_openai_payload(adapter._build_openai_payload(high_req), high_req)
    assert "temperature" not in high_payload
    assert high_payload["reasoning_effort"] == "high"

    # Explicit non-"none" reasoning_effort with temperature == 1.0 -> keeps temperature
    temp1_req = {**omitted_req, "reasoning_effort": "high", "temperature": 1.0}
    temp1_payload = adapter._finalize_openai_payload(adapter._build_openai_payload(temp1_req), temp1_req)
    assert temp1_payload["temperature"] == 1.0


@pytest.mark.parametrize("provider", ["openai", "cohere", "huggingface", "mlx"])
def test_messages_build_openai_call_params_drops_thinking_for_unsupported_providers(provider: str):
    from tldw_Server_API.app.api.v1.endpoints.messages import _build_openai_call_params
    from tldw_Server_API.app.api.v1.schemas.anthropic_messages import AnthropicMessagesRequest

    req = AnthropicMessagesRequest(
        model=f"{provider}/test-model",
        messages=[{"role": "user", "content": "Hi"}],
        thinking={"type": "enabled", "budget_tokens": 1024},
    )
    call_params = _build_openai_call_params(
        request_data=req,
        provider=provider,
        model="test-model",
        app_config={},
        api_key="test-key",
        credentials=SimpleNamespace(),
    )
    assert "thinking" not in call_params


def test_openai_and_groq_reject_reasoning_object_in_capability_registry_and_adapter():
    from tldw_Server_API.app.core.LLM_Calls.providers.groq_adapter import GroqAdapter

    with pytest.raises(ChatBadRequestError):
        cr.validate_payload("openai", {"model": "o3", "messages": [], "reasoning": {"effort": "high"}})
    with pytest.raises(ChatBadRequestError):
        cr.validate_payload("groq", {"model": "openai/gpt-oss-120b", "messages": [], "reasoning": {"effort": "high"}})

    groq_payload = GroqAdapter()._build_payload(
        {
            "model": "openai/gpt-oss-120b",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "high",
            "reasoning": {"effort": "high"},
        }
    )
    assert groq_payload["reasoning_effort"] == "high"
    assert "reasoning" not in groq_payload


def test_assistant_message_rejects_oversized_reasoning_details():
    from pydantic import ValidationError

    # > 32 blocks rejected
    with pytest.raises(ValidationError):
        ChatCompletionAssistantMessageParam.model_validate(
            {
                "role": "assistant",
                "content": "Answer",
                "reasoning_details": [{"type": "thinking", "text": f"step {i}"} for i in range(33)],
            }
        )

    # Single oversized field (> 32768 chars) rejected
    with pytest.raises(ValidationError):
        ChatCompletionAssistantMessageParam.model_validate(
            {
                "role": "assistant",
                "content": "Answer",
                "reasoning_details": [{"type": "thinking", "text": "x" * 33_000}],
            }
        )

    # Aggregate oversized reasoning_details (> 131072 chars across blocks) rejected
    with pytest.raises(ValidationError):
        ChatCompletionAssistantMessageParam.model_validate(
            {
                "role": "assistant",
                "content": "Answer",
                "reasoning_details": [{"type": "thinking", "text": "y" * 20_000} for _ in range(7)],
            }
        )


def test_anthropic_thinking_budget_raises_default_max_tokens_above_budget():
    adapter = AnthropicAdapter()
    payload = adapter._build_payload(
        {
            "model": "claude-sonnet-4-6",
            "messages": [{"role": "user", "content": "Think deeply"}],
            "thinking": {"type": "enabled", "budget_tokens": 10_000},
        }
    )
    assert payload["max_tokens"] == 11_024
    assert payload["max_tokens"] > payload["thinking"]["budget_tokens"]

    extra_payload = adapter._build_payload(
        {
            "model": "claude-sonnet-4-6",
            "messages": [{"role": "user", "content": "Think deeply"}],
            "extra_body": {"thinking": {"type": "enabled", "budget_tokens": 12_000}},
        }
    )
    assert extra_payload["max_tokens"] == 13_024


def test_qwen_config_max_completion_tokens_does_not_override_caller_max_tokens():
    adapter = QwenAdapter()
    merged = adapter._apply_config_defaults(
        {
            "model": "qwen-plus",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 256,
            "app_config": {"qwen_api": {"max_completion_tokens": 8192}},
        }
    )
    payload = adapter._build_payload(merged)
    assert payload["max_tokens"] == 256
    assert "max_completion_tokens" not in payload


@pytest.mark.asyncio
async def test_openai_stream_to_anthropic_reopens_thinking_after_text_and_emits_redacted_thinking():
    from tldw_Server_API.app.core.Chat.anthropic_messages import openai_stream_to_anthropic

    async def _interleaved_stream():
        yield 'data: {"choices":[{"delta":{"reasoning_content":"First thought"},"finish_reason":null}]}\n\n'
        yield 'data: {"choices":[{"delta":{"content":"Part 1"},"finish_reason":null}]}\n\n'
        yield 'data: {"choices":[{"delta":{"reasoning_content":"Second thought"},"finish_reason":null}]}\n\n'
        yield (
            'data: {"choices":[{"delta":{"reasoning_details":'
            '[{"type":"thinking","signature":"sig-2"},{"type":"redacted_thinking","data":"opaque-2"}]},'
            '"finish_reason":null}]}\n\n'
        )
        yield 'data: {"choices":[{"delta":{"content":"Part 2"},"finish_reason":null}]}\n\n'
        yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'

    raw_events = [chunk async for chunk in openai_stream_to_anthropic(_interleaved_stream(), model="claude-test")]
    parsed: list[tuple[str, dict]] = []
    for chunk in raw_events:
        event_name = ""
        payload_dict: dict = {}
        for line in chunk.strip().splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                payload_dict = json.loads(line[len("data: ") :])
        parsed.append((event_name, payload_dict))

    # Verify block lifecycle: no delta ever targets a closed block index.
    open_indices: set[int] = set()
    closed_indices: set[int] = set()
    started_blocks: list[tuple[int, str]] = []
    for event_name, data in parsed:
        if event_name == "content_block_start":
            idx = data["index"]
            assert idx not in open_indices and idx not in closed_indices
            open_indices.add(idx)
            started_blocks.append((idx, data["content_block"]["type"]))
        elif event_name == "content_block_delta":
            idx = data["index"]
            assert idx in open_indices, f"Delta emitted to non-open block {idx}: {data}"
        elif event_name == "content_block_stop":
            idx = data["index"]
            assert idx in open_indices
            open_indices.remove(idx)
            closed_indices.add(idx)

    assert not open_indices
    assert started_blocks == [
        (0, "thinking"),
        (1, "text"),
        (2, "thinking"),
        (3, "redacted_thinking"),
        (4, "text"),
    ]
    redacted_starts = [
        d["content_block"]
        for name, d in parsed
        if name == "content_block_start" and d["content_block"]["type"] == "redacted_thinking"
    ]
    assert redacted_starts == [{"type": "redacted_thinking", "data": "opaque-2"}]
    sig_deltas = [
        d for name, d in parsed if name == "content_block_delta" and d["delta"].get("type") == "signature_delta"
    ]
    assert sig_deltas == [
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "signature_delta", "signature": "sig-2"},
        }
    ]
