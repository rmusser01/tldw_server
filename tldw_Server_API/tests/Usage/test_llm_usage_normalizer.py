from __future__ import annotations

import json

import pytest

from tldw_Server_API.app.core.Usage.llm_usage_normalizer import normalize_llm_usage


def test_normalize_openai_usage_extracts_cache_read_and_reasoning_tokens() -> None:
    normalized = normalize_llm_usage(
        provider="openai",
        usage={
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 40},
            "completion_tokens_details": {"reasoning_tokens": 6},
        },
        choices=[{"index": 0}, {"index": 1}],
    )

    assert normalized.input_tokens == 100
    assert normalized.output_tokens == 20
    assert normalized.total_tokens == 120
    assert normalized.cached_input_tokens == 40
    assert normalized.cache_read_input_tokens == 40
    assert normalized.cache_write_input_tokens == 0
    assert normalized.billable_input_tokens == 60
    assert normalized.reasoning_tokens == 6
    assert normalized.choice_count == 2
    assert normalized.estimate_source == "provider_usage"


def test_normalize_anthropic_usage_separates_cache_write_read_and_normal_input() -> None:
    normalized = normalize_llm_usage(
        provider="anthropic",
        usage={
            "input_tokens": 100,
            "output_tokens": 25,
            "cache_creation_input_tokens": 10,
            "cache_read_input_tokens": 70,
        },
    )

    assert normalized.input_tokens == 180
    assert normalized.output_tokens == 25
    assert normalized.total_tokens == 205
    assert normalized.cached_input_tokens == 70
    assert normalized.cache_read_input_tokens == 70
    assert normalized.cache_write_input_tokens == 10
    assert normalized.billable_input_tokens == 100


@pytest.mark.parametrize("provider", ["anthropic", "openrouter", "llama.cpp"])
@pytest.mark.parametrize("field", ["prompt_tokens", "input_tokens"])
def test_cache_details_partition_an_already_totaled_prompt(provider, field):
    usage = {
        field: 180,
        f"{field}_details": {"cached_tokens": 70, "cache_creation_tokens": 10},
        "output_tokens": 25,
    }
    normalized = normalize_llm_usage(provider=provider, usage=usage)
    assert (normalized.input_tokens, normalized.total_tokens, normalized.billable_input_tokens) == (180, 205, 100)
    assert (normalized.cache_read_input_tokens, normalized.cache_write_input_tokens) == (70, 10)


@pytest.mark.parametrize("prompt", [None, 100, 180])
def test_native_cache_totals_are_idempotent_when_recounted_for_the_ledger(prompt):
    usage = {
        "input_tokens": 100,
        "cache_read_input_tokens": 70,
        "cache_creation_input_tokens": 10,
        "prompt_tokens": None,
        "output_tokens": 25,
    }
    normalized = normalize_llm_usage(
        provider="anthropic", usage=usage, prompt_tokens=prompt, total_tokens=prompt + 25 if prompt else None
    )
    assert (normalized.input_tokens, normalized.total_tokens, normalized.billable_input_tokens) == (180, 205, 100)


def test_native_uncached_usage_still_charges_ordinary_input_only():
    normalized = normalize_llm_usage(provider="anthropic", usage={"input_tokens": 100, "output_tokens": 25})
    assert (normalized.input_tokens, normalized.total_tokens, normalized.billable_input_tokens) == (100, 125, 100)


def test_normalize_gemini_usage_extracts_cached_content_and_thought_tokens() -> None:
    normalized = normalize_llm_usage(
        provider="google",
        usage={
            "promptTokenCount": 80,
            "candidatesTokenCount": 30,
            "totalTokenCount": 115,
            "cachedContentTokenCount": 50,
            "thoughtsTokenCount": 5,
        },
    )

    assert normalized.input_tokens == 80
    # Raw usageMetadata keys: candidatesTokenCount leaves out the thoughts, which Google bills as output (TASK-13952).
    assert normalized.output_tokens == 35
    assert normalized.total_tokens == 115
    assert normalized.cached_input_tokens == 50
    assert normalized.cache_read_input_tokens == 50
    assert normalized.reasoning_tokens == 5
    assert normalized.billable_input_tokens == 30


def test_normalize_openrouter_and_local_openai_compatible_usage() -> None:
    openrouter = normalize_llm_usage(
        provider="openrouter",
        usage={
            "prompt_tokens": 90,
            "completion_tokens": 10,
            "total_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 20},
            "provider": "anthropic",
        },
    )
    openrouter_anthropic = normalize_llm_usage(
        provider="openrouter",
        usage={
            "input_tokens": 100,
            "output_tokens": 25,
            "cache_creation_input_tokens": 10,
            "cache_read_input_tokens": 70,
            "provider": "anthropic",
        },
    )
    assert openrouter.input_tokens == 90
    assert openrouter.output_tokens == 10
    assert openrouter.cache_read_input_tokens == 20
    assert openrouter.billable_input_tokens == 70
    assert openrouter.raw_usage_metadata["provider"] == "anthropic"
    assert openrouter_anthropic.cached_input_tokens == 70
    assert openrouter_anthropic.cache_write_input_tokens == 10
    assert (openrouter_anthropic.input_tokens, openrouter_anthropic.total_tokens) == (180, 205)
    assert openrouter_anthropic.billable_input_tokens == 100
    for provider in ("llama.cpp", "vllm"):
        local = normalize_llm_usage(
            provider=provider,
            usage={
                "prompt_tokens": 12,
                "completion_tokens": 3,
                "total_tokens": 15,
            },
        )
        assert local.input_tokens == 12
        assert local.output_tokens == 3
        assert local.total_tokens == 15
        assert local.cached_input_tokens == 0
        assert local.billable_input_tokens == 12


def test_normalize_bounds_and_redacts_raw_usage_metadata() -> None:
    normalized = normalize_llm_usage(
        provider="custom",
        usage={
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "api_key": "sk-secret",
            "headers": {"authorization": "Bearer token"},
            "messages": [{"role": "user", "content": "private prompt"}],
            "content": "private output",
            "debug_prompt": "private debug prompt",
            "huge": "x" * 5000,
        },
    )

    serialized = json.dumps(normalized.raw_usage_metadata, sort_keys=True)
    assert len(serialized) <= 4096
    assert "sk-secret" not in serialized
    assert "Bearer token" not in serialized
    assert "private prompt" not in serialized
    assert "private output" not in serialized
    assert "private debug prompt" not in serialized
    assert normalized.raw_usage_metadata["api_key"] == "[redacted]"
    assert normalized.raw_usage_metadata["messages"] == "[redacted]"
    assert normalized.raw_usage_metadata["content"] == "[redacted]"
    assert normalized.raw_usage_metadata["debug_prompt"] == "[redacted]"


def test_prompt_sequences_redact_free_text_but_keep_counts_and_units() -> None:
    """Apply the prompt policy to nested lists and tuples only in prompt context."""
    metadata = normalize_llm_usage(
        provider="custom",
        usage={
            "input": {
                "tokens": 7,
                "parts": ("private sample", ["private nested", "2", 5], {"unit": "tokens", "label": "private"}),
            },
            "formats": ["json"],
        },
    ).raw_usage_metadata

    assert metadata["input"]["parts"] == [
        "[redacted]",
        ["[redacted]", "2", 5],
        {"unit": "tokens", "label": "[redacted]"},
    ]
    assert metadata["formats"] == ["json"]


def test_raw_usage_metadata_preserves_nested_numeric_prompt_like_usage_counters() -> None:
    normalized = normalize_llm_usage(
        provider="custom",
        usage={
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "input": {
                "text_tokens": 12,
                "audio_tokens": "4",
                "unit": "tokens",
                "content": "private source prompt",
            },
            "text": {
                "tokens": 16,
                "characters": 128,
                "sample": "private text sample",
            },
        },
    )

    metadata = normalized.raw_usage_metadata
    serialized = json.dumps(metadata, sort_keys=True)
    assert metadata["input"]["text_tokens"] == 12
    assert metadata["input"]["audio_tokens"] == "4"
    assert metadata["input"]["unit"] == "tokens"
    assert metadata["input"]["content"] == "[redacted]"
    assert metadata["text"]["tokens"] == 16
    assert metadata["text"]["characters"] == 128
    assert metadata["text"]["sample"] == "[redacted]"
    assert "private source prompt" not in serialized
    assert "private text sample" not in serialized


def test_normalize_missing_and_stream_estimated_usage_sources() -> None:
    stream_estimate = normalize_llm_usage(
        provider="openai",
        usage=None,
        prompt_tokens=5,
        completion_tokens=2,
        total_tokens=7,
        estimate_source="stream_estimate",
    )
    disconnect_estimate = normalize_llm_usage(
        provider="openai",
        usage=None,
        prompt_tokens=5,
        completion_tokens=0,
        total_tokens=5,
        estimate_source="disconnect_estimate",
    )
    missing_usage = normalize_llm_usage(provider="openai", usage=None)

    assert stream_estimate.input_tokens == 5
    assert stream_estimate.output_tokens == 2
    assert stream_estimate.total_tokens == 7
    assert stream_estimate.estimate_source == "stream_estimate"
    assert disconnect_estimate.estimate_source == "disconnect_estimate"
    assert missing_usage.input_tokens == 0
    assert missing_usage.output_tokens == 0
    assert missing_usage.total_tokens == 0
    assert missing_usage.estimate_source == "missing_usage"


def test_normalize_anthropic_usage_reads_the_one_hour_share_of_cache_writes() -> None:
    normalized = normalize_llm_usage(
        provider="anthropic",
        usage={
            "input_tokens": 5,
            "output_tokens": 10,
            "cache_creation_input_tokens": 3000,
            "cache_creation": {"ephemeral_5m_input_tokens": 1000, "ephemeral_1h_input_tokens": 2000},
            "cache_read_input_tokens": 70,
        },
    )

    assert normalized.cache_write_input_tokens == 3000
    assert normalized.cache_write_1h_input_tokens == 2000


def test_the_one_hour_share_never_exceeds_the_cache_writes() -> None:
    over = normalize_llm_usage(
        provider="anthropic",
        usage={
            "input_tokens": 5,
            "cache_creation_input_tokens": 100,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 900},
        },
    )
    no_total = normalize_llm_usage(
        provider="anthropic",
        usage={"input_tokens": 5, "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 900}},
    )

    assert over.cache_write_1h_input_tokens == 100
    assert no_total.cache_write_1h_input_tokens == 0


def test_a_non_anthropic_provider_has_no_one_hour_share() -> None:
    normalized = normalize_llm_usage(
        provider="openai",
        usage={"prompt_tokens": 10, "cache_creation": {"ephemeral_1h_input_tokens": 9}},
    )

    assert normalized.cache_write_1h_input_tokens == 0


def test_normalize_anthropic_usage_reads_speed_and_inference_geo() -> None:
    normalized = normalize_llm_usage(
        provider="anthropic",
        usage={"input_tokens": 5, "output_tokens": 10, "speed": "fast", "inference_geo": "US"},
    )
    standard = normalize_llm_usage(
        provider="anthropic",
        usage={"input_tokens": 5, "output_tokens": 10, "speed": "standard", "inference_geo": "global"},
    )

    assert (normalized.speed, normalized.inference_geo) == ("fast", "us")
    assert (standard.speed, standard.inference_geo) == ("standard", "global")


def test_a_non_anthropic_provider_has_no_speed_or_inference_geo() -> None:
    normalized = normalize_llm_usage(provider="openai", usage={"prompt_tokens": 5, "speed": "fast", "inference_geo": "us"})

    assert (normalized.speed, normalized.inference_geo) == ("", "")


def test_normalized_cache_counts_can_be_reused_without_growing_the_prompt():
    normalized = normalize_llm_usage(
        provider="anthropic",
        usage={
            "input_tokens": 100,
            "cache_read_input_tokens": 70,
            "cache_creation_input_tokens": 10,
            "output_tokens": 25,
        },
    )
    replay = normalize_llm_usage(provider="anthropic", usage=normalized.to_dict())
    assert (replay.input_tokens, replay.total_tokens, replay.billable_input_tokens) == (180, 205, 100)
