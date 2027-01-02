"""Bound provider metadata work independently of billing facts."""

import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Usage import llm_usage_normalizer as normalizer
from tldw_Server_API.app.core.Usage import usage_tracker


def test_metadata_is_not_serialized_as_growing_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    encoded = []
    dumps = json.dumps

    def measure(*args, **kwargs):
        text = dumps(*args, **kwargs)
        encoded.append(len(text))
        return text

    monkeypatch.setattr(normalizer, "json", SimpleNamespace(dumps=measure))
    usage = {f"metric_{i}": "x" * 80 for i in range(50)}
    result = normalizer.normalize_llm_usage(provider="custom", usage=usage)
    assert result.raw_usage_metadata["_truncated"] is True
    assert len(dumps(result.raw_usage_metadata)) <= 4096
    assert sum(encoded) <= 3 * 4096


@pytest.mark.parametrize("key", ["metrics", "input"])
def test_counter_detection_and_nested_values_share_a_global_limit(key: str) -> None:
    visits = 0

    class Traced(dict):
        def items(self):
            nonlocal visits
            for pair in super().items():
                visits += 1
                yield pair

        def values(self):
            nonlocal visits
            for value in super().values():
                visits += 1
                yield value

    branch = Traced({str(i): "sample" for i in range(50)})
    usage = {key: Traced({str(i): branch for i in range(50)}), "prompt_tokens": 91}
    result = normalizer.normalize_llm_usage(provider="custom", usage=usage)
    assert result.input_tokens == 91
    assert visits <= 300
    assert result.raw_usage_metadata["_truncated"] is True


def test_escaped_metadata_reserves_room_for_a_truncation_marker() -> None:
    usage = {str(i): ["🌱" * 80, '\n"'] for i in range(50)}
    data = normalizer.normalize_llm_usage(provider="custom", usage=usage).raw_usage_metadata
    assert data["0"] == usage["0"]
    assert data["_truncated"] is True
    assert len(json.dumps(data)) <= 4096


@pytest.mark.asyncio
async def test_nonstream_chat_to_ledger_normalizes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Chat.completion_pipeline import _record_dict_response_usage

    normalize = Mock(wraps=normalizer.normalize_llm_usage)
    monkeypatch.setattr(normalizer, "normalize_llm_usage", normalize)
    monkeypatch.setattr(usage_tracker, "normalize_llm_usage", normalize)
    monkeypatch.setattr(usage_tracker, "_enabled", lambda: True)
    monkeypatch.setattr(usage_tracker, "get_db_pool", AsyncMock(return_value=object()))
    monkeypatch.setattr(usage_tracker, "_get_tokens_daily_ledger", AsyncMock(return_value=None))
    sink = AsyncMock()
    monkeypatch.setattr(usage_tracker, "AuthnzUsageRepo", lambda pool: sink)
    state = SimpleNamespace(
        request=None,
        metrics=Mock(),
        cleaned_args={},
        final_conversation_id=None,
        round_token_totals=None,
        selected_durable_text_only=False,
    )
    usage = {
        "prompt_tokens": 14,
        "completion_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 3},
        "input": {"text_tokens": 3, "content": "private input"},
        "headers": {"authorization": "private header"},
        "label": "é🙂",
    }
    await _record_dict_response_usage(
        state,
        response={"usage": usage, "choices": [{}]},
        messages=[],
        content="",
        provider_name="openai",
        model_name="gpt-4o-mini",
        started_at=time.time(),
    )
    sink.insert_llm_usage_log.assert_awaited_once()
    row = sink.insert_llm_usage_log.await_args.kwargs
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (14, 7, 21)
    assert row["choice_count"] == 1
    assert row["cached_input_tokens"] == 3
    raw = row["raw_usage_metadata_json"]
    assert len(raw) <= 4096
    assert "private" not in raw
    assert json.loads(raw)["input"] == {"text_tokens": 3, "content": "[redacted]"}
    assert json.loads(raw)["label"] == "é🙂"
    assert normalize.call_count == 1


@given(st.lists(st.text(max_size=120), min_size=1, max_size=55))
@settings(max_examples=40, deadline=None)
def test_bounded_json_preserves_retained_prefix(values: list[str]) -> None:
    usage = {str(i): text for i, text in enumerate(values)}
    data = normalizer.normalize_llm_usage(provider="custom", usage=usage).raw_usage_metadata
    assert len(json.dumps(data, sort_keys=True, allow_nan=False)) <= 4096
    if len(values) <= 50 and len(json.dumps(usage)) <= 4096:
        assert data == usage
    else:
        assert data["_truncated"] is True
        kept = len(data) - 1
        assert [data[str(i)] for i in range(kept)] == values[:kept]


def test_self_referencing_prompt_metadata_stops_at_the_depth_limit() -> None:
    recursive = {}
    recursive["input"] = recursive
    result = normalizer.normalize_llm_usage(provider="custom", usage=recursive)
    assert result.raw_usage_metadata == {"input": "[redacted]"}


def test_exact_visit_limit_is_not_marked_as_truncated() -> None:
    usage: dict[str, object] = {str(i): [0] * 50 for i in range(5)}
    usage["last"] = 1
    data = normalizer.normalize_llm_usage(provider="custom", usage=usage).raw_usage_metadata
    assert data == usage
