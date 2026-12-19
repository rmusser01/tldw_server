"""Contract tests for token budgets and the readability options in the workflow catalog."""

import sys
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.Workflows.adapters._registry import registry

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def local_tokenizers(monkeypatch):
    """Use real BPE and model lookup without downloading tokenizer vocabularies."""
    import tiktoken

    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver

    ranks = {bytes([index]): index for index in range(256)}
    ranks[b" token"] = 256
    encodings = {
        name: tiktoken.Encoding(
            name=name,
            pat_str=r" token|ab|[\s\S]",
            mergeable_ranks=vocabulary,
            special_tokens={"<|endoftext|>": 500},
        )
        for name, vocabulary in (
            ("cl100k_base", ranks),
            ("o200k_base", {**ranks, b"ab": 257}),
        )
    }
    monkeypatch.setattr(tiktoken.registry, "ENCODINGS", encodings)
    # Bypass the shared resolver cache so these vocabularies stay local to this test.
    resolver = tokenizer_resolver._resolve_tiktoken_encoding_or_default_cached
    monkeypatch.setattr(tokenizer_resolver, "_resolve_tiktoken_encoding_or_default_cached", resolver.__wrapped__)


async def _dispatch(step: str, **config: Any) -> dict[str, Any]:
    """Apply catalog defaults before invoking the actual registered adapter."""
    spec = registry.get_spec(step)
    values = spec.config_model.model_validate(config).model_dump()
    return await registry.get_adapter(step)(values, {})


@pytest.mark.parametrize(
    "count,percentage,reserve,budget,fits",
    [
        (4096, 50, None, 4096, True),
        (4097, 50, None, 4096, False),
        (4096, 50, 1000, 4096, True),
        (3193, 50, 5000, 3192, False),
        (1, 0, None, 0, False),
        (0, 0, None, 0, True),
        (8192, 100, None, 8192, True),
        (1, 100, 9999, 0, False),
        (1, 99.99, None, 8191, True),
    ],
)
async def test_context_budget(local_tokenizers, count, percentage, reserve, budget, fits):
    """The percentage and the explicit completion reserve both constrain the prompt."""
    options = {} if reserve is None else {"reserve_tokens": reserve}
    result = await _dispatch(
        "context_window_check", text=" token" * count, max_percentage=percentage, model="gpt-4", **options
    )
    assert result["token_count"] == count
    assert result["available_tokens"] == budget
    assert result["fits"] is fits
    assert result["excess_tokens"] == max(count - budget, 0)


async def test_encoding_overrides_model_and_unknown_model_preserves_fallback(local_tokenizers):
    """Only the second vocabulary merges the two bytes into a single token."""
    text = "ab"
    result = await _dispatch("context_window_check", text=text, encoding="o200k_base")
    assert result["token_count"] == 1
    assert result["encoding"] == "o200k_base"
    assert result["available_tokens"] == 7372
    for model in (None, "unknown-workflow-model"):
        legacy = await registry.get_adapter("context_window_check")({"model": model, "text": text}, {})
        assert legacy["context_limit"] == 8192
        assert legacy["token_count"] == 2
        assert legacy["encoding"] == "cl100k_base"


async def test_offline_tokenizer_has_labelled_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    result = await _dispatch("context_window_check", text="twelve chars", encoding="cl100k_base")
    assert result["token_count"] == 3
    assert result["approximate"] is True
    assert result["encoding"] is None


async def test_tokenizer_data_missing_does_not_leak_exception(monkeypatch):
    def offline(name):
        raise OSError("private token cache path")

    monkeypatch.setitem(sys.modules, "tiktoken", SimpleNamespace(get_encoding=offline))
    result = await _dispatch("context_window_check", text="test", encoding="cl100k_base")
    assert result["approximate"] is True
    assert result["token_count"] == 1
    assert "private" not in str(result)


async def test_invalid_explicit_encoding_does_not_switch_to_model_default(local_tokenizers):
    result = await _dispatch("context_window_check", text="hello", encoding="not-an-encoding")
    assert result["error"] == "invalid_encoding"
    assert result["fits"] is False


async def test_special_tokens_count_as_document_text(local_tokenizers):
    result = await _dispatch("context_window_check", text="<|endoftext|>", encoding="cl100k_base")
    assert result["token_count"] == len("<|endoftext|>")
    assert result["approximate"] is False


@pytest.mark.parametrize("setting", [{"reserve_tokens": -1}, {"max_percentage": 110}, {"max_percentage": "nan"}])
async def test_invalid_budget_fails_closed(setting):
    result = await registry.get_adapter("context_window_check")({"text": "hi", **setting}, {})
    assert result["error"] == "invalid_context_window_config"
    assert result["fits"] is False


async def test_default_readability_reports_fog_and_preserves_flesch_outputs():
    result = await _dispatch("eval_readability", text="The sun is up. The cat can run.")
    assert result["scores"]["gunning_fog"] == 1.6
    assert result["scores"]["flesch_kincaid"] == result["scores"]["flesch_kincaid_grade"]
    assert result["grade_level"] == round(result["scores"]["flesch_kincaid_grade"], 1)
    assert result["reading_ease"] == round(result["scores"]["flesch_reading_ease"], 1)
    assert "smog" not in result["scores"]


@pytest.mark.parametrize(
    "metric,expected",
    [
        ("ari", 4.71 * 14 / 4 + 0.5 * 4 - 21.43),
        ("coleman_liau", 0.0588 * 350 - 0.296 * 25 - 15.8),
        ("smog", 1.043 * 30**0.5 + 3.1291),
        ("gunning_fog", 0.4 * (4 + 25)),
    ],
)
async def test_one_metric_and_legacy_scores(metric, expected):
    """Use fourteen letters for character metrics and one polysyllable for syllable metrics."""
    text = "That kid ran away."
    if metric in {"smog", "gunning_fog"}:
        text = "The kid ran happily."
    result = await _dispatch("eval_readability", text=text, metrics=[metric])
    assert result["scores"][metric] == pytest.approx(round(expected, 2))
    assert set(result["scores"]) == {metric, "flesch_kincaid_grade", "flesch_reading_ease"}


@pytest.mark.parametrize("target,meets", [(3, False), (4, True), (5, True)])
async def test_grade_target_uses_reported_grade(target, meets):
    # Seven words, ten syllables. Flesch-Kincaid grade rounds to 4.0.
    text = "The happy camel can visit the farm."
    result = await _dispatch("eval_readability", text=text, metrics=["ari"], target_grade_level=target)
    assert result["target_grade_level"] == target
    assert result["meets_target"] is meets
    assert result["meets_target"] == (result["grade_level"] <= target)


async def test_dale_chall_uses_optional_evaluator_off_loop(monkeypatch):
    loop_thread = threading.get_ident()

    def score(text):
        assert threading.get_ident() != loop_thread
        assert text == "Simple text."
        return 4.123

    monkeypatch.setitem(sys.modules, "textstat", SimpleNamespace(dale_chall_readability_score=score))
    result = await _dispatch("eval_readability", text="Simple text.", metrics=["dale_chall"])
    assert result["scores"]["dale_chall"] == 4.12


async def test_unavailable_vocabulary_does_not_discard_other_scores(monkeypatch):
    monkeypatch.setitem(sys.modules, "textstat", None)
    result = await _dispatch("eval_readability", text="One sentence.", metrics=["dale_chall", "ari"])
    assert result["error"] == "readability_metric_unavailable"
    assert result["unavailable_metrics"] == ["dale_chall"]
    assert "ari" in result["scores"]
    assert "dale_chall" not in result["scores"]


async def test_non_catalog_metric_is_rejected_on_direct_dispatch():
    result = await registry.get_adapter("eval_readability")({"text": "Hi!", "metrics": ["unknown"]}, {})
    assert result == {"error": "invalid_readability_config", "scores": {}}


@pytest.mark.parametrize("model,percentage,expected", [("gpt-4o", 16.15, 20672), ("claude-3-sonnet", 0.29, 580)])
async def test_percentage_floor_does_not_drop_tokens_at_exact_decimal_boundaries(
    local_tokenizers, model, percentage, expected
):
    result = await _dispatch("context_window_check", model=model, text="Text", max_percentage=percentage)
    assert result["available_tokens"] == expected
