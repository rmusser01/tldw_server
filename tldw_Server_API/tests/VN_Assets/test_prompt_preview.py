from types import SimpleNamespace

import pytest
import tiktoken
from hypothesis import given, settings
from hypothesis import strategies as st
from requests import RequestException

from tldw_Server_API.app.core.VN_Assets import prompts as prompts_module
from tldw_Server_API.app.core.VN_Assets.prompts import (
    PromptBudgets,
    build_prompt_preview,
    estimate_prompt_tokens,
)

long_character = {
    "name": "Mira",
    "description": "curious archivist with silver hair " * 20,
    "personality": "patient, exacting, warm, observant " * 20,
    "scenario": "researching an abandoned orbital archive " * 20,
    "first_message": "Welcome back to the stacks. " * 20,
    "creator_notes": "Keep the same uniform silhouette. " * 20,
    "style_notes": "soft ink lines, brass accessories " * 20,
}

very_long_world_book = {
    "priority": 5,
    "summary": "The orbital archive contains layered districts, ceremonial doors, and old constellations. " * 40,
}


def test_prompt_preview_preserves_slot_and_style_before_world_book() -> None:
    preview = build_prompt_preview(
        character=long_character,
        world_book_entries=[very_long_world_book],
        pack_style="watercolor, consistent outfit",
        slot_template="full body sprite, happy expression",
        labels={"expression": "happy"},
        budgets=PromptBudgets(character=20, world_book=20, pack=20, slot=20, total=60),
    )

    assert "full body sprite" in preview.prompt
    assert "watercolor" in preview.prompt
    assert preview.omitted_source_counts["world_book"] > 0
    assert preview.warnings


def test_prompt_preview_is_deterministic_with_stable_label_ordering() -> None:
    labels_a = {"pose": "standing", "expression": "happy", "variant": 2}
    labels_b = {"variant": 2, "expression": "happy", "pose": "standing"}

    first = build_prompt_preview(
        character={"name": "Mira", "description": "Archivist"},
        world_book_entries=["Archive hallway"],
        pack_style="watercolor",
        slot_template="full body sprite",
        labels=labels_a,
    )
    second = build_prompt_preview(
        character={"description": "Archivist", "name": "Mira"},
        world_book_entries=["Archive hallway"],
        pack_style="watercolor",
        slot_template="full body sprite",
        labels=labels_b,
    )

    assert first.prompt == second.prompt
    assert "expression=happy" in first.prompt
    assert first.prompt.index("expression=happy") < first.prompt.index("pose=standing")
    assert first.prompt.index("pose=standing") < first.prompt.index("variant=2")


def test_negative_prompt_stays_separate_from_positive_pack_context() -> None:
    preview = build_prompt_preview(
        character=long_character,
        world_book_entries=[very_long_world_book],
        pack_scenario="moonlit archive reading room",
        pack_style="clean watercolor sprite sheet",
        negative_prompt="blurry, extra fingers, mismatched outfit",
        slot_template="waist-up sprite, thoughtful expression",
        labels={"expression": "thoughtful"},
        budgets=PromptBudgets(character=8, world_book=8, pack=40, slot=18, total=64),
    )

    assert "waist-up sprite" in preview.prompt
    assert "moonlit archive" in preview.prompt
    assert "clean watercolor" in preview.prompt
    assert "Negative prompt:" not in preview.prompt
    assert "blurry" in preview.negative_prompt
    assert preview.prompt.index("clean watercolor") < preview.prompt.index("Character name")
    assert preview.omitted_source_counts["character"] > 0
    assert preview.omitted_source_counts["world_book"] > 0


def test_long_pack_scenario_does_not_crowd_out_style_or_separate_negative_prompt() -> None:
    preview = build_prompt_preview(
        character={"name": "Mira"},
        world_book_entries=["Archive hallway"],
        pack_scenario="scenario detail " * 100,
        pack_style="watercolor, consistent outfit",
        negative_prompt="blurry, extra fingers",
        slot_template="sprite",
        labels={"expression": "happy"},
        budgets=PromptBudgets(character=4, world_book=4, pack=18, slot=12, total=40),
    )

    assert "watercolor" in preview.prompt
    assert "Negative prompt:" not in preview.prompt
    assert "blurry" not in preview.prompt
    assert "blurry" in preview.negative_prompt
    assert preview.omitted_source_counts["pack"] > 0


def test_prompt_preview_respects_total_token_budget() -> None:
    preview = build_prompt_preview(
        character=long_character,
        world_book_entries=[very_long_world_book],
        pack_scenario="archive ceremony " * 10,
        pack_style="watercolor, consistent outfit " * 10,
        slot_template="full body sprite, happy expression",
        labels={"expression": "happy", "pose": "front"},
        budgets=PromptBudgets(character=30, world_book=30, pack=30, slot=20, total=55),
    )

    assert estimate_prompt_tokens(preview.prompt) <= 55
    assert preview.token_estimates["total"] <= 55


def test_prompt_preview_reserves_separator_tokens_inside_total_budget() -> None:
    preview = build_prompt_preview(
        character={"name": "Mira"},
        world_book_entries=["Archive hallway"],
        pack_style="watercolor",
        slot_template="sprite",
        labels={"expression": "happy"},
        budgets=PromptBudgets(character=4, world_book=4, pack=4, slot=4, total=4),
    )

    assert estimate_prompt_tokens(preview.prompt) <= 4
    assert preview.token_estimates["total"] <= 4


def test_prompt_preview_handles_character_ceiling_separator_edge_case() -> None:
    preview = build_prompt_preview(
        character={},
        world_book_entries=[],
        pack_style="b",
        slot_template="a",
        labels={},
        budgets=PromptBudgets(character=0, world_book=0, pack=100, slot=100, total=2),
    )

    assert estimate_prompt_tokens(preview.prompt) <= 2
    assert preview.token_estimates["total"] <= 2


def test_estimate_prompt_tokens_prefers_available_token_encoder(monkeypatch) -> None:
    fake_encoder = SimpleNamespace(encode=lambda text: ["tok"] * 3)
    monkeypatch.setattr(
        prompts_module,
        "_get_prompt_token_encoder",
        lambda: fake_encoder,
        raising=False,
    )

    assert estimate_prompt_tokens("single-token-ish text") == 3


def test_token_encoder_request_error_uses_deterministic_fallback(monkeypatch) -> None:
    prompts_module._get_prompt_token_encoder.cache_clear()

    def fail_get_encoding(name: str) -> None:
        raise RequestException(f"offline token cache for {name}")

    monkeypatch.setattr(tiktoken, "get_encoding", fail_get_encoding)

    assert prompts_module._get_prompt_token_encoder() is None
    assert estimate_prompt_tokens("one two three four") == 5
    prompts_module._get_prompt_token_encoder.cache_clear()


def test_prompt_preview_reports_omissions_and_warnings_when_truncated() -> None:
    preview = build_prompt_preview(
        character=long_character,
        world_book_entries=[very_long_world_book],
        pack_style="watercolor",
        slot_template="sprite",
        labels={"expression": "neutral"},
        budgets=PromptBudgets(character=5, world_book=5, pack=5, slot=5, total=20),
    )

    assert preview.omitted_source_counts["character"] > 0
    assert preview.omitted_source_counts["world_book"] > 0
    assert preview.warnings
    assert any("truncated" in warning for warning in preview.warnings)


@pytest.mark.parametrize("source", ["winter " * 512, "🧩" * 512])
def test_nearly_full_prompt_has_bounded_encoder_work(monkeypatch, source: str) -> None:
    """A single remaining token must not cause retries proportional to the source."""
    calls: list[int] = []

    def encode(text: str) -> range:
        calls.append(len(text))
        return range(len(text))

    encoder = SimpleNamespace(encode=encode)
    monkeypatch.setattr(prompts_module, "_get_prompt_token_encoder", lambda: encoder)
    prefix = "an accumulated prefix"
    result = prompts_module._truncate_to_join_budget(source, 512, existing_parts=[prefix], total_budget=len(prefix) + 1)
    assert result == ("", len(source.strip()))
    assert len(calls) <= 8 * len(source).bit_length()


@pytest.mark.parametrize("fallback", [False, True])
def test_join_budget_preserves_unicode_sources_and_omission_diagnostics(monkeypatch, fallback: bool) -> None:
    encoder = None if fallback else tiktoken.get_encoding("cl100k_base")
    monkeypatch.setattr(prompts_module, "_get_prompt_token_encoder", lambda: encoder)
    preview = build_prompt_preview(
        character={"name": "Mira", "description": "🦊 föx and glow"},
        world_book_entries=["湖の風"],
        slot_template="Blue sky",
        pack_style="雪",
        negative_prompt="crowded, blur",
        budgets=PromptBudgets(slot=4, pack=7, character=8, world_book=12, total=18),
    )
    if fallback:
        expected = ["Slot template:", "Pack style: 雪", "Character name: Mira", "World book: 湖の風"]
        counts = [4, 4, 5, 4, 4, 17]
        omissions = [2, 0, 7, 0, 0]
    else:
        expected = ["Slot template: Blue", "Pack style: 雪", "Character name: Mira Description:", "World"]
        counts = [4, 6, 7, 1, 4, 18]
        omissions = [1, 0, 7, 8, 0]
    assert preview.prompt == "\n\n".join(expected)
    assert preview.negative_prompt == "crowded, blur"
    buckets = prompts_module.SOURCE_BUCKETS
    assert preview.token_estimates == dict(zip((*buckets, "total"), counts, strict=True))
    assert preview.omitted_source_counts == dict(zip(buckets, omissions, strict=True))
    assert preview.warnings == tuple(
        f"{bucket} truncated by {count} estimated tokens"
        for bucket, count in preview.omitted_source_counts.items()
        if count
    )


@pytest.mark.parametrize(
    ("source", "budget", "prefix", "remaining", "encoded", "fallback"),
    [
        ("abcdefghij", 4, "slot", 1, "", ""),
        ("🔥🔥🔥🔥", 5, "a slot", 2, "🔥", "🔥🔥🔥🔥"),
        ("icecream", 5, "a", 1, "ice", "icec"),
        ("おはようございます", 7, "slot", 6, "おはようござ", "おはようございます"),
        ("🏵️冬の夜", 7, "a", 3, "🏵", "🏵️冬の夜"),
        ("longword", 2, "x", 1, "long", "long"),
        ("abcdefghij" * 100, 110, "Original slot", 5, "abcdefghijabcdef", "abcdefghijabcdefghij"),
    ],
)
def test_joint_budget_keeps_single_word_cutoffs(
    monkeypatch: pytest.MonkeyPatch, source: str, budget: int, prefix: str, remaining: int, encoded: str, fallback: str
) -> None:
    for codec, expected in [(tiktoken.get_encoding("cl100k_base"), encoded), (None, fallback)]:
        monkeypatch.setattr(prompts_module, "_get_prompt_token_encoder", lambda codec=codec: codec)
        result, omitted = prompts_module._truncate_to_join_budget(
            source, budget, existing_parts=[prefix], total_budget=estimate_prompt_tokens(prefix) + remaining
        )
        assert result == expected
        assert omitted == estimate_prompt_tokens(source) - estimate_prompt_tokens(result)


@settings(max_examples=75, deadline=None)
@given(
    source=st.text(alphabet="abcd eé\n雪🎨🌙", min_size=1, max_size=90),
    bucket=st.integers(min_value=0, max_value=40),
    remaining=st.integers(min_value=0, max_value=32),
)
def test_fitted_prefix_respects_both_budgets(source: str, bucket: int, remaining: int) -> None:
    prefix = "Studio 雪"
    total = estimate_prompt_tokens(prefix) + remaining
    result, omitted = prompts_module._truncate_to_join_budget(
        source, bucket, existing_parts=[prefix], total_budget=total
    )
    assert " ".join(source.split()).startswith(result)
    assert estimate_prompt_tokens(result) <= bucket
    assert estimate_prompt_tokens(f"{prefix}\n\n{result}") <= total
    assert omitted == estimate_prompt_tokens(source) - estimate_prompt_tokens(result)


def test_joint_budget_drops_tied_word_prefixes_as_one_estimated_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prompts_module, "_get_prompt_token_encoder", lambda: None)
    # The final two prefixes both cost three tokens. The separator pushes the
    # longer prefix over the total, so the next smaller source budget is two.
    result = prompts_module._truncate_to_join_budget("abcdefgh x z", 8, existing_parts=["abcd"], total_budget=4)
    assert result == ("abcdefgh", 1)
