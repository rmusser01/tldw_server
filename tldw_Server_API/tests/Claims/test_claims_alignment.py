from collections import Counter
from difflib import SequenceMatcher
from math import ceil

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Claims_Extraction import alignment
from tldw_Server_API.app.core.Claims_Extraction.alignment import align_claim, align_claim_span


@pytest.mark.unit
def test_align_claim_span_exact_mode():
    text = "Alpha Beta Gamma."
    result = align_claim(text, "Beta", mode="exact")
    assert result is not None
    assert result.method == "exact"
    assert result.score == pytest.approx(1.0)
    assert text[result.span[0] : result.span[1]] == "Beta"

    span = align_claim_span(text, "Beta", mode="exact")
    assert span is not None
    assert text[span[0] : span[1]] == "Beta"


@pytest.mark.unit
def test_align_claim_span_whitespace_normalized():
    text = "Alpha  Beta\nGamma"
    span = align_claim_span(text, "Alpha Beta Gamma", mode="exact")
    assert span is not None
    assert "Alpha" in text[span[0] : span[1]]


@pytest.mark.unit
def test_align_claim_span_fuzzy_handles_hyphen_variants():
    text = "state-of-the-art systems are common."
    span = align_claim_span(text, "state of the art systems", mode="fuzzy", threshold=0.6)
    assert span is not None
    assert "state-of-the-art" in text[span[0] : span[1]]


@pytest.mark.unit
def test_align_claim_span_unmatched_returns_none():
    text = "Completely unrelated sentence."
    assert align_claim_span(text, "Different claim", mode="exact") is None


@pytest.mark.unit
def test_align_claim_span_off_mode_disables_alignment():
    text = "Alpha Beta"
    assert align_claim_span(text, "Alpha", mode="off") is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "claim"),
    [
        ("Привет-мир это тест.", "Привет мир это тест"),
        ("Γειά-σου κόσμε", "Γειά σου κόσμε"),
        ("東京-大学は有名です", "東京 大学は有名です"),
    ],
)
def test_align_claim_span_fuzzy_handles_unicode_scripts_with_hyphen_variants(text: str, claim: str):
    span = align_claim_span(text, claim, mode="fuzzy", threshold=0.6)
    assert span is not None
    assert text[span[0] : span[1]]


@pytest.mark.unit
def test_align_claim_span_fuzzy_handles_segmented_non_spaced_script_query():
    text = "東京大学は有名です"
    span = align_claim_span(text, "東京 大学 は 有名 です", mode="fuzzy", threshold=0.6)
    assert span is not None
    assert text[span[0] : span[1]] == text


@pytest.mark.unit
def test_align_claim_exact_mode_uses_unicode_casefold_for_normalized_exact():
    text = "Straße ist lang."
    result = align_claim(text, "STRASSE IST LANG.", mode="exact")
    assert result is not None
    assert result.method == "normalized_exact"
    assert text[result.span[0] : result.span[1]] == "Straße ist lang."


@pytest.mark.unit
def test_align_claim_fuzzy_rejects_character_level_near_matches_without_token_overlap():
    text = "alpha beta gamma"
    span = align_claim_span(text, "alphx bety gammz", mode="fuzzy", threshold=0.75)
    assert span is None


@pytest.mark.unit
def test_align_claim_fuzzy_handles_simple_plural_variants():
    text = "Cats chase mice quickly near houses."
    result = align_claim(
        text,
        "cat chase mouse quickly near house",
        mode="fuzzy",
        threshold=0.75,
    )
    assert result is not None
    assert result.method == "fuzzy"
    assert text[result.span[0] : result.span[1]].startswith("Cats chase mice quickly near houses")


@pytest.mark.unit
def test_align_claim_fuzzy_handles_large_intervening_token_window():
    text = "alpha one two three beta"
    span = align_claim_span(text, "alpha beta", mode="fuzzy", threshold=0.75)
    assert span is not None
    assert text[span[0] : span[1]] == "alpha one two three beta"


@pytest.mark.unit
def test_align_claim_fuzzy_rejects_extreme_intervening_token_window():
    text = "alpha " + " ".join(f"tok{i}" for i in range(120)) + " beta"
    span = align_claim_span(text, "alpha beta", mode="fuzzy", threshold=0.75)
    assert span is None


@pytest.mark.unit
def test_align_claim_fuzzy_prefers_tight_partial_overlap_span():
    text = "Findings consistent with degenerative disc disease at L5-S1."
    span = align_claim_span(text, "mild degenerative disc disease", mode="fuzzy", threshold=0.75)
    assert span is not None
    assert text[span[0] : span[1]] == "degenerative disc disease"


@pytest.mark.unit
def test_align_claim_fuzzy_splits_letter_digit_boundaries():
    text = "Findings consistent with degenerative disc disease at L5-S1."
    span = align_claim_span(
        text,
        "degenerative disc disease at L 5 S 1",
        mode="fuzzy",
        threshold=0.75,
    )
    assert span is not None
    assert text[span[0] : span[1]] == "degenerative disc disease at L5-S1"


@pytest.mark.unit
def test_align_claim_fuzzy_does_not_stem_singular_s_endings():
    text = "news update today"
    span = align_claim_span(text, "new update today", mode="fuzzy", threshold=1.0)
    assert span is None


@pytest.mark.unit
def test_align_claim_fuzzy_handles_mixed_script_token_boundaries():
    text = "AcmeБета launched today."
    span = align_claim_span(text, "Acme Бета launched", mode="fuzzy", threshold=0.75)
    assert span is not None
    assert text[span[0] : span[1]] == "AcmeБета launched"


def _exhaustive_span(source, claim, threshold):
    """Original width-first scoring, independently recomputed for every window."""
    tokens = alignment._extract_source_tokens_with_offsets(source)
    words = [token for token, _, _ in tokens]
    query = [token for token, _, _ in alignment._extract_word_tokens_with_offsets(claim)]
    if not words or not query:
        return None
    source_set, query_set = set(words), set(query)
    words = [alignment._normalize_token(token, counterpart_tokens=query_set) for token in words]
    query = [alignment._normalize_token(token, counterpart_tokens=source_set) for token in query]
    threshold = max(0.0, min(1.0, threshold))
    minimum = max(1, ceil(len(query) * threshold))
    maximum = min(len(tokens), max(64, len(query) * 8))
    best = None
    for width in range(minimum, maximum + 1):
        for start in range(len(tokens) - width + 1):
            window = words[start : start + width]
            overlap = sum((Counter(query) & Counter(window)).values())
            if overlap < int(len(query) * threshold):
                continue
            blocks = SequenceMatcher(None, window, query, autojunk=False).get_matching_blocks()
            score = max(overlap, sum(block.size for block in blocks)) / len(query)
            if best is None or score > best.score:
                span = (tokens[start][1], tokens[start + width - 1][2])
                best = alignment.AlignmentResult(span, "fuzzy", score)
    return best if best is not None and best.score >= threshold else None


_WORDS = st.sampled_from(["cat", "CATS", "new", "news", "dog", "dogs", "東京", "мир", "β", "Straße", "X2"])


@pytest.mark.unit
@given(
    source=st.lists(_WORDS, max_size=12).map(" – ".join),
    claim=st.lists(_WORDS, max_size=7).map(" ".join),
    threshold=st.one_of(st.sampled_from([0.0, 0.5, 2 / 3, 0.75, 1.0]), st.floats(-0.1, 1.1)),
)
@example(source="cats cat dog dog cat", claim="dog cat cat", threshold=1.0)
@example(source="a x b a b a b", claim="b a", threshold=0.5)
@example(source="dog " + "x " * 63 + "cat dog", claim="cat dog", threshold=0.75)
@example(source="a b", claim="X Y", threshold=0.0)
def test_fuzzy_span_matches_exhaustive_windows(source, claim, threshold):
    assert alignment._fuzzy_token_span(source, claim, threshold) == _exhaustive_span(source, claim, threshold)


@pytest.mark.unit
def test_thousand_token_near_match_avoids_sequence_matching_and_counter_intersections(monkeypatch):
    counts = Counter()

    class CountingCounter(Counter):
        def __and__(self, other):
            counts["intersections"] += 1
            return super().__and__(other)

    class CountingMatcher(SequenceMatcher):
        def get_matching_blocks(self):
            counts["matching_blocks"] += 1
            return super().get_matching_blocks()

    monkeypatch.setattr(alignment, "Counter", CountingCounter)
    monkeypatch.setattr(alignment, "SequenceMatcher", CountingMatcher, raising=False)
    match = "amber blue cyan pink white green black"
    source = "noise " * 500 + match + " noise" * 493
    result = align_claim(source, "black amber pink blue green white cyan red", threshold=0.75)
    start = source.index(match)
    assert result == alignment.AlignmentResult((start, start + len(match)), "fuzzy", 7 / 8)
    assert counts == {}
