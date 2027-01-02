"""Behavioral contracts for local prompt improvement."""

from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.Prompt_Management.prompt_studio.prompt_improver import (
    ImprovementStrategy,
    PromptImprover,
)


@pytest.mark.parametrize(
    ("strategy", "source", "expected"),
    [
        (ImprovementStrategy.FORMALIZE, "plz return input for u", "please return input for you"),
        (ImprovementStrategy.SPECIFICITY, "edit document then do it", "edit document then perform the target item"),
        (ImprovementStrategy.CLARITY, "Read MyURL and {{UserName}}", "Please Read MyURL and {{UserName}}"),
        (ImprovementStrategy.SIMPLIFY, "utilize preutilized", "use preutilized"),
    ],
)
def test_only_intended_words_change(strategy, source, expected):
    result = PromptImprover(None).improve(source, strategy)
    assert result.original_prompt == source
    assert result.strategy == strategy
    assert result.improved_prompt == expected


@pytest.mark.parametrize(
    "strategy",
    [
        ImprovementStrategy.CLARITY,
        ImprovementStrategy.SPECIFICITY,
        ImprovementStrategy.FORMALIZE,
        ImprovementStrategy.SIMPLIFY,
    ],
)
def test_do_not_rewrite_examples_variables_or_identifiers(strategy):
    literals = """{{ u }} ${it} {maybe} data.it /ok/path file-u.txt CustomerID
`hey u do it` "maybe utilize u" 'do something'
```
plz do it maybe utilize
```
Examples:
Input: hey u
Output: maybe do it or utilize"""
    assert literals in PromptImprover(None).improve("plz maybe do it and utilize " + literals, strategy).improved_prompt


@pytest.mark.parametrize(
    ("left", "right", "threshold", "expected"),
    [
        ("cat", "sun", 1.0, False),
        ("  Straße", "STRASSE ", 1.0, True),
        ("kitten", "sitten", 0.9, False),
        ("kitten", "sitten", 0.8, True),
        ("  ", "", 0.0, False),
        ("", "test", 0.0, False),
        (None, "test", 0.5, False),
        (14, 14, 0.5, False),
    ],
)
def test_fuzzy_comparison(left, right, threshold, expected):
    compare = PromptImprover(None).fuzzy_compare_outputs
    assert compare({"text": left}, {"text": right}, threshold) is expected
    assert not compare({}, {"text": right}, threshold)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan")])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        PromptImprover(None).fuzzy_compare_outputs({"text": "a"}, {"text": "a"}, threshold)


@pytest.mark.parametrize(
    ("strategy", "field", "first", "second"),
    [
        (ImprovementStrategy.SPECIFICITY, "context", {"task": "edit"}, {"task": "read"}),
        (ImprovementStrategy.ADD_EXAMPLES, "examples", [{"input": "a"}], [{"input": "b"}]),
        (ImprovementStrategy.ADD_CONSTRAINTS, "constraints", ["short"], ["long"]),
    ],
)
def test_cache_reuses_analysis_and_isolates_inputs_and_mutable_results(strategy, field, first, second):
    improver = PromptImprover(None, enable_cache=True)
    with patch.object(improver, "analyze", wraps=improver.analyze) as analyze:
        result = improver.improve("Read", strategy, **{field: first})
        result.improvements_made.clear()
        again = improver.improve("Read", strategy, **{field: first})
        assert analyze.call_count == 2  # before and after the first rewrite
        assert again.improvements_made
        changed = improver.improve("Read", strategy, **{field: second})
        assert changed.improved_prompt != again.improved_prompt
        assert analyze.call_count == 4


def test_auto_cache_is_bounded_and_clearable():
    improver = PromptImprover(None, enable_cache=True)
    with patch.object(improver, "_apply_strategy", wraps=improver._apply_strategy) as apply:
        improver.improve("Keep")
        improver.improve("Keep")
        assert apply.call_count == 1
        for index in range(improver.CACHE_LIMIT + 1):
            improver.improve(f"Other {index}")
        assert improver.cache is not None
        assert len(improver.cache) == improver.CACHE_LIMIT
        improver.clear_cache()
        assert not improver.cache
        improver.improve("Keep")
        assert apply.call_count == improver.CACHE_LIMIT + 3


def test_non_json_context_can_still_be_used_without_caching():
    improver = PromptImprover(None, enable_cache=True)
    result = improver.improve("Read", ImprovementStrategy.SPECIFICITY, context={"task": "edit", "extra": object()})
    assert "edit" in result.improved_prompt
    assert not improver.cache


def test_recently_used_result_survives_eviction(monkeypatch):
    improver = PromptImprover(None, enable_cache=True)
    monkeypatch.setattr(improver, "CACHE_LIMIT", 2)
    with patch.object(improver, "_apply_strategy", wraps=improver._apply_strategy) as apply:
        for prompt in ("First", "Second", "First", "Third", "First"):
            improver.improve(prompt)
        assert apply.call_count == 3
        improver.improve("Second")
        assert apply.call_count == 4


def test_cache_respects_policy_changes_and_disabled_state():
    improver = PromptImprover(None, enable_cache=True, enable_chain_of_thought=False)
    strategy = ImprovementStrategy.CHAIN_OF_THOUGHT
    assert improver.improve("Read", strategy).improved_prompt == "Read"
    improver.enable_chain_of_thought = True
    assert improver.improve("Read", strategy).improved_prompt != "Read"
    uncached = PromptImprover(None)
    with patch.object(uncached, "analyze", wraps=uncached.analyze) as analyze:
        uncached.improve("Read")
        uncached.improve("Read")
        assert analyze.call_count == 4


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"subject": "ABC", "score": 2}, {"score": 2, "subject": "ABC"}),
        (["ABC", 2], ("ABC", 2)),
        ({"1": "ABC"}, {1: "ABC"}),
    ],
)
def test_cache_preserves_rendered_example_values(first, second):
    improver = PromptImprover(None, enable_cache=True)
    strategy = ImprovementStrategy.ADD_EXAMPLES
    for value in (first, second, first):
        result = improver.improve("Read", strategy, examples=[{"input": value}])
        assert f"Input: {value}\n" in result.improved_prompt
