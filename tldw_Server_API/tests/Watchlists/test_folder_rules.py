"""Smart Folder previews and membership must share three-valued matching."""

from __future__ import annotations

import weakref
from typing import Any
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.smart_folders import Rule
from tldw_Server_API.app.core.Watchlists import folder_rules
from tldw_Server_API.app.core.Watchlists.folder_rules import evaluate

pytestmark = pytest.mark.unit
SOURCE = "7b108647-551c-4a7a-8e36-8589ed036db5"


def _predicate(field: str, operator: str, value: str) -> dict[str, Any]:
    """Build the same JSON payload as a folder editor."""
    return {"type": "predicate", "field": field, "operator": operator, "value": value}


def _group(operator: str, *children: dict[str, Any]) -> dict[str, Any]:
    """Keep child order so reasons can be traced to the original rule."""
    return {"type": "group", "operator": operator, "children": list(children)}


@pytest.mark.parametrize("nested", [False, True])
def test_evaluation_releases_entry_after_decision(nested: bool) -> None:
    """Holding the explanation must not retain article fields until cyclic collection."""

    class Entry(dict[str, str]):
        """Make the retained fields weak-referenceable for this test."""

    leaf = _predicate("title", "contains", "topic")
    rule = Rule.model_validate(_group("and", leaf, leaf) if nested else leaf)
    entry = Entry(title="topic", content="a retained article")
    reference = weakref.ref(entry)
    decision = evaluate(rule, entry)
    del entry
    assert decision.truth is True
    assert reference() is None


def test_missing_author_under_not_stays_unknown() -> None:
    """An absent author cannot authorize membership through negation."""
    missing = _group("not", _predicate("author", "contains", "Ada"))
    fields = {"title": "Programming notes"}
    decision = evaluate(Rule.model_validate(missing), fields)
    assert decision.truth is None
    rule = _group("or", missing, _predicate("title", "contains", "programming"))
    result = evaluate(Rule.model_validate(rule), fields)
    assert result.truth is True and not result.pending


@pytest.mark.parametrize(
    ("field", "operator", "value", "fields", "expected"),
    [
        ("title", "contains", "STRASSE", {"title": "Die Straße"}, True),
        ("summary", "equals", "CAFE\u0301", {"summary": "café"}, True),
        ("content", "phrase", "ice cap", {"content": "An ICE CAP!"}, True),
        ("content", "phrase", "ice cap", {"content": "ice caps"}, False),
        ("content", "phrase", "x.y", {"content": "xay"}, False),
        ("url", "prefix", "https://Example", {"url": "HTTPS://example.org"}, True),
        ("url", "suffix", "/climate", {"url": "https://example.org/climate?"}, False),
        ("title", "regex", r"^étude\s+\d+$", {"title": "ÉTUDE 42"}, True),
        ("tags", "contains", "NEWS", {"tags_json": '["News","Updates"]'}, True),
        ("tags", "contains", "News", {"tags": ["newspaper"]}, False),
        ("tags", "contains", "News", {"tags_json": "[]"}, False),
        ("source_uid", "equals", SOURCE, {"source_uid": UUID(SOURCE)}, True),
        ("source_uid", "equals", SOURCE, {"source_uid": "8b108647-551c-4a7a-8e36-8589ed036db5"}, False),
    ],
)
def test_retained_fields(field: str, operator: str, value: str, fields: dict[str, Any], expected: bool) -> None:
    """A saved and reloaded rule has the same field and operator semantics."""
    payload = _predicate(field, operator, value)
    rule = Rule.model_validate_json(Rule.model_validate(payload).model_dump_json())
    assert rule.model_dump(mode="json") == payload
    assert evaluate(rule, fields).truth is expected


@pytest.mark.parametrize(
    ("operator", "published", "expected"),
    [
        ("before", "2026-01-01T00:30:00+01:00", True),
        ("after", "2025-12-31T21:30:00-03:00", True),
        ("after", "2026-01-01T00:00:00Z", False),
        ("on_or_before", "Wed, 31 Dec 2025 19:00:00 -0500", True),
        ("on_or_after", "2025-12-31T19:00:00-05:00", True),
    ],
)
def test_published_time_zones(operator: str, published: str, expected: bool) -> None:
    """Compare instants, including RFC 822 dates retained from RSS feeds."""
    rule = Rule.model_validate(_predicate("published_at", operator, "2026-01-01T00:00:00Z"))
    assert evaluate(rule, {"published_at": published}).truth is expected


def test_publication_utc_overflow_under_not_is_unknown() -> None:
    """An RFC date outside the UTC datetime range cannot supply a negative match."""
    rule = Rule.model_validate(_group("not", _predicate("published_at", "before", "2026-01-01T00:00:00Z")))
    decision = evaluate(rule, {"published_at": "Fri, 31 Dec 9999 23:59:59 -0100"})
    assert decision.truth is None and decision.reasons[0].issue == "missing"


@pytest.mark.parametrize(
    ("predicate", "fields"),
    [
        (_predicate("content", "contains", "topic"), {"content": "  "}),
        (_predicate("source_uid", "equals", SOURCE), {"source_id": 5}),
        (_predicate("source_uid", "equals", SOURCE), {"source_uid": "unknown"}),
        (_predicate("tags", "contains", "n"), {"tags_json": "invalid"}),
        (_predicate("tags", "contains", "n"), {"tags_json": "[42]"}),
        (_predicate("published_at", "before", "2026-01-01T00:00:00Z"), {"published_at": "unknown"}),
    ],
)
def test_invalid_retained_values_do_not_match_by_negation(predicate: dict[str, Any], fields: dict[str, Any]) -> None:
    """A bad or absent field is different from a definitive miss."""
    assert evaluate(Rule.model_validate(_group("not", predicate)), fields).truth is None


def test_metadata_has_to_be_retained_before_use() -> None:
    """Even a supplied unverified field cannot enable unsupported selectors."""
    fields = {"language": "en", "author": "Ada", "categories": ["climate"]}
    group = _group("or", *[_predicate(key, "contains", "a") for key in fields])
    rule = Rule.model_validate(_group("not", group))
    assert rule.unavailable_fields() == set(fields)
    decision = evaluate(rule, fields)
    assert decision.truth is None
    assert [reason.issue for reason in decision.reasons] == ["unavailable"] * 3


@pytest.mark.parametrize(("operator", "expected"), [("or", True), ("and", False)])
def test_short_circuit_and_private_reasons(operator: str, expected: bool) -> None:
    """Reasons identify evaluated clauses without persisting text or patterns."""
    yes = _predicate("title", "contains", "topic")
    no = _predicate("url", "regex", "other")
    first, second = (no, yes) if expected else (yes, no)
    rule = Rule.model_validate(_group(operator, first, second, _predicate("content", "contains", "abc")))
    decision = evaluate(rule, {"title": "secret topic", "url": "private"})
    assert decision.truth is expected and not decision.pending
    assert [(r.path, r.field, r.operator, r.truth) for r in decision.reasons] == [
        ((0,), first["field"], first["operator"], not expected),
        ((1,), second["field"], second["operator"], expected),
    ]
    assert all(value not in decision.model_dump_json() for value in ("secret", "private", "topic", "other"))


@pytest.mark.parametrize(
    "payload",
    [
        _group("or"),
        _group("not", _predicate("title", "contains", "a"), _predicate("title", "contains", "b")),
        _predicate("title", "contains", "  "),
        _predicate("title", "regex", "x" * 1001),
        _predicate("title", "regex", "(?d)topic"),
        _predicate("title", "regex", "x{10000}"),
        _predicate("source_uid", "equals", "2"),
        _predicate("source_uid", "contains", SOURCE),
        _predicate("tags", "before", "2026-01-01T00:00:00Z"),
        _predicate("published_at", "after", "2026-01-01T00:00:00"),
        _predicate("published_at", "after", "not a date"),
        _predicate("title", "semantic", "topic"),
        {"type": "semantic", "value": "topic"},
        {**_predicate("title", "contains", "Ada"), "provider": "remote"},
    ],
)
def test_invalid_rule_cannot_be_created(payload: dict[str, Any]) -> None:
    """Do not let malformed rules or provider controls reach background work."""
    with pytest.raises(ValidationError):
        Rule.model_validate(payload)


@pytest.mark.integration
@pytest.mark.parametrize("pattern", ["[", "(?x)a{1 0 0 0}", "(?ix:a{1 0 0 0})"])
def test_invalid_pattern_returns_422(pattern: str) -> None:
    """Validate every branch, including counts split by verbose regex syntax."""
    app = FastAPI()

    @app.post("/")
    def preview(rule: Rule) -> bool | None:
        return evaluate(rule, {"title": "topic"}).truth

    payload = _group("or", _predicate("title", "contains", "topic"), _predicate("url", "regex", pattern))
    with TestClient(app) as client:
        assert client.post("/", json=payload).status_code == 422
        assert client.post("/", json=payload["children"][0]).json() is True


def test_limits_across_sibling_groups_and_nested_negations() -> None:
    """Count all predicates across branches and every node on a path."""
    leaf = _predicate("title", "contains", "topic")
    half = _group("and", *[leaf] * 32)
    Rule.model_validate(_group("or", half, half))
    with pytest.raises(ValidationError):
        Rule.model_validate(_group("or", half, half, leaf))
    tree = leaf
    for _ in range(7):
        tree = _group("not", tree)
    Rule.model_validate(tree)
    with pytest.raises(ValidationError):
        Rule.model_validate(_group("not", tree))


def test_regex_timeout_under_not_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the engine to time out without depending on machine speed."""
    monkeypatch.setattr(folder_rules, "REGEX_TIMEOUT_SECONDS", 0.0)
    rule = Rule.model_validate(_group("not", _predicate("title", "regex", "topic")))
    decision = evaluate(rule, {"title": "a long article"})
    assert decision.truth is None and decision.reasons[0].issue == "timeout"


def test_entry_budget_is_shared_across_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the article budget expires, later clauses stay unknown."""
    clock = iter((0.0, 0.0, 0.0, 1.0))
    monkeypatch.setattr(folder_rules, "monotonic", lambda: next(clock, 1.0))
    first = _predicate("title", "contains", "topic")
    second = _group("not", _predicate("content", "regex", "else"))
    decision = evaluate(Rule.model_validate(_group("and", first, second)), {"title": "topic", "content": "text"})
    assert decision.truth is None and decision.reasons[-1].issue == "timeout"


def test_last_predicate_cannot_admit_a_match_after_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Discard a result even when the final comparison itself exhausted the budget."""
    clock = iter((0.0, 0.0, 1.0))
    monkeypatch.setattr(folder_rules, "monotonic", lambda: next(clock, 1.0))
    rule = Rule.model_validate(_predicate("content", "contains", "topic"))
    decision = evaluate(rule, {"content": "Topic"})
    assert decision.truth is None and decision.reasons[0].issue == "timeout"


@given(
    st.recursive(
        st.sampled_from(["title", "content", "summary"]),
        lambda node: st.one_of(st.tuples(st.just("not"), node), st.tuples(st.sampled_from(["and", "or"]), node, node)),
        max_leaves=6,
    )
)
def test_nested_missing_fields_obey_three_valued_logic(tree: Any) -> None:
    """Compare generated trees with independent min/max truth tables."""

    def build(node: Any) -> tuple[dict[str, Any], int]:
        """Use -1, 0 and +1 for false, unknown and true."""
        if isinstance(node, str):
            return _predicate(node, "contains", "topic"), {"title": 1, "content": -1, "summary": 0}[node]
        operator, *children = node
        predicates, values = zip(*(build(child) for child in children), strict=True)
        truth = {"not": -values[0], "or": max(values), "and": min(values)}[operator]
        return _group(operator, *predicates), truth

    payload, expected = build(tree)
    decision = evaluate(Rule.model_validate(payload), {"title": "Topic", "content": "Other"})
    assert decision.truth is {-1: False, 0: None, 1: True}[expected]
