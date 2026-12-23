"""Deterministic deadline and fallback contracts for chunk-template patterns."""

from __future__ import annotations

import re
from configparser import ConfigParser
from types import SimpleNamespace

import pytest
import regex
from loguru import logger

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Chunking import regex_safety
from tldw_Server_API.app.core.Chunking.hierarchical.spans import compute_paragraph_spans
from tldw_Server_API.app.core.Chunking.templates import TemplateClassifier, TemplateProcessor


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> ConfigParser:
    values = ConfigParser()
    values["Chunking"] = {"regex_timeout_seconds": "0.125"}
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: values)
    monkeypatch.setattr(regex_safety, "_re2", None)
    return values


def test_deadline_interrupts_matching_and_discards_partial_results(settings, monkeypatch):
    """The fake matcher can only interrupt if it receives a deadline before doing work."""
    calls = []

    class InterruptingPattern:
        def search(self, text, *, timeout=None):
            calls.append(("search", timeout))
            if timeout:
                raise TimeoutError("private source")
            return re.search("Title", text)

        def sub(self, replacement, text, *, timeout=None):
            calls.append(("sub", timeout))
            if timeout:
                raise TimeoutError("private source")
            return text.replace("Title", replacement)

        def finditer(self, text, *, timeout=None):
            calls.append(("finditer", timeout))
            yield re.search("(Title)", text)
            if timeout:
                raise TimeoutError("private source")

    engine = SimpleNamespace(**vars(regex))
    engine.compile = lambda *_a, **_kw: InterruptingPattern()
    monkeypatch.setattr(regex_safety, "regex", engine, raising=False)
    processor = TemplateProcessor()
    text = "Title private source"
    logs = []
    sink = logger.add(logs.append, level="WARNING")
    try:
        removed = processor._remove_headers(text, {"patterns": ["^Title"]})
        sections = processor._extract_sections(text, {"pattern": "^(Title)"})
        score = TemplateClassifier.score(
            {"classifier": {"title_regex": "Title"}}, title=text, filename=None, url=None, media_type=None
        )
        spans = compute_paragraph_spans(text + "\nTitle", {"boundaries": [{"kind": "heading", "pattern": "Title"}]})
    finally:
        logger.remove(sink)
    assert calls == [("sub", 0.125), ("finditer", 0.125), ("search", 0.125), ("search", 0.125)]
    assert removed == text
    assert sections == {"text": text, "metadata": {"sections": []}}
    assert score == 0
    assert spans == [(0, len(text) + 6, "paragraph")]
    assert logs
    assert all("private source" not in str(entry) and "Title" not in str(entry) for entry in logs)
    assert all(entry.record["exception"] is None for entry in logs)


def test_positive_deadline_takes_precedence_over_optional_engine(settings, monkeypatch):
    calls = []

    def optional_compile(pattern, **kwargs):
        calls.append("untimed")
        return re.compile(pattern)

    def timed_compile(pattern, flags):
        matcher = regex.compile(pattern, flags)

        def search(text, *, timeout):
            calls.append(timeout)
            return matcher.search(text, timeout=timeout)

        return SimpleNamespace(search=search)

    monkeypatch.setattr(regex_safety, "_re2", SimpleNamespace(compile=optional_compile))
    engine = SimpleNamespace(**vars(regex))
    engine.compile = timed_compile
    monkeypatch.setattr(regex_safety, "regex", engine)
    assert regex_safety.safe_search(re.compile("^Heading"), "Heading")
    assert calls == [0.125]


@pytest.mark.parametrize("accept", [True, False])
def test_optional_engine_normalizes_implicit_unicode_without_losing_flags(settings, monkeypatch, accept):
    settings["Chunking"]["regex_timeout_seconds"] = "0"
    compiled = []

    def optional_compile(pattern, **kwargs):
        compiled.append(pattern)
        if not accept:
            raise ValueError("unsupported")
        return re.compile(pattern)

    monkeypatch.setattr(regex_safety, "_re2", SimpleNamespace(compile=optional_compile))
    assert regex_safety.safe_search(re.compile("Title"), "Title")
    assert regex_safety.safe_search(re.compile("^heading", re.I | re.M), "intro\nHeading")
    assert compiled == ["Title"]


def test_each_boundary_prepares_once_and_keeps_case_and_multiline(settings, monkeypatch):
    loads = []

    def load():
        loads.append("read")
        return settings

    monkeypatch.setattr(config, "load_comprehensive_config", load)
    rules = {"boundaries": [{"kind": "part", "pattern": "^part", "flags": "im"}]}
    assert compute_paragraph_spans("Preface\nPART I\nbody\n", rules) == [
        (0, 8, "paragraph"),
        (8, 15, "part"),
        (15, 20, "paragraph"),
    ]
    assert loads == ["read"]


def test_ordinary_templates_keep_original_offsets_flags_and_captures(settings):
    processor = TemplateProcessor()
    text = "Cover\n# Intro\nText\n# Two"
    assert processor._remove_headers(text, {"patterns": ["^# .*"]}) == "Cover\n\nText\n"
    assert processor._extract_sections(text, {})["metadata"]["sections"] == [
        {"title": "Intro", "position": 6},
        {"title": "Two", "position": 19},
    ]
    assert processor._extract_sections(text, {"pattern": "^Text"})["metadata"]["sections"] == [
        {"title": "Text", "position": 14}
    ]
    score = TemplateClassifier.score(
        {"classifier": {"filename_regex": r"\.MD$", "title_regex": "^TITLE", "url_regex": "HOST"}},
        filename="note.md",
        title="Title",
        url="https://host",
        media_type=None,
    )
    assert score == 0.5


def test_failed_engine_setup_skips_only_the_affected_rule(settings, monkeypatch):
    calls = []

    def compile_rule(pattern, flags):
        calls.append(pattern)
        if pattern == "^Skip":
            raise regex.error("private reason")
        return regex.compile(pattern, flags)

    engine = SimpleNamespace(**vars(regex))
    engine.compile = compile_rule
    monkeypatch.setattr(regex_safety, "regex", engine, raising=False)
    spans = compute_paragraph_spans(
        "Skip\nKeep\n",
        {"boundaries": [{"kind": "first", "pattern": "^Skip"}, {"kind": "second", "pattern": "^Keep"}]},
    )
    assert spans == [(0, 5, "paragraph"), (5, 10, "second")]
    assert calls == ["^Skip", "^Keep"]


@pytest.mark.parametrize("value", ["bad", "nan", "inf", "-1"])
def test_invalid_setting_does_not_disable_match_deadline(settings, monkeypatch, value):
    settings["Chunking"]["regex_timeout_seconds"] = value
    timeouts = []

    def search(text, *, timeout):
        timeouts.append(timeout)
        return re.search("Heading", text)

    engine = SimpleNamespace(**vars(regex))
    engine.compile = lambda *_args: SimpleNamespace(search=search)
    monkeypatch.setattr(regex_safety, "regex", engine, raising=False)
    assert regex_safety.safe_search(re.compile("Heading"), "Heading")
    assert timeouts == [2.0]
