from __future__ import annotations

import json
from pathlib import Path

import pytest

import tldw_Server_API.app.core.Chat.validate_dictionary as validate_module
from tldw_Server_API.app.core.Chat.chat_dictionary import parse_user_dict_markdown_file
from tldw_Server_API.app.core.Chat.validate_dictionary import validate_dictionary
from tldw_Server_API.app.core.Templating.template_renderer import TemplateContext, render

pytestmark = pytest.mark.unit


def _mk(payload_entries):


    return {"name": "test", "entries": payload_entries}


def test_schema_invalid_missing_entries_warns():


    res = validate_dictionary({"name": "x"}, schema_version=1)
    assert any(w.get("code") == "schema_invalid" and w.get("field") == "entries" for w in res.warnings)


def test_regex_invalid_is_caught():


    payload = _mk([{"type": "regex", "pattern": "(unclosed", "replacement": "x"}])
    res = validate_dictionary(payload)
    assert any(e.get("code") == "regex_invalid" for e in res.errors)


def test_regex_unsafe_nested_quantifiers():


    payload = _mk([{"type": "regex", "pattern": "(a+)+$", "replacement": "x"}])
    res = validate_dictionary(payload)
    assert any(e.get("code") == "regex_unsafe" for e in res.errors)


def test_template_forbidden_construct():


    payload = _mk([{"type": "literal", "pattern": "hello", "replacement": "{% for x in y %}hi{% endfor %}"}])
    res = validate_dictionary(payload)
    assert any(e.get("code") == "template_forbidden_construct" for e in res.errors)


def test_template_expensive_operator_forbidden():


    payload = _mk([{"type": "literal", "pattern": "hello", "replacement": "{{ 'x' * 100 }}"}])
    res = validate_dictionary(payload)
    assert any(e.get("code") == "template_forbidden_construct" for e in res.errors)


def test_template_arbitrary_method_call_forbidden():


    payload = _mk([{"type": "literal", "pattern": "hello", "replacement": "{{ obj.public_method() }}"}])
    res = validate_dictionary(payload)
    assert any(e.get("code") == "template_forbidden_construct" for e in res.errors)


def test_template_unknown_function_weather_marked_external():


    payload = _mk([{"type": "literal", "pattern": "w", "replacement": "{{ weather('Boston') }}"}])
    res = validate_dictionary(payload)
    assert any(e.get("code") == "template_external_calls_disabled" for e in res.errors)


def test_probability_out_of_range():


    payload = _mk([{"type": "literal", "pattern": "x", "replacement": "y", "probability": 2.0}])
    res = validate_dictionary(payload)
    assert any(e.get("code") == "probability_out_of_range" for e in res.errors)


def test_duplicate_pattern_detected():


    payload = _mk([
        {"type": "literal", "pattern": "x", "replacement": "a"},
        {"type": "literal", "pattern": "x", "replacement": "b"},
    ])
    res = validate_dictionary(payload)
    assert any(e.get("code") == "duplicate_pattern" for e in res.errors)


def test_unknown_schema_version_is_schema_invalid_error():


    payload = _mk([{"type": "literal", "pattern": "x", "replacement": "y"}])
    res = validate_dictionary(payload, schema_version=999)
    assert res.ok is False
    assert any(e.get("code") == "schema_invalid" and e.get("field") == "schema_version" for e in res.errors)


def test_partial_reason_max_entries(monkeypatch):


    monkeypatch.setenv("CHAT_DICT_VALIDATE_MAX_ENTRIES", "1")
    payload = _mk([
        {"type": "literal", "pattern": "x1", "replacement": "a"},
        {"type": "literal", "pattern": "x2", "replacement": "b"},
    ])
    res = validate_dictionary(payload)
    assert res.partial is True
    assert res.partial_reason == "max_entries"


def test_partial_reason_timeout(monkeypatch):


    monkeypatch.setenv("CHAT_DICT_VALIDATE_TIMEOUT_MS", "1")
    payload = _mk([
        {"type": "literal", "pattern": "x1", "replacement": "a"},
        {"type": "literal", "pattern": "x2", "replacement": "b"},
    ])

    values = iter([0.0, 0.0, 2.0, 2.0, 2.0, 2.0])

    def fake_perf_counter():
        try:
            return next(values)
        except StopIteration:
            return 2.0

    monkeypatch.setattr(validate_module.time, "perf_counter", fake_perf_counter)
    res = validate_dictionary(payload)
    assert res.partial is True
    assert res.partial_reason == "timeout"


def test_strict_promotes_template_unknown_function_warning_to_error():


    payload = _mk([{"type": "literal", "pattern": "x", "replacement": "{{ custom_fn('v') }}"}])

    non_strict = validate_dictionary(payload, strict=False)
    assert any(w.get("code") == "template_unknown_function" for w in non_strict.warnings)
    assert not any(e.get("code") == "template_unknown_function" for e in non_strict.errors)

    strict = validate_dictionary(payload, strict=True)
    assert any(e.get("code") == "template_unknown_function" for e in strict.errors)
    assert not any(w.get("code") == "template_unknown_function" for w in strict.warnings)


def test_cli_strict_returns_1_for_fatal_errors(tmp_path):


    payload = _mk([{"type": "regex", "pattern": "(unclosed", "replacement": "x"}])
    p = tmp_path / "fatal.json"
    p.write_text(json.dumps(payload), encoding="utf-8")

    rc = validate_module.main(["--file", str(p), "--strict"])
    assert rc == 1


def test_cli_strict_returns_0_for_non_fatal_errors(tmp_path):


    payload = _mk([{"type": "literal", "pattern": "x", "replacement": "{{ custom_fn('v') }}"}])
    p = tmp_path / "non_fatal.json"
    p.write_text(json.dumps(payload), encoding="utf-8")

    rc = validate_module.main(["--file", str(p), "--strict"])
    assert rc == 0


def test_cli_returns_2_on_file_read_error():


    rc = validate_module.main(["--file", "/definitely/not/here.json"])
    assert rc == 2


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("kind", ["missing", "directory", "invalid-utf8", "empty"])
def test_markdown_read_failures_are_fatal_only_for_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], strict: bool, kind: str
) -> None:
    path = tmp_path / "dictionary.md"
    if kind == "directory":
        path.mkdir()
    elif kind == "invalid-utf8":
        path.write_bytes(b"hello: world\n\xff")
    elif kind == "empty":
        path.touch()

    assert parse_user_dict_markdown_file(str(path)) == {}  # nosec B101
    args = ["--file", str(path)] + (["--strict"] if strict else [])
    status = validate_module.main(args)
    report = json.loads(capsys.readouterr().out)
    if kind == "empty":
        assert status == 0 and report["ok"]  # nosec B101
        assert report["warnings"][0]["field"] == "entries"  # nosec B101
    else:
        assert status == 2 and not report["ok"]  # nosec B101
        assert report["errors"][0]["message"].startswith("Failed to read file:")  # nosec B101


@pytest.mark.parametrize(
    "source, error",
    [
        ("{{ upper('hello') }}", None),
        ("{% raw %}{{ x }}{% endraw %}", "template_forbidden_construct"),
        ("{% if x %}hi{% endif %}", "template_forbidden_construct"),
        ("{{ 'x' * 2 }}", "template_forbidden_construct"),
        ("{{ broken(", "template_parse_error"),
    ],
)
def test_expression_constructs_match_render_behavior(source: str, error: str | None) -> None:
    result = validate_dictionary(_mk([{"type": "literal", "pattern": "key", "replacement": source}]))
    assert result.ok is (error is None)  # nosec B101
    if error:
        assert result.errors[0]["code"] == error  # nosec B101
        assert result.errors[0]["field"] == "replacement"  # nosec B101
    assert render(source, TemplateContext()) == (source if error else "HELLO")  # nosec B101
