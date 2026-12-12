from __future__ import annotations

import os
from dataclasses import fields
from datetime import datetime, timezone
from typing import Any

import pytest

from tldw_Server_API.app.core.Templating.template_renderer import (
    TemplateContext,
    TemplateEnv,
    TemplateOptions,
    _clear_template_cache,
    _ENV,
    render,
)
import tldw_Server_API.app.core.Templating.template_renderer as template_renderer

pytestmark = pytest.mark.unit


def test_basic_now_renders_year():


    ctx = TemplateContext(env=TemplateEnv(timezone="UTC"))
    out = render("Today is {{ now('%Y', tz='UTC') }}", ctx)
    assert str(datetime.now(timezone.utc).year) in out


def test_strict_undefined_fallbacks_to_original():


     # Unknown name should not raise; renderer returns original text
    ctx = TemplateContext()
    tpl = "Hello {{ unknown_variable }}"
    out = render(tpl, ctx)
    assert out == tpl


def test_random_gated_off_fallbacks():


     # When random is not allowed, randint is undefined and render should fallback
    ctx = TemplateContext()
    tpl = "Roll: {{ randint(1, 6) }}"
    opts = TemplateOptions(allow_random=False)
    out = render(tpl, ctx, opts)
    assert out == tpl


def test_random_allowed_is_deterministic_with_seed():


    ctx = TemplateContext()
    tpl = "Roll: {{ randint(1, 6) }}"
    opts = TemplateOptions(allow_random=True, random_seed=123)
    out1 = render(tpl, ctx, opts)
    out2 = render(tpl, ctx, opts)
    assert out1 == out2
    assert out1.startswith("Roll: ")


def test_max_output_cap_truncates():


    big = "x" * 3000
    ctx = TemplateContext(extra={"big": big})
    opts = TemplateOptions(max_output_chars=2000)
    out = render("{{ big }}", ctx, opts)
    assert len(out) == 2000
    assert out == "x" * 2000


def test_block_tag_construct_falls_back_to_original():


    ctx = TemplateContext()
    tpl = "{% if true %}x{% endif %}"
    out = render(tpl, ctx)
    assert out == tpl


def test_compiled_template_cache_reuses_compiled_template(monkeypatch):


    _clear_template_cache()
    calls = {"n": 0}
    original_from_string = _ENV.from_string

    def counting_from_string(src: str) -> Any:
        calls["n"] += 1
        return original_from_string(src)

    monkeypatch.setattr(_ENV, "from_string", counting_from_string)

    ctx = TemplateContext(extra={"v": "ok"})
    opts = TemplateOptions(cache_max_entries=16)
    tpl = "{{ v }}"

    out1 = render(tpl, ctx, opts)
    out2 = render(tpl, ctx, opts)

    assert out1 == "ok"
    assert out2 == "ok"
    assert calls["n"] == 1


def test_runtime_arithmetic_errors_fallback_to_original():
    ctx = TemplateContext()
    tpl = "{{ 1 / 0 }}"

    out = render(tpl, ctx, TemplateOptions())

    assert out == tpl


def test_oversized_range_errors_fallback_to_original():
    ctx = TemplateContext()
    tpl = "{{ range(1000000)|list|length }}"

    out = render(tpl, ctx, TemplateOptions())

    assert out == tpl


def test_expensive_string_multiplication_is_rejected_before_rendering():
    ctx = TemplateContext()
    tpl = "{{ 'x' * 100 }}"

    out = render(tpl, ctx, TemplateOptions(max_output_chars=20))

    assert out == tpl


def test_extra_objects_cannot_call_public_methods():
    class Probe:
        def __init__(self) -> None:
            self.hit = False

        def public_method(self) -> str:
            self.hit = True
            return "CALLED"

    probe = Probe()
    tpl = "{{ obj.public_method() }}"

    out = render(tpl, TemplateContext(extra={"obj": probe}), TemplateOptions())

    assert out == tpl
    assert probe.hit is False


def test_default_now_uses_context_timezone(monkeypatch):
    real_datetime = datetime

    class FrozenDateTime:
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            value = real_datetime(2026, 1, 1, 0, 30, tzinfo=timezone.utc)
            if tz is not None:
                return value.astimezone(tz)
            return value

    monkeypatch.setattr(template_renderer, "datetime", FrozenDateTime)
    ctx = TemplateContext(env=TemplateEnv(timezone="America/Los_Angeles"))

    out = render("{{ now('%Y-%m-%d') }}", ctx, TemplateOptions())

    assert out == "2025-12-31"


def test_unused_renderer_api_surface_is_removed():
    option_names = {field.name for field in fields(TemplateOptions)}

    assert "allow_external_calls" not in option_names
    assert not hasattr(template_renderer, "TemplateRenderError")


@pytest.fixture
def template_calls(monkeypatch: pytest.MonkeyPatch):
    """Count public validation and compilation calls without retaining render data."""
    from unittest.mock import Mock

    _clear_template_cache()
    parse = Mock(wraps=_ENV.parse)
    compile_template = Mock(wraps=_ENV.from_string)
    monkeypatch.setattr(_ENV, "parse", parse)
    monkeypatch.setattr(_ENV, "from_string", compile_template)
    try:
        yield parse, compile_template
    finally:
        _clear_template_cache()


def test_validated_cache_keeps_user_and_random_helpers_local(template_calls) -> None:
    parse, compile_template = template_calls
    src = "{{ user().display_name }} {{ randint(1, 1) }}"
    enabled = TemplateOptions(allow_random=True)
    assert render(src, TemplateContext(user={"name": "Ada"}), enabled) == "Ada 1"
    assert render(src, TemplateContext(user={"name": "Lin"}), TemplateOptions()) == src
    assert render(src, TemplateContext(user={"name": "Sam"}), enabled) == "Sam 1"
    assert (parse.call_count, compile_template.call_count) == (1, 1)


def test_validated_cache_evicts_both_compilation_and_validation(template_calls) -> None:
    parse, compile_template = template_calls
    for name in "abacb":
        assert (
            render("{{ " + name + " }}", TemplateContext(extra={name: name}), TemplateOptions(cache_max_entries=2))
            == name
        )
    assert (parse.call_count, compile_template.call_count) == (4, 4)


@pytest.mark.parametrize("limit, padding", [(0, 0), (2, 8192)])
def test_bypassed_cache_revalidates_each_render(template_calls, limit: int, padding: int) -> None:
    parse, compile_template = template_calls
    src = "{{ value }}" + " " * padding
    options = TemplateOptions(cache_max_entries=limit, max_output_chars=10000)
    for value in ("A", "B"):
        assert render(src, TemplateContext(extra={"value": value}), options) == value + " " * padding
    assert (parse.call_count, compile_template.call_count) == (2, 2)


def test_invalid_sources_never_evict_a_validated_entry(template_calls) -> None:
    parse, compile_template = template_calls
    ctx = TemplateContext(extra={"value": "ok"})
    options = TemplateOptions(cache_max_entries=1)
    for _ in range(2):
        assert render("{{ value }}", ctx, options) == "ok"
        for rejected in ("{% if true %}x{% endif %}", "{{ 2 * 3 }}", "{{ bad"):
            assert render(rejected, ctx, options) == rejected
    assert (parse.call_count, compile_template.call_count) == (5, 1)


def test_smaller_cache_limit_applies_on_warm_hit(template_calls) -> None:
    parse, compile_template = template_calls
    ctx = TemplateContext(extra={"a": "A", "b": "B"})
    for key, limit in [("a", 2), ("b", 2), ("a", 1), ("b", 1)]:
        assert render("{{ " + key + " }}", ctx, TemplateOptions(cache_max_entries=limit)) == key.upper()
    assert (parse.call_count, compile_template.call_count) == (3, 3)
