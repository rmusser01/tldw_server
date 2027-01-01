"""Tests for the compiled-template cache and identity passthrough short-circuit.

TASK-13514 Stage 2: rendering history messages with the default identity
template must not recompile regexes or re-parse Jinja templates, and the
rendered output must stay byte-identical to the uncached sandboxed render.

The renderer lives in ``core/Utils/template_render`` (TASK-13950.13);
``Chat/prompt_template_manager`` only re-exports its public names.
"""

import re

import pytest

from tldw_Server_API.app.core.Utils import template_render as tr

pytestmark = [pytest.mark.unit]


@pytest.fixture(autouse=True)
def _clear_template_cache():
    """Isolate the compile cache between tests when it exists."""
    compile_cache = getattr(tr, "_compile_template", None)
    if compile_cache is not None and hasattr(compile_cache, "cache_clear"):
        compile_cache.cache_clear()
    yield
    if compile_cache is not None and hasattr(compile_cache, "cache_clear"):
        compile_cache.cache_clear()


class _Counters:
    """Count `_SANDBOX.from_string` calls and `re.compile` invocations."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.from_string_calls = 0
        self.re_compile_calls = 0
        real_from_string = tr._SANDBOX.from_string
        real_compile = re.compile

        def counting_from_string(source: str):
            self.from_string_calls += 1
            return real_from_string(source)

        def counting_compile(*args, **kwargs):
            self.re_compile_calls += 1
            return real_compile(*args, **kwargs)

        monkeypatch.setattr(tr._SANDBOX, "from_string", counting_from_string)
        monkeypatch.setattr(re, "compile", counting_compile)


def test_identity_template_short_circuits(monkeypatch) -> None:
    """Identity renders never touch the Jinja sandbox or compile regexes."""
    counters = _Counters(monkeypatch)
    for i in range(200):
        # Alternate whitespace spellings; both must take the short-circuit.
        template = "{{message_content}}" if i % 2 else "{{ message_content }}"
        rendered = tr.safe_render(template, {"message_content": f"msg-{i}"})
        assert rendered == f"msg-{i}"
    assert counters.from_string_calls == 0
    assert counters.re_compile_calls == 0


def test_custom_templates_cached(monkeypatch) -> None:
    """Repeated custom templates compile exactly once; distinct templates compile separately."""
    counters = _Counters(monkeypatch)
    custom = "PREFIX {{ message_content | upper }} || 'x' && {{other}}"
    for _ in range(50):
        out = tr.safe_render(custom, {"message_content": "hi", "other": "o2"})
        assert out == "PREFIX HI || 'x' && o2"
    assert counters.from_string_calls == 1
    # lru_cache proof: 50 renders of the same template, exactly one compile.
    # (re.compile calls seen during render are Jinja internals — our
    # normalization patterns are compiled at import.)

    # Normalization itself never compiles: patterns are module-level.
    before = counters.re_compile_calls
    for _ in range(50):
        tr._normalize_template_syntax(custom)
    assert counters.re_compile_calls == before

    # A different template must not reuse the first one's cache entry.
    other = tr.safe_render("[{{ message_content }}]", {"message_content": "x"})
    assert other == "[x]"
    assert counters.from_string_calls == 2


def test_render_output_unchanged() -> None:
    """Golden strings: cached/short-circuited output matches the sandboxed render byte-for-byte."""
    identity_cases = [
        ("{{message_content}}", {"message_content": "hello world"}, "hello world"),
        ("{{ message_content }}", {"message_content": "hello world"}, "hello world"),
        # autoescape must be preserved by the identity short-circuit
        ("{{message_content}}", {"message_content": "a<b>&\"c'd"}, "a&lt;b&gt;&amp;&#34;c&#39;d"),
        ("{{message_content}}", {}, ""),
        ("{{message_content}}", {"message_content": None}, "None"),
        ("{{message_content}}", {"message_content": 42}, "42"),
    ]
    for template, data, expected in identity_cases:
        assert tr.safe_render(template, data) == expected

    custom_cases = [
        (
            "PREFIX {{ message_content | upper }} || 'x' && {{other}}",
            {"message_content": "hi", "other": "o2"},
            "PREFIX HI || 'x' && o2",
        ),
        (
            "{% if message_content %}Y{% else %}N{% endif %}:{{message_content}}",
            {"message_content": "v"},
            "Y:v",
        ),
    ]
    for template, data, expected in custom_cases:
        assert tr.safe_render(template, data) == expected
