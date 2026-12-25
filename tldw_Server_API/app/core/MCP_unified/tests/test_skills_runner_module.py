"""Contract tests for the isolated model-only Skills runner."""

import tracemalloc

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from tldw_Server_API.app.core.MCP_unified.modules.implementations.skills_runner_prompt import (
    SkillPromptTooLarge,
    render_skill_request,
)
from tldw_Server_API.app.core.MCP_unified.modules.implementations.skills_runner_settings import (
    SkillsRunnerSettings,
)
from tldw_Server_API.app.core.Skills.execution_snapshot import SkillRunSnapshot
from tldw_Server_API.app.core.Skills.skill_executor import SkillExecutor

pytestmark = pytest.mark.unit

_PREFIX = (
    'You are executing the Skill "review".\n'
    "Follow the Skill instructions and return the requested result.\n"
    "No tools or supporting files are available.\n\n"
)
_USER = "Execute the Skill instructions."


def _render(content: str, arguments: str = "", **limits: int):
    settings = SkillsRunnerSettings(provider="example", model="configured", **limits)
    return render_skill_request(SkillRunSnapshot("review", 3, content), arguments, settings)


def test_exact_request_contract_and_combined_budgets():
    body = "Run \U0001f4dd: \u00e9 \u00e9"
    combined = _PREFIX + body + _USER
    limits = {
        "max_prompt_chars": len(combined),
        "max_prompt_bytes": len(combined.encode()),
        "max_output_tokens": 123,
        "max_output_chars": 456,
        "max_output_bytes": 789,
        "max_provider_response_bytes": 987,
    }
    content = "Run \U0001f4dd: ${0} $ARGUMENTS"
    result = _render(content, "\u00e9", **limits)
    assert result.system_prompt == _PREFIX + body
    assert result.user_prompt == _USER
    for key in ("max_output_tokens", "max_output_chars", "max_output_bytes", "max_provider_response_bytes"):
        assert getattr(result, key) == limits[key]
    for key in ("max_prompt_chars", "max_prompt_bytes"):
        with pytest.raises(SkillPromptTooLarge):
            _render(content, "\u00e9", **{**limits, key: limits[key] - 1})


@pytest.mark.parametrize(
    ("template", "arguments"),
    [
        ("$ARGUMENTS[1]/${0}/${2}/$100", r"'hello world' a\ b"),
        ("${0} ${1} $ARGUMENTS", "'unclosed quote"),
        ("${0}GUMENTS", "$AR next"),
        ("$ARG${999}UMENTS", "select * from items; -- keep"),
        ("$ARGUMENTS[0] ${1} $ARGUMENTS", "$ARGUMENTS '${1}'"),
        ("$${0}${1}", "ARG UMENTS"),
        ("${0001} $ARGUMENTS[\u0660]", "left right"),
        ("$ARGUMENTS/${0}/$ARGUMENTS[2]", ""),
    ],
)
def test_two_pass_substitution_matches_existing_executor(template, arguments):
    expected = SkillExecutor().substitute_arguments(template, arguments)
    assert _render(template, arguments).system_prompt == _PREFIX + expected


@given(
    st.lists(
        st.sampled_from(("$", "ARG", "UMENTS", "$ARGUMENTS", "${0}", "${1}", "${5}", "$ARGUMENTS[1]")), max_size=18
    ),
    st.sampled_from(("x y", "$ARGUMENTS", "$ARG UMENTS", "ARG UMENTS", "", "'x y'", "'")),
)
def test_substitution_preserves_placeholders_across_fragments(parts, arguments):
    template = "".join(parts)
    assert _render(template, arguments).system_prompt == _PREFIX + SkillExecutor().substitute_arguments(
        template, arguments
    )


def test_long_indices_do_not_require_unbounded_integers():
    template = "${" + "0" * 5000 + "1}$ARGUMENTS[" + "9" * 5000 + "]"
    assert _render(template, "a b").system_prompt == _PREFIX + "b"


@pytest.mark.parametrize("token", ["$ARGUMENTS", "${0}", "$ARGUMENTS[0]"])
def test_repeated_expansion_fails_atomically(token):
    template = token * 1000
    arguments = "private" * 1000
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        with pytest.raises(SkillPromptTooLarge) as error:
            _render(template, arguments)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not tracing:
            tracemalloc.stop()
    # Eager substitution would allocate at least 7 MB before rejection.
    assert peak - before < 2 * 1024 * 1024
    assert "private" not in str(error.value)


def test_empty_substitutions_do_not_consume_prompt_budget():
    size = len(_PREFIX + _USER)
    assert _render("${99}$ARGUMENTS" * 2000, max_prompt_chars=size).system_prompt == _PREFIX
    with pytest.raises(SkillPromptTooLarge):
        _render("", max_prompt_bytes=size - 1)


@pytest.mark.parametrize(
    ("key", "ceiling"),
    [
        ("max_prompt_chars", 100000),
        ("max_prompt_bytes", 400000),
        ("max_output_chars", 100000),
        ("max_output_bytes", 400000),
        ("max_output_tokens", 8192),
        ("max_provider_response_bytes", 2000000),
        ("snapshot_timeout_seconds", 15),
        ("run_timeout_seconds", 120),
        ("cancellation_cleanup_seconds", 15),
    ],
)
def test_settings_enforce_strict_positive_integer_limits(key, ceiling):
    values = {"provider": "example", "model": "configured"}
    for valid in (1, ceiling):
        assert getattr(SkillsRunnerSettings(**values, **{key: valid}), key) == valid
    for invalid in (0, -1, True, 1.0, "1", ceiling + 1):
        with pytest.raises(ValidationError):
            SkillsRunnerSettings(**values, **{key: invalid})


@pytest.mark.parametrize("blank", ["\x1c", "\x1d", "\x1e", "\x1f"])
def test_selectors_reject_whitespace_like_the_model_port(blank):
    for key in ("provider", "model"):
        with pytest.raises(ValidationError):
            SkillsRunnerSettings(**({"provider": "example", "model": "configured"} | {key: blank}))


def test_settings_require_fixed_nonempty_selectors_and_exclude_overrides():
    for values in ({}, {"model": "  "}, {"provider": ""}, {"endpoint": "private"}, {"max_retries": 1}):
        config = {"provider": "example", "model": "configured"} | values if values else {}
        with pytest.raises(ValidationError) as error:
            SkillsRunnerSettings(**config)
        assert "private" not in str(error.value)
