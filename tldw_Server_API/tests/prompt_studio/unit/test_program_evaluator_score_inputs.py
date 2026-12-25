"""Program text, visible output, and objective scoring for Prompt Studio."""

import pytest

from tldw_Server_API.app.core.Prompt_Management.prompt_studio.program_evaluator import ProgramEvaluator


@pytest.fixture
def evaluate(monkeypatch):
    monkeypatch.setenv("PROMPT_STUDIO_ENABLE_CODE_EVAL", "true")
    monkeypatch.setenv("PROMPT_STUDIO_ALLOW_UNSAFE_CODE_EVAL", "true")
    evaluator = ProgramEvaluator()

    def run(program, spec=None):
        return evaluator.evaluate(project_id=None, db=None, llm_output=program, spec=spec)

    return run


def test_printed_metric_excludes_globals_and_keeps_program_output(evaluate):
    result = evaluate("```python\nother = 91\nprint('score = 2.5')\n```")
    assert result.success
    assert result.stdout == "score = 2.5\n"
    assert result.metrics["parsed_metric_value"] == 2.5
    assert result.reward == pytest.approx(10 * (1 - 1 / 3.5))


def test_trailer_text_printed_by_program_remains_visible(evaluate):
    result = evaluate("```python\nvalue = 4\nprint('__GLOBALS_JSON__')\nprint('done', end='')\n```", {"metric_var": "value"})
    assert result.success
    assert result.stdout == "__GLOBALS_JSON__\ndone"
    assert result.metrics["metric_var_value"] == 4


def test_fallback_reads_printed_scientific_notation(evaluate):
    result = evaluate("```python\nprint('loss = 1e-3')\n```", {"objective": "minimize"})
    assert result.success
    assert result.metrics["parsed_metric_value"] == 0.001
    assert result.reward == pytest.approx(10 / 1.001)


def test_nonfinite_printed_number_uses_the_no_metric_fallback(evaluate):
    result = evaluate("```python\nprint('loss = 1e999')\n```")
    assert result.success
    assert "parsed_metric_value" not in result.metrics
    assert result.reward == 1.0


@pytest.mark.parametrize("declaration", ["other = 5", "metric = 'words'", "metric = float('inf')"])
def test_unusable_explicit_metric_fails_scoring_even_with_printed_number(evaluate, declaration):
    result = evaluate(f"```python\n{declaration}\nprint(9)\n```", {"metric_var": "metric"})
    assert result.success is False
    assert result.return_code == 0
    assert result.metrics["failure_kind"] == "invalid_metric"
    assert "parsed_metric_value" not in result.metrics
    assert result.reward == -1.0
    assert result.stdout == "9\n"


def test_constraints_and_explicit_metric_use_numeric_program_globals(evaluate):
    result = evaluate(
        "```python\nx = 4\nother = 12\nprint(11)\n```",
        {"metric_var": "x", "constraints": ["x + 1 == 5", "other >= 2"]},
    )
    assert result.success
    assert result.metrics["constraints_ok"] is True
    assert result.metrics["metric_var_value"] == 4
    assert result.reward == 8.0


@pytest.mark.parametrize("source", [
    "x = 4\nprint(x * 2)",
    "factor = 3\ndef value(n):\n    subtotal = n + 1\n    return factor * subtotal\nprint(value(2))",
])
def test_unfenced_program_matches_fenced_source_and_results(evaluate, source):
    fenced = f"```python\n{source}\n```"
    assert ProgramEvaluator()._extract_code(source) == source
    unfenced_result = evaluate(source)
    fenced_result = evaluate(fenced)
    assert unfenced_result.success
    assert unfenced_result.stdout == fenced_result.stdout
    assert unfenced_result.metrics == fenced_result.metrics
    assert unfenced_result.reward == fenced_result.reward


@pytest.mark.parametrize("prose", ["Here is a calculation for today.", "Summary", "Explanation follows:\nx = 3\nprint(x)"])
def test_unfenced_prose_is_rejected_as_a_whole(evaluate, prose):
    result = evaluate(prose)
    assert result.success is False
    assert result.error == "No code detected in output"


def test_python_fence_in_prose_precedes_generic_fence(evaluate):
    result = evaluate("Example:\n```\nprint(12345)\n```\nUse this result:\n```python\nprint(7)\n```")
    assert result.success
    assert result.metrics["parsed_metric_value"] == 7
