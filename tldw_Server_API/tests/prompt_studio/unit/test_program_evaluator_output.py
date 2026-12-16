"""Bounded output collection for the Prompt Studio Python runner."""

import time
import tracemalloc

import pytest

from tldw_Server_API.app.core.Prompt_Management.prompt_studio.program_evaluator import ProgramEvaluator


@pytest.fixture
def evaluator(monkeypatch: pytest.MonkeyPatch) -> ProgramEvaluator:
    """Enable local evaluation with stderr available to the test programs."""
    monkeypatch.setenv("PROMPT_STUDIO_ENABLE_CODE_EVAL", "true")
    monkeypatch.setenv("PROMPT_STUDIO_ALLOW_UNSAFE_CODE_EVAL", "true")
    monkeypatch.setenv("PROMPT_STUDIO_CODE_EVAL_IMPORT_WHITELIST", "sys")
    return ProgramEvaluator()


def test_verbose_program_retains_bounded_output_and_scores_scalars(evaluator: ProgramEvaluator) -> None:
    """Parent allocations must stay below the size of even one output stream."""
    code = """
    import sys
    for i in range(64):
        print('x' * 65536, end='')
        print('y' * 65536, file=sys.stderr, end='')
    unused = 'z' * 4000000
    score = 4
    status = 'done'
    """
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        before, previous_peak = tracemalloc.get_traced_memory()
        result = evaluator.evaluate(
            project_id=None,
            db=None,
            llm_output=code,
            spec={"metric_var": "score", "constraints": ["status == 'done'", "i == 63"]},
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not tracing:
            tracemalloc.stop()
    assert peak - max(before, previous_peak) < 4_000_000
    assert result.stdout == "x" * 4000 + "...(truncated)"
    assert result.stderr == "y" * 4000 + "...(truncated)"
    assert result.metrics["metric_var_value"] == 4
    assert result.metrics["constraints_ok"] is True
    assert result.reward == 8.0


def test_unrelated_recursive_global_does_not_prevent_scoring(evaluator: ProgramEvaluator) -> None:
    """Only selected scalar globals should be serialized."""
    result = evaluator.evaluate(
        project_id=None,
        db=None,
        llm_output="unused = []\nunused.append(unused)\nscore = '2.5'\nprint('✓' * 4000, end='')",
        spec={"metric_var": "score"},
    )
    assert result.success
    assert result.stdout == "✓" * 4000
    assert result.metrics["metric_var_value"] == 2.5


def test_printed_score_after_verbose_output(evaluator: ProgramEvaluator) -> None:
    """A late printed score takes precedence over earlier numbers."""
    result = evaluator.evaluate(project_id=None, db=None, llm_output="print(1, 'x' * 200000, 2.5)")
    assert result.metrics["parsed_metric_value"] == 2.5


def test_timeout_retains_truncated_text_and_reaps_promptly(
    evaluator: ProgramEvaluator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wall clock limit also applies while draining both streams."""
    monkeypatch.setenv("PROMPT_STUDIO_CODE_EVAL_TIMEOUT_MS", "500")
    code = """
    import sys
    print('✓' * 20000, flush=True)
    print('a' * 20000, file=sys.stderr, flush=True)
    while True:
        pass
    """
    start = time.monotonic()
    result = evaluator.evaluate(project_id=None, db=None, llm_output=code)
    assert time.monotonic() - start < 2.0
    assert not result.success
    assert result.return_code == 124
    assert result.metrics["failure_kind"] == "timeout"
    assert result.stdout == "✓" * 4000 + "...(truncated)"
    assert result.stderr == "a" * 4000 + "...(truncated)"


def test_execution_error_marks_stderr_past_exact_utf8_limit(evaluator: ProgramEvaluator) -> None:
    """One extra byte past 4,000 four-byte characters must mark the output truncated."""
    result = evaluator.evaluate(
        project_id=None,
        db=None,
        llm_output="import sys\nprint('🌐' * 4000, file=sys.stderr)\nraise RuntimeError('failed')",
    )
    assert result.metrics["failure_kind"] == "execution_error"
    assert result.stdout == ""
    assert result.stderr == "🌐" * 4000 + "...(truncated)"


def test_oversized_requested_scalar_does_not_replace_metric(evaluator: ProgramEvaluator) -> None:
    """A constraint value over budget should fail its check while preserving the metric."""
    result = evaluator.evaluate(
        project_id=None,
        db=None,
        llm_output="status = 'a' * 100000\nscore = 4",
        spec={"metric_var": "score", "constraints": ["status != ''"]},
    )
    assert result.stdout == ""
    assert result.metrics["metric_var_value"] == 4
    assert result.metrics["constraints_ok"] is False
    assert result.reward == 4.0


@pytest.mark.parametrize("number", ["1.25", "-2.5e-3"])
def test_printed_score_at_display_boundary(evaluator: ProgramEvaluator, number: str) -> None:
    """A short number crossing the display buffer still contributes its whole value."""
    result = evaluator.evaluate(
        project_id=None, db=None, llm_output=f"print('x' * 16000 + '{number}' + 'y' * 48770)"
    )
    assert result.metrics["parsed_metric_value"] == float(number)
    assert result.stdout == "x" * 4000 + "...(truncated)"


def test_oversized_number_is_never_scored_in_fragments(evaluator: ProgramEvaluator) -> None:
    """Neither end of a number spanning the discarded region is a standalone score."""
    result = evaluator.evaluate(
        project_id=None, db=None, llm_output="print('3.5 ', '0' * 100000 + '17')"
    )
    assert result.stdout == "3.5  " + "0" * 3995 + "...(truncated)"
    assert result.metrics["parsed_metric_value"] == 3.5


def test_score_crossing_retained_tail_boundary(evaluator: ProgramEvaluator) -> None:
    """Include the sign and exponent even when only the last digits fit in the tail."""
    trailer_size = len("\n\n__GLOBALS_JSON__\n{}\n")
    padding = evaluator._STDOUT_TAIL_BYTES - trailer_size - 1
    result = evaluator.evaluate(
        project_id=None, db=None, llm_output=f"print('x' * 100000 + '-2.5e-3' + 'y' * {padding})"
    )
    assert result.metrics["parsed_metric_value"] == -0.0025
