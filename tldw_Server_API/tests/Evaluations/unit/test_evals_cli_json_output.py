"""The evaluation CLI keeps JSON stdout usable as a single document."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from rich.console import Console

from tldw_Server_API.app.core.Evaluations.cli import benchmark_cli
from tldw_Server_API.cli import evals_cli
from tldw_Server_API.cli.commands import evaluation, health
from tldw_Server_API.cli.utils import output

pytestmark = pytest.mark.unit


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> CliRunner:
    """Exercise Click dispatch without opening provider stores or using the host configuration."""
    monkeypatch.setattr(evals_cli.main, "llm_commands", frozenset())
    monkeypatch.setattr(evals_cli, "cli_context", evals_cli.CLIContext())
    monkeypatch.setattr(evals_cli, "load_cli_config", lambda *_: {"logging": {"level": "INFO"}})
    return CliRunner()


@pytest.mark.parametrize("value", ["☃ [bold]x[/bold]" * 12, "null", "42", "", False, 7, None, [], {}])
def test_json_preserves_values(value: object, capsys: pytest.CaptureFixture[str]) -> None:
    output.print_json(value, title="Heading")
    assert json.loads(capsys.readouterr().out) == value


@pytest.mark.parametrize("tty", [False, True], ids=["pipe", "tty"])
@pytest.mark.parametrize(
    ("args", "expected", "code"),
    [
        (["config", "show", "--section", "logging"], {"level": "INFO"}, 0),
        (["users", "list"], [], 0),
        (["health", "check"], {"status": "unhealthy", "timestamp": "2026-01-01"}, 1),
        (["eval", "geval", "text", "summary"], {"detail": "長" * 80}, 0),
        (["eval", "quality", "text", "reply"], {"detail": "長" * 80}, 0),
        (["eval", "rag", "query", "context", "reply"], {"detail": "長" * 80}, 0),
    ],
)
def test_json_ignores_terminal_formatting(
    cli: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tty: bool,
    args: list[str],
    expected: object,
    code: int,
) -> None:
    monkeypatch.setattr(output, "console", Console(force_terminal=tty, width=24))
    monkeypatch.setattr(
        health,
        "_perform_health_check",
        lambda *_a, **_kw: {"status": "unhealthy", "timestamp": date(2026, 1, 1)},
    )
    for func in ("_run_geval_assessment", "_run_quality_evaluation", "_run_rag_evaluation"):
        monkeypatch.setattr(evaluation, func, lambda *_: {"detail": "長" * 80})

    result = cli.invoke(evals_cli.main, [*args, "--format", "json"], color=tty)
    assert result.exit_code == code, result.output
    assert json.loads(result.stdout) == expected


@pytest.mark.parametrize("args", [["label-choice", "question", "-l", "SUPPORTED"], ["nli-factcheck", "c", "e"]])
def test_classification_keeps_success_off_stdout(
    cli: CliRunner, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    monkeypatch.setattr(evaluation, "chat_api_call", lambda **_: '{"label":"SUPPORTED"}')
    result = cli.invoke(evals_cli.main, ["eval", *args, "--format", "json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["prediction"] == "SUPPORTED"
    assert "completed" in result.stderr


def test_batch_progress_and_saved_message_stay_off_stdout(
    cli: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "items.json"
    target = tmp_path / "result.json"
    source.write_text('[{"type":"custom"}]', encoding="utf-8")
    monkeypatch.setattr(evaluation, "_run_single_evaluation", lambda *_: {"status": "completed"})
    result = cli.invoke(evals_cli.main, ["eval", "batch", str(source), "--output", str(target), "--format", "json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == json.loads(target.read_text(encoding="utf-8")) == [{"status": "completed"}]
    assert "Results saved" in result.stderr


def test_unscored_custom_retains_error_and_result(cli: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"status": "unscored", "details": {"explanation": "no rating"}}
    monkeypatch.setattr(evaluation, "_run_custom_evaluation", lambda *_: payload)
    result = cli.invoke(evals_cli.main, ["--quiet", "eval", "custom", "clarity", "text", "--format", "json"])
    assert result.exit_code == 1
    assert json.loads(result.stdout) == payload
    assert "produced no score" in result.stderr


def test_empty_benchmarks_still_emit_an_object(cli: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark_cli, "get_registry", lambda: SimpleNamespace(list_benchmarks=lambda: []))
    result = cli.invoke(evals_cli.main, ["benchmark", "list", "--output-format", "json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {}


def test_human_output_keeps_headings_and_success(cli: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluation, "_run_geval_assessment", lambda *_: {"details": {"meaning": 42}})
    result = cli.invoke(evals_cli.main, ["eval", "geval", "text", "summary"])
    assert result.exit_code == 0, result.output
    assert "Evaluation Results" in result.stdout
    assert "meaning" in result.stdout
    assert "completed successfully" in result.stdout


def test_ocr_defaults_to_machine_output(cli: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Evaluations import unified_evaluation_service

    async def evaluate_ocr(**kwargs: object) -> dict:
        return {"summary": {"count": 1}}

    monkeypatch.setattr(
        unified_evaluation_service, "UnifiedEvaluationService", lambda: SimpleNamespace(evaluate_ocr=evaluate_ocr)
    )
    source = tmp_path / "ocr.json"
    source.write_text('[{"id": "item", "extracted_text": "text"}]', encoding="utf-8")
    result = cli.invoke(evals_cli.main, ["eval", "ocr", "--items-file", str(source)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"summary": {"count": 1}}


def test_configuration_failure_never_writes_text_to_json_stdout(
    cli: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object) -> None:
        raise evals_cli.ConfigError("fixture is invalid")

    monkeypatch.setattr(evals_cli, "load_cli_config", fail)
    result = cli.invoke(evals_cli.main, ["config", "show", "--format", "json"])
    assert result.exit_code == 1
    assert not result.stdout
    assert "fixture is invalid" in result.stderr
