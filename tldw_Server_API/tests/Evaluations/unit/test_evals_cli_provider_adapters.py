"""Installed evaluation CLI entry point with real evaluators and controlled local provider calls."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from importlib.metadata import entry_points

import pytest
from click.testing import CliRunner

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Evaluations import (
    evaluation_manager,
    ms_g_eval,
    rag_evaluator,
    response_quality_evaluator,
)
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import resolve_provider_section
from tldw_Server_API.cli.commands import evaluation
from tldw_Server_API.cli.utils.output import print_json

COMMANDS = {
    "geval": ["geval", "A source document", "A summary"],
    "rag": ["rag", "Which color?", "The color is blue.", "Blue."],
    "quality": ["quality", "Which color?", "Blue.", "--criteria", "creativity"],
    "custom": ["custom", "originality", "A short story"],
}


@pytest.fixture()
def cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", lambda user_id: tmp_path)
    calls = []
    rendered = []
    entry = next(iter(entry_points(group="console_scripts", name="tldw-evals"))).load()

    def geval_transport(*, api_endpoint, model, api_key, **kwargs):
        calls.append(("geval", api_endpoint, model, api_key))
        return "3"

    def transport(kind, reply):
        def analyze(api_name, input_data, custom_prompt, api_key, *args, **kwargs):
            calls.append((kind, api_name, kwargs.get("model_override"), api_key))
            return reply

        return analyze

    monkeypatch.setattr(ms_g_eval, "_call_adapter_text", geval_transport)
    monkeypatch.setattr(rag_evaluator, "analyze", transport("rag", "3"))
    monkeypatch.setattr(response_quality_evaluator, "analyze", transport("quality", "3"))
    monkeypatch.setattr(evaluation_manager, "analyze", transport("custom", '{"score": 8, "explanation": "Rated"}'))
    monkeypatch.setattr(evaluation, "print_json", lambda data, *args, **kwargs: rendered.append(data))
    database = tmp_path / "selected.db"

    def invoke(args, *, quiet=True, config_file=None):
        options = ["--quiet"] if quiet else []
        if config_file is not None:
            options.extend(["--config", str(config_file)])
        return CliRunner().invoke(entry, [*options, "--db-path", str(database), "eval", *args])

    return invoke, calls, rendered, database


@pytest.mark.parametrize("kind", COMMANDS)
def test_each_direct_command_uses_the_requested_provider_and_model(cli, kind):
    invoke, calls, rendered, _ = cli
    args = [
        *COMMANDS[kind],
        "--provider",
        "ollama",
        "--model",
        "selected-judge",
        "--api-key",
        "local-fixture",
        "--format",
        "json",
    ]
    if kind != "custom":
        args.append("--no-save")
    result = invoke(args)
    assert result.exit_code == 0, result.output
    assert calls and set(calls) == {(kind, "ollama", "selected-judge", "local-fixture")}
    assert rendered[0]["model"] == "selected-judge" and rendered[0]["provider"] == "ollama"
    assert datetime.fromisoformat(rendered[0]["timestamp"]).utcoffset() == timedelta(0)
    assert rendered[0]["metrics"]
    if kind == "quality":
        assert "custom_creativity" in rendered[0]["metrics"]


def test_configured_custom_model_reaches_both_the_answer_and_the_judge(cli, tmp_path):
    invoke, calls, rendered, _ = cli
    config = tmp_path / "eval.yaml"
    config.write_text(json.dumps({resolve_provider_section("ollama"): {"model": "configured-judge"}}))
    result = invoke(
        ["custom", "metric", "{model_response}", "--provider", "ollama", "--format", "json"], config_file=config
    )
    assert result.exit_code == 0, result.output
    assert rendered[0]["model"] == "configured-judge"
    assert [call[2] for call in calls] == ["configured-judge", "configured-judge"]


@pytest.mark.parametrize("kind", ["rag", "quality"])
def test_selected_database_receives_only_saved_results(cli, kind):
    invoke, calls, rendered, database = cli
    args = [*COMMANDS[kind], "--provider", "ollama", "--model", "local-judge", "--format", "json"]
    unsaved = invoke([*args, "--no-save"])
    assert unsaved.exit_code == 0, unsaved.output
    assert rendered[-1]["evaluation_id"] is None
    assert not database.exists()
    saved = invoke([*args, "--save"])
    assert saved.exit_code == 0, saved.output
    with closing(sqlite3.connect(database)) as conn:
        rows = conn.execute(
            "SELECT evaluation_id, results, metadata, evaluation_type FROM internal_evaluations"
        ).fetchall()
    assert len(rows) == 1 and rows[0][0] == rendered[-1]["evaluation_id"]
    assert json.loads(rows[0][1])["metrics"] == rendered[-1]["metrics"]
    assert json.loads(rows[0][2])["model"] == "local-judge"
    assert rows[0][3] == ("response_quality" if kind == "quality" else "rag")


@pytest.mark.parametrize("reply", ["invalid private provider reply", "0.5"])
def test_invalid_geval_score_fails_without_recording_a_zero(cli, tmp_path, monkeypatch, reply):
    invoke, _, _, _ = cli
    monkeypatch.setattr(ms_g_eval, "_call_adapter_text", lambda **kwargs: reply)
    result = invoke([*COMMANDS["geval"], "--provider", "ollama", "--save"])
    assert result.exit_code != 0
    assert "invalid score" in " ".join(result.output.split())
    assert "private provider reply" not in result.output
    assert not (tmp_path / "geval_results.json").exists()


def test_failed_history_metric_write_does_not_report_an_id_or_leave_a_record(cli):
    invoke, _, rendered, database = cli
    evaluation_manager.EvaluationManager(db_path=database)
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute(
            "CREATE TRIGGER fail_metric BEFORE INSERT ON evaluation_metrics "
            "BEGIN SELECT RAISE(ABORT, 'fixture write failure'); END"
        )
    result = invoke([*COMMANDS["quality"], "--provider", "ollama", "--save", "--format", "json"])
    assert result.exit_code != 0 and not rendered
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM internal_evaluations").fetchone() == (0,)


def test_rejected_history_target_cannot_fall_back_to_another_store(cli, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import db_path_utils

    invoke, calls, rendered, _ = cli
    monkeypatch.setattr(db_path_utils, "_iter_trusted_database_roots", lambda **kwargs: [tmp_path / "permitted"])
    result = invoke([*COMMANDS["rag"], "--provider", "ollama", "--save", "--format", "json"])
    assert result.exit_code != 0 and not calls and not rendered
    assert not list(tmp_path.rglob("*.db"))


def test_geval_legacy_file_and_validation_failure(cli, tmp_path):
    invoke, calls, rendered, _ = cli
    args = [*COMMANDS["geval"], "--provider", "ollama", "--model", "local-judge", "--format", "json"]
    assert invoke([*args, "--no-save"]).exit_code == 0
    report = tmp_path / "geval_results.json"
    assert not report.exists()
    assert invoke([*args, "--save"]).exit_code == 0
    assert json.loads(report.read_text())["scores"] == rendered[-1]["metrics"]
    count = len(calls)
    invalid = invoke(["geval", "", "summary", "--provider", "ollama", "--no-save"])
    assert invalid.exit_code != 0 and "cannot be empty" in invalid.output
    assert len(calls) == count


def test_geval_evaluates_and_saves_with_any_supplied_key_prefix(cli, tmp_path):
    invoke, calls, rendered, _ = cli
    result = invoke(
        [
            *COMMANDS["geval"],
            "--provider",
            "ollama",
            "--model",
            "real-model",
            "--api-key",
            "test_local_fixture",
            "--save",
            "--format",
            "json",
        ]
    )
    assert result.exit_code == 0, result.output
    assert len(calls) == 4 and all(call[2] == rendered[-1]["model"] for call in calls)
    assert (tmp_path / "geval_results.json").is_file()


@pytest.mark.parametrize("bad_reply", ["Error: ", "malformed "])
def test_unscored_custom_batch_omits_provider_reply_from_logs_and_report(cli, tmp_path, monkeypatch, bad_reply):
    invoke, _, _, _ = cli
    marker = "private-fixture-marker"
    monkeypatch.setattr(evaluation_manager, "analyze", lambda *a, **kw: bad_reply + marker)
    monkeypatch.setattr(evaluation, "print_json", print_json)
    source, output = tmp_path / "in.json", tmp_path / "out.json"
    source.write_text(json.dumps([{"type": "custom", "metric_name": "metric", "text": marker, "api_key": marker}]))
    result = invoke(["batch", str(source), "--output", str(output), "--format", "json"], quiet=False)
    assert result.exit_code != 0
    assert marker not in result.output + output.read_text()
    (row,) = json.loads(output.read_text())
    assert row["status"] == "unscored" and row["evaluation_index"] == 1


def test_batch_uses_row_overrides_and_all_four_real_adapters(cli, tmp_path):
    invoke, calls, _, _ = cli
    specs = [
        {"type": "geval", "text": "Transcript", "summary": "Summary", "save": False},
        {"type": "rag", "query": "Question", "context": "Context", "response": "Answer", "save": False},
        {"type": "quality", "text": "Question", "response": "Answer", "save": False},
        {"type": "custom", "metric_name": "metric", "text": "Story", "model": "custom-model"},
    ]
    source, output = tmp_path / "batch.json", tmp_path / "result.json"
    source.write_text(json.dumps(specs))
    result = invoke(
        [
            "batch",
            str(source),
            "--provider",
            "ollama",
            "--model",
            "batch-model",
            "--api-key",
            "batch-fixture",
            "--output",
            str(output),
        ]
    )
    assert result.exit_code == 0, result.output
    rows = json.loads(output.read_text())
    assert [r.get("evaluation_type") for r in rows] == ["geval", "rag", "quality", "custom"]
    assert set(calls) == {
        (kind, "ollama", "custom-model" if kind == "custom" else "batch-model", "batch-fixture") for kind in COMMANDS
    }


@pytest.mark.parametrize("quiet", [True, False])
@pytest.mark.parametrize("fmt", ["table", "json"])
def test_batch_failures_keep_index_and_hide_input_and_provider_errors(cli, tmp_path, monkeypatch, quiet, fmt):
    invoke, calls, _, _ = cli
    monkeypatch.setattr(evaluation, "print_json", print_json)
    marker = "synthetic-sensitive-marker"
    eval_one = evaluation._run_single_evaluation

    def run(spec, *args):
        if spec.get("type") == "invalid":
            raise ValueError(f"invalid upstream response containing {marker}")
        return eval_one(spec, *args)

    monkeypatch.setattr(evaluation, "_run_single_evaluation", run)
    source, output = tmp_path / "batch.json", tmp_path / "result.json"
    source.write_text(
        json.dumps(
            [
                {"type": "invalid", "api_key": marker, "text": marker},
                {
                    "type": "custom",
                    "metric_name": "metric",
                    "text": "safe",
                    "provider": "ollama",
                    "model": "local",
                },
            ]
        )
    )
    result = invoke(["batch", str(source), "--format", fmt, "--output", str(output)], quiet=quiet)
    raw = output.read_text()
    assert marker not in result.output + raw
    first, second = json.loads(raw)
    assert first["evaluation_index"] == 1 and first["status"] == "failed" and first["error"]
    assert "input" not in first and second["status"] == "completed"
    assert result.exit_code != 0


def test_batch_custom_refuses_an_explicit_unsupported_save(cli, tmp_path):
    invoke, calls, _, _ = cli
    source, output = tmp_path / "batch.json", tmp_path / "result.json"
    source.write_text(json.dumps([{"type": "custom", "metric_name": "metric", "text": "example", "save": True}]))
    result = invoke(["batch", str(source), "--output", str(output)])
    assert result.exit_code != 0
    (row,) = json.loads(output.read_text())
    assert row["status"] == "failed" and row["evaluation_index"] == 1
    assert "do not support saving" in row["error"]
    assert not calls


def test_batch_rejects_nonboolean_save_before_running_judge(cli, tmp_path):
    invoke, calls, _, _ = cli
    source, output = tmp_path / "in.json", tmp_path / "out.json"
    source.write_text(json.dumps([{"type": "rag", "save": "false", "query": "q", "context": "c", "response": "r"}]))
    result = invoke(["batch", str(source), "--output", str(output)])
    assert result.exit_code != 0
    assert "boolean" in json.loads(output.read_text())[0]["error"]
    assert not calls


def test_parallel_batch_history_matches_ordered_report(cli, tmp_path):
    invoke, _, _, database = cli
    source = tmp_path / "batch.jsonl"
    source.write_text(
        "".join(
            json.dumps({"type": kind, "text": "text", "query": "question", "context": "context", "response": str(n)})
            + "\n"
            for n, kind in enumerate(["rag", "quality"] * 3)
        ),
        encoding="utf-8",
    )
    result = invoke(
        ["batch", str(source), "--provider", "ollama", "--model", "local-judge", "--parallel", "3", "--format", "json"]
    )
    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)
    assert [row["evaluation_type"] for row in rows] == ["rag", "quality"] * 3
    with closing(sqlite3.connect(database)) as conn:
        ids = {key for (key,) in conn.execute("SELECT evaluation_id FROM internal_evaluations")}
    assert len(ids) == 6 and ids == {row["evaluation_id"] for row in rows}


@pytest.mark.parametrize("failure_mode", ["provider_error", "out_of_range"])
def test_quality_cli_fails_and_does_not_save_on_unavailable_or_invalid_ratings(
    cli, tmp_path, monkeypatch, failure_mode
):
    from tldw_Server_API.app.core.Evaluations.circuit_breaker import LLMCircuitBreaker

    invoke, _, rendered, database = cli
    monkeypatch.setattr(response_quality_evaluator, "llm_circuit_breaker", LLMCircuitBreaker())

    def failing_analyze(*args, **kwargs):
        if failure_mode == "provider_error":
            raise RuntimeError("upstream provider down")
        return "99"

    monkeypatch.setattr(response_quality_evaluator, "analyze", failing_analyze)
    direct = invoke([*COMMANDS["quality"], "--provider", "ollama", "--model", "local-judge", "--save", "--format", "json"])
    assert direct.exit_code != 0
    assert "Response quality provider evaluation failed" in direct.output
    assert not rendered
    if database.exists():
        with closing(sqlite3.connect(database)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM internal_evaluations").fetchone() == (0,)

    source, output = tmp_path / "quality_batch.json", tmp_path / "quality_batch_out.json"
    source.write_text(json.dumps([{"type": "quality", "text": "Question", "response": "Answer", "save": False}]))
    batch = invoke(
        ["batch", str(source), "--provider", "ollama", "--model", "local-judge", "--output", str(output)],
    )
    assert batch.exit_code != 0
    (row,) = json.loads(output.read_text())
    assert row["status"] == "failed" and row["evaluation_index"] == 1

