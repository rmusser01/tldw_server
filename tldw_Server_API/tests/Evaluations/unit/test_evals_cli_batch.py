"""Registered evaluation batch command, with no external provider requests."""

import json
from pathlib import Path
from threading import Barrier, Event, Lock

import pytest
from click.testing import CliRunner, Result

from tldw_Server_API.cli import evals_cli
from tldw_Server_API.cli.commands import evaluation


@pytest.fixture(autouse=True)
def isolated_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evals_cli.main, "llm_commands", frozenset())
    monkeypatch.setattr(evals_cli, "cli_context", evals_cli.CLIContext())
    monkeypatch.setattr(evals_cli, "load_cli_config", lambda *_: {})


def run(source: Path, parallel: int, *extra: str, quiet: bool = False) -> Result:
    options = ["--quiet"] if quiet else []
    return CliRunner().invoke(
        evals_cli.main, [*options, "eval", "batch", str(source), "--parallel", str(parallel), *extra]
    )


@pytest.mark.parametrize("quiet", [False, True])
@pytest.mark.parametrize("parallel", [1, 3])
def test_requested_parallelism_and_ordered_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet: bool, parallel: int
) -> None:
    source, output = tmp_path / "items.jsonl", tmp_path / "results.json"
    source.write_text("".join(json.dumps({"n": n}) + "\n" for n in range(8)), encoding="utf-8")
    lock, later_finished = Lock(), Event()
    first_wave = Barrier(parallel, timeout=3)
    active = peak = 0

    def evaluate(spec, *_):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
        try:
            n = spec["n"]
            if n < parallel:
                first_wave.wait()
            if n == 0 and parallel > 1:
                assert later_finished.wait(3)
            if n == 1:
                later_finished.set()
                raise RuntimeError("private-example")
            if n == 4:
                return {"status": "unscored", "details": "private-example"}
            return {"n": n}
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(evaluation, "_run_single_evaluation", evaluate)
    result = run(source, parallel, "--output", str(output), quiet=quiet)
    assert peak == parallel and active == 0
    assert result.exit_code == 1 and "private-example" not in result.output
    rows = json.loads(output.read_text(encoding="utf-8"))
    assert rows == [
        {"n": 0},
        {"evaluation_index": 2, "status": "failed", "error": "RuntimeError"},
        {"n": 2},
        {"n": 3},
        {"evaluation_index": 5, "status": "unscored", "error": "evaluation_unscored"},
        {"n": 5},
        {"n": 6},
        {"n": 7},
    ]


@pytest.mark.parametrize("parallel", [-1, 0, 9, 33])
def test_invalid_parallelism_is_rejected(tmp_path: Path, parallel: int) -> None:
    source = tmp_path / "items.json"
    source.write_text("[{}]", encoding="utf-8")
    result = run(source, parallel)
    assert result.exit_code == 2 and "--parallel" in result.output


@pytest.mark.parametrize("content", ["", "  \n\n", "[]"])
def test_empty_batch_leaves_existing_report_intact(tmp_path: Path, content: str) -> None:
    source, output = tmp_path / "items.jsonl", tmp_path / "output.json"
    source.write_text(content, encoding="utf-8")
    output.write_text("prior", encoding="utf-8")
    result = run(source, 2, "--output", str(output))
    assert result.exit_code == 1 and "empty" in result.output.lower()
    assert output.read_text(encoding="utf-8") == "prior"


def test_bounded_input_and_ordered_incremental_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, output = tmp_path / "items.jsonl", tmp_path / "result.json"
    source.write_text("".join(json.dumps({"n": n}) + "\n" for n in range(1000)), encoding="utf-8")
    loads = json.loads
    decoded = serialized = peak = 0

    def decode(text, *args, **kwargs):
        nonlocal decoded, peak
        value = loads(text, *args, **kwargs)
        if isinstance(value, dict) and "n" in value:
            decoded += 1
            peak = max(peak, decoded - serialized)
        return value

    class Score:
        def __str__(self) -> str:
            nonlocal serialized
            serialized += 1
            return "ok"

    monkeypatch.setattr(json, "loads", decode)
    monkeypatch.setattr(evaluation, "_run_single_evaluation", lambda spec, *_: {**spec, "score": Score()})
    result = run(source, 3, "--format", "json", "--output", str(output))
    assert result.exit_code == 0, result.output
    assert 0 < peak <= 3 and decoded == serialized == 1000
    assert (
        loads(result.stdout)
        == loads(output.read_text(encoding="utf-8"))
        == [{"n": n, "score": "ok"} for n in range(1000)]
    )


def test_bad_jsonl_row_does_not_suppress_following_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "items.jsonl"
    source.write_text('\n{"n":1}\nprivate-example\n{"n":3}\n', encoding="utf-8")
    monkeypatch.setattr(evaluation, "_run_single_evaluation", lambda spec, *_: spec)
    result = run(source, 2, "--format", "json")
    assert result.exit_code == 1 and "private-example" not in result.output
    first, failed, third = json.loads(result.stdout)
    assert first == {"n": 1} and third == {"n": 3}
    assert failed == {"evaluation_index": 2, "status": "failed", "error": "Invalid JSON on line 3"}


def test_parallel_geval_report_follows_input_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Evaluations import ms_g_eval

    later_ready = Event()
    source = tmp_path / "geval.json"
    specs = [{"type": "geval", "text": str(n), "summary": "summary", "save": n != 3} for n in (1, 2, 3)]
    source.write_text(json.dumps(specs, indent=2), encoding="utf-8")

    def judge(*, transcript, save, **_):
        if transcript == "1":
            assert later_ready.wait(3)
        if transcript == "2":
            later_ready.set()
        assert save is False, "Workers must not compete to write the shared G-Eval report"
        return {"metrics": {"accuracy": int(transcript)}}

    monkeypatch.setattr(ms_g_eval, "run_geval", judge)
    result = run(source, 2, "--model", "offline", "--format", "json")
    assert result.exit_code == 0, result.output
    assert [row["metrics"]["accuracy"] for row in json.loads(result.stdout)] == [1, 2, 3]
    assert json.loads((tmp_path / "geval_results.json").read_text(encoding="utf-8")) == {
        "scores": {"accuracy": 2},
        "average_scores": {"average_accuracy": 2},
    }


def test_report_write_error_preserves_previous_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, output = tmp_path / "items.jsonl", tmp_path / "result.json"
    source.write_text('{"n":1}\n{"n":2}\n', encoding="utf-8")
    output.write_text("prior", encoding="utf-8")

    def evaluate(spec, *_):
        if spec["n"] == 2:
            spec["cycle"] = spec
        return spec

    monkeypatch.setattr(evaluation, "_run_single_evaluation", evaluate)
    result = run(source, 2, "--output", str(output))
    assert result.exit_code == 1
    assert output.read_text(encoding="utf-8") == "prior"
