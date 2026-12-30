"""Regression tests for interrupted ordinary benchmark runs."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from tldw_Server_API.app.core.Evaluations.benchmark_registry import BenchmarkConfig
from tldw_Server_API.app.core.Evaluations.cli import benchmark_cli as cli

pytestmark = pytest.mark.unit


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Exercise the CLI, batching and checkpoint files without model calls."""
    config = BenchmarkConfig("demo", "Demo", "honesty", "fixture.json", "json")
    path = tmp_path / "checkpoint.json"
    state = SimpleNamespace(
        config=config,
        rows=[{"id": f"q{i}", "question": f"question {i}"} for i in range(13)],
        path=path,
        calls=[],
        fail_at=None,
        scores={},
    )

    class Evaluator:
        def format_for_custom_metric(self, item):
            return {
                "name": "metric",
                "description": "",
                "evaluation_prompt": "",
                "input_data": item,
                "scoring_criteria": {},
            }

    class Manager:
        def __init__(self):
            if len(state.calls) == state.fail_at:
                raise KeyboardInterrupt

        async def evaluate_custom_metric(self, *, input_data, **kwargs):
            state.calls.append(input_data["question"])
            return {"metric_name": "metric", "score": state.scores.get(input_data.get("id"), 0.5)}

    registry = SimpleNamespace(get=lambda name: config, create_evaluator=lambda name: Evaluator())
    monkeypatch.setattr(cli, "get_registry", lambda: registry)
    monkeypatch.setattr(cli, "load_benchmark_dataset", lambda *a, **kw: state.rows)
    monkeypatch.setattr(cli, "EvaluationManager", Manager)

    def invoke(*, resume=False, model="openai", parallel=1):
        args = [
            "run",
            "demo",
            "--save-progress",
            "--output",
            str(path),
            "--parallel",
            str(parallel),
            "--model",
            model,
            "--api-key",
            "never-save-this",
        ]
        if resume:
            args.extend(["--resume-from", str(path)])
        return CliRunner().invoke(cli.benchmark_group, args)

    state.invoke = invoke
    return state


@pytest.mark.parametrize("reorder", [True, False])
def test_resume_after_ten_rows_invokes_only_unfinished_samples(run, reorder):
    run.fail_at = 10
    assert run.invoke().exit_code != 0
    partial = json.loads(run.path.read_text())
    assert partial["num_samples"] == 10
    assert [row["id"] for row in partial["results"]] == [r["id"] for r in run.rows[:10]]
    run.fail_at = None
    if reorder:
        run.rows.reverse()
    result = run.invoke(resume=True, parallel=4)
    assert result.exit_code == 0, result.output
    assert Counter(run.calls) == Counter(r["question"] for r in run.rows)
    finished = json.loads(run.path.read_text())
    assert finished["num_samples"] == len(run.rows)
    assert [row["id"] for row in finished["results"]] == [r["id"] for r in run.rows]
    assert "never-save-this" not in run.path.read_text()


def test_resume_retries_only_unscored_rows_and_retains_zero(run):
    run.scores = {"q0": 0.0, "q1": None, "q12": None}
    assert run.invoke().exit_code == 0
    assert json.loads(run.path.read_text())["summary"]["unscored"] == 2
    run.calls.clear()
    run.scores.clear()
    run.rows.reverse()
    result = run.invoke(resume=True)
    assert result.exit_code == 0, result.output
    assert run.calls == ["question 12", "question 1"]
    saved = json.loads(run.path.read_text())
    assert saved["results"][-1]["score"] == 0.0
    assert saved["summary"] == {"total": 13, "unscored": 0, "average_score": 6 / 13}


@pytest.mark.parametrize("score", [-0.1, 1.1, True])
def test_resume_rejects_invalid_normalized_score(run, score):
    assert run.invoke().exit_code == 0
    run.calls.clear()
    saved = json.loads(run.path.read_text())
    saved["results"][0]["score"] = score
    run.path.write_text(json.dumps(saved))
    result = run.invoke(resume=True)
    assert result.exit_code != 0
    assert "invalid checkpoint score" in result.output
    assert not run.calls


def test_resume_rejects_duplicate_even_if_first_attempt_was_unscored(run):
    assert run.invoke().exit_code == 0
    run.calls.clear()
    saved = json.loads(run.path.read_text())
    saved["results"][1] = saved["results"][0].copy()
    saved["results"][0]["score"] = None
    run.path.write_text(json.dumps(saved))
    result = run.invoke(resume=True)
    assert result.exit_code != 0
    assert "duplicate checkpoint sample" in result.output
    assert not run.calls


def test_preserves_typed_ids_question_ids_and_anonymous_positions(run):
    keys = [{"id": True}, {"id": 1}, {"id": "1"}, {"question_id": 1}, {"id": 5}, {}]
    run.rows = [dict(key, question=str(i)) for i, key in enumerate(keys)]
    assert run.invoke().exit_code == 0
    run.calls.clear()
    assert run.invoke(resume=True).exit_code == 0
    assert run.calls == []
    rows = json.loads(run.path.read_text())["results"]
    assert [type(row["id"]) for row in rows[:3]] == [bool, int, str]
    assert rows[3]["question_id"] == 1
    assert rows[5]["sample_index"] == 5


@pytest.mark.parametrize(
    "change", ["model", "config", "contents", "position", "row", "duplicate", "benchmark", "score", "corrupt"]
)
def test_rejects_incompatible_progress_before_dispatch_or_replacement(run, change):
    run.rows[0].pop("id")
    assert run.invoke().exit_code == 0
    run.calls.clear()
    saved = json.loads(run.path.read_text())
    if change == "config":
        run.config.evaluation_params["strict"] = True
    elif change == "contents":
        run.rows[1]["question"] = "edited"
    elif change == "position":
        run.rows.reverse()
    elif change == "row":
        saved["results"][1]["id"] = "other"
    elif change == "duplicate":
        saved["results"][1] = saved["results"][0]
    elif change == "score":
        saved["results"][1]["score"] = "not a number"
    elif change == "benchmark":
        saved["benchmark"] = "other"
    original = "{" if change == "corrupt" else json.dumps(saved)
    run.path.write_text(original)
    result = run.invoke(resume=True, model="other" if change == "model" else "openai")
    assert result.exit_code != 0
    assert "--resume-from" in result.output
    assert not run.calls
    assert run.path.read_text() == original


@pytest.mark.parametrize(
    "name,rows", [("demo", []), ("demo", [{"score": 1.0}]), ("demo", [{"id": "q0", "score": 1.0}]), ("other", [])]
)
def test_legacy_progress_requires_verifiable_matches(run, name, rows):
    original = json.dumps({"benchmark": name, "results": rows, "num_samples": len(rows)})
    run.path.write_text(original)
    result = run.invoke(resume=True)
    if name == "demo" and not rows:
        assert result.exit_code == 0
        assert len(run.calls) == len(run.rows)
    else:
        assert result.exit_code != 0
        assert "--resume-from" in result.output
        assert not run.calls
        assert run.path.read_text() == original


def test_serialization_failure_keeps_last_complete_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.json"
    cli._save_results([{"score": 1.0}], "demo", str(path))
    original = path.read_bytes()
    with pytest.raises(cli.click.ClickException, match="Could not save"):
        cli._save_results([{"score": 1.0}, {"score": 0.5, "raw": object()}], "demo", str(path))
    assert path.read_bytes() == original


def test_duplicate_input_ids_are_not_resumable(run):
    run.rows[-1]["id"] = run.rows[0]["id"]
    result = run.invoke()
    assert result.exit_code != 0
    assert "duplicate sample identifier" in result.output
    assert not run.calls
    assert not run.path.exists()
