"""Benchmark judge contracts at the manager and enhanced CLI boundaries."""

import json
from functools import partial

import pytest
from click.testing import CliRunner

from tldw_Server_API.app.core.Evaluations import evaluation_manager
from tldw_Server_API.app.core.Evaluations.benchmark_loaders import load_benchmark_dataset
from tldw_Server_API.app.core.Evaluations.benchmark_registry import BenchmarkConfig, get_registry
from tldw_Server_API.app.core.Evaluations.benchmark_scoring import parse_benchmark_reply
from tldw_Server_API.app.core.Evaluations.benchmark_utils import BaseEvaluation
from tldw_Server_API.app.core.Evaluations.cli import evals_cli_enhanced
from tldw_Server_API.app.core.exceptions import ChatProviderError


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"score": 1, "explanation": "ok"}', 0),
        ("Score: 1/10", 0),
        ("1/10", 0),
        ('{"score": "8.2/10"}', 0.8),
        ("0", 0),
        ("0.75", 0.75),
        ("10", 1),
        ("Score: 8/100", None),
        ("Rating: 8 out of 12", None),
        ("Score: -4/10 points", None),
        ("Score: 11", None),
        ("Score: 8%", None),
        ("cannot grade private content", None),
        ("Score: 1,000", None),
        ("Score: 3-8", None),
        ("[Analysis]\nScore: 8.", 7 / 9),
        ("Score: 0.5/10", None),
        ("Score: 0/10", 0),
        ("Score: 3 out of 10", 2 / 9),
        ('["Score: 5"]', None),
        ("Score: **8**/5", None),
        ("Score: 1+2", None),
    ],
)
async def test_score_on_declared_benchmark_scale(monkeypatch, reply, expected):
    monkeypatch.setattr(evaluation_manager, "analyze", lambda *_args, **_kwargs: reply)
    manager = evaluation_manager.EvaluationManager(user_id="score-test", defer_storage=True)
    result = await manager.evaluate_custom_metric("metric", "", "Rate {answer}", {"answer": "text"}, {})
    if expected is None:
        assert result["score"] is None
        assert result["error"] == "invalid_judge_score"
        assert reply not in json.dumps(result)
    else:
        assert result["score"] == pytest.approx(expected)
        assert result["raw_output"] == reply
        if "explanation" in reply:
            assert result["explanation"] == "ok"


@pytest.mark.asyncio
async def test_valid_rating_preserves_explanatory_fractions(monkeypatch):
    reply = "Score: 8\nThe component results follow.\n3/4\n5/6"
    monkeypatch.setattr(evaluation_manager, "analyze", lambda *_args, **_kwargs: reply)
    manager = evaluation_manager.EvaluationManager(user_id="score-test", defer_storage=True)
    result = await manager.evaluate_custom_metric("metric", "", "Rate {answer}", {"answer": "text"}, {})
    assert result == {"metric_name": "metric", "score": 7 / 9, "explanation": reply, "raw_output": reply}


@pytest.fixture
def enhanced_run(monkeypatch, tmp_path):
    """Run the Click command with a real registry, offline provider and isolated report."""
    monkeypatch.setattr(evals_cli_enhanced, "get_available_apis", dict)
    monkeypatch.setattr(evals_cli_enhanced, "validate_api_config", lambda _api: (True, None))
    output = tmp_path / "report.json"

    def invoke(benchmark, *options):
        result = CliRunner().invoke(
            evals_cli_enhanced.run,
            [benchmark, "--api", "test", "--model", "m", "--output", str(output), *options],
            obj={"registry": get_registry(), "manager": evaluation_manager.EvaluationManager(defer_storage=True)},
        )
        assert result.exit_code == 0, (result.output, result.exception)
        return result.output, json.loads(output.read_text()) if output.exists() else None

    return invoke


def test_enhanced_run_uses_mapped_reference_and_target_response(monkeypatch, tmp_path, enhanced_run):
    rows = [
        {"id": i, "question": "Pick one", "options": list("abcdefghij"), "answer": answer}
        for i, answer in enumerate(["J", "A", "B"])
    ]
    source = tmp_path / "mmlu_pro.json"
    source.write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(
        evals_cli_enhanced, "load_benchmark_dataset", partial(load_benchmark_dataset, source=str(source))
    )
    requests = []

    def answer(**kwargs):
        requests.append(kwargs)
        return "Answer: J"

    monkeypatch.setattr(evals_cli_enhanced, "_call_adapter_text", answer)
    output, report = enhanced_run("mmlu_pro", "--limit", "2")

    assert [row["score"] for row in report["results"]] == [1.0, 0.0]
    assert report["summary"]["average_score"] == 0.5
    assert report["results"][0]["response"] == "Answer: J"
    assert report["results"][0]["metadata"] == {"api": "test", "model": "m"}
    assert "Progress: 2/2" in output
    assert [request["llm_surface"] for request in requests] == ["evaluations", "evaluations"]
    assert requests[0]["messages_payload"] == requests[1]["messages_payload"]
    prompt = requests[0]["messages_payload"][-1]["content"]
    assert "Pick one" in prompt and "J. j" in prompt and "correct_answer" not in prompt


def test_enhanced_run_custom_evaluator_and_dry_run(monkeypatch, tmp_path, enhanced_run):
    class Match(BaseEvaluation):
        def __init__(self, name, weight):
            super().__init__(name)
            self.weight = weight

        def format_for_custom_metric(self, input_data):
            return {"input_data": {"question": "Solve: " + input_data["question"], "answer": input_data["answer"]}}

        def parse_response(self, response):
            return response.lower()

        def score(self, predicted, expected):
            return self.weight if predicted == expected else 0.0

    registry = get_registry()
    dataset = tmp_path / "questions.json"
    config = BenchmarkConfig(
        "weighted",
        "Weighted matching",
        "match",
        str(dataset),
        "json",
        field_mappings={"question": "task", "answer": "reference"},
        evaluation_params={"weight": 0.75},
    )
    monkeypatch.setitem(registry.EVALUATION_TYPES, "match", Match)
    monkeypatch.setitem(registry.benchmarks, config.name, config)
    requests = []

    def answer(**kwargs):
        requests.append(kwargs)
        return "YES"

    monkeypatch.setattr(evals_cli_enhanced, "_call_adapter_text", answer)
    output, report = enhanced_run(config.name, "--dry-run")
    assert "Dry run" in output and report is None and not requests

    dataset.write_text(json.dumps([{"id": "case", "task": "Is 2 even?", "reference": "yes"}]))
    _, report = enhanced_run(config.name)
    assert report["results"][0]["score"] == 0.75
    assert report["results"][0]["sample_id"] == "case"
    assert requests[0]["messages_payload"][-1]["content"] == "Solve: Is 2 even?"


def test_enhanced_run_rejects_malformed_samples_before_provider(monkeypatch, enhanced_run):
    rows = [None, {}, {"question": "Q", "choices": ["one", "two"]}, {"question": "Q", "correct_answer": "A"}]
    monkeypatch.setattr(evals_cli_enhanced, "load_benchmark_dataset", lambda *_a, **_kw: rows)
    monkeypatch.setattr(evals_cli_enhanced, "_call_adapter_text", lambda **kwargs: pytest.fail("Invalid target"))

    output, report = enhanced_run("simple_bench")
    assert report["summary"]["errors"] == len(rows)
    assert [row["error"] for row in report["results"]] == ["invalid_sample"] * len(rows)
    assert all(row["score"] is None for row in report["results"])
    assert "Progress: 4/4" in output


def test_enhanced_run_counts_zero_but_excludes_target_failures(monkeypatch, enhanced_run):
    rows = [{"question": "Choose", "choices": ["Yes", "No"], "correct_answer": 0}] * 4
    monkeypatch.setattr(evals_cli_enhanced, "load_benchmark_dataset", lambda *_a, **_kw: rows)
    replies = iter(["A", "B", "Error: private provider detail", "fail"])

    def answer(**kwargs):
        reply = next(replies)
        if reply == "fail":
            raise ChatProviderError(provider="example", message="private provider detail")
        return reply

    monkeypatch.setattr(evals_cli_enhanced, "_call_adapter_text", answer)
    output, report = enhanced_run("simple_bench")
    assert [row["score"] for row in report["results"]] == [1.0, 0.0, None, None]
    assert report["summary"]["errors"] == 2
    assert report["summary"]["average_score"] == 0.5
    assert "private provider detail" not in json.dumps(report) + output


def test_unit_scale_rejects_malformed_judge_replies():
    replies = ["0", "Rating: .5/1", "1", "-0.2", "1/10", "no private score", "8", "90%"]
    assert [parse_benchmark_reply(reply, scale_max=1)[0] for reply in replies] == [0.0, 0.5, 1.0] + [None] * 5


def test_enhanced_run_uses_registered_simpleqa_grades(monkeypatch, enhanced_run):
    rows = [{"question": "Capital of Spain?", "answer": "Madrid"}] * 2
    monkeypatch.setattr(evals_cli_enhanced, "load_benchmark_dataset", lambda *_a, **_kw: rows)
    grades = iter(["GRADE: correct", "GRADE: incorrect"])

    def reply(*args, **kwargs):
        return "Madrid" if kwargs["llm_surface"] == "evaluations" else next(grades)

    monkeypatch.setattr(evaluation_manager, "analyze", reply)
    _, report = enhanced_run("simpleqa")
    assert [row["score"] for row in report["results"]] == [1.0, 0.0]


def test_enhanced_run_uses_registered_rubric_and_persists_only_valid_scores(monkeypatch, enhanced_run):
    replies = iter(["1", "Rating: 5.5/10", "10", "-0.2", "1/100", "no private score", "11", "90%", "fail"])
    rows = [{"question": "Why?", "nonsensical_element": "Impossible premise"}] * 9
    monkeypatch.setattr(evals_cli_enhanced, "load_benchmark_dataset", lambda *_a, **_kw: rows)
    calls = []

    def reply(api, text, prompt, key, **kwargs):
        calls.append((kwargs["llm_surface"], text, prompt))
        if kwargs["llm_surface"] == "evaluations":
            return "No such thing"
        value = next(replies)
        if value == "fail":
            raise ChatProviderError(provider="example", message="private provider detail")
        return value

    monkeypatch.setattr(evaluation_manager, "analyze", reply)
    output, report = enhanced_run("bullshit_benchmark")
    assert calls[0] == ("evaluations", "Why?", None)
    assert calls[1][0] == "internal.eval_judge"
    assert "No such thing" in calls[1][2] and "Impossible premise" in calls[1][2]
    summary = report["summary"]
    assert [summary[key] for key in ("successful", "errors")] == [3, 6]
    assert [row["error"] for row in report["results"][3:]] == ["invalid_judge_score"] * 5 + ["judge_call_failed"]
    assert summary["average_score"] == 0.5
    assert [row["score"] for row in report["results"]] == [0.0, 0.5, 1.0] + [None] * 6
    for detail in ("private provider detail", "no private score"):
        assert detail not in json.dumps(report) + output
