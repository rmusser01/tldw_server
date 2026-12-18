"""Benchmark judge contracts at the manager and enhanced CLI boundaries."""

import json

import pytest
from click.testing import CliRunner

from tldw_Server_API.app.core.Evaluations import evaluation_manager
from tldw_Server_API.app.core.Evaluations.benchmark_registry import get_registry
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


def test_enhanced_run_uses_unit_scale_and_persists_only_valid_scores(tmp_path, monkeypatch):
    replies = iter(["0", "Rating: .5/1", "1", "-0.2", "1/10", "no private score", "8", "90%", "fail"])
    monkeypatch.setattr(evals_cli_enhanced, "get_available_apis", dict)
    monkeypatch.setattr(evals_cli_enhanced, "validate_api_config", lambda _api: (True, None))
    monkeypatch.setattr(evals_cli_enhanced, "load_benchmark_dataset", lambda *_a, **_kw: [{}] * 9)

    def reply(**_kwargs):
        value = next(replies)
        if value == "fail":
            raise ChatProviderError(provider="example", message="private provider detail")
        return value

    monkeypatch.setattr(evals_cli_enhanced, "_call_adapter_text", reply)
    output = tmp_path / "report.json"
    result = CliRunner().invoke(
        evals_cli_enhanced.run,
        ["simple_bench", "--api", "test", "--model", "m", "--output", str(output)],
        obj={"registry": get_registry(), "manager": None},
    )
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads(output.read_text())
    summary = report["summary"]
    assert [summary[key] for key in ("successful", "errors")] == [3, 6]
    assert [row["error"] for row in report["results"][3:]] == ["invalid_judge_score"] * 5 + ["judge_call_failed"]
    assert summary["average_score"] == 0.5
    assert [row["score"] for row in report["results"]] == [0.0, 0.5, 1.0] + [None] * 6
    for detail in ("private provider detail", "no private score"):
        assert detail not in output.read_text() + result.output
