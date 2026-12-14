"""WordBench uncertainty statistics describe observed token distributions only."""

import json
import math
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Evaluations.wordbench_runner import WordBenchRunner

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        {"choices": [{"message": {"content": "text only"}}]},
        {"choices": [{"text": "text only", "logprobs": {"top_logprobs": [None]}}]},
        {"completion": "text only"},
    ],
)
async def test_benchmark_keeps_text_without_counting_it_as_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reply: dict
) -> None:
    measured = {"choices": [{"text": "A", "logprobs": {"top_logprobs": [{"A": math.log(0.75), "B": math.log(0.25)}]}}]}
    runner = WordBenchRunner()
    monkeypatch.setattr(runner, "_call_provider", AsyncMock(side_effect=[reply, measured]))
    output = tmp_path / "output.json"
    results = await runner.run_benchmark(["missing", "observed"], str(output))

    missing, observed = results
    assert "error" not in missing
    assert missing["logprobs"]["generated_text"] == "text only"
    assert missing["analysis"]["status"] == "unavailable"
    assert missing["analysis"]["entropy"] is None
    assert missing["analysis"]["top_probability"] is None
    assert missing["analysis"]["concentration"] is None
    assert "unavailable" in missing["display"]
    assert observed["analysis"]["status"] == "available"

    saved = json.loads(output.read_text())
    assert saved["num_prompts"] == 2
    assert saved["results"][0]["generated_text"] == "text only"
    assert saved["results"][0]["analysis"]["status"] == "unavailable"
    summary = runner.compare_distributions(results)
    assert runner.compare_distributions(saved["results"]) == summary
    assert summary["total_prompts"] == 2
    assert summary["measured_prompts"] == summary["unavailable_prompts"] == 1
    assert summary["avg_entropy"] == pytest.approx(-0.75 * math.log(0.75) - 0.25 * math.log(0.25))
    assert summary["avg_top_probability"] == pytest.approx(0.75)
    assert summary["concentration_distribution"] == {"high": 0, "medium": 1, "low": 0}
    assert summary["most_certain_prompt"]["prompt"] == summary["most_uncertain_prompt"]["prompt"] == "observed"


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [True, False])
async def test_no_observations_have_no_average_or_extrema(monkeypatch: pytest.MonkeyPatch, failed: bool) -> None:
    runner = WordBenchRunner()
    missing = {"choices": [{"text": "x", "logprobs": {"tokens": ["x"]}}]}
    monkeypatch.setattr(
        runner, "_call_provider", AsyncMock(side_effect=[missing, TimeoutError() if failed else missing])
    )
    summary = runner.compare_distributions(await runner.run_benchmark(["one", "two"]))
    assert summary["total_prompts"] == 2
    assert summary["failed_prompts"] == int(failed)
    assert summary["unavailable_prompts"] == 2 - int(failed)
    assert summary["measured_prompts"] == 0
    assert summary["most_uncertain_prompt"] is summary["most_certain_prompt"] is None
    assert summary["avg_entropy"] is summary["avg_top_probability"] is None
    assert sum(summary["concentration_distribution"].values()) == 0


@given(st.lists(st.booleans(), max_size=16))
def test_legacy_missing_rows_do_not_change_a_measured_zero_entropy_distribution(rows: list[bool]) -> None:
    """Reports predating status used a null top token and zero entropy for missing data."""
    runner = WordBenchRunner()
    parsed = runner.capture.parse_logprobs({"choices": [{"text": "one", "logprobs": {"top_logprobs": [{"one": 0.0}]}}]})
    analysis = runner.capture.analyze_distribution(parsed)
    analysis.pop("status")
    missing = runner.capture.analyze_distribution({})
    missing.pop("status")
    missing.update(entropy=0.0, top_probability=0.0, concentration="low")
    results = [{"prompt": "observed", "analysis": analysis}]
    for failed in rows:
        if failed:
            results.append({"prompt": "failed", "error": "timeout", "analysis": None})
        else:
            results.append({"prompt": "missing", "analysis": missing})
    summary = runner.compare_distributions(results)
    assert summary["avg_entropy"] == 0
    assert summary["avg_top_probability"] == 1.0
    assert summary["most_certain_prompt"]["prompt"] == "observed"
    assert summary["measured_prompts"] == 1
    assert summary["failed_prompts"] == sum(rows)
    assert summary["unavailable_prompts"] == len(rows) - sum(rows)
