from __future__ import annotations

import math

import pytest

from tldw_Server_API.app.core.Evaluations.benchmark_utils import NextTokenCapture
from tldw_Server_API.app.core.Evaluations.wordbench_runner import WordBenchRunner


def test_parse_logprobs_completions_style():


    capture = NextTokenCapture(top_k=2)
    response = {
        "choices": [
            {
                "text": "x",
                "logprobs": {
                    "tokens": ["x"],
                    "top_logprobs": [
                        {"x": -0.1, "y": -1.0}
                    ],
                },
            }
        ]
    }

    parsed = capture.parse_logprobs(response)
    assert parsed["generated_token"] == "x"
    tokens = [t["token"] for t in parsed["top_tokens"]]
    assert tokens[:2] == ["x", "y"]


def test_parse_logprobs_chat_style():


    capture = NextTokenCapture(top_k=2)
    response = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "x"},
                "logprobs": {
                    "content": [
                        {
                            "token": "x",
                            "logprob": -0.1,
                            "top_logprobs": [
                                {"token": "x", "logprob": -0.1},
                                {"token": "y", "logprob": -1.0},
                            ],
                        }
                    ]
                },
            }
        ]
    }

    parsed = capture.parse_logprobs(response)
    assert parsed["generated_token"] == "x"
    tokens = [t["token"] for t in parsed["top_tokens"]]
    assert tokens[:2] == ["x", "y"]


@pytest.mark.asyncio
@pytest.mark.parametrize("style", ["completion", "chat"])
@pytest.mark.parametrize(
    ("count", "top3", "top5"),
    [
        (0, 0.0, 0.0), (1, 0.6, 0.6), (2, 0.9, 0.9), (3, 0.95, 0.95),
        (4, 0.95, 0.97), (5, 0.95, 0.985), (6, 0.95, 0.985),
    ],
)
async def test_runner_reports_observed_probability_mass(monkeypatch, style, count, top3, top5):
    runner = WordBenchRunner()
    probabilities = [0.6, 0.3, 0.05, 0.02, 0.015, 0.01][:count]
    entries = [
        {"token": str(index), "logprob": math.log(probability)}
        for index, probability in reversed(list(enumerate(probabilities)))
    ]
    generated = "0"
    if style == "completion":
        values = {entry["token"]: entry["logprob"] for entry in entries}
        choice = {"text": generated, "logprobs": {"tokens": [generated], "top_logprobs": [values]}}
    else:
        content = [{"token": generated, "top_logprobs": entries}]
        choice = {"message": {"content": generated}, "logprobs": {"content": content}}

    async def reply(provider, request):
        return {"choices": [choice]}

    monkeypatch.setattr(runner, "_call_provider", reply)
    result = await runner.analyze_prompt("next token")
    analysis = result["analysis"]
    assert analysis["cumulative_top3"] == pytest.approx(top3)
    assert analysis["cumulative_top5"] == pytest.approx(top5)
    assert analysis["top_token"] == (entries[-1]["token"] if entries else None)
    assert analysis["alternative_count"] == max(0, count - 1)
    assert f"Cumulative top 3: {top3:.3f}" in result["display"]
    assert f"Cumulative top 5: {top5:.3f}" in result["display"]
