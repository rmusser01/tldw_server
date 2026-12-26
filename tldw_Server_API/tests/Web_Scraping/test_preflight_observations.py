"""Coverage and outcome checks for synthetic preflight reports."""

from __future__ import annotations

from copy import deepcopy
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Web_Scraping.preflight import runner
from tldw_Server_API.app.core.Web_Scraping.runtime import PolicyDecision
from tldw_Server_API.app.core.Web_Scraping.scraper_analyzers.recommendations import generate_recommendations
from tldw_Server_API.app.core.Web_Scraping.scraper_analyzers.scoring import calculate_difficulty_score

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
@pytest.mark.parametrize("error_code", ["policy_denied", "policy_error"])
async def test_primary_policy_failure_gives_no_access_advice(monkeypatch: pytest.MonkeyPatch, error_code: str) -> None:
    policy = AsyncMock()
    if error_code == "policy_denied":
        policy.decide.return_value = PolicyDecision(False, "strict", "denied", "preflight", "test")
    else:
        policy.decide.side_effect = RuntimeError("unavailable checker")
    monkeypatch.setattr(runner, "_default_policy_checker", lambda: policy)

    report = await runner.gather_analysis("https://example.invalid/article")

    assert report["score"] == {"score": 0, "label": "Unknown"}
    assert report["recommendations"]["tools"] == []
    assert "policy" in " ".join(report["recommendations"]["strategy"]).lower()
    assert {item["error_code"] for item in report["results"].values()} == {error_code}


@pytest.mark.parametrize(
    "status",
    ["policy_denied", "timeout", "unavailable", "external_tool_disabled", "budget_exhausted", "error"],
)
def test_stale_signals_from_unavailable_checks_are_ignored(status: str) -> None:
    results = {
        "robots": {"status": "success", "crawl_delay": 1},
        "js": {"status": status, "js_required": True},
        "captcha": {"status": status, "captcha_detected": True},
        "behavioral": {"status": status, "honeypot_detected": True},
        "rate_limit": {"status": status, "results": {"blocking_code": 429, "requests_sent": 2}},
    }
    original = deepcopy(results)
    assert calculate_difficulty_score(results) == {"score": 0, "label": "Unknown"}
    recommendations = generate_recommendations(results)
    assert recommendations["tools"] == []
    assert "unknown" in " ".join(recommendations["strategy"]).lower()
    assert original == results


@pytest.mark.parametrize(
    "results",
    [{}, {"tls": {"status": "inconclusive"}}, {"captcha": {"status": "error", "error_code": "timeout"}}],
)
def test_unobserved_reports_do_not_infer_easy_access(results: dict[str, Any]) -> None:
    assert calculate_difficulty_score(results) == {"score": 0, "label": "Unknown"}
    assert generate_recommendations(results)["tools"] == []


def test_valid_negative_result_is_measured_and_coverage_is_visible() -> None:
    results = {"tls": {"status": "inactive"}, "js": {"status": "error", "error_code": "timeout"}}
    assert calculate_difficulty_score(results) == {"score": 0, "label": "Easy"}
    advice = generate_recommendations(results)
    assert advice["tools"] == []
    assert "1 of 8" in " ".join(advice["strategy"])


def test_mixed_results_keep_measured_score_only() -> None:
    results = {
        "robots": {"status": "not_found"},
        "behavioral": {"status": "success", "honeypot_detected": True},
        "js": {"status": "success", "js_required": False},
        "captcha": {"status": "error", "error_code": "timeout", "captcha_detected": True},
        "waf": {"status": "external_tool_disabled"},
    }
    assert calculate_difficulty_score(results) == {"score": 2, "label": "Easy"}
    advice = generate_recommendations(results)
    assert advice["tools"] == []
    assert "2 of 8" in " ".join(advice["strategy"])
