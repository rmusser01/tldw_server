"""Verify common-row comparisons and conservative four-way decisions."""

from itertools import product

import pytest

from tldw_Server_API.app.core.Prompt_Management.prompt_studio.ablation_scores import (
    VARIANTS,
    ablation_report,
    choose_variant,
)

IDS = dict(zip(VARIANTS, (18, 35, 40, 41), strict=True))


def experiment(*scores):
    cases = list(range(1, len(scores) + 1))
    preview = {"ready": True, "held_out_ids": cases, "protocol": "studio_ablation_v1", "held_out_count": len(cases)}
    snap = {
        "sources": {"original": {"id": 18}, "rewrite": {"id": 35}},
        "preview": preview,
        "graders": {str(i): "exact_response" for i in cases},
    }
    sides = {
        str(i): {
            role: {"score": value, "outcome": "graded", "run_id": i * 4 + j, "reason": None}
            for j, (role, value) in enumerate(zip(VARIANTS, row, strict=True))
        }
        for i, row in enumerate(scores, 1)
    }
    return snap, sides


def test_all_winners_and_ties():
    for scores in product(range(4), repeat=4):
        values = dict(zip(VARIANTS, scores, strict=True))
        best = max(scores)
        role, reason = choose_variant(values, complete=True)
        if scores.count(best) > 1:
            assert (role, reason) == ("original", "tie")
        elif best == scores[0]:
            assert (role, reason) == ("original", "original_best")
        else:
            assert values[role] == best and reason == "variant_improved"
        assert choose_variant(values, complete=False) == ("original", "incomplete_evidence")


def test_comparable_rows_and_interaction():
    snap, rows = experiment((0, 1, 0, 1), (1, 0, 1, 1), (0, 1, 0, 1), (0, 0, 1, 1), (1, 1, 1, 1))
    report = ablation_report(snap, rows, IDS, reason=None)
    assert report["recommended_prompt_id"] == 41
    assert report["complete_count"] == 5
    assert report["contrasts"] == pytest.approx(
        {
            "rewrite_without_examples": 0.2,
            "rewrite_with_examples": 0.4,
            "examples_on_original": 0.2,
            "examples_on_rewrite": 0.4,
            "combined": 0.6,
            "interaction": 0.2,
        }
    )
    r = report["variants"]["rewrite"]
    assert (r["gained"], r["regressed"], r["unchanged"]) == (2, 1, 2)
    assert report["variants"]["original"]["unchanged"] == 5
    assert ablation_report(snap, dict(reversed(rows.items())), IDS, reason=None) == report


def test_stopped_or_partial_never_promotes():
    snap, rows = experiment((0, 0, 1, 0), (1, 1, 1, 1))
    cancelled = ablation_report(snap, rows, IDS, reason="cancelled")
    assert cancelled["decision_reason"] == "cancelled" and cancelled["recommended_prompt_id"] == 18
    rows["2"]["rewrite"] = {"outcome": "failed", "reason": "timeout", "run_id": None, "score": None}
    partial = ablation_report(snap, rows, IDS, reason=None)
    assert partial["decision_reason"] == "incomplete_evidence" and partial["recommended_prompt_id"] == 18
    assert partial["complete_count"] == 1 and partial["variants"]["original"]["mean"] == 0
    assert partial["variants"]["rewrite"]["failed"] == 1
    del rows["1"]["original"]
    empty = ablation_report(snap, rows, IDS, reason=None)
    assert empty["variants"]["original"]["not_run"] == 1
    assert all(v["mean"] is None for v in empty["variants"].values())
    assert all(value is None for value in empty["contrasts"].values())


@pytest.mark.parametrize("value", [None, True, -1, 1.1, float("inf"), float("nan"), "1"])
def test_invalid_grades_rejected(value):
    snap, rows = experiment((value, 1, 0, 0), (0, 1, 0, 0))
    with pytest.raises(ValueError):
        ablation_report(snap, rows, IDS, reason=None)


def test_usage_has_own_coverage_and_does_not_vote():
    snap, rows = experiment((0, 0, 0, 1), (1, 1, 0, 1), (0, 0, 0, 0))
    rows["1"]["rewrite_examples"]["usage"] = {"total_tokens": 90, "latency_ms": 0, "cost": 0, "currency": "USD"}
    rows["2"]["rewrite_examples"]["usage"] = {"input_tokens": 30, "latency_ms": 50, "cost": 1, "currency": "EUR"}
    rows["3"]["rewrite_examples"]["usage"] = {"cost": 0, "currency": "USD"}
    report = ablation_report(snap, rows, IDS, reason=None)
    usage = report["variants"]["rewrite_examples"]["usage"]
    assert usage["input_tokens"] == {"observed": 1, "mean": 30}
    assert usage["latency_ms"] == {"observed": 2, "mean": 25}
    assert usage["cost"] == {"observed": 3, "mean": None, "currency": None}
    assert report["recommended_prompt_id"] == 41
    del rows["2"]["original"]
    cost = ablation_report(snap, rows, IDS, reason=None)["variants"]["rewrite_examples"]["usage"]["cost"]
    assert cost == {"observed": 2, "mean": 0, "currency": "USD"}


def test_duplicate_or_missing_run_identity_rejected():
    snap, rows = experiment((0, 1, 0, 0), (0, 1, 0, 0))
    for bad_id in (None, False, rows["1"]["rewrite"]["run_id"]):
        rows["1"]["original"]["run_id"] = bad_id
        with pytest.raises(ValueError):
            ablation_report(snap, rows, IDS, reason=None)


def test_swapped_sources_cannot_change_a_stopped_decision():
    snap, rows = experiment((0, 1, 0, 0), (0, 1, 0, 0))
    with pytest.raises(ValueError):
        ablation_report(snap, rows, {**IDS, "original": 35, "rewrite": 18}, reason="cancelled")


@pytest.mark.parametrize("bad_reason", [{"private": "text"}, "A" * 120, "sensitive output"])
def test_non_code_reasons_rejected(bad_reason):
    snap, rows = experiment((0, 1, 0, 0), (0, 1, 0, 0))
    rows["1"]["original"] = {"outcome": "failed", "reason": bad_reason, "score": None, "run_id": None}
    with pytest.raises(ValueError):
        ablation_report(snap, rows, IDS, reason=None)


def test_invalid_usage_cannot_affect_evidence_or_counts():
    snap, rows = experiment((0, 1, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0))
    rows["1"]["original"]["usage"] = {"cost": 0.2, "currency": ["USD"]}
    rows["2"]["original"]["usage"] = "bad"
    del rows["3"]["rewrite"]
    report = ablation_report(snap, rows, IDS, reason=None)
    assert report["variants"]["original"]["usage"]["cost"]["mean"] is None
    for variant in report["variants"].values():
        assert variant["graded"] + variant["failed"] + variant["not_run"] == 3
        assert variant["gained"] + variant["regressed"] + variant["unchanged"] == 2


def test_unattempted_reason_and_distinct_effects():
    snap, rows = experiment((0, 1, 0, 1), (0, 1, 1, 1), (0, 0, 0, 1), (1, 1, 0, 1))
    assert ablation_report(snap, rows, IDS, reason=None)["contrasts"] == {
        "rewrite_without_examples": 0.5,
        "rewrite_with_examples": 0.75,
        "examples_on_original": 0,
        "examples_on_rewrite": 0.25,
        "combined": 0.75,
        "interaction": 0.25,
    }
    rows["1"]["rewrite"] = {"outcome": "not_run", "reason": "budget_exhausted"}
    report = ablation_report(snap, rows, IDS, reason="failed")
    assert report["rows"][0]["cells"]["rewrite"]["reason"] == "budget_exhausted"
