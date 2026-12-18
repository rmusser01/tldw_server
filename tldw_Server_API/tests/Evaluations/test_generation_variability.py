"""Distinguish observed summary variation from missing or changing judge decisions."""

import json

import pytest

from Helper_Scripts.Evals.political_pdf_eval_report import _qa_metrics
from Helper_Scripts.Evals.qa_stability import compare


def _metrics(summary, finish="stop"):
    """Use valid rows to isolate the inline citation order in the answer."""
    evidence = [{"claim": "The team packed tents.", "source_span_ids": ["P1"]}]
    message = {"content": json.dumps({"summary": summary, "evidence": evidence})}
    request = {"context_evidence": {"passages": [{"id": "P1"}, {"id": "P2"}]}}
    return _qa_metrics({"choices": [{"message": message, "finish_reason": finish}]}, request)[0]


def test_summary_fingerprint_preserves_repeated_references_separately_from_evidence():
    first = _metrics("The team packed tents [P1]. They brought food [P2][P1].")
    second = _metrics("They packed tents [P1]. They brought food [P2][P1].")
    assert first["summary_fingerprint"] != second["summary_fingerprint"]
    assert first["inline_citations"] == second["inline_citations"] == ["P1", "P2", "P1"]
    assert first["cited_span_ids"] == ["P1"]


def test_truncation_does_not_supply_a_comparable_generation():
    assert not _metrics("Partial [P1].", "length").get("summary_fingerprint")


@pytest.mark.parametrize("changed_input", [False, True])
def test_generation_changes_do_not_require_completed_verification(changed_input):
    before = {"one": ("first", "config", None, None, ("text", ("P1",)))}
    after = {"one": ("next", "other" if changed_input else "config", True, "draft", ("new", ("P2",)))}
    result = compare(before, after)
    assert result["same_input_summaries"] == int(not changed_input)
    assert result["changed_summaries"] == result["changed_inline_citations"] == ([] if changed_input else ["one"])
    assert result["incomplete"] == ["one"]
    assert result["same_input_decisions"] == 0


def test_judge_payload_change_does_not_imply_answer_changed():
    answer = ("same summary", ("P1",))
    first = {"one": ("first", "config", False, "old", answer)}
    repeat = {"one": ("next", "config", True, "new", answer)}
    report = compare(first, repeat)
    assert report["same_input_summaries"] == 1
    assert report["changed_drafts"] == ["one"]
    assert not report["changed_summaries"] and not report["changed_inline_citations"]
