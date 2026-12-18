"""Source selection, validation and correction for short briefs."""
import json

import pytest
from hypothesis import given, strategies as st

from tldw_Server_API.app.core.Research_Workspace.source_briefs import (
    brief_requested, candidate_prompt, correction_prompt, evidence_plan, planning_prompt, repair_issues,
)


pytestmark = pytest.mark.unit
QUESTION = "Summarize the housing rules in 80–140 words for a general reader."
SOURCE = {"P1": "Tenants of new units may ask for a grant if approved by the board.",
          "P2": "The city reviews applications."}
ROW = {"source": "P1", "actor": "Tenants of new units", "action": "may ask for a grant",
       "condition": "if approved by the board", "role": "point"}


def test_only_short_summary_requests_enable_extra_work():
    assert brief_requested(QUESTION)
    assert brief_requested("Write a short summary for beginners.")
    assert not brief_requested("Does the executive summary give an example?")
    assert not brief_requested("Summarize in 400–500 words for beginners.")
    assert not brief_requested("Which tenants apply in 80–140 words?")


def test_picker_retains_conditions_deduplicates_and_rejects_cross_passage_facts():
    plan = evidence_plan(json.dumps({"claims": [
        ROW, ROW, dict(ROW, source="P2"), dict(ROW, action="may evict tenants"),
        dict(ROW, condition="if approved by the city"), dict(ROW, actor="The city"),
    ]}), SOURCE)
    assert plan == [ROW]
    assert "source" in planning_prompt(QUESTION, SOURCE)
    draft = candidate_prompt(QUESTION, plan, SOURCE)
    assert SOURCE["P1"] in draft and SOURCE["P2"] not in draft
    assert "if approved by the board" in draft


@given(text=st.text(max_size=100))
def test_invalid_evidence_never_becomes_an_instruction(text):
    assert not evidence_plan(json.dumps({"claims": [dict(ROW, source="P7", action=text)]}), SOURCE)


def test_repair_needs_completed_assessment_and_uses_only_flagged_evidence():
    report = {"findings": [
        {"status": "supported", "text": "The city reviews applications."},
        {"status": "unsupported", "text": "All tenants qualify.", "reason": "wrong scope"},
    ]}
    metrics = {"integrity_valid": True, "all_claims_evaluated": True}
    assert not repair_issues({}, {}, report)
    assert not repair_issues({}, dict(metrics, integrity_valid=False), report)
    issues = repair_issues({"summary_length_valid": False}, metrics, report)
    assert len(issues) == 2 and "wrong scope" in str(issues)
    assert "reviews applications" not in str(issues)
    prompt = correction_prompt(QUESTION, "All tenants qualify [P1].", SOURCE, issues)
    assert "wrong scope" in prompt and SOURCE["P1"] in prompt
    assert "Keep supported" in prompt
    assert not repair_issues({}, metrics, {"findings": report["findings"][:1]})


def test_noncontiguous_selection_does_not_offer_a_dropped_id_in_format_examples():
    """The writer and the separate correction must share the exact selected vocabulary."""
    sources = {"P7": SOURCE["P1"]}
    plan = [dict(ROW, source="P7")]
    for prompt in (candidate_prompt(QUESTION, plan, sources),
                   correction_prompt(QUESTION, "A draft [P7].", sources, [])):
        assert "P1" not in prompt
        assert '"source_span_ids":["P7"]' in prompt
