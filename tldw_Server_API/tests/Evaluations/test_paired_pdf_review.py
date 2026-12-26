"""Check answer completeness separately from whether Claims accepts the written facts."""

import json
from pathlib import Path

import pytest
from Helper_Scripts.Evals import paired_pdf_review as review


def test_frozen_15_is_portable_and_has_both_baselines():
    panel = json.loads((Path(review.__file__).parent / "configs/mandate_15.v1.json").read_text())
    cases = panel["cases"]
    assert len({case["id"] for case in cases}) == panel["case_count"] == len(cases) == 15
    assert all(c["source_pages"] and c["review_parts"] for c in cases)
    assert review.totals([c["notebooklm"] for c in cases]) == [13, 15, 9, 10, 8]
    assert review.totals([c["previous_luna"] for c in cases]) == [11, 12, 10, 10, 8]


@pytest.mark.parametrize(("case_id", "base", "add", "missing"), [
    ("H06", "The main proposal supports employee involvement organizations and a board seat. "
     "The alternative proposes Worker’s Choice in right-to-work states.",
     " Qualifying corporations would offer a non-voting seat.", {"eligibility", "voting limit"}),
    ("X01", "The chief manages the White House Office and EOP staffs. OMB represents the President.",
     " The chief has clear authority. OMB presents a unified position.", {"authority", "shared position"}),
])
def test_supported_but_incomplete_prose(case_id, base, add, missing):
    case = next(c for c in review.panel_cases() if c["id"] == case_id)
    assert set(review.missing_parts(case, base)) == missing
    assert review.missing_parts(case, base + add) == []


def test_presence_hints_match_whole_words_and_do_not_count_reference_labels():
    case = {"review_parts": {"office": ["OMB"], "year": ["2020"]}}
    assert review.missing_parts(case, "A tomb [2020].") == ["office", "year"]
    assert review.missing_parts(case, "OMB in 2020 [P1].") == []


@pytest.mark.parametrize("score", ["1111", "1111?", "01111", "", "111111"])
def test_missing_or_inconsistent_grades_cannot_inflate_results(score):
    with pytest.raises(ValueError):
        review.totals([score])


def test_grade_packet_must_match_the_current_first_attempt():
    rows = [{"id": "a", "answer": "Answer", "fingerprint": "new", "notebooklm": "11010", "previous_luna": "11111"}]
    grades = {"a": {"fingerprint": "new", "score": "11111"}}
    assert review.compare_grades(rows, grades)["notebooklm_gains"] == ["a"]
    grades["a"]["fingerprint"] = "old"
    with pytest.raises(ValueError, match="Mismatched"):
        review.compare_grades(rows, grades)
    with pytest.raises(ValueError, match="every"):
        review.compare_grades(rows, {})


def test_repeat_attribution_separates_rewriting_from_verdict_changes():
    from Helper_Scripts.Evals.qa_stability import compare

    first = dict.fromkeys("abcde", ("first", "input", True, "body-1"))
    second = {"a": ("second", "input", False, "body-1"),
              "b": ("second", "input", False, "body-2"),
              "c": ("second", "input", True, "body-2"),
              "d": ("second", "different", False, "body-2"),
              "e": ("second", "input", None, None)}
    result = compare(first, second)
    assert result["approval_changes"] == ["a", "b"]
    assert result["changed_drafts"] == ["b", "c"]
    assert result["same_draft_approval_changes"] == ["a"]
    assert result["incomplete"] == ["e"]


def test_generation_checklist_is_shared_with_default_rag():
    from tldw_Server_API.app.core.Prompt_Management.service_prompts import _RAG_ANSWER_DEFAULT
    from tldw_Server_API.app.core.Research_Workspace.section_summaries import build_section_extraction_prompt

    qa, _ = build_section_extraction_prompt("Council", "Compare both options.", "Text", focused_qa=True)
    for prompt in (qa, _RAG_ANSWER_DEFAULT):
        assert "question order" in prompt
        assert "voting rights" in prompt
        assert "one measure" in prompt
        assert "read the answer alone" in prompt
    assert "notebooklm" not in qa.lower()


@pytest.mark.parametrize(("summary", "expected"), [
    ("The council acts [P1]. The mayor signs [P2].", []),
    ("The council acts. The mayor signs [P2].", ["shared_trailing_citation"]),
    ("The council acts [P1]. The mayor signs.", ["missing_citation"]),
    ("The council acts [P9].", ["unknown_citation"]),
    ("The U.S. council acts [P1][P2].", []),
    ("[P1]", ["citation_without_claim"]),
])
def test_answer_only_coverage_is_independent_of_valid_evidence_rows(summary, expected):
    from Helper_Scripts.Evals.run_political_pdf_eval import completion_checks

    parsed = {"summary": summary, "evidence": [{"claim": "The council acts.", "source_span_ids": ["P1"]}]}
    body = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(parsed)}}]}
    metrics = completion_checks(body, [{"id": "P1"}, {"id": "P2"}], "Who signs?", strict=True)
    assert metrics["structured_output_valid"]
    assert [gap["reason"] for gap in metrics["citation_review"]] == expected
    assert metrics["passed"] is (not expected)
    assert "citation_review" not in completion_checks(body, [{"id": "P1"}])


@pytest.mark.parametrize(("change", "linked"), [
    ({}, True), ({"source_id": "other"}, False), ({"start_char": 18}, False),
    ({"navigation_version": "new"}, False), ({"media_id": 2}, False),
])
def test_continuation_hint_requires_exact_canonical_adjacency(change, linked):
    from tldw_Server_API.app.core.Claims_Extraction.workspace_citations import render_answer_headings

    common = {"media_id": 1, "source_id": "s", "navigation_version": "v1"}
    first = dict(common, start_char=0, end_char=17, text="Survey functions.")
    second = dict(common, start_char=17, end_char=43, text="These functions may move.")
    context = render_answer_headings({"P3": {**second, **change}, "P8": first})
    assert ("P8 → P3" in context) is linked
    assert "Survey functions" not in context
    assert ("cite both" if linked else "missing") in context
    assert len(context) <= 16_000


def test_absent_first_answer_counts_as_a_loss_with_a_bound_zero_grade():
    rows = [{"id": "a", "answer": "", "fingerprint": "new", "notebooklm": "11111", "previous_luna": "11111"}]
    grades = {"a": {"fingerprint": "new", "score": "00000"}}
    result = review.compare_grades(rows, grades)
    assert result["current"] == [0, 0, 0, 0, 0]
    assert result["notebooklm_losses"] == ["a"]
    assert result["unanswered"] == ["a"]


@pytest.mark.parametrize(("fingerprint", "score"), [("old", "00000"), ("new", "10000"), ("new", "11111")])
def test_absent_first_answer_rejects_stale_grades_and_partial_credit(fingerprint, score):
    rows = [{"id": "a", "answer": "", "fingerprint": "new", "notebooklm": "11111", "previous_luna": "11111"}]
    with pytest.raises(ValueError, match="Mismatched"):
        review.compare_grades(rows, {"a": {"fingerprint": fingerprint, "score": score}})
