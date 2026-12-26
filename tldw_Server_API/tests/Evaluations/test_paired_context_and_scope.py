"""Contrastive checks for context retention, program goals and named responsibilities."""

import json

import pytest

from tldw_Server_API.app.core.Research_Workspace.section_summaries import build_section_extraction_prompt


@pytest.mark.parametrize(("topic", "tail"), [
    ("**Survey operations.** The office conducts two surveys. ", "These functions could move to a new agency."),
    ("The agency head sets priorities. ", "This process begins with staff consultations."),
    ("The enabling act:\n\n1. Establishes the council.\n\n2. ", "Creates a non-voting seat on the board."),
])
def test_focused_boundary_retains_governing_paragraph(topic, tail):
    source = "Earlier work. " * 67 + "\n\n" + topic + tail + " Other material." * 30
    _, spans = build_section_extraction_prompt("Title", "", source, focused_qa=True)
    assert any(topic + tail in span["text"] for span in spans)
    assert "".join(s["text"] for s in spans) == source
    for span in spans:
        assert span["text"] == source[span["start_char"]:span["end_char"]]
        assert 0 < len(span["text"]) <= 1000


def test_focused_split_cannot_invent_context_for_an_isolated_fragment():
    source = "These functions could move. " + "X" * 2345
    _, spans = build_section_extraction_prompt("Title", "", source, focused_qa=True)
    assert "".join(s["text"] for s in spans) == source
    assert spans[0]["start_char"] == 0
    assert all(0 < s["end_char"] - s["start_char"] <= 1000 for s in spans)


async def _approve_everything(claim, *passages):
    """Even an overconfident verifier must keep a goal distinct from an outcome."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import verify_cited_text

    def approve(*args, **kwargs):
        result = {"propositions": [{"claim": claim, "evidence": passages[0], "supported": True}],
                  "actors_match": True, "scope_preserved": True, "conditions_preserved": True,
                  "label": "supported", "confidence": 0.98, "rationale": "All supported."}
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(result)}}]}

    evidence = {f"P{i}": {"text": source} for i, source in enumerate(passages, 1)}
    return await verify_cited_text(claim + " " + "".join(f"[{k}]" for k in evidence), evidence,
                                   provider="openai", model="test", analyze_fn=approve)


@pytest.mark.asyncio
@pytest.mark.parametrize(("claim", "status"), [
    ("The council expanded programs reducing pollution.", "unsupported"),
    ("The council expanded programs that reduce pollution.", "unsupported"),
    ("The council expanded programs which reduced pollution.", "unsupported"),
    ("The council expanded programs that aim to reduce pollution.", "supported"),
    ("The council expanded programs that could reduce pollution.", "supported"),
    ("The council expanded programs aimed at reducing pollution.", "supported"),
    ("The council expanded programs to reduce pollution.", "supported"),
])
async def test_a_program_goal_cannot_establish_an_effect(claim, status):
    result = await _approve_everything(claim, "The council expanded programs aimed at reducing pollution.")
    assert result["findings"][0]["status"] == status


@pytest.mark.asyncio
@pytest.mark.parametrize("claim", [
    "The council expanded programs reducing pollution.",
    "The council expanded programs that reduce pollution.",
])
async def test_achieved_result_can_have_its_own_evidence(claim):
    result = await _approve_everything(claim, "The council expanded programs aimed at reducing pollution.",
                                      "Those programs reduced pollution last year.")
    assert result["verdict"] == "supported"


def test_reuse_skips_only_affected_receipts():
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding

    evidence = {"P1": {"text": "New programs aimed at reducing pollution."}}
    assert not compatible_finding("propositions-v34", "Programs reducing pollution. [P1]", evidence)
    assert compatible_finding("propositions-v34", "The council meets on Friday. [P1]", evidence)


def test_program_relative_clause_rechecks_only_an_unsubstantiated_outcome():
    from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import compatible_finding
    from tldw_Server_API.app.core.Claims_Extraction.citation_scope_checks import scope_conflict

    aim = "The report describes programs aimed at embedding exporters in supply chains."
    actual = "These programs have embedded local exporters in supply chains."
    outcome = "The report describes programs that embed exporters in supply chains."
    evidence = {"P1": {"text": aim}}
    assert scope_conflict(outcome, [aim])
    assert not compatible_finding("propositions-v41", outcome, evidence)
    assert compatible_finding("propositions-v41", aim, evidence)
    assert compatible_finding("propositions-v41", "Programs that monitor exporters.", evidence)
    assert not scope_conflict("Programs that monitor exporters.", [aim])
    assert not scope_conflict(outcome, [aim, actual])
    assert compatible_finding("propositions-v41", outcome, {**evidence, "P2": {"text": actual}})
    assert compatible_finding("propositions-v42", outcome, evidence)


def test_organization_comparison_collects_distinct_cues_from_the_cited_excerpts():
    from tldw_Server_API.app.core.Claims_Extraction.workspace_citations import render_answer_headings

    context = render_answer_headings({
        "P2": {"text": "The director is manager of both staffs. Set clear lines of authority."},
        "P4": {"text": "The bureau should work toward a common position on behalf of the governor."},
        "P5": {"text": "Programs aimed at lowering costs."},
        "P6": {"resolution_error": "citation_source_unavailable"},
        "P7": {"text": "This confidential name is not a role cue."},
    })
    assert "management and authority" in context and "P2" in context
    assert "shared position" in context and "P4" in context
    assert "stated goal" in context and "P5" in context
    assert "confidential" not in context and "P6" not in context


def test_staff_scope_is_not_satisfied_by_the_other_offices_authority():
    from Helper_Scripts.Evals.paired_pdf_review import missing_parts, panel_cases

    case = next(c for c in panel_cases() if c["id"] == "X01")
    partial = "The chief sets priorities. OMB has legal authority and represents the EOP with one voice."
    assert set(missing_parts(case, partial)) == {"staff scope", "authority"}
    complete = "The chief manages the WHO and EOP staffs with clear authority. OMB represents a unified position."
    assert missing_parts(case, complete) == []


def test_management_review_recognizes_the_quoted_position_but_not_an_office_count():
    from Helper_Scripts.Evals.paired_pdf_review import missing_parts, panel_cases

    case = next(c for c in panel_cases() if c["id"] == "X01")
    shared = "OMB should work toward a “One OMB” position on behalf of the President. [P11]"
    assert "shared position" not in missing_parts(case, shared)
    assert "shared position" in missing_parts(case, "One OMB director coordinates agency communications. [P8]")


def test_less_supportive_is_a_review_signal_for_an_alternative():
    from Helper_Scripts.Evals.paired_pdf_review import missing_parts, panel_cases

    case = next(c for c in panel_cases() if c["id"] == "R02")
    assert missing_parts(case, "FTC regional offices. Another group was less supportive.") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "status"), [
    ("Office of Public Liaison", "supported"),
    ("Office of Legislative Affairs", "unsupported"),
])
async def test_similar_office_names_need_matching_source_initials(name, status):
    result = await _approve_everything(
        f"For the {name}, the author recommends a director with campaign experience.",
        "The OPL Director should have campaign experience.",
    )
    assert result["findings"][0]["status"] == status


@pytest.mark.asyncio
async def test_explicit_office_name_outweighs_automatic_initials():
    claim = "The Office of Public Liaison director should have campaign experience."
    result = await _approve_everything(claim, "The Office of Public Liaison (PL) director should have campaign experience.")
    assert result["verdict"] == "supported"


def test_short_summary_budgets_leave_headroom_and_preserve_identity():
    from tldw_Server_API.app.core.Research_Workspace.section_summaries import build_section_overview_instruction

    question = "Summarize the chapter in 120–180 words."
    qa, _ = build_section_extraction_prompt("Title", question, "Text", focused_qa=True)
    overview = build_section_overview_instruction("summary", question, {"selected_sections": 1})
    for prompt in (qa, overview):
        assert "5 sentences" in prompt
        assert "24–32" in prompt
        assert "office initials" in prompt
    general, _ = build_section_extraction_prompt("Title", "Describe the chapter.", "Text", focused_qa=True)
    assert "5 sentences" not in general
    tight, _ = build_section_extraction_prompt("Title", "Use 127–128 words.", "Text", focused_qa=True)
    assert "5 sentences" not in tight


@pytest.mark.asyncio
async def test_capitalized_director_title_is_not_part_of_office_initials():
    result = await _approve_everything(
        "The Office of Market Research Director should have campaign experience.",
        "The OMR Director should have campaign experience.",
    )
    assert result["verdict"] == "supported"


def test_paired_claim_regressions_load_through_the_production_eval_schema():
    import hashlib
    from pathlib import Path

    from Helper_Scripts.Evals.run_political_pdf_eval import load_verification_regressions

    path = Path(__file__).resolve().parents[3] / "Helper_Scripts/Evals/configs/political_pdf_intent_context.v1.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cases, _ = load_verification_regressions({
        "source": {"sha256": "7f2e97507370bbadb109034ecda0085c5a2e5f3837cfb843da272c3a41523c4c"},
        "verification_regressions": {"path": str(path), "sha256": digest},
    })
    assert len(cases) == 10
    for positive, negative in zip(cases[::2], cases[1::2], strict=True):
        assert positive["expected_statuses"] == ["supported"]
        assert "supported" not in negative["expected_statuses"]
        assert positive["evidence"] == negative["evidence"] or positive["evidence"][-1] == negative["evidence"][-1]


def test_indented_list_moves_with_its_introduction():
    introduction = "The housing bill:\n\n   1. Establishes a council.\n\n   2. "
    proposal = "Creates a non-voting seat for each district. "
    source = "Earlier work. " * 66 + "\n\n" + introduction + proposal + " Other material." * 24
    _, spans = build_section_extraction_prompt("Title", "", source, focused_qa=True)
    assert any(introduction + proposal in span["text"] for span in spans)
