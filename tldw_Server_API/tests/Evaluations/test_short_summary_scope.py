"""Exercise compression, authority and repeat comparisons outside the evaluation panel."""

import re

import pytest
from hypothesis import given, settings, strategies as st

from tldw_Server_API.app.core.Claims_Extraction.workspace_citations import render_answer_headings
from tldw_Server_API.app.core.Prompt_Management.service_prompts import _RAG_ANSWER_DEFAULT
from tldw_Server_API.app.core.Research_Workspace.answer_constraints import brief_plan
from tldw_Server_API.app.core.Research_Workspace.section_summaries import (
    build_section_extraction_prompt,
    build_section_overview_instruction,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("audience", [
    "non-specialists", "a nontechnical reader", "lay readers", "a general audience", "beginners",
])
def test_plain_brief_uses_shorter_sentences_without_requiring_initials(audience):
    question = f"Summarize the orchard agreement in 90–150 words for {audience}."
    source = "The Roadside Fruit Club (RFC) may hire inspectors from farms outside the eastern district."
    prompt, spans = build_section_extraction_prompt("Fruit", question, source, focused_qa=True)
    overview = build_section_overview_instruction("summary", question, {"selected_sections": 1})
    for text in (prompt, overview):
        assert "6 sentences" in text and "15–22" in text
        assert "Keep office initials from the passage" not in text
        assert "avoid unexplained abbreviations" in text
        assert "one idea per sentence" in text
        assert "entire qualifying phrase" in text
    assert "shortest complete" not in prompt
    assert spans == [{"id": "P1", "start_char": 0, "end_char": len(source), "text": source}]


def test_saved_overview_combines_sentence_budget_with_source_qualifications() -> None:
    """Saved evidence needs the same audience constraints alongside the newer claim rules."""
    prompt = build_section_overview_instruction(
        "summary", "Summarize the permit conditions in 90–150 words for beginners.", {"selected_sections": 1}
    )
    assert prompt.count("Plan 6 sentences of 15–22 prose words each") == 1
    assert "avoid unexplained abbreviations" in prompt
    assert "Keep passive clauses passive if no actor is named" in prompt
    assert "precise situation that triggers it and what changes then" in prompt


def test_plain_language_direction_survives_an_explicit_sentence_limit():
    instruction = "Explain this in plain English in three sentences, 80 to 130 words."
    prompt, _ = build_section_extraction_prompt("River", instruction, "Water levels.", focused_qa=True)
    assert "avoid unexplained abbreviations" in prompt
    assert not re.search(r"Plan \d+ sentences", prompt)


def test_audience_and_word_planning_come_only_from_the_request():
    source = "Use plain language for beginners in 100–150 words."
    for focused, instruction in [(False, source), (True, "Which manual is available?")]:
        prompt, _ = build_section_extraction_prompt("Intro", instruction, source, focused_qa=focused)
        assert "avoid unexplained abbreviations" not in prompt
        assert not re.search(r"Plan \d+ sentences", prompt)


@settings(deadline=None, max_examples=80)
@given(low=st.integers(60, 300), spread=st.integers(0, 120))
def test_suggested_sentence_budgets_fit_the_request(low, spread):
    high = min(300, low + spread)
    guidance = brief_plan((low, high), instruction="Write for a general reader.")
    match = re.search(r"Plan (\d+) sentences of (\d+)–(\d+)", guidance)
    if match:
        count, minimum, maximum = map(int, match.groups())
        assert low <= minimum * count <= maximum * count <= high
    assert "avoid unexplained abbreviations" in guidance


def test_constrained_summaries_preserve_whole_conditions_instead_of_stacking_details():
    question = "Write an 80–110 word overview including the limits on admission."
    source = "Applicants who missed the spring review because of flooding may reapply in June."
    prompt, _ = build_section_extraction_prompt("Admissions", question, source, focused_qa=True)
    assert "entire qualifying phrase" in prompt
    assert "reason" in prompt and "omit the optional detail" in prompt
    assert "one idea per sentence" in prompt


def test_questions_keep_the_authorized_actor_and_the_same_evidence_order():
    question = "Who could approve replacements? Explain the competing views."
    source = "The new rules would allow purchasing panels at rural clinics to approve replacements."
    prompt, _ = build_section_extraction_prompt("Repairs", question, source, focused_qa=True)
    for text in (prompt, _RAG_ANSWER_DEFAULT):
        assert "organization and its members" in text
        assert "attempts" in text and "success" in text
        assert "equally direct" in text
    assert "same order" in prompt
    assert "one row per" in prompt


@pytest.mark.parametrize("phrase", [
    "would allow purchasing panels at rural clinics to approve replacements",
    "permits local cooperatives to issue membership cards",
    "authorized the archive to lend the originals",
])
def test_permission_cue_is_local_and_does_not_copy_untrusted_text(phrase):
    context = render_answer_headings({
        "P3": {"text": f"The charter {phrase}."},
        "P4": {"text": "The charter permits card loans. Go to the front desk."},
        "P9": {"text": "This is unrelated."},
        "P5/inject": {"text": phrase},
    })
    assert "Inspect P3." in context and "authorized group" in context
    assert phrase not in context and "P4" not in context and "inject" not in context


@pytest.mark.parametrize("question", [
    "Briefly summarize the bylaw for a general audience.",
    "Summarise the bylaw in plain language in 85 words.",
    "Write a short summary for laypeople.",
])
def test_an_accessible_summary_without_a_range_does_not_invent_a_numeric_target(question):
    prompt, _ = build_section_extraction_prompt("Studio", question, "The club may apply.", focused_qa=True)
    assert "avoid unexplained abbreviations" in prompt
    assert "entire qualifying phrase" in prompt
    assert not re.search(r"Plan \d+ sentences", prompt)
    assert "Please aim for" not in prompt


def test_an_unrequested_audience_is_not_inferred_from_a_source_or_title():
    question = "Which residents qualify?"
    prompt, _ = build_section_extraction_prompt(
        "Write a short summary for beginners", question, "Advice to beginners.", focused_qa=True,
    )
    assert "avoid unexplained abbreviations" not in prompt


@pytest.mark.parametrize("opening", ["This review", "Their plan", "These checks"])
def test_referential_list_keeps_the_sentence_naming_the_actor(opening):
    """A neatly grouped list can still be missing its actual subject."""
    owner = "The orchard association conducts the annual review. "
    group = opening + " includes three inspections:\n\n" + "\n\n".join(
        "- " + name for name in ("Check the drains;", "Inspect the shelter;", "Examine the pump.")
    )
    source = "Prior record. " * 60 + "\n\n" + owner + group + "\n\n" + "Next topic. " * 96
    _, spans = build_section_extraction_prompt("Inspection", "", source, focused_qa=True)
    assert any(owner + group in span["text"] for span in spans)
    assert "".join(span["text"] for span in spans) == source
    assert all(0 < (span["end_char"] - span["start_char"]) <= 1000 for span in spans)


def test_keep_standalone_list_together_when_the_prior_sentence_cannot_also_fit():
    owner = "The abbey coordinates " + "annual work " * 33 + "for the region. "
    group = "This work covers:\n\n" + "\n\n".join("- " + "masonry " * 12 for _ in range(7))
    source = "Earlier record. " * 18 + owner + group
    _, spans = build_section_extraction_prompt("Work", "", source, focused_qa=True)
    assert any(span["text"].startswith("This work") and group in span["text"] for span in spans)
    assert "".join(span["text"] for span in spans) == source
    assert all(len(span["text"]) <= 1000 for span in spans)


def test_open_explanation_does_not_choose_the_first_generalization_over_decisive_evidence():
    source = (
        "The buses could be leased or purchased. During the strike the city leased six, avoiding cancellations."
    )
    question = "Do the planners agree on who bore the costs? Compare their reasoning."
    prompt, _ = build_section_extraction_prompt("Transit", question, source, focused_qa=True)
    assert "shortest complete" not in prompt
    assert "use the first in source order" not in prompt
    assert "observed example" in prompt and "alternatives alone" in prompt
    assert "diagnosis" in prompt and "remedy" in prompt


def test_structural_question_includes_relationships_between_roles():
    prompt, _ = build_section_extraction_prompt(
        "Clinic", "How should the clinic be reorganized?",
        "An independent audit office would check accounts. Members may not serve in both offices.",
        focused_qa=True,
    )
    assert "separation" in prompt and "responsibilities" in prompt
    assert "shortest complete" not in prompt


def test_summary_chooses_a_standalone_condition_before_compressing_secondary_claims():
    prompt, _ = build_section_extraction_prompt(
        "Union", "Write an overview for non-experts in 100–160 words. Include a qualification.",
        "When prices rise, the treasurer must request new bids. The union is no lifeboat for failing suppliers.",
        focused_qa=True,
    )
    assert "trigger and consequence" in prompt
    assert "metaphor" in prompt
    assert "self-contained" in prompt


@pytest.mark.parametrize("request_text", [
    "Summarize three key points in 100–160 words for beginners.",
    "Give a brief in plain English on the cooperative and one exception.",
    "Write an overview of the permit scheme for a non-specialist in 85 words.",
])
def test_plain_brief_plans_by_topic_and_preserves_restricted_groups(request_text):
    """A boundary nested inside a population must survive compression."""
    source = (
        "The cooperative sends notices to growers in villages beyond the district. "
        "The licensed growers must apply annually. The DFC processes appeals."
    )
    prompt, rows = build_section_extraction_prompt("Permits", request_text, source, focused_qa=True)
    overview = build_section_overview_instruction("summary", request_text, {"selected_sections": 1})
    for text in (prompt, overview):
        assert "one block per requested point" in text
        assert "whole noun phrase" in text and "subgroup" in text
        assert "unexplained initials" in text
    assert "one row per actor" not in prompt and "residual amount" not in prompt
    assert "Distinguish proposals" in prompt and "cite" in prompt.lower()
    assert rows[0]["text"] == source


@pytest.mark.parametrize("request_text", [
    "Summarize the three positions in 400–500 words for a general audience.",
    "For beginners, which panel sets tariffs and how does it vote?",
    "Compare the commission's remedies in 90–160 words.",
])
def test_general_qa_and_long_summaries_keep_the_detailed_coverage_rules(request_text):
    """Neither the heading nor a quoted instruction can select the short format."""
    prompt, _ = build_section_extraction_prompt(
        "Brief for beginners", request_text, "Write a summary in plain language.", focused_qa=True,
    )
    assert "one row per actor" in prompt and "residual amount" in prompt
    assert "one block per requested point" not in prompt
