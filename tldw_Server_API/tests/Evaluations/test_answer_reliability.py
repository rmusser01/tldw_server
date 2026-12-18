"""Check source structure and question coverage using non-policy examples."""

import json

import pytest
from hypothesis import given, settings, strategies as st

from tldw_Server_API.app.core.Claims_Extraction.workspace_citations import render_answer_headings
from tldw_Server_API.app.core.Prompt_Management.service_prompts import _RAG_ANSWER_DEFAULT
from tldw_Server_API.app.core.Research_Workspace.section_summaries import build_section_extraction_prompt

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("marker", ["- ", "- l ", "• ", "* "])
def test_compact_bullet_group_keeps_its_lead_and_final_item(marker):
    """The last member must be citable with the other members of the same list."""
    group = "The studio lends three tools:\n\n" + "\n\n".join(
        marker + label for label in ("a square;", "a folding rule; and", "a small pair of dividers.")
    )
    source = "Earlier work. " * 65 + "\n\n" + group + "\n\n" + "Later work. " * 75
    _, spans = build_section_extraction_prompt("Studio", "Which tools?", source, focused_qa=True)
    assert any(group in span["text"] for span in spans)
    assert "".join(span["text"] for span in spans) == source


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 1050), st.integers(1, 180))
def test_long_or_unpunctuated_lists_preserve_offsets_and_bounded_progress(padding, count):
    source = "A" * padding + "\n\nMaterials:\n\n" + "- Mineral pigment\n\n" * count
    _, spans = build_section_extraction_prompt("Studio", "Materials?", source, focused_qa=True)
    assert "".join(span["text"] for span in spans) == source
    for span in spans:
        assert 0 < len(span["text"]) <= 1000
        assert span["text"] == source[span["start_char"]:span["end_char"]]


def test_split_list_cues_require_contiguous_verified_passages():
    common = {"source_id": "one", "media_id": 3, "navigation_version": "v1"}
    spans = {
        "P3": dict(common, text="Tools:", start_char=2, end_char=8),
        "P6": dict(common, text="- a pen", start_char=8, end_char=15),
        "P9": dict(common, text="- chalk", start_char=16, end_char=23),
    }
    prompt = render_answer_headings(spans)
    assert "P3 → P6" in prompt
    assert "missing for P9" in prompt
    assert "a pen" not in prompt


def test_numbered_heading_excludes_unrelated_body_and_preserves_byline():
    title = "**12**\n\n## Lenses — Mei Chen"
    prompt = render_answer_headings({
        "P3": {"attribution_context": title + "\n\nAn unrelated quotation from Joe."},
        "P5": {"attribution_context": title + "\n\nA different opening paragraph."},
        "P7": {"attribution_context": "Plain title\n\nBy Jules Dent"},
    })
    rows = [json.loads(line) for line in prompt.splitlines() if line.startswith("{")]
    assert {"passage_ids": ["P3", "P5"], "heading_excerpt": title} in rows
    assert "Joe" not in prompt and "Jules Dent" in prompt


@pytest.mark.parametrize("question", [
    "Do the curators agree about loans?", "Compare the two positions.",
    "Which gallery issued the memo, and does it record dissent?",
])
def test_comparison_explicitly_answers_the_requested_relationship(question):
    prompt, _ = build_section_extraction_prompt("Museum", question, "Loan rules.", focused_qa=True)
    assert "state the conclusion" in prompt
    assert "decisive example" in prompt
    assert question in prompt


def test_shared_guidance_binds_capacity_and_exclusions_without_inventing_assignments():
    question = "Who should measure water quality?"
    prompt, _ = build_section_extraction_prompt("Pond", question, "Rangers cannot assess it.", focused_qa=True)
    for text in (prompt, _RAG_ANSWER_DEFAULT):
        assert "capacity to act" in text
        assert "replacement" in text
        assert "unknown speaker" in text
    assert "decisive example" not in prompt
    assert '"interpretation":""' not in prompt


def test_source_guidance_targets_only_excerpts_with_scoped_effects():
    prompt = render_answer_headings({
        "P1": {"text": "Rain reduced the lab’s ability to sample snow."},
        "P2": {"text": "The lab collected one sample."},
        "P3": {"text": "The volunteers lack capacity to audit supplies."},
    })
    assert "Inspect P1, P3" in prompt
    assert "P2" not in prompt and "sample snow" not in prompt
