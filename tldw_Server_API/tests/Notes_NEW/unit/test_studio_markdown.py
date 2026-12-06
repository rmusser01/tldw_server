"""Focused tests for Notes Studio payload normalization."""

from __future__ import annotations

from itertools import product

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Notes.studio_markdown import (
    _try_canonical_studio_sections,
    build_derived_studio_payload,
    normalize_studio_payload,
    render_studio_markdown,
    studio_payload_from_markdown,
)
from tldw_Server_API.app.core.Sync.v2.notes_moodboard_studio_contract import (
    StudioSectionsV1,
)

pytestmark = pytest.mark.unit


def test_normalize_studio_payload_preserves_contract_valid_sections_exactly() -> None:
    """Preserve exact contract-valid section content during normalization."""
    sections = [
        {
            "id": "custom-cue-α",
            "kind": "cue",
            "title": "  Cues 🌿  ",
            "items": ["  first cue  ", "Cafe\u0301 cue"],
        },
        {
            "id": "custom-summary",
            "kind": "summary",
            "title": "  Summary  ",
            "content": "  leading\ntrailing  ",
        },
    ]
    expected = StudioSectionsV1.model_validate(
        {"sections": sections}
    ).model_dump(mode="json")["sections"]

    normalized = normalize_studio_payload(
        {"meta": {"title": "Title"}, "sections": sections},
        template_type="lined",
        handwriting_mode="accented",
    )

    assert normalized["sections"] == expected


def test_normalize_studio_payload_preserves_valid_empty_sections() -> None:
    """Preserve an explicitly empty valid section list over legacy content."""
    normalized = normalize_studio_payload(
        {"meta": {"title": "Title"}, "sections": []},
        template_type="lined",
        handwriting_mode="accented",
        existing_payload={
            "sections": [
                {
                    "id": "legacy-notes",
                    "kind": "notes",
                    "title": "Notes",
                    "content": "Legacy content",
                }
            ]
        },
    )

    assert normalized["sections"] == []


def test_build_derived_studio_payload_normalizes_layout_and_validates_sections() -> None:
    """Build derived state with fallback metadata and canonical sections."""
    sections = [
        {
            "id": "notes-1",
            "kind": "notes",
            "title": "Notes",
            "content": "Accepted content",
        }
    ]

    derived = build_derived_studio_payload(
        {"meta": {"title": "   "}, "sections": sections},
        template_type="  ",
        handwriting_mode="  ",
        fallback_title=" Study Notes ",
        source_note_id="source-note",
    )

    assert derived == {
        "meta": {"title": "Study Notes", "source_note_id": "source-note"},
        "layout": {
            "template_type": "lined",
            "handwriting_mode": "accented",
            "render_version": 1,
        },
        "sections": sections,
    }


def test_try_canonical_studio_sections_returns_valid_state_or_none() -> None:
    """Return canonical sections for valid input and None for invalid input."""
    sections = [
        {
            "id": "summary-1",
            "kind": "summary",
            "title": "Summary",
            "content": "Accepted content",
        }
    ]

    assert _try_canonical_studio_sections(sections) == sections
    assert _try_canonical_studio_sections({"sections": sections}) is None


@given(
    marker=st.sampled_from(("`", "~")),
    length=st.sampled_from((3, 4, 6, 10)),
    indent=st.sampled_from(("", " ", "  ", "   ")),
)
def test_fence_boundaries_and_indented_headings_survive_repeated_regeneration(marker, length, indent):
    fence = marker * length
    other = "~~~" if marker == "`" else "```"
    body = f"{indent}{fence}text\n## fenced  \n{other}\n{marker * (length - 1)}\n# literal\n{indent}{fence}\n\n\t## indented"
    source = f"# Study\n\nBefore.\n\n## Example\n\n{body}\n\n## Summary\n\nAfter."
    options = {"template_type": "lined", "handwriting_mode": "off"}
    parsed = studio_payload_from_markdown(source, **options)
    assert [(section["title"], section["content"]) for section in parsed["sections"]] == [  # nosec B101 - pytest assertion
        ("Introduction", "Before."),
        ("Example", body),
        ("Summary", "After."),
    ]
    assert studio_payload_from_markdown(render_studio_markdown(parsed), existing_payload=parsed, **options) == parsed  # nosec B101 - pytest assertion


def test_inserted_heading_leaves_existing_custom_ids_intact():
    existing = {
        "sections": [
            {"id": " notes-2 ", "kind": "notes", "title": "Notes", "content": "One"},
            {"id": "notes-1", "kind": "notes", "title": "Examples", "content": "Two"},
        ]
    }
    rebuilt = studio_payload_from_markdown(
        "# Form\n\nA new introduction\n\n## Notes\n\nOne\n\n## Examples\n\nTwo",
        template_type="lined",
        handwriting_mode="off",
        existing_payload=existing,
    )
    ids = [section["id"] for section in rebuilt["sections"]]
    assert ids[1:] == [" notes-2 ", "notes-1"]  # nosec B101 - pytest assertion
    assert len(set(ids)) == len(ids)  # nosec B101 - pytest assertion


def test_cues_keep_standalone_code_and_prose_after_a_fence():
    options = {"template_type": "lined", "handwriting_mode": "off"}
    body = "    ## literal  \n- Question?\n````md\n## sample\n````\nFurther detail."
    edited = f"# Title\n\n## Questions\n\n{body}"
    payload = studio_payload_from_markdown(edited, **options)
    assert payload["sections"][0]["items"] == [  # nosec B101 - pytest assertion
        "    ## literal  ",
        "Question?\n````md\n## sample\n````\nFurther detail.",
    ]
    assert render_studio_markdown(payload) == edited  # nosec B101 - pytest assertion


def test_list_fence_closers_respect_the_item_indentation():
    options = {"template_type": "lined", "handwriting_mode": "off"}
    for bullet, fence, leading, padding, closing_indent in product(
        "-*+", ("```", "~~~"), range(4), range(1, 5), range(4)
    ):
        prefix = " " * leading + bullet + " " * padding
        indent = " " * len(prefix)
        block = (
            f"{prefix}{fence}md\n{indent}## literal\n{indent}    {fence}\n"
            f"{indent}## still literal\n{indent}{' ' * closing_indent}{fence}"
        )
        markdown = f"# Study\n\n## Notes\n\n{block}\n\n## Summary\n\nKeep"
        parsed = studio_payload_from_markdown(markdown, **options)
        assert [section["title"] for section in parsed["sections"]] == ["Notes", "Summary"]  # nosec B101 - pytest assertion
        assert render_studio_markdown(parsed) == markdown  # nosec B101 - pytest assertion


def test_rendered_cue_item_boundaries_can_be_read_without_an_existing_sidecar():
    item_shapes = ("Why?", "    ## indented", "```md\n## literal\n```", "~~~\n- literal\n~~~")
    for length in range(2, 7):
        for items in product(item_shapes, repeat=length):
            payload = {"meta": {"title": "T"}, "sections": [{"kind": "cue", "title": "Questions", "items": items}]}
            parsed = studio_payload_from_markdown(
                render_studio_markdown(payload), template_type="lined", handwriting_mode="off"
            )
            assert parsed["sections"][0]["items"] == list(items)  # nosec B101 - pytest assertion


def test_preamble_keeps_custom_generated_cue_kind_and_identity():
    existing = {
        "sections": [
            {"id": "source-inquiry", "kind": "cue", "title": "Research Questions", "items": ["Why?"]},
        ]
    }
    payload = studio_payload_from_markdown(
        "# Study\n\nIntro\n\n## Research Questions\n\n- Why?",
        template_type="lined",
        handwriting_mode="off",
        existing_payload=existing,
    )
    assert payload["sections"][1] == existing["sections"][0]  # nosec B101 - pytest assertion


def test_displayed_fallback_heading_keeps_the_exact_stored_section():
    sections = [{"id": "source", "kind": "notes", "title": "   ", "content": "An accepted source"}]
    existing = {"meta": {"title": "T"}, "sections": sections}
    markdown = render_studio_markdown(existing)
    assert "## Section" in markdown  # nosec B101 - pytest assertion
    rebuilt = studio_payload_from_markdown(
        markdown, template_type="lined", handwriting_mode="off", existing_payload=existing
    )
    assert rebuilt["sections"] == sections  # nosec B101 - pytest assertion
    # Empty titles are invalid canonical data. A legacy rebuild uses the visible fallback.
    sections[0]["title"] = ""
    repaired = studio_payload_from_markdown(
        markdown, template_type="lined", handwriting_mode="off", existing_payload=existing
    )
    assert repaired["sections"][0]["title"] == "Section"  # nosec B101 - pytest assertion
