"""Learning selects known line boundaries without copying the example into a rule."""

import pytest

from tldw_Server_API.app.core.Chunking.hierarchical.spans import compute_paragraph_spans
from tldw_Server_API.app.core.Chunking.templates import TemplateLearner


@pytest.mark.parametrize(
    ("example", "kinds"),
    [
        ("", []),
        ("  \n\t", []),
        ("We discuss Chapter 12.\nPart III\n===\nPlain prose.", []),
        ("Chapter 12 First\nCHAPTER 14 Second", ["chapter"]),
        ("# Abstract\n## Title\n### Other", ["header_atx"]),
        ("References\n ABSTRACT\nSection 2.3\nBody", ["section", "abstract", "references"]),
        ("~~~text\nChapter 1\n# Example\n~~~\nSection 11", ["section"]),
        ("#\nTitle", []),
    ],
)
def test_only_observed_boundary_kinds_are_selected(example: str, kinds: list[str]) -> None:
    learned = TemplateLearner.learn_boundaries(example)
    assert [rule["kind"] for rule in learned["boundaries"]] == kinds


def test_learned_rules_generalize_to_new_lines_without_retaining_examples() -> None:
    template = TemplateLearner.learn_boundaries("Chapter 7 Confidential title\n# Header")
    assert "Confidential" not in str(template)
    spans = compute_paragraph_spans("chapter 19\nNew title\nSection 7\n# Other", template)
    assert [kind for _, _, kind in spans] == ["chapter", "paragraph", "header_atx"]
