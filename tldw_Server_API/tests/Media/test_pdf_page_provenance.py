"""Exact page and section offsets use the final stored text, never proportions."""

import hashlib

import pytest
from hypothesis import given
from hypothesis import strategies as st

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("stored_content", ["Alpha\n\nBravo", "Bravo\n\nAlpha", "", "Alpha"])
def test_page_map_is_bound_to_exact_stored_content(stored_content):
    from tldw_Server_API.app.core.Media.page_provenance import page_map_for_content

    original = "Alpha\n\nBravo"
    page_map = [{"page_number": 1, "start_char": 0, "end_char": len(original)}]
    metadata = {"page_map": page_map, "page_map_content_hash": hashlib.sha256(original.encode()).hexdigest()}
    assert page_map_for_content(metadata, stored_content) == (page_map if stored_content == original else [])


def test_unbound_page_map_is_unavailable():
    from tldw_Server_API.app.core.Media.page_provenance import page_map_for_content

    assert page_map_for_content({"page_map": [{"page_number": 1, "start_char": 0, "end_char": 5}]}, "Alpha") == []


def test_page_spans_clip_cross_page_excerpt_and_ignore_blank_pages():
    from tldw_Server_API.app.core.Media.page_provenance import page_spans_for_range

    page_map = [
        {"page_number": 1, "start_char": 0, "end_char": 10, "printed_page_label": "iv"},
        {"page_number": 2, "start_char": 12, "end_char": 12},
        {"page_number": 3, "start_char": 14, "end_char": 100},
    ]
    assert page_spans_for_range(page_map, 8, 20) == [
        {"page_number": 1, "start_char": 8, "end_char": 10, "printed_page_label": "iv"},
        {"page_number": 3, "start_char": 14, "end_char": 20},
    ]


@given(st.lists(st.integers(min_value=0, max_value=100), min_size=1, max_size=30))
def test_valid_map_preserves_all_physical_pages(lengths):
    from tldw_Server_API.app.core.Media.page_provenance import validate_page_map

    offset = 0
    page_map = []
    for number, length in enumerate(lengths, 1):
        page_map.append({"page_number": number, "start_char": offset, "end_char": offset + length})
        offset += length + 2
    assert validate_page_map(page_map, offset - 2) == page_map


@pytest.mark.parametrize(
    "bad_entry",
    [
        {"page_number": True, "start_char": 0, "end_char": 20},
        {"page_number": 0, "start_char": 0, "end_char": 20},
        {"page_number": 1, "start_char": -1, "end_char": 20},
        {"page_number": 1, "start_char": 10, "end_char": 5},
        {"page_number": 1, "start_char": 0, "end_char": 21},
    ],
)
def test_invalid_page_map_fails_closed(bad_entry):
    from tldw_Server_API.app.core.Media.page_provenance import validate_page_map

    assert validate_page_map([bad_entry], 20) == []


def test_exact_page_section_includes_children_and_uses_uneven_page_lengths():
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    nodes = [
        {"id": "chapter", "level": 1, "target_type": "page", "target_start": 1, "source": "pdf_outline"},
        {"id": "child", "level": 2, "target_type": "page", "target_start": 2, "source": "pdf_outline"},
        {"id": "next", "level": 1, "target_type": "page", "target_start": 3, "source": "pdf_outline"},
    ]
    page_map = [
        {"page_number": 1, "start_char": 0, "end_char": 10},
        {"page_number": 2, "start_char": 12, "end_char": 70},
        {"page_number": 3, "start_char": 72, "end_char": 100},
    ]
    assert resolve_navigation_span(nodes[0], nodes, page_map, 100) == (0, 72)
    assert resolve_navigation_span(nodes[-1], nodes, page_map, 100) == (72, 100)
    assert resolve_navigation_span(nodes[0], nodes, [], 100) is None


def test_printed_toc_page_requires_explicit_matching_label():
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    node = {"id": "toc", "level": 1, "target_type": "page", "target_start": 1, "source": "generated_toc"}
    page_map = [
        {"page_number": 1, "start_char": 0, "end_char": 10},
        {"page_number": 2, "start_char": 12, "end_char": 70, "printed_page_label": "1"},
    ]
    assert resolve_navigation_span(node, [node], page_map, 70) == (12, 70)
    page_map[1].pop("printed_page_label")
    assert resolve_navigation_span(node, [node], page_map, 70) is None


@pytest.mark.parametrize("source", ["pdf_outline", "generated_toc"])
def test_sections_that_share_a_page_start_at_their_own_headings(source):
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    pages = ["Chapter 1\n\nFirst text.", "Chapter 2\n\nSecond text.\n\n## Chapter 3\n\nThird text.", "Chapter 4\n\nEnd."]
    content = "\n\n".join(pages)
    page_map, offset = [], 0
    for number, page in enumerate(pages, 1):
        page_map.append({"page_number": number, "start_char": offset, "end_char": offset + len(page),
                         "printed_page_label": str(number)})
        offset += len(page) + 2

    def outline(*rows):
        return [{"id": str(index), "level": level, "title": title, "target_type": "page", "target_start": page,
                 "source": source} for index, (level, title, page) in enumerate(rows)]

    def texts(nodes):
        spans = [resolve_navigation_span(node, nodes, page_map, len(content), content=content) for node in nodes]
        return [span and content[slice(*span)].strip() for span in spans]

    nodes = outline((1, "Chapter 1", 1), (1, "Chapter 2", 2), (1, "Chapter 3", 2), (1, "Chapter 4", 3))
    assert texts(nodes) == [pages[0], "Chapter 2\n\nSecond text.", "## Chapter 3\n\nThird text.", pages[2]]
    # Without its heading on the page, the second section's start is unknown, and so is the first one's end.
    nodes[2]["title"] = "Not on this page"
    assert texts(nodes) == [pages[0], None, None, pages[2]]
    # A section may share the page with the chapter that holds it.
    nodes = outline((1, "Chapter 2", 2), (2, "Opening", 2), (1, "Chapter 4", 3))
    assert texts(nodes) == [pages[1], pages[1], pages[2]]


def test_overlong_printed_label_is_dropped_and_never_matches_a_toc_page():
    from tldw_Server_API.app.core.Media.page_provenance import (
        page_spans_for_range,
        resolve_navigation_span,
        validate_page_map,
    )

    def loaded(label):
        page = {"page_number": 1, "start_char": 0, "end_char": 70, "printed_page_label": label}
        return validate_page_map([page], 70)

    assert page_spans_for_range(loaded("x" * 64), 0, 70)[0]["printed_page_label"] == "x" * 64
    assert "printed_page_label" not in page_spans_for_range(loaded("x" * 65), 0, 70)[0]
    # Cut to 64 characters, this label would be read as page "1" when the map is validated again.
    node = {"id": "toc", "level": 1, "target_type": "page", "target_start": 1, "source": "generated_toc"}
    assert resolve_navigation_span(node, [node], loaded("1"), 70) == (0, 70)
    assert resolve_navigation_span(node, [node], loaded("1" + " " * 70 + "x"), 70) is None


def test_missing_next_chapter_page_does_not_expand_scope_to_document_end():
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    nodes = [
        {"id": "first", "level": 1, "target_type": "page", "target_start": 1, "source": "generated_toc"},
        {"id": "next", "level": 1, "target_type": "page", "target_start": 2, "source": "generated_toc"},
    ]
    page_map = [{"page_number": 1, "start_char": 0, "end_char": 100, "printed_page_label": "1"}]
    assert resolve_navigation_span(nodes[0], nodes, page_map, 100) is None


def test_char_section_keeps_explicit_end_when_no_child_is_truncated():
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    node = {"id": "chunk", "level": 1, "target_type": "char_range", "target_start": 4, "target_end": 25}
    assert resolve_navigation_span(node, [node], [], 100) == (4, 25)


@pytest.mark.parametrize("heading, title, offset, trimmed", [
    ("## Methods\n", "Methods", 0, True),
    ("## 2. *Methods:* what we did >\n", "what we did", 0, True),
    ("**Methods:**\n", "Methods", 0, True),
    ("Methods\n", "Methods", -2, True),
    # The outline is ambiguous: this is a place inside the heading, a byline or running text.
    ("## Methods\n", "Methods", 1, False),
    ("**Bea Example**\n", "Methods", 0, False),
    ("Methods are described here.\n", "Methods", 0, False),
])
def test_char_section_ends_at_the_next_real_heading(heading, title, offset, trimmed):
    """Older structure rows merged a title that comes back later, together with all that lies between."""
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    content = f"# Results\nFirst text.\n\n{heading}Method text.\n\n# Results\nLast text."
    start, last = content.index(heading) + offset, content.rindex("# Results")
    nodes = [
        {"id": "a", "title": "Results", "level": 1, "target_type": "char_range", "target_start": 0},
        {"id": "b", "title": title, "level": 1, "target_type": "char_range", "target_start": start, "target_end": last},
    ]

    def first_section(stored_end):
        nodes[0]["target_end"] = stored_end
        return resolve_navigation_span(nodes[0], nodes, [], len(content), content=content)

    assert first_section(len(content)) == (0, start if trimmed else len(content))
    # These ends hold nothing of the next section, so a saved output of this range stays valid.
    for own_end in (8, content.index(heading)):
        assert first_section(own_end) == (0, own_end)
    assert resolve_navigation_span(nodes[1], nodes, [], len(content), content=content) == (start, last)


@pytest.mark.asyncio
async def test_pdf_pages_survive_persistence_and_chunk_retrieval(tmp_path):
    import asyncio
    import json

    import pymupdf

    from tldw_Server_API.app.api.v1.schemas.media_request_models import AddMediaForm
    from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database, get_document_version
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.Ingestion_Media_Processing.persistence import process_document_like_item
    from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import MediaDBRetriever, RetrievalConfig

    path = tmp_path / "mapped.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "The first chapter discusses history.")
        doc.new_page().insert_text((72, 72), "Quasar is the distinctive final chapter evidence.")
        doc.save(path)
    db_path = tmp_path / "media.db"
    with scoped_context(user_id=1, is_admin=False):
        result = await process_document_like_item(
            item_input_ref=path.name,
            processing_source=str(path),
            media_type="pdf",
            is_url=False,
            form_data=AddMediaForm(media_type="pdf", perform_analysis=False, perform_chunking=True),
            chunk_options={"method": "sentences", "max_size": 50, "overlap": 0},
            temp_dir=tmp_path,
            loop=asyncio.get_running_loop(),
            db_path=str(db_path),
            client_id="1",
            user_id=1,
        )
        assert result.get("db_id"), result.get("error")
        db = create_media_database(db_path=str(db_path), client_id="1")
        try:
            metadata = get_document_version(db, media_id=result["db_id"], version_number=None)["safe_metadata"]
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            assert metadata["page_count"] == 2
            assert len(metadata["page_map"]) == 2
            assert metadata["page_map_source_hash"] == hashlib.sha256(path.read_bytes()).hexdigest()
            retriever = MediaDBRetriever(
                str(db_path),
                user_id="1",
                media_db=db,
                config=RetrievalConfig(use_vector=False, fts_level="chunk"),
            )
            documents = await retriever.retrieve("Quasar", allowed_media_ids=[result["db_id"]])
            assert documents
            assert any(span["page_number"] == 2 for span in documents[0].metadata["page_spans"])
            assert documents[0].page_number is not None
        finally:
            db.close_connection()


def contribution_fixture(second_heading="**The case for support**"):
    pages = [
        "# 1. Two positions\n\n**The case for abolition**\nAuthor A argues abolition.\n",
        "Running header\nAuthor A's final sentence.\n\n" + second_heading + "\nAuthor B argues support.\n\n**ENDNOTES**\nShared references.\n",
        "# 2. Next chapter\nOther material.\n",
    ]
    content = "\n\n".join(pages)
    offset = 0
    page_map = []
    for index, page in enumerate(pages):
        page_map.append({"page_number": index + 1, "printed_page_label": str(index + 7),
                         "start_char": offset, "end_char": offset + len(page)})
        offset += len(page) + 2
    nodes = [
        {"id": "chapter", "title": "1. Two positions", "level": 1, "target_start": 7},
        {"id": "abolish", "title": "The case for abolition", "parent_id": "chapter", "level": 2, "target_start": 7},
        {"id": "support", "title": "The case for support", "parent_id": "chapter", "level": 2, "target_start": 8},
        {"id": "next", "title": "2. Next chapter", "level": 1, "target_start": 9},
    ]
    for node in nodes:
        node.update(target_type="page", source="generated_toc")
    return content, page_map, nodes


def test_child_contribution_boundary_keeps_previous_authors_closing_text_and_shared_references():
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    content, page_map, nodes = contribution_fixture()
    first = resolve_navigation_span(nodes[1], nodes, page_map, len(content), content=content)
    second = resolve_navigation_span(nodes[2], nodes, page_map, len(content), content=content)
    assert first == (content.index("**The case for abolition**"), content.index("**The case for support**"))
    assert second == (first[1], page_map[2]["start_char"])
    assert "Author A's final sentence" in content[first[0]:first[1]]
    assert "Author A's final sentence" not in content[second[0]:second[1]]
    assert "Shared references" in content[second[0]:second[1]]


@pytest.mark.parametrize("node_index", [0, 3])
def test_child_refinement_preserves_parent_chapter_ranges(node_index):
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    content, page_map, nodes = contribution_fixture()
    before = resolve_navigation_span(nodes[node_index], nodes, page_map, len(content))
    assert resolve_navigation_span(nodes[node_index], nodes, page_map, len(content), content=content) == before


@pytest.mark.parametrize("heading", ["**The case for support**\n\n**The case for support**", "**The case for supports**", "No matching heading"])
def test_child_heading_ambiguous_or_missing_fails_closed_for_both_adjacent_contributions(heading):
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    content, page_map, nodes = contribution_fixture(heading)
    for index in (1, 2):
        assert resolve_navigation_span(nodes[index], nodes, page_map, len(content), content=content) is None


def test_child_heading_matches_markup_and_whitespace_but_never_a_different_page():
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    content, page_map, nodes = contribution_fixture("### **The   case for support**")
    assert resolve_navigation_span(nodes[2], nodes, page_map, len(content), content=content)[0] == content.index("### **The")
    nodes[2]["target_start"] = 9
    assert resolve_navigation_span(nodes[2], nodes, page_map, len(content), content=content) is None
