"""Source coverage and chapter numbering for ebook front matter."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Chunking import improved_chunking_process
from tldw_Server_API.app.core.Chunking.strategies.ebook_chapters import EbookChapterChunkingStrategy


@pytest.mark.parametrize("prefix", ["Title\n\nPrélude by the author", "", " \n\t"])
@pytest.mark.parametrize("with_metadata", [False, True])
def test_front_matter_precedes_chapters_without_renumbering(prefix, with_metadata):
    chapters = ["Chapter 1: Dawn\nFirst chapter.", "Chapter 2: Dusk\nSecond chapter."]
    text = "\n\n".join(([prefix] if prefix else []) + chapters)
    expected = ([prefix] if prefix.strip() else []) + chapters
    strategy = EbookChapterChunkingStrategy()

    if not with_metadata:
        assert strategy.chunk(text) == expected
        return
    chunks = strategy.chunk_with_metadata(text)
    assert [chunk.text for chunk in chunks] == expected
    assert [chunk.metadata.index for chunk in chunks] == list(range(len(expected)))
    for chunk in chunks:
        start = text.index(chunk.text)
        assert (chunk.metadata.start_char, chunk.metadata.end_char) == (start, start + len(chunk.text))
    assert [(c.metadata.options["chapter_number"], c.metadata.options["chapter_title"]) for c in chunks[-2:]] == [
        (1, "Chapter 1:"),
        (2, "Chapter 2:"),
    ]
    assert all(chunk.metadata.options["total_chapters"] == 2 for chunk in chunks[-2:])


@pytest.mark.parametrize("entry_point", ["plain", "metadata", "ingestion"])
def test_long_front_matter_obeys_size_overlap_and_source_offsets(entry_point):
    text = "  Préface   alpha\nbeta\tγamma  delta\nepsilon\n\nChapter 1:\nbody"
    strategy = EbookChapterChunkingStrategy()
    expected = ["Préface   alpha\nbeta", "beta\tγamma  delta", "delta\nepsilon", "Chapter 1:\nbody"]
    if entry_point == "plain":
        plain = strategy.chunk(text, max_size=3, overlap=1)
        assert [chunk.split() for chunk in plain] == [chunk.split() for chunk in expected]
        return
    if entry_point == "metadata":
        chunks = strategy.chunk_with_metadata(text, max_size=3, overlap=1)
        spans = [(c.metadata.start_char, c.metadata.end_char, c.text) for c in chunks]
        assert [c.metadata.options["chapter_number"] for c in chunks] == [0, 0, 0, 1]
    else:
        items = improved_chunking_process(text, {"method": "ebook_chapters", "max_size": 3, "overlap": 1})
        spans = [(item["metadata"]["start_index"], item["metadata"]["end_index"], item["text"]) for item in items]
    assert [content for _, _, content in spans] == expected
    assert all(text[start:end] == content for start, end, content in spans)


def test_unmarked_book_keeps_its_existing_size_split():
    text = "  Préface   alpha beta gamma delta "
    strategy = EbookChapterChunkingStrategy()
    assert strategy.chunk(text, max_size=3, overlap=1) == ["Préface alpha beta", "beta gamma delta", "delta"]
    chunks = strategy.chunk_with_metadata(text, max_size=3, overlap=1)
    assert [c.text for c in chunks] == ["Préface   alpha beta", "beta gamma delta", "delta"]
    assert all(c.metadata.options == {"no_chapters": True} for c in chunks)


@settings(max_examples=40, deadline=None)
@given(
    word_count=st.integers(min_value=1, max_value=30),
    max_size=st.integers(min_value=1, max_value=8),
    overlap=st.integers(min_value=0, max_value=7),
)
def test_every_preface_word_is_covered_within_the_size_limit(word_count, max_size, overlap):
    words = [f"préface{i}" for i in range(word_count)]
    text = "\t ".join(words) + "\n\nChapter 1: Body"
    chunks = EbookChapterChunkingStrategy().chunk_with_metadata(
        text, max_size=max_size, overlap=min(overlap, max_size - 1)
    )
    opening = [chunk for chunk in chunks if chunk.metadata.options["chapter_number"] == 0]
    assert {word for chunk in opening for word in chunk.text.split()} == set(words)
    assert all(0 < chunk.metadata.word_count <= max_size for chunk in opening)
    assert all(text[c.metadata.start_char : c.metadata.end_char] == c.text for c in opening)


@pytest.mark.parametrize("prefix", ["", "\n\n  ", "Title\n\nAuthor's preface."])
@pytest.mark.parametrize("with_metadata", [False, True])
def test_markdown_heading_prefix_attaches_to_chapters(prefix, with_metadata):
    chapters = ["## Chapter I\n\nFirst chapter.", "## Chapter II\n\nSecond chapter."]
    text = "\n\n".join(([prefix] if prefix else []) + chapters)
    expected = ([prefix.strip()] if prefix.strip() else []) + chapters
    strategy = EbookChapterChunkingStrategy()

    if not with_metadata:
        assert strategy.chunk(text) == expected
        return
    chunks = strategy.chunk_with_metadata(text)
    assert [chunk.text for chunk in chunks] == expected
    assert all(text[c.metadata.start_char : c.metadata.end_char] == c.text for c in chunks)
    expected_chapters = [
        *([(0, "Front matter")] if prefix.strip() else []),
        (1, "Chapter I"),
        (2, "Chapter II"),
    ]
    assert [
        (c.metadata.options["chapter_number"], c.metadata.options["chapter_title"]) for c in chunks
    ] == expected_chapters


def test_markdown_heading_custom_pattern_without_front_matter():
    text = "  ## Page 1\n\nAlpha body.\n\n\t### Page 2\n\nBeta body."
    strategy = EbookChapterChunkingStrategy()
    expected = ["## Page 1\n\nAlpha body.", "### Page 2\n\nBeta body."]

    assert strategy.chunk(text, custom_chapter_pattern=r"Page\s+\d+") == expected
    chunks = strategy.chunk_with_metadata(text, custom_chapter_pattern=r"Page\s+\d+")
    assert [chunk.text for chunk in chunks] == expected
    assert [(c.metadata.options["chapter_number"], c.metadata.options["chapter_title"]) for c in chunks] == [
        (1, "Page 1"),
        (2, "Page 2"),
    ]
    assert all(text[c.metadata.start_char : c.metadata.end_char] == c.text for c in chunks)
