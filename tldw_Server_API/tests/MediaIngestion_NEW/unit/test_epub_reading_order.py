"""Check EPUB reading order from the package manifest through chapter summaries."""

from pathlib import Path
from zipfile import ZipFile

import pytest
from ebooklib import epub

from tldw_Server_API.app.core.Ingestion_Media_Processing.Books import Book_Processing_Lib as books

READERS = [books.epub_to_markdown, books.read_epub, books.read_epub_filtered]


@pytest.mark.parametrize("reader", READERS)
def test_document_item_with_decoded_content_keeps_its_text(reader, monkeypatch):
    class TextDocument(epub.EpubItem):
        def get_type(self):
            return books.ebooklib.ITEM_DOCUMENT

    book = epub.EpubBook()
    document = TextDocument(uid="chapter", file_name="chapter.xhtml", media_type="application/xhtml+xml")
    document.set_content("<p>Déjà lu</p>")
    book.add_item(document)
    book.spine = [("chapter", "yes")]
    monkeypatch.setattr(books, "_read_epub_book", lambda path: book)
    text, parsed = reader("decoded.epub")
    assert parsed is book
    assert "Déjà lu" in text


def write_book(path: Path, spine: list) -> Path:
    book = epub.EpubBook()
    book.set_title("Reading Order")
    book.set_language("en")
    book.set_identifier("order-fixture")
    for uid, heading, body in [
        ("second", "Chapter 2", "Second passage"),
        ("extra", "Loose page", "Unreferenced resource"),
        ("copyright", "Rights", "Copyright notice"),
        ("appendix", "Appendix", "Appendix passage"),
        ("first", "Chapter 1", "First passage"),
    ]:
        page = epub.EpubHtml(uid=uid, file_name=f"{uid}.xhtml", title=heading)
        page.content = f"<h2>{heading}</h2><p>{body}</p>"
        book.add_item(page)
    book.toc = [epub.Link("first.xhtml", "Chapter 1", "c1"), epub.Link("second.xhtml", "Chapter 2", "c2")]
    book.add_item(epub.EpubNav(title="Reader navigation"))
    book.add_item(epub.EpubNcx())
    book.spine = spine
    epub.write_epub(str(path), book)
    return path


@pytest.mark.parametrize("reader", READERS)
def test_uses_spine_order_and_keeps_each_authored_heading(reader, tmp_path):
    book_path = write_book(tmp_path / "ordered.epub", ["nav", "copyright", "first", "second", ("appendix", "no")])
    text, book = reader(str(book_path))
    assert book is not None
    headings = [line for line in text.splitlines() if line.startswith("#")]
    expected = ["## Chapter 1", "## Chapter 2", "## Appendix"]
    if reader is not books.read_epub_filtered:
        expected.insert(0, "## Rights")
    if reader is books.epub_to_markdown:
        expected.insert(0, "# Table of Contents")
    assert headings == expected
    assert "Unreferenced resource" not in text
    assert text.index("First passage") < text.index("Second passage") < text.index("Appendix passage")
    assert ("Copyright notice" in text) == (reader is not books.read_epub_filtered)


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("spine", [[], ["missing"], ["first", "missing", "first"]])
def test_damaged_spine_recovers_remaining_documents_in_manifest_order(reader, spine, tmp_path):
    path = write_book(tmp_path / "legacy.epub", spine)
    text, _ = reader(str(path))
    passages = ["Second passage", "Unreferenced resource", "Appendix passage", "First passage"]
    if "first" in spine:
        passages.insert(0, passages.pop())
    assert [text.count(passage) for passage in passages] == [1] * len(passages)
    assert [text.index(p) for p in passages] == sorted(text.index(p) for p in passages)
    assert "# Reader navigation" not in text


@pytest.mark.parametrize("method", ["markdown", "basic", "filtered"])
@pytest.mark.parametrize("pattern", [None, r"^#+ Chapter [12]$"], ids=["default", "custom"])
def test_chapter_chunks_and_analysis_follow_the_spine(method, pattern, monkeypatch, tmp_path):
    path = write_book(tmp_path / "chunks.epub", ["first", "second"])
    analyzed = []

    def summarize(*, input_data, **kwargs):
        analyzed.append(input_data)
        return "Summary of " + input_data.splitlines()[0]

    monkeypatch.setattr(books, "analyze", summarize)
    result = books.process_epub(
        str(path),
        extraction_method=method,
        perform_analysis=True,
        api_name="test",
        chunk_options={"custom_chapter_pattern": pattern} if pattern else None,
    )
    chunks = [chunk for chunk in result["chunks"] if "passage" in chunk["text"]]
    titles = [chunk["text"].splitlines()[0] for chunk in chunks]
    assert [title.removeprefix("## ") for title in titles] == ["Chapter 1", "Chapter 2"]
    assert [chunk["metadata"]["analysis"] for chunk in chunks] == ["Summary of " + title for title in titles]
    assert "First passage" in chunks[0]["text"] and "Second passage" in chunks[1]["text"]
    assert [text for text in analyzed if "passage" in text] == [chunk["text"] for chunk in chunks]


@pytest.mark.parametrize("reader", READERS)
def test_package_without_spine_reads_chapters_in_manifest_order(reader, tmp_path):
    source = write_book(tmp_path / "with-spine.epub", ["second", "first"])
    legacy = tmp_path / "without-spine.epub"
    with ZipFile(source) as original, ZipFile(legacy, "w") as patched:
        for entry in original.infolist():
            data = original.read(entry)
            if entry.filename.endswith(".opf"):
                start = data.index(b"<spine")
                end = data.index(b"</spine>", start) + len(b"</spine>")
                data = data[:start] + data[end:]
            patched.writestr(entry, data)
    text, _ = reader(str(legacy))
    assert text.index("Second passage") < text.index("First passage")
    assert "# Reader navigation" not in text
