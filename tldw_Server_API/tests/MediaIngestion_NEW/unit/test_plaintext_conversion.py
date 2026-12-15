from pathlib import Path

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.Plaintext import Plaintext_Files as docs


@pytest.mark.unit
@pytest.mark.parametrize("extension", ["txt", "md", "markdown"])
@pytest.mark.parametrize("content", ["Final line\n", "  indented\ttext\n\n\n", "first\r\nsecond\r\n"])
def test_text_document_conversion_preserves_original_whitespace(tmp_path, extension, content):
    source = tmp_path / f"source.{extension}"
    source.write_bytes(content.encode("utf-8"))

    converted, _source_format, _metadata = docs.convert_document_to_text(source)

    assert converted == content


@pytest.mark.unit
def test_text_document_processing_preserves_source_and_unchunked_content(tmp_path):
    content = "  original\ttext\n\n\nFinal line\n"
    source = tmp_path / "source.txt"
    source.write_bytes(content.encode("utf-8"))

    result = docs.process_document_content(source, False, None, False, False, None, None, None, None)

    assert (result["content"], result["chunks"][0]["text"]) == (content, content)


@pytest.mark.unit
def test_invalid_json_returns_source_and_parse_diagnostic(tmp_path):
    source = tmp_path / "unparsed.json"
    content = ' {\r\n  "nested": "keep  this",\r\n\r\n\r\n}\t\r\n'
    source.write_bytes(content.encode("utf-8"))

    result = docs.process_document_content(source, False, None, False, False, None, None, None, None)

    assert (result["content"], result["chunks"][0]["text"]) == (content, content)  # nosec B101 -- Raw fallback.
    assert result["metadata"]["raw"]["json_parse_error"]  # nosec B101 -- Retain the parse diagnostic.


@pytest.mark.unit
@pytest.mark.parametrize("extension", ["md", "markdown"])
def test_markdown_chunker_receives_original_source(tmp_path, monkeypatch, extension):
    content = "Hard break  \nnext line\n\n    indented\n\n~~~python\n    keep()\n\n\n\tend()\n~~~\n"
    source = tmp_path / f"code.{extension}"
    source.write_bytes(content.encode("utf-8"))
    received = []
    chunk = docs.improved_chunking_process

    def observe_chunk(text, options):
        received.append(text)
        return chunk(text, options)

    monkeypatch.setattr(docs, "improved_chunking_process", observe_chunk)
    result = docs.process_document_content(
        source, True, {"method": "fixed_size", "max_size": 500, "overlap": 0}, False, False, None, None, None, None
    )

    assert result["content"] == content  # nosec B101 -- Markdown-significant whitespace.
    assert received == [content]  # nosec B101 -- Exercise the real chunker input.


@pytest.mark.unit
@pytest.mark.parametrize("extension", ["txt", "md", "json"])
def test_empty_document_still_warns_without_chunks(tmp_path, extension):
    source = tmp_path / f"empty.{extension}"
    source.write_bytes(b"")
    result = docs.process_document_content(source, True, None, False, False, None, None, None, None)

    assert result["status"] == "Warning" and result["content"] == ""  # nosec B101 -- Empty input contract.
    assert not result["chunks"] and result["warnings"]  # nosec B101 -- No chunk emission for empty input.


@pytest.mark.unit
def test_convert_document_to_text_requires_defusedxml(monkeypatch, tmp_path):
    xml_path = tmp_path / "sample.xml"
    xml_path.write_text("<root><value>1</value></root>", encoding="utf-8")

    monkeypatch.setattr(docs, "_DEFUSED_AVAILABLE", False)
    monkeypatch.setattr(docs, "DET", None)

    with pytest.raises(ValueError, match="defusedxml"):
        docs.convert_document_to_text(xml_path)


@pytest.mark.unit
def test_convert_document_to_text_rejects_outside_base_dir(tmp_path):
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="outside allowed base directory"):
        docs.convert_document_to_text(outside, base_dir=base_dir)


@pytest.mark.unit
def test_convert_document_to_text_reads_markdown_extension(tmp_path):
    markdown_path = tmp_path / "sample.markdown"
    markdown_path.write_text("# Heading\n\nBody", encoding="utf-8")

    content, source_format, metadata = docs.convert_document_to_text(markdown_path)

    assert "# Heading" in content
    assert "Body" in content
    assert source_format == "markdown"
    assert metadata["extracted_title"] is None


@pytest.mark.unit
def test_convert_document_to_text_converts_xhtml_as_html(tmp_path):
    xhtml_path = tmp_path / "sample.xhtml"
    xhtml_path.write_text(
        "<html><head><title>XHTML Title</title></head><body><h1>Hello</h1><script>bad()</script></body></html>",
        encoding="utf-8",
    )

    content, source_format, metadata = docs.convert_document_to_text(xhtml_path)

    assert "Hello" in content
    assert "bad()" not in content
    assert source_format == "html"
    assert metadata["html_title"] == "XHTML Title"
