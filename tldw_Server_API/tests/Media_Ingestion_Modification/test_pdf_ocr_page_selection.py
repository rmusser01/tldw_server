"""PDF page OCR must retain the requested parser's output for pages left untouched."""

import pymupdf
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf


@pytest.fixture
def page_backend(monkeypatch):
    replies = []
    calls = []

    class PageBackend:
        name = "fixture"

        def ocr_image(self, image, lang):
            calls.append(lang)
            reply = replies[len(calls) - 1]
            if isinstance(reply, Exception):
                raise reply
            return reply

    monkeypatch.setenv("OCR_PAGE_CONCURRENCY", "1")
    monkeypatch.setattr(pdf, "_get_ocr_backend", lambda name: PageBackend())
    return replies, calls


def make_pdf(path, *, scanned_page):
    with pymupdf.open() as document:
        cover = document.new_page()
        cover.insert_text((36, 72), "Native cover", fontsize=18)
        cover.insert_text((36, 112), "This cover has more than forty characters of selectable text.")
        if scanned_page:
            page = document.new_page()
            pixels = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 4, 4), False)
            pixels.clear_with(128)
            page.insert_image(pymupdf.Rect(36, 42, 128, 120), stream=pixels.tobytes("png"))
        document.save(path)
    return path


def process(path, mode, parser="pymupdf"):
    return pdf.process_pdf(
        path,
        filename=path.name,
        parser=parser,
        perform_chunking=False,
        perform_analysis=False,
        enable_ocr=True,
        ocr_backend="fixture",
        ocr_mode=mode,
        ocr_dpi=72,
        ocr_min_page_text_chars=40,
    )


@pytest.mark.parametrize("mode", ["fallback", "always"])
def test_mixed_pdf_selects_pages_and_publishes_content_once(tmp_path, page_backend, mode):
    path = make_pdf(tmp_path / "mixed.pdf", scanned_page=True)
    replies, calls = page_backend
    replies.extend(["Read scan"] if mode == "fallback" else ["Read cover", "Read scan"])
    result = process(path, mode)
    assert result["status"] == "Success", result
    assert len(calls) == len(replies)
    assert (result["analysis_details"]["ocr"]["total_pages"], result["analysis_details"]["ocr"]["ocr_pages"]) == (
        2,
        len(calls),
    )
    first = "## Native cover" if mode == "fallback" else "Read cover"
    assert result["content"].count(first) == result["content"].count("Read scan") == 1
    assert result["content"].index(first) < result["content"].index("Read scan")
    # Replacing the scan changes the stored text and invalidates parser offsets.
    assert "page_map" not in result["metadata"]
    assert "page_map_content_hash" not in result["metadata"]
    if mode == "always":
        assert "Native cover" not in result["content"]


def test_text_only_fallback_retains_parser_rendering_and_skips_backend(tmp_path, monkeypatch):
    path = make_pdf(tmp_path / "native.pdf", scanned_page=False)

    def unexpected(name):
        pytest.fail("A native-only document initialized the OCR backend")

    monkeypatch.setattr(pdf, "_get_ocr_backend", unexpected)
    result = process(path, "fallback")
    assert result["content"] == pdf.normalize_pdf_text_for_storage(pdf.extract_text_and_format_from_pdf(str(path)))
    assert result["parser_used"] == "pymupdf"
    page, = result["metadata"]["page_map"]
    assert (page["page_number"], page["start_char"], page["end_char"]) == (1, 0, len(result["content"]))


@pytest.mark.parametrize("reply", ["", RuntimeError("provider unavailable")])
def test_failed_page_ocr_keeps_parser_content_and_reports_warning(tmp_path, page_backend, reply):
    path = make_pdf(tmp_path / "failed.pdf", scanned_page=True)
    replies, calls = page_backend
    replies.append(reply)
    result = process(path, "fallback")
    assert calls == ["eng"]
    assert result["parser_used"] == "pymupdf"
    assert result["content"] == pdf.normalize_pdf_text_for_storage(pdf.extract_text_and_format_from_pdf(str(path)))
    assert any("OCR" in warning for warning in result["warnings"])


def test_mixed_fallback_preserves_pymupdf4llm_native_page_markdown(tmp_path, page_backend):
    path = make_pdf(tmp_path / "cover-and-scan.pdf", scanned_page=True)
    replies, calls = page_backend
    replies.append("Recognized scan")
    chunks = pdf.pymupdf4llm.to_markdown(str(path), page_chunks=True)
    native = pdf.normalize_pdf_text_for_storage(chunks[0]["text"]).strip()
    result = process(path, "fallback", parser="pymupdf4llm")
    assert calls == ["eng"]
    assert native and native in result["content"]
    assert result["content"].index(native) < result["content"].index("Recognized scan")


@pytest.mark.parametrize("exporter", ["breaks", "ambiguous", "page_no", "legacy"])
@pytest.mark.parametrize("mode", ["fallback", "always"])
def test_mixed_pdf_preserves_docling_native_page_markdown(tmp_path, monkeypatch, page_backend, exporter, mode):
    import sys
    from importlib.machinery import ModuleSpec
    from types import ModuleType, SimpleNamespace

    path = make_pdf(tmp_path / "docling.pdf", scanned_page=True)
    replies, calls = page_backend
    replies.extend(["", "Recognized scan"] if mode == "always" else ["Recognized scan"])
    package = ModuleType("docling")
    package.__spec__ = ModuleSpec("docling", loader=None, is_package=True)
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "docling", package)
    monkeypatch.setattr(pdf, "_is_usable_torch_module_for_docling", lambda: True)

    class Document:
        pages = {1: object(), 2: object()}

        def export_to_markdown(self, *, page_no=None, page_break_placeholder=None):
            if page_break_placeholder and exporter == "breaks":
                return "**Docling cover**" + page_break_placeholder + "[image]"
            return {None: "Original document", 1: "**Docling cover**", 2: "[image]"}[page_no]

    class PageNumberDocument:
        def export_to_markdown(self, *, page_no=None):
            return {None: "Original document", 1: "**Docling cover**", 2: "[image]"}[page_no]

    class LegacyDocument:
        def __init__(self, source):
            with pymupdf.open(source) as document:
                self.text = (
                    "Original document"
                    if len(document) > 1
                    else ("**Docling cover**" if document[0].get_text().strip() else "[image]")
                )

        def export_to_markdown(self):
            return self.text

    def convert(source):
        if exporter == "legacy":
            return SimpleNamespace(document=LegacyDocument(source))
        document = PageNumberDocument() if exporter == "page_no" else Document()
        return SimpleNamespace(document=document)

    converter = SimpleNamespace(convert=convert)
    monkeypatch.setitem(
        sys.modules, "docling.document_converter", SimpleNamespace(DocumentConverter=lambda **kw: converter)
    )

    result = process(path, mode, parser="docling")
    assert calls == ["eng"] * len(replies)
    assert result["parser_used"] == "docling+ocr"
    assert result["content"].index("**Docling cover**") < result["content"].index("Recognized scan")


@pytest.mark.parametrize("mode, all_sparse", [("always", False), ("fallback", True), ("fallback", False)])
@pytest.mark.parametrize("failed_reply", ["", RuntimeError("page service unavailable")], ids=["empty", "error"])
def test_partial_ocr_preserves_parser_formatting_and_successful_pages(
    tmp_path, page_backend, mode, all_sparse, failed_reply
):
    path = tmp_path / "partial.pdf"
    with pymupdf.open() as document:
        if mode == "fallback" and not all_sparse:
            cover = document.new_page()
            cover.insert_text((36, 72), "A native page long enough to avoid page OCR in fallback mode.")
        if isinstance(failed_reply, Exception):
            document.new_page()
        sparse = document.new_page()
        sparse.insert_text((36, 72), "Brief heading", fontsize=18)
        if isinstance(failed_reply, Exception):
            document.new_page().insert_text((36, 72), "Unprocessed", fontsize=18)
        else:
            document.new_page()
        document.save(path)

    replies, calls = page_backend
    replies.extend(
        ["Recognized scan", failed_reply] if isinstance(failed_reply, Exception) else [failed_reply, "Recognized scan"]
    )
    result = process(path, mode)
    assert calls == ["eng", "eng"]
    assert result["analysis_details"]["ocr"]["ocr_pages"] == 1
    assert result["content"].count("## Brief heading") == 1
    assert result["parser_used"] == "pymupdf+ocr"
    if isinstance(failed_reply, Exception):
        assert result["content"].index("Recognized scan") < result["content"].index("## Brief heading")
        assert result["content"].index("## Brief heading") < result["content"].index("## Unprocessed")
        assert any("error" in warning.lower() for warning in result["warnings"])
    else:
        assert result["content"].index("## Brief heading") < result["content"].index("Recognized scan")
        assert any("no text" in warning for warning in result["warnings"])


@pytest.mark.parametrize("mode", ["fallback", "always"])
def test_blank_parser_fragment_keeps_selectable_text_during_partial_ocr(tmp_path, monkeypatch, page_backend, mode):
    """A blank formatted fragment must not hide text available in the PDF."""
    path = make_pdf(tmp_path / "blank-fragment.pdf", scanned_page=True)
    replies, calls = page_backend
    replies.extend(["", "Recognized scan"] if mode == "always" else ["Recognized scan"])

    def blank_cover(filename, *, page_chunks=False):
        return [{"text": "  \n"}, {"text": "[image]"}] if page_chunks else "[image]"

    monkeypatch.setattr(pdf.pymupdf4llm, "to_markdown", blank_cover)
    result = process(path, mode, parser="pymupdf4llm")
    assert calls == ["eng"] * len(replies)
    assert result["content"].count("Native cover") == 1
    assert result["content"].count("Recognized scan") == 1
    assert result["content"].index("Native cover") < result["content"].index("Recognized scan")
