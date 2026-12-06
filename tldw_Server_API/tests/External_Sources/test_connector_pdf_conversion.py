"""PDF conversion contracts at the external-source worker boundary."""

from unittest.mock import Mock

import pymupdf
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf
from tldw_Server_API.app.services.connectors_worker import _convert_document_bytes_to_text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        {"status": "Error", "content": "partial"},
        {"status": "Cancelled", "content": "partial"},
        {"status": "Warning", "content": None},
        {"status": "Pending", "content": ""},
        {"status": "Success", "error": "conversion error", "content": "partial"},
        None,
    ],
)
async def test_connector_rejects_unusable_pdf_results(monkeypatch, result):
    convert = Mock(return_value=result)
    monkeypatch.setattr(pdf, "process_pdf", convert)
    with pytest.raises(ValueError, match="PDF"):
        await _convert_document_bytes_to_text(raw=b"pdf", name="source.pdf", effective_mime="application/pdf")
    convert.assert_called_once()


@pytest.mark.asyncio
async def test_connector_does_not_repeat_pdf_pipeline_after_exception(monkeypatch):
    convert = Mock(side_effect=RuntimeError("parser unavailable"))
    monkeypatch.setattr(pdf, "process_pdf", convert)
    with pytest.raises(ValueError, match="PDF"):
        await _convert_document_bytes_to_text(raw=b"pdf", name="source.pdf", effective_mime="")
    convert.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("document_text", ["Known offline PDF text.", ""])
@pytest.mark.parametrize("docling_installed", [False, True], ids=["missing-primary", "failing-primary"])
async def test_connector_pdf_uses_pipeline_fallback_once(monkeypatch, document_text, docling_installed):
    import importlib.util
    from importlib.machinery import ModuleSpec

    with pymupdf.open() as document:
        page = document.new_page()
        if document_text:
            page.insert_text((72, 72), document_text)
        raw = document.tobytes()

    find_spec = importlib.util.find_spec

    def find_parser(name, *args):
        if name in {"docling", "docling.document_converter"}:
            return ModuleSpec(name, loader=None) if docling_installed else None
        return find_spec(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_parser)
    monkeypatch.setattr(pdf, "_is_usable_torch_module_for_docling", lambda: True)
    primary = Mock(side_effect=RuntimeError("primary parser failed"))
    monkeypatch.setattr(pdf, "docling_parse_pdf", primary)
    fallback = Mock(wraps=pdf.pymupdf4llm_parse_pdf)
    monkeypatch.setattr(pdf, "pymupdf4llm_parse_pdf", fallback)
    convert = Mock(wraps=pdf.process_pdf)
    monkeypatch.setattr(pdf, "process_pdf", convert)
    result = await _convert_document_bytes_to_text(raw=raw, name="source.pdf", effective_mime="application/pdf")
    assert result == document_text
    assert primary.call_count == int(docling_installed)
    fallback.assert_called_once()
    convert.assert_called_once_with(file_input=raw, filename="source.pdf", parser="docling", perform_chunking=False)


@pytest.mark.asyncio
async def test_empty_plain_document_is_still_empty():
    assert await _convert_document_bytes_to_text(raw=b"", name="notes.txt", effective_mime="text/plain") == ""
