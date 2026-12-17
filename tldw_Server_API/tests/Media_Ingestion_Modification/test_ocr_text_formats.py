"""Report actual OCR formats at the PDF and workflow boundaries."""

from types import SimpleNamespace

import pymupdf
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import registry
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends import tesseract_cli
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.base import OCRBackend
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.types import OCRBlock, OCRResult
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.PDF_Processing_Lib import _ocr_pdf_pages
from tldw_Server_API.app.core.Workflows.adapters import run_ocr_adapter

pytestmark = pytest.mark.unit


class PlainBackend(OCRBackend):
    name = "plain"

    @classmethod
    def available(cls):
        return True

    def ocr_image(self, image_bytes, lang=None):
        return "plain text"


@pytest.mark.parametrize("requested", [None, "text", "json", "html", "markdown"])
def test_default_adapter_tracks_request_separately_from_text(requested):
    result = PlainBackend().ocr_image_structured(b"image", output_format=requested, prompt_preset="table")
    assert (result.text, result.format, result.raw) == ("plain text", "text", None)
    assert result.meta["output_format"] == requested
    assert result.meta["prompt_preset"] == "table"
    assert bool(result.warnings) == (requested not in {None, "text"})


async def _both_results(backend, requested, monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "get_backend", lambda _: backend)
    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.delenv("TLDW_TEST_MODE", raising=False)
    monkeypatch.setenv("WORKFLOWS_FILE_BASE_DIR", str(tmp_path))
    image = tmp_path / "image.png"
    pdf = tmp_path / "page.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=72, height=72)
        image.write_bytes(page.get_pixmap().tobytes("png"))
        doc.save(pdf)
    workflow = await run_ocr_adapter({"image_uri": image.as_uri(), "output_format": requested}, {})
    _, _, count, pages = _ocr_pdf_pages(str(pdf), "eng", 72, backend, per_page_check=False, output_format=requested)
    assert count == 1
    return workflow, pages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", ["json", "html"])
async def test_tesseract_remains_plain_text_in_workflow_and_pdf(requested, monkeypatch, tmp_path):
    monkeypatch.setattr(tesseract_cli, "run_ocr_command", lambda *a, **kw: SimpleNamespace(stdout="raw <text>\n"))
    backend = tesseract_cli.TesseractCLIBackend()
    for result in await _both_results(backend, requested, monkeypatch, tmp_path):
        assert result["format"] == "text" and result["text"] == "raw <text>\n"
        assert result["meta"]["output_format"] == requested
        assert requested in result["warnings"][0].lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", ["html", "json", "markdown"])
async def test_backend_specific_structure_survives_workflow_and_pdf(requested, monkeypatch, tmp_path):
    rich = OCRResult(text="recognized", format=requested, blocks=[OCRBlock("block")], raw={"layout": [1]})

    class StructuredBackend(PlainBackend):
        def ocr_image_structured(self, *args, **kwargs):
            return rich

    for result in await _both_results(StructuredBackend(), requested, monkeypatch, tmp_path):
        assert result == rich.as_dict()


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", ["json", "html"])
async def test_process_pdf_task_reports_actual_page_format_for_text_only_backend(
    requested, monkeypatch, tmp_path
):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf_lib

    pdf = tmp_path / "scan.pdf"
    with pymupdf.open() as doc:
        doc.new_page(width=72, height=72)
        doc.save(pdf)

    monkeypatch.setattr(tesseract_cli, "run_ocr_command", lambda *a, **kw: SimpleNamespace(stdout="scanned text\n"))
    monkeypatch.setattr(pdf_lib, "_get_ocr_backend", lambda _name=None: tesseract_cli.TesseractCLIBackend())

    result = await pdf_lib.process_pdf_task(
        file_bytes=pdf.read_bytes(),
        filename="scan.pdf",
        perform_chunking=False,
        perform_analysis=False,
        enable_ocr=True,
        ocr_backend="tesseract",
        ocr_mode="always",
        ocr_output_format=requested,
    )
    structured = result["analysis_details"]["ocr"]["structured"]
    assert structured["format"] == "text"
    assert structured["meta"]["output_format"] == requested
    assert structured["pages"][0]["format"] == "text"
