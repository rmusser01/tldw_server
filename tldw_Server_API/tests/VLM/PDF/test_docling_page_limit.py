"""Real PDF boundaries for the Docling VLM adapter, without downloading a model."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.VLM.backends.docling_vlm import DoclingVLMBackend


def _pdf(tmp_path: Path, count: int) -> Path:
    path = tmp_path / "pages.pdf"
    with pymupdf.open() as document:
        for number in range(1, count + 1):
            document.new_page().insert_text((72, 72), f"source {number}")
        document.save(path)
    return path


class _RecordingConverter:
    def __init__(self, evidence=()):
        self.evidence = evidence
        self.submissions = []
        self.inputs = []
        self.ranges = []

    def convert(self, path, *, page_range=None):
        self.inputs.append(Path(path))
        self.ranges.append(page_range)
        with pymupdf.open(path) as doc:
            first, last = page_range or (1, len(doc))
            pages = [int(doc[i - 1].get_text().split()[-1]) for i in range(first, last + 1)]
        self.submissions.append(pages)
        tables, figures, images = [], [], []
        for number in pages:
            if number in self.evidence:
                box = [float(number), 1.0, 2.0, 3.0]
                tables.append(SimpleNamespace(prov=[SimpleNamespace(page_no=number)], bbox=box))
                figures.append(SimpleNamespace(page_number=number, bbox=box))
                images.append(f"![image {number}](local)")
        return SimpleNamespace(
            status="success",
            pages=[SimpleNamespace(page_no=i - 1) for i in pages],
            document=SimpleNamespace(
                pages={i: object() for i in pages},
                tables=tables,
                figures=figures,
                export_to_markdown=lambda: "\n".join(images),
            ),
        )


class _LegacyConverter(_RecordingConverter):
    def convert(self, path):
        return super().convert(path)


def _backend(converter):
    class RecordingBackend(DoclingVLMBackend):
        @staticmethod
        def _load_converter():
            return converter

    return RecordingBackend()


def _ingest(monkeypatch, path, converter, limit):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf

    monkeypatch.setattr(pdf, "_get_vlm_backend", lambda name: _backend(converter))
    monkeypatch.setattr(pdf, "pymupdf4llm_parse_pdf", lambda path: "Parsed text")
    return pdf.process_pdf(
        file_input=str(path),
        filename=path.name,
        parser="pymupdf4llm",
        perform_chunking=False,
        perform_analysis=False,
        enable_vlm=True,
        vlm_backend="docling",
        vlm_detect_tables_only=False,
        vlm_max_pages=limit,
    )


@pytest.mark.parametrize("converter_type", [_RecordingConverter, _LegacyConverter])
def test_pdf_limits_conversion_before_extraction_and_keeps_unknown_images_unlocated(
    monkeypatch,
    tmp_path,
    converter_type,
):
    path = _pdf(tmp_path, 4)
    converter = converter_type(evidence=(2, 3))
    result = _ingest(monkeypatch, path, converter, 2)

    assert converter.submissions == [[1, 2]]
    if converter_type is _LegacyConverter:
        assert not converter.inputs[0].exists()
    else:
        assert converter.ranges == [(1, 2)]
    with pymupdf.open(path) as source:
        assert len(source) == 4
    summary = result["analysis_details"]["vlm"]
    assert summary["pages_scanned"] == 2
    assert summary["complete"] is False
    chunks = [chunk["metadata"] for chunk in result["extra_chunks"]]
    assert [(chunk["label"], chunk["page"]) for chunk in chunks] == [
        ("table", 2),
        ("figure", 2),
        ("image", None),
    ]
    assert [chunk["bbox"][0] for chunk in chunks] == [2, 2, 0]


@pytest.mark.parametrize(
    ("pages", "limit", "evidence", "detections"),
    [(2, None, (), 0), (2, 7, (), 0), (2, 2, (), 0), (1, None, (1,), 3), (2, 8, (2,), 3)],
)
def test_scanned_pages_are_independent_of_detection_groups(
    tmp_path,
    monkeypatch,
    pages,
    limit,
    evidence,
    detections,
):
    converter = _RecordingConverter(evidence)
    result = _ingest(monkeypatch, _pdf(tmp_path, pages), converter, limit)
    summary = result["analysis_details"]["vlm"]
    assert converter.submissions == [list(range(1, pages + 1))]
    assert summary["pages_scanned"] == pages
    assert summary["complete"] is True
    assert summary["detections_total"] == detections


def test_conversion_tracks_successful_pages_before_placeholder_pages(tmp_path):
    class Partial(_RecordingConverter):
        def convert(self, path, *, page_range=None):
            result = super().convert(path, page_range=page_range)
            result.status = "partial_success"
            result.document.pages = {1: object(), 2: object()}
            result.pages = result.pages[:1]
            return result

    result = _backend(Partial()).process_pdf(str(_pdf(tmp_path, 2)))
    assert result.extra["pages_scanned"] == 1
    assert result.extra["complete"] is False


def test_failed_legacy_conversion_cleans_the_subset_without_touching_source(tmp_path):
    class Failing(_LegacyConverter):
        def convert(self, path):
            super().convert(path)
            raise RuntimeError("model unavailable")

    path = _pdf(tmp_path, 3)
    converter = Failing()
    with pytest.raises(RuntimeError, match="model unavailable"):
        _backend(converter).process_pdf(str(path), max_pages=1)
    assert converter.submissions == [[1]]
    assert not converter.inputs[0].exists()
    assert path.is_file()


def test_native_converter_type_error_is_not_retried_on_the_whole_pdf(tmp_path):
    class Failing(_RecordingConverter):
        def convert(self, path, *, page_range=None):
            super().convert(path, page_range=page_range)
            raise TypeError("conversion failed")

    converter = Failing()
    with pytest.raises(TypeError, match="conversion failed"):
        _backend(converter).process_pdf(str(_pdf(tmp_path, 3)), max_pages=1)
    assert converter.submissions == [[1]]


@pytest.mark.asyncio
async def test_retrieval_late_chunking_keeps_only_the_requested_page_prefix(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.VLM import registry
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.processing import process_tables_and_vlm
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_config import ProcessingOptions
    from tldw_Server_API.app.core.RAG.rag_service.types import Document

    path = _pdf(tmp_path, 3)
    converter = _RecordingConverter(evidence=(1, 3))
    monkeypatch.setattr(registry, "get_backend", lambda name: _backend(converter))
    options = ProcessingOptions(enable_vlm_late_chunking=True, vlm_backend="docling", vlm_max_pages=1)
    original = Document(id="pdf", content="Parsed", metadata={"source": "media_db", "url": str(path)})
    result = SimpleNamespace(documents=[original], timings={}, errors=[])
    await process_tables_and_vlm(SimpleNamespace(processing=options), SimpleNamespace(result=result))
    assert result.errors == []
    assert converter.submissions == [[1]]
    assert [doc.metadata["page"] for doc in result.documents[1:]] == [1]
    assert "Detected table" in result.documents[1].content


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_limit_never_triggers_an_unbounded_scan(tmp_path, limit):
    converter = _RecordingConverter()
    with pytest.raises(ValueError, match="max_pages"):
        _backend(converter).process_pdf(str(_pdf(tmp_path, 2)), max_pages=limit)
    assert converter.submissions == []


def test_out_of_range_structured_items_are_not_exposed(tmp_path):
    class Stray(_RecordingConverter):
        def convert(self, path, *, page_range=None):
            result = super().convert(path, page_range=page_range)
            result.document.tables.append(SimpleNamespace(page=3))
            return result

    result = _backend(Stray((1,))).process_pdf(str(_pdf(tmp_path, 3)), max_pages=1)
    assert [item.metadata.get("page") for item in result.detections] == [1, 1, None]
    assert [entry["page"] for entry in result.extra["by_page"]] == [1, None]


def test_legacy_markdown_detections_do_not_invent_page_numbers(tmp_path):
    class MarkdownOnly:
        def convert(self, path):
            with pymupdf.open(path) as doc:
                assert len(doc) == 1
            markdown = "| A | B |\n| -- | -- |\n\n![a](local)\n![b](local)"
            return SimpleNamespace(document=SimpleNamespace(export_to_markdown=lambda: markdown))

    result = _backend(MarkdownOnly()).process_pdf(str(_pdf(tmp_path, 2)), max_pages=1)
    assert result.extra["pages_scanned"] == 1
    assert result.extra["complete"] is False
    assert [item.label for item in result.detections] == ["table", "image", "image"]
    assert all("page" not in item.metadata for item in result.detections)
    assert [entry["page"] for entry in result.extra["by_page"]] == [None]


def test_duplicate_converted_page_cannot_mark_document_complete(tmp_path):
    class Duplicate(_RecordingConverter):
        def convert(self, path, *, page_range=None):
            result = super().convert(path, page_range=page_range)
            result.pages = [result.pages[0], result.pages[0]]
            return result

    result = _backend(Duplicate()).process_pdf(str(_pdf(tmp_path, 2)))
    assert result.extra["pages_scanned"] == 1
    assert result.extra["complete"] is False


def test_rejects_converter_returning_evidence_outside_requested_range(tmp_path, monkeypatch):
    class IgnoredRange(_RecordingConverter):
        def convert(self, path, *, page_range=None):
            return super().convert(path, page_range=(2, 3))

    result = _ingest(monkeypatch, _pdf(tmp_path, 3), IgnoredRange((2, 3)), 2)
    summary = result["analysis_details"]["vlm"]
    assert summary["complete"] is False
    assert summary["pages_scanned"] == 0
    assert not result.get("extra_chunks")
    assert "VLM document scan was incomplete." in result["warnings"]


def test_document_pages_fallback_validates_one_based_keys(tmp_path):
    class DocPagesOnly(_RecordingConverter):
        def convert(self, path, *, page_range=None):
            result = super().convert(path, page_range=page_range)
            result.pages = None
            return result

    result = _backend(DocPagesOnly()).process_pdf(str(_pdf(tmp_path, 3)), max_pages=2)
    assert result.extra["pages_scanned"] == 2
    assert result.extra["complete"] is False
