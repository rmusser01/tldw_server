from __future__ import annotations

import inspect
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..base import VLMBackend, VLMDetection, VLMResult
from ..resource_cache import use_resource


def _convert_pdf(converter: Any, pdf_path: str, max_pages: int | None) -> tuple[Any, int, int]:
    """Return the conversion, submitted page count, and original page count."""
    import pymupdf

    with pymupdf.open(pdf_path) as source:
        total = len(source)
        if max_pages is not None and max_pages < total:
            try:
                supports_range = "page_range" in inspect.signature(converter.convert).parameters
            except (TypeError, ValueError):
                supports_range = False
            if not supports_range:
                # Older converters need a physical prefix. Restrict even Markdown
                # exports, whose detections often carry no page provenance.
                with TemporaryDirectory(prefix="vlm-") as temp_dir:
                    prefix = Path(temp_dir) / "prefix.pdf"
                    with pymupdf.open() as subset:
                        subset.insert_pdf(source, from_page=0, to_page=max_pages - 1)
                        subset.save(prefix)
                    return converter.convert(str(prefix)), max_pages, total

    if max_pages is not None and max_pages < total:
        # Docling ranges are inclusive and one-based. max_num_pages would
        # reject the entire file instead of converting the requested prefix.
        return converter.convert(pdf_path, page_range=(1, max_pages)), max_pages, total
    return converter.convert(pdf_path), total, total


def _scanned_pages(result: Any, submitted: int, successful: bool) -> int:
    """Prefer processed pages over document placeholders for failed pages."""
    pages = getattr(result, "pages", None)
    # ConversionResult.pages uses 0-based page_no, while document.pages uses 1-based keys.
    zero_based = pages is not None
    if pages is None:
        if not successful:
            return 0
        pages = getattr(result.document, "pages", None)
        if pages is None:
            return submitted  # Older successful converters omit the page collection.
    numbers = set()
    unnumbered = 0
    for page in pages:
        number = page if isinstance(page, int) else getattr(page, "page_no", None)
        if number is None:
            unnumbered += 1
        elif (0 <= number < submitted) if zero_based else (1 <= number <= submitted):
            numbers.add(number)
        else:
            # Unlocated Markdown from a converter that ignored its range is unsafe to use.
            raise RuntimeError("Docling returned a page outside the requested range")
    scanned = len(numbers) + unnumbered
    if scanned > submitted:
        raise RuntimeError("Docling returned more pages than requested")
    return scanned


def _item_page(item: Any) -> int | None:
    """Docling records provenance separately from the legacy page fields."""
    page = getattr(item, "page", None)
    if page is None:
        page = getattr(item, "page_number", None)
    provenance = getattr(item, "prov", None)
    if page is None and provenance:
        page = getattr(provenance[0], "page_no", None)
    return int(page) if page is not None else None


def _structured_detections(doc: Any, submitted: int) -> list[VLMDetection]:
    detections = []
    for name, label, score in (
        ("tables", "table", 0.9),
        ("figures", "figure", 0.8),
        ("images", "image", 0.75),
        ("illustrations", "figure", 0.78),
    ):
        items = getattr(doc, name, None)
        if not isinstance(items, list):
            continue
        for item in items:
            page = _item_page(item)
            if page is not None and not 1 <= page <= submitted:
                continue
            bbox = getattr(item, "bbox", None) or [0.0] * 4
            metadata = {"page": page} if page is not None else {}
            detections.append(VLMDetection(label, score, [float(x) for x in bbox], metadata))
    return detections


def _markdown_detections(doc: Any, *, include_tables: bool) -> list[VLMDetection]:
    """Markdown-only detections have no trustworthy page location."""
    export = getattr(doc, "export_to_markdown", None)
    markdown = export() if callable(export) else None
    if not isinstance(markdown, str):
        return []
    detections = []
    if include_tables:
        for block in re.split(r"\n\n+", markdown):
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            if len(lines) >= 2 and "|" in lines[0] and re.search(r"\|\s*-{2,}\s*\|", lines[1]):
                detections.append(VLMDetection("table", 0.6, [0.0] * 4, {}))
    for _ in re.finditer(r"!\[[^\]]*\]\([^)]+\)", markdown):
        detections.append(VLMDetection("image", 0.55, [0.0] * 4, {}))
    return detections


def _by_page(detections: list[VLMDetection]) -> list[dict[str, Any]]:
    groups: dict[int | None, list[dict[str, Any]]] = {}
    for item in detections:
        groups.setdefault(item.metadata.get("page"), []).append(
            {"label": item.label, "score": item.score, "bbox": item.bbox}
        )
    return [{"page": page, "detections": items} for page, items in groups.items()]


class DoclingVLMBackend(VLMBackend):
    """
    Docling-backed VLM for structural element detection in PDFs.

    This backend leverages Docling's DocumentConverter to parse a PDF and
    extract table-like structures. It is optimized for PDF-level processing
    via `process_pdf(...)`. The `process_image(...)` method returns no detections
    and exists only to satisfy the interface; the PDF integration calls
    `process_pdf(...)` when available.

    Detections include a label, a best-effort score and available page provenance.
    The result records converted pages separately from detection groups. A prefix
    scan cannot replace a complete document scan.
    """

    name = "docling"
    provider_modules = ("docling.document_converter",)

    @classmethod
    def available(cls) -> bool:
        try:
            from docling.document_converter import DocumentConverter  # noqa: F401
        except Exception:
            return False
        return True

    @staticmethod
    def _load_converter() -> Any:
        from docling.document_converter import DocumentConverter

        return DocumentConverter()

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "available": self.available()}

    # Interface requirement (not used for docling).
    def process_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> VLMResult:
        return VLMResult(detections=[], texts=None, extra={("page" if context else "ctx"): (context or {})})

    # PDF-oriented processing for docling.
    def process_pdf(
        self,
        pdf_path: str,
        *,
        max_pages: int | None = None,
    ) -> VLMResult:
        """Convert only the requested prefix and report coverage independently of detections."""
        if max_pages is not None and max_pages < 1:
            raise ValueError("max_pages must be positive")
        with use_resource((self.name,), self._load_converter) as converter:
            result, submitted, total = _convert_pdf(converter, pdf_path, max_pages)
        doc = getattr(result, "document", None)
        status = getattr(result, "status", None)
        successful = doc is not None and (status is None or getattr(status, "value", status) == "success")
        scanned = _scanned_pages(result, submitted, successful)
        complete = successful and scanned == total

        detections: list[VLMDetection] = []
        try:
            detections = _structured_detections(doc, submitted)
        except Exception:
            complete = False
        try:
            detections.extend(_markdown_detections(doc, include_tables=not detections))
        except Exception:
            complete = False  # Keep partial detections available to processing-only callers.

        return VLMResult(
            detections=detections,
            extra={"by_page": _by_page(detections), "complete": complete, "pages_scanned": scanned},
        )
