"""Extract a PDF outline for both reader navigation and background outputs."""

from threading import Lock
from typing import BinaryIO

from loguru import logger

from tldw_Server_API.app.core.Media.document_outline_schemas import OutlineEntry
from tldw_Server_API.app.core.Media.pdf_original import MAX_PDF_FILE_SIZE as MAX_OUTLINE_FILE_SIZE
from tldw_Server_API.app.core.Media.pdf_original import pymupdf_available as _check_pymupdf_available

__all__ = ["MAX_OUTLINE_ENTRIES", "MAX_OUTLINE_FILE_SIZE", "_check_pymupdf_available", "_extract_pdf_outline"]

# Large manuals have thousands of bookmarks. More than this is not an outline that a person can use.
MAX_OUTLINE_ENTRIES = 20_000
_PYMUPDF_LOCK = Lock()  # Readers extract in worker threads, and PyMuPDF does not support parallel use.


def _extract_pdf_outline(pdf_data: bytes | BinaryIO) -> tuple[list[OutlineEntry], int]:
    """
    Extract table of contents from PDF using PyMuPDF.

    Args:
        pdf_data: Raw PDF file content as bytes, or a file-like object (BinaryIO).
                  If a BinaryIO is passed, its contents will be read into memory.

    Returns:
        Tuple of (list of outline entries, total page count)

    Raises:
        RuntimeError: If PyMuPDF is not installed
    """
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is not installed") from exc

    # Handle both bytes and file-like objects
    pdf_bytes = pdf_data.read() if hasattr(pdf_data, "read") else pdf_data

    entries: list[OutlineEntry] = []

    with _PYMUPDF_LOCK:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        try:
            total_pages = doc.page_count

            # get_toc returns list of [level, title, page_number, ...]
            # page_number is 1-indexed
            toc = doc.get_toc()
            if len(toc) > MAX_OUTLINE_ENTRIES:
                # A cut outline would stretch its last sections to the end of the document.
                logger.warning("PDF outline ignored: {} entries", len(toc))
                return [], total_pages

            # Read backwards, so that a bookmark already knows the first entry it holds.
            for item in reversed(toc):
                if len(item) >= 3:
                    level, title, page = item[0], item[1], item[2]
                    # Validate and clamp values
                    if isinstance(level, int) and isinstance(title, str) and isinstance(page, int):
                        # Clamp level to 1-6 range
                        level = max(1, min(6, level))
                        # Filter out entries with empty titles
                        title_stripped = title.strip()
                        if not title_stripped:
                            continue
                        if not 1 <= page <= total_pages:
                            # A link or a broken target has no place in the text, unless it groups entries that do.
                            if not entries or entries[-1].level <= level:
                                continue
                            page = entries[-1].page
                        entries.append(OutlineEntry(level=level, title=title_stripped, page=page))
            entries.reverse()

            logger.debug(
                "Extracted {} outline entries from PDF with {} pages",
                len(entries),
                total_pages,
            )
            return entries, total_pages

        finally:
            doc.close()
