"""Resolve page excerpts from ingestion boundaries or the original PDF."""

from __future__ import annotations

import re
from bisect import bisect_right
from typing import BinaryIO

_PAGE_HEADING = re.compile(r"(?m)^## Page ([1-9][0-9]{0,8})[ \t]*\r?$")


def page_stop(page: int, pages: list[int], source: str) -> int | None:
    """Return an exclusive, one-based end page. A final bookmark continues through EOF."""
    if source not in {"pdf_outline", "generated_toc"}:
        return page + 1
    index = bisect_right(pages, page)
    return pages[index] if index < len(pages) else None


def stored_page_excerpt(content: str, first: int, stop: int | None, page_count: int | None) -> str | None:
    """Return None for missing boundaries, distinct from an explicitly empty page."""
    if "\f" in content:
        pages = content.split("\f")
        if not pages[-1].strip() and len(pages) != page_count:
            pages.pop()
    elif "## Page " in content:
        headings = list(_PAGE_HEADING.finditer(content))
        if not headings or any(int(match[1]) != number for number, match in enumerate(headings, 1)):
            return None
        if content[: headings[0].start()].strip():
            return None
        pages = []
        for index, heading in enumerate(headings):
            end = headings[index + 1].start() if index + 1 < len(headings) else len(content)
            text = content[heading.end() : end].strip()
            pages.append(text.removesuffix("\n---").strip() if text != "---" else "")
    else:
        return None
    if page_count is not None and len(pages) != page_count:
        return None
    end = len(pages) if stop is None else stop - 1
    if not 1 <= first <= end <= len(pages):
        return None
    return "\n".join(page.strip() for page in pages[first - 1 : end]).strip()


def read_pdf_excerpt(source: BinaryIO, first: int, stop: int | None, size_limit: int) -> str:
    """Read just the selected page range, respecting the outline reader's file limit."""
    import pymupdf

    data = source.read(size_limit + 1)
    if len(data) > size_limit:
        return ""
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        end = doc.page_count if stop is None else stop - 1
        if not 1 <= first <= end <= doc.page_count:
            return ""
        return "\n".join(doc[index].get_text("text").strip() for index in range(first - 1, end)).strip()
