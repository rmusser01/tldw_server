"""Recover numeric table references lost in Markdown when the PDF confirms a raised prefix."""

import re
from collections import Counter
from os import PathLike

import pymupdf
from loguru import logger

from tldw_Server_API.app.core.Media.table_notes import MAX_TABLE_LEGENDS, is_table_legend

_DEFINITION = re.compile(r"^[ \t]*(?:>[ \t]*)?(\d{1,3})[ \t]*(?=[A-Z])", re.MULTILINE)


def _raised_prefixes(page: pymupdf.Page) -> dict[str, str]:
    """Map unique full lines to a raised reference touching a larger baseline number."""
    counts: Counter[str] = Counter()
    prefixes = {}
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", ()):
            spans = line["spans"]
            text = "".join(span["text"] for span in spans).strip()
            counts[text] += 1
            if len(spans) < 2 or line["dir"] != (1, 0):
                continue
            ref, value = spans[:2]
            size = value["size"]
            if (re.fullmatch(r"\d{1,3}", ref["text"]) and re.match(r"\d", value["text"])
                    and 0 < ref["size"] <= 0.85 * size
                    and 0.15 * size <= value["origin"][1] - ref["origin"][1] <= 0.8 * size
                    and abs(ref["bbox"][2] - value["origin"][0]) <= 0.3 * size):
                prefixes[text] = ref["text"]
    return {text: ref for text, ref in prefixes.items() if counts[text] == 1}


def _restore_cells(text: str, prefixes: dict[str, str]) -> str:
    """Require an exact, unique cell and a matching definition just below its table."""
    lines = text.splitlines(keepends=True)
    counts = Counter(cell.strip() for line in lines if line.startswith("|") for cell in line.split("|")[1:-1])
    notes: set[str] = set()
    legends = 0
    in_table = False
    for i in reversed(range(len(lines))):
        line = lines[i]
        if not line.startswith("|") or not line.rstrip().endswith("|"):
            if in_table:
                notes.clear()
                legends = 0
            in_table = False
            if match := _DEFINITION.match(line):
                notes.add(match[1])
                legends = 0
            elif line.strip():
                if legends < MAX_TABLE_LEGENDS and is_table_legend(line):
                    legends += 1
                else:
                    notes.clear()
                    legends = 0
            continue
        in_table = True
        cells = line.split("|")
        for j, cell in enumerate(cells[1:-1], 1):
            value = cell.strip()
            ref = prefixes.get(value)
            if ref and ref in notes and counts[value] == 1:
                cells[j] = cell.replace(ref, f"<sup>{ref}</sup>", 1)
        lines[i] = "|".join(cells)
        if all(re.fullmatch(r"\s*:?-{3,}:?\s*", item) for item in cells[1:-1]):
            notes.clear()
    return "".join(lines)


def restore_table_references(path: str | PathLike[str], pages: dict[int, str]) -> dict[int, str]:
    """Repair explicitly mapped native pages before normalization, hashing and chunking."""
    candidates = [n for n, text in pages.items() if "|" in text and _DEFINITION.search(text)]
    if not candidates:
        return pages
    restored = pages.copy()
    try:
        with pymupdf.open(path) as pdf:
            for number in candidates:
                if 1 <= number <= len(pdf):
                    prefixes = _raised_prefixes(pdf[number - 1])
                    if prefixes:
                        restored[number] = _restore_cells(pages[number], prefixes)
    except (OSError, RuntimeError, ValueError, pymupdf.FileDataError) as exc:
        logger.debug("PDF span data unavailable for table references ({})", type(exc).__name__)
    return restored
