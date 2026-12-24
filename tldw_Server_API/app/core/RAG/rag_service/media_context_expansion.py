"""Bounded canonical context for retrieved media excerpts."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

from tldw_Server_API.app.core.DB_Management.media_db.api import (
    get_document_version,
    get_media_by_id,
    get_unvectorized_chunks_in_range,
    managed_media_database,
)
from tldw_Server_API.app.core.Media.page_provenance import page_map_for_content, page_spans_for_range
from tldw_Server_API.app.core.Media.table_notes import MAX_TABLE_LEGENDS, is_table_legend

from .types import DataSource, Document

_PAGE_FIELDS = {
    "page",
    "page_no",
    "page_number",
    "page_start",
    "page_end",
    "page_spans",
    "printed_page_label",
    "page_map",
    "page_map_content_hash",
    "page_map_source_hash",
    "page_count",
}


def _integer(value: Any) -> int | None:
    if type(value) is int:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None


def _without_pages(metadata: dict[str, Any]) -> dict[str, Any]:
    """Discard old locations before deriving locations for the canonical slice."""
    cleaned = {
        key: value
        for key, value in metadata.items()
        if key not in _PAGE_FIELDS and key.removeprefix("citation.") not in _PAGE_FIELDS
    }
    if isinstance(cleaned.get("citation"), dict):
        cleaned["citation"] = {key: value for key, value in cleaned["citation"].items() if key not in _PAGE_FIELDS}
    return cleaned


def _list_item_start(content: str, start: int, end: int, limit: int, page_map: list[dict[str, Any]]) -> int:
    """Recover a clipped bold bullet and its immediate lead-in on the same page."""
    if not re.match(r"[^*\n]{1,160}[.!?]\*\*", content[start:min(end, start + 165)]):
        return start
    page_start = next((row["start_char"] for row in page_map if row["start_char"] < start < row["end_char"]), start)
    lower = max(page_start, limit, start - 320)
    cut = content.rfind("\n\n", lower, start)
    if cut < 0 and lower == start - 320:
        return start
    begin = cut + 2 if cut >= 0 else lower
    if not re.fullmatch(r"[ \t]*(?:[-+*](?:[ \t]+l)?|\d+[.)])[ \t]+\*\*[^*\n]+", content[begin:start]):
        return start
    if cut >= 0:
        prior = content.rfind("\n\n", lower, cut)
        lead = prior + 2 if prior >= 0 else lower
        if (prior >= 0 or lower == page_start) and re.fullmatch(r"[^#*\n]{1,170}:", content[lead:cut]):
            return lead
    return begin


def _sentence_end(content: str, end: int, limit: int, page_map: list[dict[str, Any]]) -> int:
    """Finish a clipped sentence on one verified page, allowing a lowercase soft wrap."""
    if not re.search(r"[A-Za-z]\s*$", content[max(0, end - 16):end]):
        return end
    page_end = next((row["end_char"] for row in page_map if row["start_char"] < end < row["end_char"]), end)
    upper = min(page_end, limit, end + 320)
    tail = content[end:upper]
    if not re.match(r"[ \t]*[a-z]", tail):
        return end
    # Require an actual boundary in the canonical source, not just the end of the window.
    match = re.search(r"""[.!?]["'”’)]*(?=\s|$)""", content[end:upper + 1])
    if not match or match.end() > len(tail):
        return end
    continuation = tail[:match.end()]
    if "\n" in continuation and not re.fullmatch(
        r"[^|\n]*[a-z,]\n{1,2}[a-z][^|\n]*", continuation
    ):
        return end
    return end + match.end()


# A single capital or a short title before a period is an abbreviation, not the end of a sentence.
_SENTENCE_STOP = re.compile(
    r"(?<!\b[A-Z])(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bNo)(?<!\bvs)(?<!\bFig)(?<!\bSec)"
    r"""[.!?]["'”’)\]*_]*(?:[ ]?<sup>[^<\n]{0,40}</sup>)?["'”’)\]*_]*(?=\s+[^a-z\s]|\s*\Z)"""
)
_LIST_ITEM = re.compile(r"[ \t]*(?:[-+*•]|\d{1,3}[.)])[ \t]+\S")
# Text blocks end at a blank line, unless a sentence plainly runs on, and before each list item, row or heading.
_BLOCK_BREAK = re.compile(
    r"\n\n(?![a-z])|(?<=[^a-z,\n])\n\n|\n(?=[ \t]*(?:#|\||[-+*•][ \t]|\d{1,3}[.)][ \t]))"
)


def _sentence_bounds(
    content: str, start: int, end: int, floor: int, limit: int, page_map: list[dict[str, Any]],
) -> tuple[int, int]:
    """Finish a sentence, list item or table row cut at either edge, within one verified page and section."""
    lower = next((p["start_char"] for p in page_map if p["start_char"] <= start < p["end_char"]), start)
    upper = next((p["end_char"] for p in page_map if p["start_char"] < end <= p["end_char"]), end)
    lower, upper = max(lower, floor, start - 320), min(upper, limit, end + 320)

    breaks = [m.end() for m in _BLOCK_BREAK.finditer(content, max(0, lower - 2), start) if m.end() >= lower]
    if not breaks and (lower == 0 or content[lower - 1] == "\n"):
        breaks = [lower]
    begin = breaks[-1] if breaks else lower
    stops = [m.end() for m in _SENTENCE_STOP.finditer(content, begin, min(len(content), start + 2))
             if m.end() <= start]
    if stops:
        begin = stops[-1]
    if (stops or breaks) and content[begin:start].strip():
        start = begin + len(content[begin:start]) - len(content[begin:start].lstrip())

    # The seed can already end with a complete sentence; look past its edge so "3." in "3.5" is not one.
    tail = max(start, end - 80)
    text_end = tail + len(content[tail:end].rstrip())
    if any(m.end() == text_end for m in _SENTENCE_STOP.finditer(content, tail, min(len(content), end + 8))):
        return start, end
    block = _BLOCK_BREAK.search(content, text_end, min(len(content), upper + 3))
    stop = max(end, block.start()) if block else upper
    if stop > upper or not content[end:stop].strip():
        return start, end
    sentence = _SENTENCE_STOP.search(content, end, stop if block else min(len(content), upper + 2))
    if sentence and sentence.end() <= upper:
        return start, sentence.end()
    line = content[content.rfind("\n", 0, end) + 1:stop]
    if block and (_LIST_ITEM.match(line) or line.startswith("|") or not re.search(r"[a-z,]\s*$", line)):
        return start, stop
    return start, end


def _list_end(content: str, start: int, end: int, limit: int, page_map: list[dict[str, Any]]) -> int:
    """Keep the rest of a short list whose lead-in or first items were retrieved; never part of a longer one."""
    page_end = next((p["end_char"] for p in page_map if p["start_char"] < end <= p["end_char"]), end)
    upper = min(page_end, limit)
    text = content[start:end].rstrip()
    if not (text.endswith(":") or _LIST_ITEM.match(text[text.rfind("\n") + 1:])):
        return end
    cursor = start + len(text)
    while gap := re.match(r"\n{1,2}(?=[ \t]*(?:[-+*•]|\d{1,3}[.)])[ \t]+\S)", content[cursor:cursor + 80]):
        item = cursor + gap.end()
        if item >= upper:
            break
        block = _BLOCK_BREAK.search(content, item, min(len(content), end + 643))
        cursor = min(block.start() if block else len(content), upper)
        if cursor > end + 640:
            return end
    return max(end, cursor)


def _complete_edges(
    documents: list[Document], content: str, page_map: list[dict[str, Any]], media_id: str,
) -> list[Document]:
    """Finish text cut at a chunk edge, keeping the matched range so ranking still scores the original hit."""
    finished = []
    for doc in documents:
        start, end, metadata = doc.start_char, doc.end_char, doc.metadata or {}
        if (start is None or end is None or metadata.get("media_id") != media_id
                or metadata.get("chunk_type") == "table" or content[start:end] != doc.content):
            finished.append(doc)
            continue
        floor, limit = _integer(metadata.get("section_start")), _integer(metadata.get("section_end"))
        floor = floor if floor is not None and 0 <= floor <= start else 0
        limit = limit if limit is not None and end <= limit <= len(content) else len(content)
        left, right = start, end
        if metadata.get("retrieval_method") == "vector":
            left, right = _sentence_bounds(content, start, end, floor, limit, page_map)
            right = _list_end(content, left, right, limit, page_map)
        elif metadata.get("chunk_type") == "text" and doc.content.rstrip().endswith(":"):
            right = _list_end(content, start, end, limit, page_map)
        spans = page_spans_for_range(page_map, left, right)
        if (left, right) == (start, end) or not spans:
            finished.append(doc)
            continue
        page = spans[0]["page_number"]
        finished.append(replace(
            doc, content=content[left:right], start_char=left, end_char=right, page_number=page,
            metadata={"matched_start_char": start, "matched_end_char": end, **metadata,
                      "start_char": left, "end_char": right, "page_spans": spans, "page_number": page,
                      "ranked_start_char": start, "ranked_end_char": end},
        ))
    return finished


def ranking_view(documents: list[Document]) -> list[Document]:
    """Show the ranker each hit without the text added to finish it, so a completed edge cannot reorder results."""
    view = []
    for doc in documents:
        metadata = getattr(doc, "metadata", None) or {}
        start, end = metadata.get("ranked_start_char"), metadata.get("ranked_end_char")
        left, right = doc.start_char, doc.end_char
        # A redacted or sanitized passage no longer lines up with its offsets, so rank it as it stands.
        if (start is None or end is None or left is None or right is None
                or len(doc.content) != right - left):
            view.append(doc)
        else:
            view.append(replace(doc, content=doc.content[start - left:end - left],
                                start_char=start, end_char=end))
    return view


def restore_completed(ranked: list[Document], completed: list[Document]) -> list[Document]:
    """Put the finished text back on ranked hits, keeping their order, scores and metadata."""
    full = {doc.id: doc for doc in completed if "ranked_start_char" in (getattr(doc, "metadata", None) or {})}
    return [
        replace(doc, content=full[doc.id].content, start_char=full[doc.id].start_char, end_char=full[doc.id].end_char)
        if doc.id in full else doc
        for doc in ranked
    ]


_TABLE_LABEL = re.compile(r"\btable[ \t]+([0-9]{1,5}(?:\.[0-9]{1,5})?[a-z]?)\b(?![./–—-]\w)", re.I)
_TABLE_RULE = re.compile(r"\|(?:[ \t]*:?-{3,}:?[ \t]*\|){2,}")


_FIGURE_TABLE = re.compile(r"\btable for (?:figure|fig\.)[ \t]+(\d{1,5}[a-z]?)\b(?![./–—-]\w)", re.I)
_TABLE_HINT = re.compile(r"(?:#{1,6} +)?(?:<u>)?\[[^\n|]{1,240}\](?:</u>)?\n{1,2}")


def _caption_mentions(query: str, caption: str, figures: list[str]) -> list[tuple[int, int]]:
    """Require a figure link or an exact descriptive title, never a partial term hit."""
    if figures:
        ref = _FIGURE_TABLE.search(caption)
        return [(0, 0)] if ref and ref[1].casefold() == figures[0].casefold() else []
    inline = caption.startswith("|")
    if inline:
        title = re.sub(r"<br>|[*_]", "", caption.strip("|")).strip(" \t:")
    else:
        title = re.split(r"\s+[–—-]\s+|:", caption, maxsplit=1)[0].strip(" \t#*_\n")
    if len(_context_terms(title)) < 3:
        return []
    pattern = re.escape(title)
    if inline:
        # A dash in a first-cell heading can delimit the subject and its scope.
        pattern = r"(?:[–—]|\s+for\s+(?:the\s+)?)".join(map(re.escape, re.split(r"\s*[–—]\s*", title)))
    mentions = re.compile(
        rf"\b({pattern})(?=\s+(?:table|for)\b)|\b(?:in|from|using)\s+(?:the\s+)?({pattern})(?=\s*[:,])",
        re.I,
    )
    return [m.span(m.lastindex or 1) for m in mentions.finditer(query)]


_ASKED_NOTES = re.compile(
    r"\b(?:foot)?notes?\s+(\d{1,3}(?:\s*(?:,|and|&)\s*\d{1,3}){0,7})\b", re.I,
)


def _requested_notes(query: str) -> set[str]:
    """Find explicitly requested note numbers, excluding unrelated figures and years."""
    return {n for group in _ASKED_NOTES.findall(query) for n in re.findall(r"\d+", group)}


_STATUS_MARKER = re.compile(r"<sup>\**([a-zA-Z])\**</sup>")
_STATUS_WORD = re.compile(r"\b(?:(estimat)(?:e[ds]?|ion)|(provisional|preliminary|revised))\b", re.I)
_GROUP_ROW = re.compile(
    r"(?m)^\|\*\*([^*|\n]{1,120})\*\*(?:[ \t]*<sup>[\d, ]+</sup>)?(?:<br>)?\|(?:<br>|\|)+$"
)


def _table_context(
    query: str, content: str, pages: list[dict[str, Any]], target: tuple[int, int], budget: int, slots: int,
) -> list[tuple[int, int]]:
    """Keep a table, its page-wide scale and a uniquely marked estimate key as separate slices."""
    start, end = target
    spans = [target]
    room = budget - (end - start)
    if slots < 2 or room <= 0:
        return spans
    page = next(i for i, p in enumerate(pages) if p["start_char"] <= start < p["end_char"])
    lower = pages[page]["start_char"]
    if re.search(r"\b(?:units?|scale)\b", query, re.I) and start - lower <= 2400:
        lead = content[lower:start]
        scales = list(re.finditer(
            r"(?im)^\(data in [^|\n()]{2,135}unless otherwise (?:noted|specified|indicated)\)[ \t]*$", lead,
        ))
        if len(scales) == 1 and "|" not in lead and scales[0].end() - scales[0].start() <= room:
            spans.append((lower + scales[0].start(), lower + scales[0].end()))
            room -= scales[0].end() - scales[0].start()
    status = _STATUS_WORD.search(query)
    if len(spans) >= slots or not status:
        return spans
    # Match the actual superscript to one unambiguous status key. Never import
    # numbered definitions just because the next table uses the same digits.
    columns = next((line for line in content[start:end].splitlines() if line.startswith("|")), "")
    markers = set(_STATUS_MARKER.findall(columns))
    if len(markers) != 1:
        return spans
    marker = markers.pop()
    legend = re.compile(r"(?m)^(?:<sup>" + marker + r"</sup>|" + marker + r")[ \t]*([A-Z][^|\n]{1,95})$")
    keys: list[re.Match[str]] = []
    for block in pages[page:page + 2]:
        lo, hi = max(end, block["start_char"]), block["end_char"]
        for key in legend.finditer(content, lo, hi):
            if keys:
                return spans
            keys.append(key)
    if keys and keys[0].end() - keys[0].start() <= room:
        term = _STATUS_WORD.match(keys[0][1])
        if term and (term[1] or term[2]).casefold() == (status[1] or status[2]).casefold():
            spans.append(keys[0].span())
    return spans


_DATA_ROW = re.compile(r"(?m)^\|([^|\n]{1,120})\|[^\n]*\|$")


def _requested_table_rows(
    query: str, content: str, start: int, end: int, budget: int,
) -> list[tuple[int, int]]:
    """Preserve a table header and one uniquely named row or group beyond the prefix."""
    groups = list(_GROUP_ROW.finditer(content, start, end))
    # A repeated row name under different group labels is not a row identity.
    # Only use a standalone row when the table has no group headings.
    candidates = groups or list(_DATA_ROW.finditer(content, start, end))
    matches = []
    for i, row in enumerate(candidates):
        label = row[1].removesuffix("<br>").strip(" *_")
        if len(label.split()) >= 2 and re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", query, re.I):
            matches.append(i)
    if len(matches) != 1:
        return []
    i = matches[0]
    left, right = candidates[i].span()
    if groups:
        right = groups[i + 1].start() - 1 if i + 1 < len(groups) else end
        if right <= groups[i].end():
            return []
    if right <= start + budget or right - left >= budget:
        return []
    head = content.rfind("|\n", start, min(left, start + budget - (right - left) + 1)) + 1
    if head <= start or content.count("\n|", start, head) < 3:
        return []
    return [(start, head), (left, right)]


def _table_targets(
    query: str, content: str, pages: list[dict[str, Any]], budget: int, slots: int,
) -> list[tuple[int, int]]:
    """Retain a long table's header and endnotes in separate, bounded source spans."""
    requested = _requested_notes(query) if slots >= 2 and len(query) <= 2000 else set()
    target = _named_table(query, content, pages, budget * 4 if slots >= 2 else budget)
    if not target:
        return []
    start, end = target
    if end - start <= budget:
        return _table_context(query, content, pages, target, budget, slots)
    if not requested:
        # A descriptive caption can list several row groups. Only references
        # outside that title tell us which rows the reader actually requested.
        row_query = query
        if not _TABLE_LABEL.search(query):
            for line in content[start:end].splitlines():
                if line.startswith("|"):
                    break
                if line.startswith(("#", "*", "_")) and (mentions := _caption_mentions(query, line, [])):
                    left, right = mentions[0]
                    row_query = query[:left] + " " + query[right:]
                    break
        grouped = _requested_table_rows(row_query, content, start, end, budget)
        if grouped:
            return grouped
    # Only reserve a second slot when the tail actually contains a requested note.
    # Otherwise keep the normal whole-row prefix. Never join text across the gap.
    lower = end - budget // 2
    last_pipe = content.rfind("|", lower, end)
    if last_pipe >= lower and any(
        m[2] in requested for m in _TABLE_NOTE.finditer(content, last_pipe + 1, end)
    ):
        tail = content.find("\n|", lower, last_pipe) + 1
        if tail > lower:
            head = content.rfind("|\n", start, start + budget - (end - tail) + 1) + 1
            if head > start and content.count("\n|", start, head) >= 3:
                return [(start, head), (tail, end)]
    prefix = _named_table(query, content, pages, budget)
    return [prefix] if prefix else []


def _named_table(query: str, content: str, pages: list[dict[str, Any]], budget: int) -> tuple[int, int] | None:
    """Resolve a unique number or an exact multiword title adjoining a same-page table."""
    if not pages or budget <= 0 or len(query) > 2000:
        return None
    labels = _TABLE_LABEL.findall(query)
    figures = _FIGURE_TABLE.findall(query)
    if len(labels) + len(figures) > 1:
        return None
    if labels:
        caption = re.compile(
            r"(?im)^[ \t#*_]{0,24}table[ \t]+" + re.escape(labels[0]) + r"\b(?![./–—-]\w)[^\n]{0,320}\n"
        )
    else:
        if not re.search(r"\b(?:table|for)\b|\b(?:in|from|using)\b[^?\n]{1,340}[:,]", query, re.I):
            return None
        caption = re.compile(r"(?m)^(?:[#*_][^|\n]{1,320}\n|\|[*_][^|\n]{1,160}\|)")
    targets: dict[int, tuple[int, tuple[int, int] | None]] = {}
    for match in caption.finditer(content):
        cursor = match.end()
        if match[0].startswith("|"):
            newline = content.find("\n", cursor, cursor + 1000)
            if newline < 0 or not _TABLE_RULE.match(content, newline + 1):
                continue
            cursor = match.start()
        if content.startswith("\n", cursor):
            cursor += 1
        hint = _TABLE_HINT.match(content, cursor)
        if hint:
            cursor = hint.end()
        if not content.startswith("|", cursor):
            continue
        # Two names ending at the same query position can be a title and its
        # suffix. Prefer the full title. Tied titles and separate requests remain
        # ambiguous, even when only one table would fit the character budget.
        mentions = [(0, 0)] if labels else _caption_mentions(query, match[0], figures)
        for left, right in mentions:
            previous = targets.get(right)
            if previous is None or left < previous[0]:
                targets[right] = (left, (match.start(), cursor))
            elif left == previous[0]:
                targets[right] = (left, None)
        if len(targets) > 1:
            return None
    if not targets:
        return None
    _, candidate = next(iter(targets.values()))
    if candidate is None:
        return None
    start, cursor = candidate
    page = next((p for p in pages if p["start_char"] <= start <= cursor < p["end_char"]), None)
    if not page:
        return None
    # Reports often put the units in parentheses directly above the caption.
    lead = content[max(page["start_char"], start - 200):start]
    units = re.search(r"(?m)^\([^\n()]{1,175}\)[ \t]*\n{1,2}\Z", lead)
    if units:
        start -= len(lead) - units.start()
    # The measure itself may be a section heading above the scale.
    lead = content[max(page["start_char"], start - 320):start]
    heading = re.search(r"(?m)^#{1,6}[ \t]+(?![*_]*[Tt]able \d)[^\n|]{1,290}\n{1,2}\Z", lead)
    if heading:
        start -= len(lead) - heading.start()
    stop = min(page["end_char"], start + budget)
    row_ends: list[int] = []
    columns = 0
    while cursor < stop:
        boundary = content.find("\n", cursor, stop + 1)
        if boundary < 0:
            if stop != page["end_char"]:
                break
            boundary = stop
        line = content[cursor:boundary].strip()
        if not row_ends:
            columns = line.count("|")
        if columns < 3 or not line.startswith("|") or not line.endswith("|") or line.count("|") != columns:
            break
        if _TABLE_RULE.fullmatch(line):
            if len(row_ends) != 1:
                # Another separator belongs to a new table, as does its header.
                if row_ends:
                    row_ends.pop()
                break
        elif len(row_ends) == 1:
            return None
        row_ends.append(boundary)
        cursor = boundary + 1
    if len(row_ends) < 3:
        return None
    return start, _table_note_end(content, start, row_ends[-1], stop, _requested_notes(query))


def _table_note_end(
    content: str, start: int, end: int, stop: int, requested: set[str] | None = None,
) -> int:
    """Commit intervening keys only with a complete referenced definition inside the window."""
    references = {n for ref in _NOTE_REF.finditer(content, start, end) for n in re.findall(r"\d+", ref[1])}
    # A converter can flatten compound markers into the adjacent measurement.
    # Only bridge sequential quoted definitions when the reader named a note
    # and this table has an independent superscript confirming a local key.
    pending = set(requested or ()) if references else set()
    expected = 1
    cursor = end
    legends = 0
    while (references or pending) and cursor < stop:
        note = _TABLE_NOTE.match(content, cursor, stop + 1)
        if note:
            if note.end() > stop:
                break
            if note.end() < len(content) and content[note.end()] != "\n":
                break
            number = note[2]
            if number not in references and not (
                pending and note[0].lstrip().startswith(">") and int(number) == expected <= 12
            ):
                break
            expected = int(number) + 1
            cursor = note.end()
            if number in references or number in pending:
                end = cursor
                references.discard(number)
                pending.discard(number)
            legends = 0
            continue
        key = _TABLE_KEY_LINE.match(content, cursor, stop)
        if not key or legends >= MAX_TABLE_LEGENDS or not is_table_legend(key[1]):
            break
        cursor = key.end()
        legends += 1
    return end


_TABLE_KEY_LINE = re.compile(r"\n{1,2}([^|\n]{1,100})(?=\n)")
_TABLE_NOTE = re.compile(
    r"\n{1,2}(?:>[ \t]*)?(<sup>)?(\d{1,3})(?(1)</sup>)[ \t]*[A-Z][^|\n]{1,1399}(?=\n|\Z)"
)


_NOTE_REF = re.compile(r"<sup>(\d{1,3}(?:,\s*\d{1,3}){0,7})</sup>", re.I)
_NOTE_START = re.compile(r"(?m)^(?:>[ \t]*)?(\d{1,3})[ \t]+(?=[A-Z])|(?<=[.!?]) +(\d{1,3})[ \t]+(?=[A-Z])")


def _referenced_note(
    query: str, docs: list[Document], content: str, pages: list[dict[str, Any]], budget: int,
) -> tuple[int, int] | None:
    """Use a spare result only for a uniquely linked definition adding a requested detail."""
    if len(docs) < 2 or budget <= 0 or len(query) > 2000:
        return None
    terms = _context_terms(query)
    retained = _context_terms(" ".join(doc.content for doc in docs[:-1]))
    last_terms = (terms & _context_terms(docs[-1].content)) - retained
    references: dict[int, set[str]] = {}
    for doc in docs[:-1]:
        if doc.page_number is None or len(doc.metadata["page_spans"]) != 1:
            continue
        for ref in _NOTE_REF.finditer(doc.content):
            references.setdefault(doc.page_number, set()).update(re.findall(r"\d+", ref[1]))
    if not references:
        return None

    # Reference pages are inserted in retrieval order. A different page may
    # have a locally relevant note too, but cannot disambiguate this page.
    by_number = {p["page_number"]: p for p in pages}
    for page_number, numbers in references.items():
        page = by_number.get(page_number)
        if not page:
            continue
        matches: list[tuple[int, int]] = []
        local = " ".join(d.content for d in docs[:-1] if d.page_number == page_number)
        needed = terms - _context_terms(local)
        if not needed:
            continue
        lo, hi = page["start_char"], page["end_char"]
        markers = list(_NOTE_START.finditer(content, lo, hi))
        counts = Counter(m[1] or m[2] for m in markers)
        for i, marker in enumerate(markers):
            number = marker[1] or marker[2]
            if number not in numbers or counts[number] != 1:
                continue
            start = marker.start(1 if marker[1] else 2)
            # Do not interpret an ordinary number after a sentence as an inline
            # note unless this paragraph already starts with a numbered note.
            if marker[2]:
                split = content.rfind("\n\n", lo, start)
                para = split + 2 if split >= 0 else lo
                if not _NOTE_START.match(content, para, start):
                    continue
            stop = markers[i + 1].start() if i + 1 < len(markers) else hi
            newline = content.find("\n", start, stop)
            end = newline if newline >= 0 else stop
            if end - start > min(1400, budget):
                continue
            detail = _context_terms(content[start:end])
            if needed & detail and last_terms <= detail:
                matches.append((start, end))
        if matches:
            return matches[0] if len(matches) == 1 else None
    return None


def _missing_paragraph(
    query: str, documents: list[Document], content: str, budget: int,
) -> tuple[int, int] | None:
    """Recover one omitted detail in a multi-part request without displacing the leading hit."""
    if len(documents) < 2 or budget <= 0 or len(query) > 2000 or not re.search(r"[.?;]\s+\w", query):
        return None
    terms = _context_terms(query)
    retained = _context_terms(" ".join(d.content for d in documents[:-1]))
    last = _context_terms(documents[-1].content)
    unique_last = (terms & last) - retained
    missing = terms - retained - last
    keys = {t for t in missing if len(t) >= 7 and t.isalpha()}
    if not keys or len(keys) > 24:
        return None
    # Scan once. Ambiguous terms cannot identify a specific passage.
    once: dict[str, int | None] = {}
    for match in re.finditer(r"\b[^\W\d_]{7,}\b", content):
        key = match[0].casefold()
        if key in keys:
            once[key] = None if key in once else match.start()
    best = None
    best_count = 1
    limit = min(1400, budget)
    for offset in once.values():
        if offset is None:
            continue
        left = content.rfind("\n\n", max(0, offset - limit - 2), offset)
        right = content.find("\n\n", offset, offset + limit + 2)
        start = left + 2 if left >= 0 else 0
        end = right if right >= 0 else len(content)
        if end - start > limit:
            continue
        paragraph = content[start:end]
        if "|" in paragraph or re.search(r"(?m)^\s*#", paragraph):
            continue
        hits = terms & _context_terms(paragraph)
        if len(hits) > best_count and unique_last <= hits:
            best_count = len(hits)
            best = start, end
    return best


def _redundant_rank(documents: list[Document]) -> int | None:
    """Offer only an excerpt wholly contained by another, preferring the lowest rank."""
    for i in reversed(range(len(documents))):
        doc = documents[i]
        if doc.start_char is None or doc.end_char is None:
            continue
        for j, other in enumerate(documents):
            if j == i or other.start_char is None or other.end_char is None:
                continue
            if other.start_char <= doc.start_char and doc.end_char <= other.end_char:
                return i
    return None


_SECTION_HEADING = re.compile(r"(?m)^#{1,6}[ \t]+[^\n|]{1,240}$")


def _missing_section(
    query: str, docs: list[Document], content: str, pages: list[dict[str, Any]], budget: int,
) -> tuple[int, int] | None:
    """Recover one complete short report section for an omitted side of a comparison."""
    if budget <= 0 or len(query) > 2000 or not re.search(r"\b(?:compare|contrast|versus|both)\b", query, re.I):
        return None
    terms = _context_terms(query)
    candidate = None
    for page in pages:
        lo, hi = page["start_char"], page["end_char"]
        headings = list(_SECTION_HEADING.finditer(content, lo, hi))
        for i, heading in enumerate(headings):
            if len(terms & _context_terms(heading[0])) < 2:
                continue
            start = heading.start()
            end = headings[i + 1].start() if i + 1 < len(headings) else hi
            if end - start > min(1600, budget):
                continue
            body = content[heading.end():end].strip()
            if not body.endswith((".", "!", "?")) or "|" in body or len(terms & _context_terms(body)) < 3:
                continue
            if any(d.start_char is not None and d.end_char is not None
                   and d.start_char < end and d.end_char > heading.end() for d in docs):
                continue
            if candidate is not None:
                return None
            candidate = start, start + len(content[start:end].rstrip())
    return candidate


def _prioritize_pdf_detail(documents: list[Document], query: str, content: str, pages: list[dict[str, Any]],
                           owner: dict[str, Any], budget: int, target: tuple[int, int] | None) -> None:
    """Use one slot for a named table, a referenced note or an absent query topic."""
    if not documents or owner["type"] != "pdf" or any(
        d.source != DataSource.MEDIA_DB or d.metadata.get("media_id") != owner["media_id"]
        or d.start_char is None or d.end_char is None or not d.metadata.get("page_spans") for d in documents
    ):
        return
    table = target is not None
    index = 0 if table else len(documents) - 1
    if not table and not _TABLE_LABEL.search(query):
        redundant = _redundant_rank(documents)
        if any("<sup>" in doc.content for doc in documents):
            if redundant is not None and redundant > 0:
                index = redundant
            ordered = documents[:index] + documents[index + 1:] + [documents[index]]
            target = _referenced_note(query, ordered, content, pages, budget)
        if not target and redundant is not None:
            index = redundant
            target = _missing_section(query, documents, content, pages, budget)
        if not target:
            index = len(documents) - 1
            target = _missing_paragraph(query, documents, content, budget)
    if not target:
        return
    start, end = target
    for rank, doc in enumerate(documents):
        if doc.start_char is not None and doc.end_char is not None and doc.start_char <= start and end <= doc.end_char:
            # Protect an existing tail hit from eviction when prepending the header.
            if table and rank:
                documents.insert(0, documents.pop(rank))
            return
    spans = page_spans_for_range(pages, start, end)
    if len(spans) != 1:
        return
    page = spans[0]["page_number"]
    kind = "table" if table else "text"
    metadata = dict(owner, chunk_type=kind, retrieval_method=f"pdf_{kind}_locator",
                    start_char=start, end_char=end, page_number=page, page_spans=spans)
    hit = Document(id=f"media:{owner['media_id']}:{kind}:{start}:{end}", content=content[start:end],
                   metadata=metadata, score=documents[index].score, start_char=start, end_char=end, page_number=page)
    if not table:
        documents[index] = hit
        return
    # Keep the result count and all other relative ranks. Replace a redundant row first.
    redundant = next((i for i, d in enumerate(documents)
                      if d.start_char is not None and d.end_char is not None
                      and start <= d.start_char < d.end_char <= end), -1)
    documents.pop(redundant)
    documents.insert(0, hit)


def _table_neighbors(content: str, start: int, end: int, lower: int, upper: int,
                     pages: list[dict[str, Any]], budget: int) -> tuple[int, int]:
    """Restore adjacent whole pipe rows around a verified table hit, within one page."""
    page = next((p for p in pages if p["start_char"] <= start < end <= p["end_char"]), None)
    if not page or budget <= 0:
        return start, end
    lower = max(lower, page["start_char"], start - min(800, budget))
    upper = min(upper, page["end_char"], end + min(800, budget))
    seed = content[start:end].strip().splitlines()
    if not seed or not seed[0].strip().startswith("|"):
        return start, end
    columns = seed[0].count("|")

    def row(line: str) -> bool:
        return columns >= 3 and line.startswith("|") and line.endswith("|") and line.count("|") == columns

    def separator(line: str) -> bool:
        return row(line) and all(re.fullmatch(r"\s*:?-{3,}:?\s*", cell) for cell in line[1:-1].split("|"))

    if not all(row(line.strip()) for line in seed):
        return start, end
    left, right = start, end
    # A second header followed by a separator starts a new table, even without a blank line.
    if not any(separator(line.strip()) for line in seed):
        for _ in range(5):
            if left <= lower or content[left - 1] != "\n":
                break
            pos = content.rfind("\n", lower, left - 1)
            pos = pos + 1 if pos >= 0 else lower
            line = content[pos:left - 1].strip()
            if (pos and content[pos - 1] != "\n") or not row(line):
                break
            left = pos
            if separator(line) and left > lower:
                # Include the column names when they fit, and stop at the header.
                pos = content.rfind("\n", lower, left - 1)
                pos = pos + 1 if pos >= 0 else lower
                if (not pos or content[pos - 1] == "\n") and row(content[pos:left - 1].strip()):
                    left = pos
                break
    upper = min(upper, end + budget - (start - left))
    for _ in range(5):
        if right >= upper or content[right] != "\n":
            break
        pos = content.find("\n", right + 1, upper + 1)
        if pos < 0:
            if upper != len(content):
                break
            pos = upper
        line = content[right + 1:pos].strip()
        following = content[pos + 1:min(upper, pos + 801)].split("\n", 1)[0].strip()
        if not row(line) or separator(following) or (separator(line) and right != end):
            break
        right = pos
    return left, _table_note_end(content, left, right, upper)


def _context_terms(query: str) -> set[str]:
    """Identify substantive terms for expanding a clipped PDF vector hit."""
    return set(re.findall(r"\b\w{4,}\b", query.casefold())).difference({
        "that", "this", "these", "those", "what", "when", "where", "which", "from",
        "with", "does", "have", "their", "they", "were", "would", "under", "into",
    })


def _paragraph_neighbors(
    content: str, start: int, end: int, lower: int, upper: int,
    pages: list[dict[str, Any]], terms: set[str], budget: int,
) -> tuple[int, int]:
    """Recover a relevant lead and one complete neighboring paragraph inside verified bounds."""
    if len(terms) < 2 or not budget:
        return start, end

    def relevant(text: str) -> bool:
        words = set(re.findall(r"\b\w{4,}\b", text.casefold()))
        return len(terms & words) >= 2 and not re.search(r"(?m)^\s*#", text)

    first = next((row["start_char"] for row in pages if row["start_char"] <= start < row["end_char"]), start)
    last = next((row["end_char"] for row in pages if row["start_char"] < end <= row["end_char"]), end)
    floor = max(lower, first)
    cut = content.rfind("\n\n", max(floor, start - min(640, budget)), start)
    lead = cut + 2 if cut >= 0 else floor
    if 0 < start - lead <= min(640, budget) and relevant(content[lead:start]):
        budget -= start - lead
        start = lead
    ceiling = min(last, upper, end + min(800, budget))
    if content.startswith("\n\n", end):
        stop = content.find("\n\n", end + 2, ceiling + 2)
        if stop < 0 and ceiling == last:
            stop = last
        if end + 2 < stop <= ceiling and relevant(content[end + 2:stop]):
            end = stop
    return start, end


def _requested_summary_paragraph(text: str, query: str) -> bool:
    """Match a complete prose paragraph by an explicitly requested multiword label."""
    title = re.match(r"\*\*([^*|\n]{1,120})\*\*\s", text)
    if not title or len(title[1].split()) < 2 or "|" in text or _SECTION_HEADING.search(text):
        return False
    return text.endswith((".", "!", "?")) and bool(
        re.search(r"(?<!\w)" + re.escape(title[1]) + r"(?!\w)", query, re.I)
    )


def _summary_label_start(
    content: str, start: int, end: int, floor: int, pages: list[dict[str, Any]], query: str, budget: int,
) -> int:
    """Restore a clipped bold label and a directly preceding named paragraph, if requested."""
    if budget <= 0:
        return start
    page = next((p for p in pages if p["start_char"] <= start < p["end_char"]), None)
    if not page:
        return start
    lower = max(floor, page["start_char"])
    window = max(lower, start - min(budget, 1000))
    boundary = content.rfind("\n\n", window, start)
    label_start = boundary + 2 if boundary >= 0 else lower
    if start - label_start > min(120, budget):
        return start
    label = re.match(r"\*\*([^*\n|]{1,120})\*\*(?=\s)", content[label_start:min(page["end_char"], end)])
    if not label or start >= label_start + label.end():
        return start
    if boundary < 0:
        return label_start
    prior = content.rfind("\n\n", window, boundary)
    if prior < 0 and window != lower:
        return label_start
    begin = prior + 2 if prior >= 0 else lower
    if _requested_summary_paragraph(content[begin:boundary], query):
        return begin
    return label_start


def _summary_neighbors(
    content: str, start: int, end: int, lower: int, upper: int, pages: list[dict[str, Any]],
    kind: str, query: str, terms: set[str], budget: int,
) -> tuple[int, int]:
    """Keep a named short list or the first relevant sentence after a narrative hit."""
    if budget <= 0:
        return start, end
    page = next((p for p in pages if p["start_char"] <= start < end <= p["end_char"]), None)
    if not page:
        return start, end
    if kind == "list":
        if lower < page["start_char"] or upper > page["end_char"] or upper - lower > 1600:
            return start, end
        if start - lower + upper - end > budget:
            return start, end
        heading = _SECTION_HEADING.match(content, lower, start)
        if not heading or _SECTION_HEADING.search(content, heading.end(), upper):
            return start, end
        title = heading[0].strip("#* \t")
        if len(title.split()) < 2 or not re.search(r"(?<!\w)" + re.escape(title) + r"(?!\w)", query, re.I):
            return start, end
        section = content[lower:upper].rstrip()
        if "|" in section or not section.endswith((".", "!", "?")):
            return start, end
        return lower, max(end, lower + len(section))

    # A long paragraph can begin with the requested measurement. Require a real
    # sentence boundary in the source, never one created by the character cap.
    extended = end
    if content.startswith("\n\n", end):
        ceiling = min(page["end_char"], upper, end + budget, end + 640)
        sentence = re.match(r"""[A-Z][^|\n]{1,637}?[.!?]["'”’)]*(?= [A-Z]|\n\n|\Z)""", content[end + 2:ceiling + 2])
        if (sentence and end + 2 + sentence.end() <= ceiling
                and len(_context_terms(sentence[0]) & terms) >= 2):
            extended = end + 2 + sentence.end()

    # A sentence-level hit can stop inside the paragraph before a named total.
    # Only extend to a complete, adjacent paragraph on this page and in this section.
    limit = min(page["end_char"], upper, end + budget, end + 1000)
    boundary = content.find("\n\n", extended, limit)
    if boundary >= 0 and "|" not in content[extended:boundary] and not _SECTION_HEADING.search(content, extended, boundary):
        stop = content.find("\n\n", boundary + 2, limit + 2)
        if stop < 0 and limit == len(content):
            stop = limit
        if stop > boundary + 2 and _requested_summary_paragraph(content[boundary + 2:stop], query):
            return start, stop
    return start, extended


def _comparison_terms(query: str) -> set[str]:
    if not re.search(r"\b(?:compare|contrast|agree|disagree|differ|versus|both)\b", query, re.I):
        return set()
    words = set(re.findall(r"\b[a-z]{4,}\b", query.casefold()))
    return words.difference({"compare", "contrast", "agree", "disagree", "differ", "versus", "both",
                             "that", "which", "their", "what", "does", "with", "they", "this", "from"})


def _comparison_start(
    content: str, start: int, end: int, section_start: int, pages: list[dict[str, Any]],
    terms: set[str], budget: int,
) -> int:
    """Include the other measures of a short matching section when only its tail ranked."""
    if start - section_start > budget or end - section_start > 1600:
        return start
    if not any(page["start_char"] <= section_start < end <= page["end_char"] for page in pages):
        return start
    heading = _SECTION_HEADING.match(content, section_start, start)
    if not heading or len(_context_terms(heading[0]) & terms) < 2:
        return start
    lead = content[heading.end():start]
    if "|" in lead or _SECTION_HEADING.search(lead) or len(_context_terms(lead) & terms) < 2:
        return start
    return section_start


def _comparison_end(content: str, end: int, limit: int, page_map: list[dict[str, Any]], terms: set[str]) -> int:
    """Include a nearby comparison detail only when its complete paragraph matches the question."""
    page_end = next((row["end_char"] for row in page_map if row["start_char"] < end < row["end_char"]), end)
    upper = min(page_end, limit, end + 1200)
    cursor = result = end
    for _ in range(2):
        if not content.startswith("\n\n", cursor):
            break
        start = cursor + 2
        boundary = content.find("\n\n", start, upper + 2)
        if boundary < 0:
            break
        paragraph = content[start:boundary]
        if not paragraph.strip() or re.search(r"(?m)^\s*(?:#|[-*]\s|\d+\.\s)", paragraph):
            break
        if len(terms.intersection(re.findall(r"\b[a-z]{4,}\b", paragraph.casefold()))) >= 2:
            result = boundary
        cursor = boundary
    return result


def _named_comparison_end(
    content: str, start: int, end: int, limit: int, pages: list[dict[str, Any]], query: str, budget: int,
) -> int:
    """Follow a named heading through a clipped biography or profile to a requested detail."""
    if budget <= 0 or len(query) > 2000:
        return end
    page = next((p for p in pages if p["start_char"] < end < p["end_char"]), None)
    if not page:
        return end
    # A vector hit can span pages. Only the last heading on the ending page owns this tail.
    headings = list(_SECTION_HEADING.finditer(content, max(start, page["start_char"]), end))
    if not headings:
        return end
    heading = headings[-1]
    # Require a name or phrase, not a loose overlap with common words in the text.
    words = re.findall(r"\b\w+\b", heading[0].casefold())
    request = " ".join(re.findall(r"\b\w+\b", query.casefold()))
    request = f" {request} "
    common = {"the", "and", "two", "for", "from", "with", "how", "what", "their", "both", "each"}
    subject = next(
        ({a, b} for a, b in zip(words, words[1:])
         if min(len(a), len(b)) >= 3 and a not in common and b not in common and f" {a} {b} " in request),
        None,
    )
    if not subject:
        return end
    topics = _comparison_terms(query).difference(words, {"each", "their", "give", "cite", "source", "explain"})
    if not topics:
        return end
    ceiling = min(limit, page["end_char"])
    stop = min(ceiling, end + budget, end + 1600)
    # Do not classify a cut fragment as a new paragraph. Allow intervening credits or captions.
    cursor = content.find("\n\n", end, stop)
    if cursor < 0 or re.search(r"(?m)^\s*#|\|", content[end:cursor]):
        return end
    for _ in range(4):
        left = cursor + 2
        right = content.find("\n\n", left, stop + 2)
        if right < 0:
            if stop != ceiling:
                break
            right = ceiling
        paragraph = content[left:right].strip()
        if "|" in paragraph or re.search(r"(?m)^\s*(?:#|[-*•]\s|\d+[.)]\s)", paragraph):
            break
        tokens = set(re.findall(r"\b\w+\b", paragraph.casefold()))
        if subject & tokens and topics & tokens and paragraph.endswith((".", "!", "?")):
            return right
        if right == ceiling or len(paragraph) > 160:
            break
        cursor = right
    return end


async def expand_media_context(
    documents: list[Document],
    *,
    media_db: Any = None,
    media_db_path: str | None = None,
    enable_parent_expansion: bool,
    parent_context_size: int,
    include_sibling_chunks: bool,
    sibling_window: int,
    verify_locations: bool = False,
    finish_pdf_sentences: bool = False,
    complete_edges: bool = False,
    query: str = "",
) -> tuple[list[Document], dict[str, int]]:
    """Expand verified media excerpts with a per-side character cap.

    Neighbor chunks extend the original seed. Hidden parents are removed and
    outdated excerpts remain unexpanded. Cancellation stops the worker before
    its next database read. Single-source search can complete sentences and
    table rows. An explicit table number or title can reserve one result for
    a caption and its rows. A referenced note or missing topic may replace
    a redundant hit if doing so retains the other matched terms.
    ``complete_edges`` only finishes text that search cut, in every PDF.
    """
    stats = {
        "context_expanded_count": 0,
        "siblings_added_count": 0,
        "context_skipped_count": 0,
        "context_hidden_count": 0,
        "context_unmapped_count": 0,
    }
    if not documents or not (enable_parent_expansion or include_sibling_chunks or verify_locations):
        return documents, stats
    if not any(doc.source == DataSource.MEDIA_DB for doc in documents):
        return documents, stats
    if media_db is None and not media_db_path:
        stats["context_skipped_count"] = sum(doc.source == DataSource.MEDIA_DB for doc in documents)
        return documents, stats
    budget = min(2000, max(0, _integer(parent_context_size) or 0))
    window = min(50, max(0, _integer(sibling_window) or 0))
    cancelled = threading.Event()

    def run() -> tuple[list[Document], dict[str, int]]:
        output = []
        parents: dict[int, tuple[str | None, list[dict[str, Any]], dict[str, Any]] | None] = {}
        incorporated = set()
        terms = _comparison_terms(query) if finish_pdf_sentences else set()
        neighbors_terms = _context_terms(query) if finish_pdf_sentences else set()
        summary = finish_pdf_sentences and len(query) <= 2000 and re.search(
            r"\b(?:summari[sz]e|summary|overview|summari[sz]ing)\b", query, re.I,
        )
        neighbor_budget = 3200
        table_targets: list[tuple[int, int]] = []
        remaining = 3200
        session = (
            nullcontext(media_db)
            if media_db is not None
            else managed_media_database(
                "rag_context_expansion", db_path=media_db_path, initialize=False, existing_only=True
            )
        )
        with session as db:
            for doc in documents:
                if cancelled.is_set():
                    break
                if doc.source != DataSource.MEDIA_DB:
                    output.append(doc)
                    continue
                metadata = doc.metadata or {}
                media_id = _integer(metadata.get("media_id") or metadata.get("source_id"))
                if media_id is None or media_id < 1:
                    output.append(doc)
                    stats["context_skipped_count"] += 1
                    continue
                if media_id not in parents:
                    parent = get_media_by_id(db, media_id, respect_scope=True)
                    if cancelled.is_set():
                        break
                    if (
                        not parent
                        or _integer(parent.get("id")) != media_id
                        or parent.get("deleted")
                        or parent.get("is_trash")
                        or parent.get("system_operation_id")
                    ):
                        parents[media_id] = None
                    else:
                        version = get_document_version(db, media_id, include_content=True)
                        if cancelled.is_set():
                            break
                        canonical = version or parent
                        content = canonical.get("content")
                        safe_metadata = canonical.get("safe_metadata") or {}
                        if isinstance(safe_metadata, str):
                            try:
                                safe_metadata = json.loads(safe_metadata)
                            except (ValueError, TypeError):
                                safe_metadata = {}
                        parents[media_id] = (
                            content,
                            page_map_for_content(safe_metadata, content) if isinstance(content, str) else [],
                            {
                                "media_id": str(media_id), "source_id": str(media_id),
                                "source": "media_db", "source_type": "media_db", "evidence_origin": "local_library",
                                "type": parent.get("type"), "media_type": parent.get("type"),
                                "title": parent.get("title"), "url": parent.get("url"),
                            },
                        )
                    # Reserve the requested table before unrelated neighbor rows spend the allowance.
                    # A partial group can otherwise leave a year and value without their owning label.
                    owned = parents[media_id]
                    if (owned and owned[0] and owned[2]["type"] == "pdf" and query and verify_locations
                            and finish_pdf_sentences and not enable_parent_expansion and not include_sibling_chunks
                            and all(d.source == DataSource.MEDIA_DB and d.metadata.get("media_id") == str(media_id)
                                    for d in documents)):
                        table_targets = _table_targets(query, owned[0], owned[1], neighbor_budget, len(documents))
                        neighbor_budget -= sum(end - start for start, end in table_targets)
                cached_parent = parents[media_id]
                if cached_parent is None:
                    stats["context_hidden_count"] += 1
                    continue
                content, page_map, owner_metadata = cached_parent
                start = _integer(doc.start_char if doc.start_char is not None else metadata.get("start_char"))
                end = _integer(doc.end_char if doc.end_char is not None else metadata.get("end_char"))
                cleaned = _without_pages(metadata)
                if (
                    not isinstance(content, str)
                    or start is None
                    or end is None
                    or not 0 <= start < end <= len(content)
                    or content[start:end] != doc.content
                ):
                    output.append(replace(doc, metadata=cleaned, page_number=None))
                    stats["context_skipped_count"] += 1
                    continue
                cleaned.update(owner_metadata)
                lower, upper = max(0, start - budget), min(len(content), end + budget)
                section_start, section_end = (
                    _integer(metadata.get("section_start")),
                    _integer(metadata.get("section_end")),
                )
                if (
                    section_start is not None
                    and section_end is not None
                    and 0 <= section_start <= start < end <= section_end <= len(content)
                ):
                    lower, upper = max(lower, section_start), min(upper, section_end)
                expanded_start, expanded_end = (lower, upper) if enable_parent_expansion else (start, end)
                chunk_index = _integer(doc.chunk_index if doc.chunk_index is not None else metadata.get("chunk_index"))
                if include_sibling_chunks and window and chunk_index is not None:
                    if cancelled.is_set():
                        break
                    neighbors = get_unvectorized_chunks_in_range(
                        db, media_id, max(0, chunk_index - window), chunk_index + window
                    )
                    for neighbor in neighbors:
                        neighbor_start, neighbor_end = (
                            _integer(neighbor.get("start_char")),
                            _integer(neighbor.get("end_char")),
                        )
                        if (
                            neighbor_start is None
                            or neighbor_end is None
                            or not 0 <= neighbor_start < neighbor_end <= len(content)
                            or content[neighbor_start:neighbor_end] != neighbor.get("chunk_text")
                            or neighbor_start >= upper
                            or neighbor_end <= lower
                        ):
                            continue
                        expanded_start = min(expanded_start, max(lower, neighbor_start))
                        expanded_end = max(expanded_end, min(upper, neighbor_end))
                        if neighbor_start < start or neighbor_end > end:
                            incorporated.add((media_id, neighbor_start, neighbor_end))
                if cancelled.is_set():
                    break
                if (finish_pdf_sentences and verify_locations and not enable_parent_expansion
                        and not include_sibling_chunks and owner_metadata["type"] == "pdf"
                        and metadata.get("chunk_type") == "table"):
                    expanded_start, expanded_end = _table_neighbors(
                        content, start, end, section_start if section_start is not None else 0,
                        section_end if section_end is not None else len(content), page_map, neighbor_budget,
                    )
                    neighbor_budget -= start - expanded_start + expanded_end - end
                elif (finish_pdf_sentences and verify_locations and not enable_parent_expansion
                        and not include_sibling_chunks and owner_metadata["type"] == "pdf"
                        and metadata.get("retrieval_method") == "vector"):
                    limit = section_end if section_end is not None and section_end >= end else len(content)
                    floor = section_start if section_start is not None and 0 <= section_start <= start else 0
                    expanded_start = _list_item_start(content, start, end, floor, page_map)
                    expanded_end = _sentence_end(content, end, limit, page_map)
                    if summary and metadata.get("chunk_type") == "text":
                        restored = _summary_label_start(
                            content, expanded_start, expanded_end, floor, page_map, query, neighbor_budget,
                        )
                        neighbor_budget -= expanded_start - restored
                        expanded_start = restored
                    earlier, later = _paragraph_neighbors(
                        content, expanded_start, expanded_end, floor, limit, page_map, neighbors_terms, neighbor_budget,
                    )
                    neighbor_budget -= (expanded_start - earlier) + (later - expanded_end)
                    expanded_start, expanded_end = earlier, later
                elif (terms and remaining and verify_locations and not enable_parent_expansion
                      and not include_sibling_chunks and owner_metadata["type"] == "pdf"
                      and metadata.get("chunk_type") == "text" and metadata.get("retrieval_method") != "vector"
                      and section_start is not None and section_end is not None
                      and 0 <= section_start <= start < end <= section_end <= len(content)):
                    if end < section_end:
                        expanded_end = _comparison_end(content, end, min(section_end, end + remaining), page_map, terms)
                        remaining -= expanded_end - end
                    if section_start < start and expanded_end == section_end:
                        expanded_start = _comparison_start(
                            content, start, expanded_end, section_start, page_map, terms, neighbor_budget,
                        )
                        neighbor_budget -= start - expanded_start
                if (terms and remaining > 0 and verify_locations and not enable_parent_expansion
                        and not include_sibling_chunks and owner_metadata["type"] == "pdf"
                        and metadata.get("chunk_type") == "text"
                        and (section_end is None or expanded_end <= section_end <= len(content))):
                    detail_end = _named_comparison_end(
                        content, expanded_start, expanded_end, section_end or len(content), page_map, query, remaining,
                    )
                    remaining -= detail_end - expanded_end
                    expanded_end = detail_end
                if (summary and verify_locations and not enable_parent_expansion and not include_sibling_chunks
                        and owner_metadata["type"] == "pdf" and metadata.get("chunk_type") in ("text", "list")
                        and section_start is not None and section_end is not None
                        and 0 <= section_start <= expanded_start < expanded_end <= section_end <= len(content)):
                    earlier, later = _summary_neighbors(
                        content, expanded_start, expanded_end, section_start, section_end, page_map,
                        metadata["chunk_type"], query, neighbors_terms, neighbor_budget,
                    )
                    neighbor_budget -= expanded_start - earlier + later - expanded_end
                    expanded_start, expanded_end = earlier, later
                spans = page_spans_for_range(page_map, expanded_start, expanded_end)
                cleaned.update(start_char=expanded_start, end_char=expanded_end)
                if spans:
                    cleaned.update(page_spans=spans, page_number=spans[0]["page_number"])
                else:
                    stats["context_unmapped_count"] += 1
                if (expanded_start, expanded_end) != (start, end):
                    cleaned.update(matched_start_char=start, matched_end_char=end)
                    stats["context_expanded_count"] += 1
                output.append(
                    replace(
                        doc,
                        content=content[expanded_start:expanded_end],
                        metadata=cleaned,
                        start_char=expanded_start,
                        end_char=expanded_end,
                        page_number=spans[0]["page_number"] if spans else None,
                    )
                )
        if (finish_pdf_sentences and verify_locations and not enable_parent_expansion
                and not include_sibling_chunks and len(parents) == 1 and not cancelled.is_set()):
            owned = next(iter(parents.values()))
            if owned and owned[0] and query:
                if table_targets:
                    for target in reversed(table_targets[:len(output)]):
                        _prioritize_pdf_detail(output, query, owned[0], owned[1], owned[2], neighbor_budget, target)
                else:
                    _prioritize_pdf_detail(output, query, owned[0], owned[1], owned[2], neighbor_budget, None)
        if ((complete_edges or (finish_pdf_sentences and len(parents) == 1)) and verify_locations
                and not enable_parent_expansion and not include_sibling_chunks and not cancelled.is_set()):
            for owned in parents.values():
                if owned and isinstance(owned[0], str) and owned[1] and owned[2]["type"] == "pdf":
                    output = _complete_edges(output, owned[0], owned[1], owned[2]["media_id"])
        stats["siblings_added_count"] = len(incorporated)
        return output, stats

    try:
        return await asyncio.to_thread(run)
    except asyncio.CancelledError:
        cancelled.set()
        raise
