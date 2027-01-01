"""Deterministic Markdown rendering and normalization helpers for Notes Studio documents."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from tldw_Server_API.app.core.Sync.v2.notes_moodboard_studio_contract import (
    StudioSectionsV1,
)

NOTE_STUDIO_RENDER_VERSION = 1
_CUE_SECTION_TITLES = {"cue", "cues", "key questions", "questions"}
_SUMMARY_SECTION_TITLES = {"summary", "summaries"}
_FENCE = re.compile(r"^ {0,3}(?P<bullet>[-*+] {1,4})?(?P<run>`{3,}|~{3,})(?P<info>.*)$")
_DEFAULT_SECTION_TITLES = {
    "cue": "Key Questions",
    "notes": "Notes",
    "summary": "Summary",
}


def stable_content_hash(content: str) -> str:
    """Return a stable sha256 hash with a Notes Studio prefix."""
    normalized = str(content or "").replace("\r\n", "\n").replace("\r", "\n")
    return f"sha256:{hashlib.sha256(normalized.encode('utf-8')).hexdigest()}"


def render_studio_markdown(payload: Mapping[str, Any]) -> str:
    """Render canonical Studio payload data into deterministic Markdown."""
    meta = payload.get("meta") if isinstance(payload, Mapping) else {}
    sections = payload.get("sections") if isinstance(payload, Mapping) else []

    title = str((meta or {}).get("title") or "Untitled Study Notes").strip() or "Untitled Study Notes"
    markdown_parts: list[str] = [f"# {title}"]

    for section in _iter_sections(sections):
        markdown_parts.append(f"## {_render_section_title(section)}\n\n{_render_section_body(section)}")

    return "\n\n".join(markdown_parts)


def _render_section_title(section: Mapping[str, Any]) -> str:
    """Return the heading shown in the editable Markdown."""
    return str(section.get("title") or "").strip() or "Section"


def _render_section_body(section: Mapping[str, Any]) -> str:
    """Render the editable body without the heading that identifies the section."""
    if str(section.get("kind") or "").strip().lower() != "cue":
        content = str(section.get("content") or "")
        return content if content.strip() else "Content pending."
    items = [str(item) for item in section.get("items") or [] if str(item).strip()]
    if not items:
        return "- Review the source excerpt."
    bullets = [f"- {item}" for item in items]
    # A leading standalone code block has no preceding item to disambiguate.
    if next(_markdown_lines((items[0].partition("\n")[0],)))[1]:
        bullets[0] = items[0]
    return "\n".join(bullets)


def canonical_studio_sections(sections: Any) -> list[dict[str, Any]]:
    """Validate and dump exact Task 1 Studio sections without semantic repair."""
    parsed = StudioSectionsV1.model_validate({"sections": sections})
    return parsed.model_dump(mode="json")["sections"]


def build_derived_studio_payload(
    payload: Mapping[str, Any],
    *,
    template_type: str,
    handwriting_mode: str,
    render_version: int = NOTE_STUDIO_RENDER_VERSION,
    fallback_title: str = "Untitled Study Notes",
    source_note_id: str,
) -> dict[str, Any]:
    """Build a derive payload around exact contract-validated section state."""
    incoming_meta = payload.get("meta")
    raw_title = incoming_meta.get("title") if isinstance(incoming_meta, Mapping) else None
    title = raw_title.strip() if isinstance(raw_title, str) else ""
    if not title:
        title = str(fallback_title).strip() or "Untitled Study Notes"
    return {
        "meta": {
            "title": title,
            "source_note_id": source_note_id,
        },
        "layout": {
            "template_type": str(template_type).strip() or "lined",
            "handwriting_mode": str(handwriting_mode).strip() or "accented",
            "render_version": int(render_version),
        },
        "sections": canonical_studio_sections(payload.get("sections")),
    }


def normalize_studio_payload(
    payload: Mapping[str, Any] | None,
    *,
    template_type: str,
    handwriting_mode: str,
    render_version: int = NOTE_STUDIO_RENDER_VERSION,
    fallback_title: str = "Untitled Study Notes",
    source_note_id: str | None = None,
    existing_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize a generated payload to the Stage 2 canonical Notes Studio shape."""
    incoming_payload = payload if isinstance(payload, Mapping) else {}
    existing = existing_payload if isinstance(existing_payload, Mapping) else {}
    incoming_meta = incoming_payload.get("meta") if isinstance(incoming_payload.get("meta"), Mapping) else {}
    existing_meta = existing.get("meta") if isinstance(existing.get("meta"), Mapping) else {}

    normalized_title = (
        str(incoming_meta.get("title") or existing_meta.get("title") or fallback_title).strip() or fallback_title
    )
    normalized_source_note_id = source_note_id
    if normalized_source_note_id is None:
        normalized_source_note_id = str(
            incoming_meta.get("source_note_id") or existing_meta.get("source_note_id") or ""
        ).strip() or None

    meta: dict[str, Any] = {}
    if isinstance(existing_meta, Mapping):
        meta.update(dict(existing_meta))
    if isinstance(incoming_meta, Mapping):
        meta.update(dict(incoming_meta))
    meta["title"] = normalized_title
    meta["source_note_id"] = normalized_source_note_id

    normalized_sections = _try_canonical_studio_sections(
        incoming_payload.get("sections")
    )
    if normalized_sections is None:
        normalized_sections = _normalize_sections(
            incoming_payload.get("sections"),
            existing_sections=existing.get("sections"),
        )
        if not normalized_sections:
            normalized_sections = _try_canonical_studio_sections(
                existing.get("sections")
            )
            if normalized_sections is None:
                normalized_sections = _normalize_sections(
                    existing.get("sections"), existing_sections=None
                )

    return {
        "meta": meta,
        "layout": {
            "template_type": str(template_type).strip() or "lined",
            "handwriting_mode": str(handwriting_mode).strip() or "accented",
            "render_version": int(render_version),
        },
        "sections": normalized_sections,
    }


def studio_payload_from_markdown(
    markdown: str,
    *,
    template_type: str,
    handwriting_mode: str,
    render_version: int = NOTE_STUDIO_RENDER_VERSION,
    fallback_title: str = "Untitled Study Notes",
    source_note_id: str | None = None,
    existing_payload: Mapping[str, Any] | None = None,
    preserve_existing_sections_when_empty: bool = True,
) -> dict[str, Any]:
    """Rebuild a canonical Studio payload from structured Studio Markdown."""
    title, section_blocks = _parse_studio_markdown(markdown)
    normalized_existing_payload = existing_payload
    if not preserve_existing_sections_when_empty and not section_blocks:
        normalized_existing_payload = None
    payload = {
        "meta": {"title": title or fallback_title},
        "sections": _build_sections_from_blocks(
            section_blocks,
            existing_sections=(
                (normalized_existing_payload or {}).get("sections")
                if isinstance(normalized_existing_payload, Mapping)
                else None
            ),
        ),
    }
    return normalize_studio_payload(
        payload,
        template_type=template_type,
        handwriting_mode=handwriting_mode,
        render_version=render_version,
        fallback_title=title or fallback_title,
        source_note_id=source_note_id,
        existing_payload=normalized_existing_payload,
    )


def _iter_sections(sections: Any) -> Iterable[dict[str, Any]]:
    if not isinstance(sections, list):
        return []
    normalized_sections: list[dict[str, Any]] = []
    for section in sections:
        if isinstance(section, Mapping):
            normalized_sections.append(dict(section))
    return normalized_sections


def _try_canonical_studio_sections(
    sections: Any,
) -> list[dict[str, Any]] | None:
    """Return canonical Studio sections, or ``None`` for invalid input."""
    try:
        return canonical_studio_sections(sections)
    except (TypeError, ValueError):
        return None


def _normalize_sections(sections: Any, *, existing_sections: Any = None) -> list[dict[str, Any]]:
    section_blocks: list[tuple[str, list[str]]] = []
    for section in _iter_sections(sections):
        kind = _normalize_section_kind(
            section.get("kind"),
            str(section.get("title") or ""),
            len(section_blocks),
        )
        title = str(section.get("title") or "").strip() or _DEFAULT_SECTION_TITLES.get(kind, "Section")
        if kind == "cue":
            items = [str(item).strip() for item in section.get("items") or [] if str(item).strip()]
            section_blocks.append((title, [f"- {item}" for item in items]))
            continue
        content = str(section.get("content") or "").strip()
        section_blocks.append((title, content.split("\n") if content else []))

    return _build_sections_from_blocks(section_blocks, existing_sections=existing_sections)


def _parse_studio_markdown(markdown: str) -> tuple[str | None, list[tuple[str, list[str]]]]:
    normalized = str(markdown or "").replace("\r\n", "\n").replace("\r", "\n")
    title: str | None = None
    preamble_lines: list[str] = []
    section_blocks: list[tuple[str, list[str]]] = []
    current_title: str | None = None
    current_lines: list[str] = []

    for line, is_code in _markdown_lines(normalized.split("\n")):
        stripped = line.lstrip(" ")
        if not is_code and current_title is None and title is None and stripped.startswith("# "):
            title = stripped[2:].strip() or None
            continue
        if not is_code and stripped.startswith("## "):
            if current_title is not None:
                # The renderer separates neighboring sections with one blank line.
                if current_lines[-1:] == [""]:
                    current_lines.pop()
                section_blocks.append((current_title, current_lines))
            current_title = stripped[3:].strip() or "Section"
            current_lines = []
            continue
        if current_title is None:
            preamble_lines.append(line)
        else:
            current_lines.append(line)

    if current_title is not None:
        section_blocks.append((current_title, current_lines))
    for _, lines in section_blocks:
        if lines[:1] == [""]:
            del lines[0]  # One blank line separates the heading from the body.

    preamble = _trim_blank_lines(preamble_lines)
    if preamble:
        preamble_title = _DEFAULT_SECTION_TITLES["notes"]
        if section_blocks:
            authored_titles = {heading.casefold() for heading, _ in section_blocks}
            preamble_title = "Introduction"
            suffix = 2
            while preamble_title.casefold() in authored_titles:
                preamble_title = f"Introduction {suffix}"
                suffix += 1
        section_blocks.insert(0, (preamble_title, preamble))

    return title, section_blocks


def _markdown_lines(lines: Iterable[str]) -> Iterator[tuple[str, bool]]:
    """Yield original lines and whether Markdown treats them as literal code."""
    fence = ""
    item_indent = ""
    for line in lines:
        # Accept closers relative to the list item and Studio's existing flat cue rendering.
        marker = _FENCE.match(line.removeprefix(item_indent))
        if fence:
            if marker and not marker["bullet"] and marker["run"].startswith(fence) and not marker["info"].strip():
                fence = ""
                item_indent = ""
            yield line, True
        elif marker and (marker["run"][0] == "~" or "`" not in marker["info"]):
            fence = marker["run"]
            item_indent = " " * marker.start("run") if marker["bullet"] else ""
            yield line, not marker["bullet"]
        else:
            yield line, line.expandtabs(4).startswith("    ")


def _trim_blank_lines(lines: list[str]) -> list[str]:
    start = 0
    end = len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return lines[start:end]


def _build_sections_from_blocks(
    section_blocks: list[tuple[str, list[str]]],
    *,
    existing_sections: Any,
) -> list[dict[str, Any]]:
    identities = _section_identities_for_headings(section_blocks, existing_sections)
    existing = {str(section.get("id") or ""): section for section in _iter_sections(existing_sections)}
    normalized_sections: list[dict[str, Any]] = []

    for (kind, section_id), (title, lines) in zip(identities, section_blocks, strict=True):
        title_text = title.strip() or _DEFAULT_SECTION_TITLES.get(kind, "Section")
        previous = existing.get(section_id, {})
        previous_title = previous.get("title")
        if isinstance(previous_title, str) and previous_title and _render_section_title(previous) == title_text:
            title_text = previous_title
        field = "items" if kind == "cue" else "content"
        if previous.get("kind") == kind and field in previous and _render_section_body(previous) == "\n".join(lines):
            # Untouched Markdown can represent richer stored data, such as an empty
            # cue list or section content with leading or trailing blank lines.
            value = previous[field]
        elif kind == "cue":
            value = _parse_bullet_items(lines)
        else:
            value = "\n".join(_trim_blank_lines(lines))
        normalized_sections.append({"id": section_id, "kind": kind, "title": title_text, field: value})

    return normalized_sections


def _section_identities_for_headings(
    blocks: list[tuple[str, list[str]]], existing_sections: Any
) -> list[tuple[str, str]]:
    """Match unchanged headings, then unambiguous renamed bodies, before assigning other IDs."""
    by_heading: dict[str, deque[tuple[str, str]]] = defaultdict(deque)
    by_kind: dict[str, deque[str]] = defaultdict(deque)
    by_body: dict[str, list[tuple[str, str]]] = defaultdict(list)
    section_id: str | None
    for index, section in enumerate(_iter_sections(existing_sections)):
        title = _render_section_title(section)
        kind = _normalize_section_kind(section.get("kind"), title, index)
        section_id = str(section.get("id") or "")
        if section_id.strip():
            by_heading[title].append((kind, section_id))
            by_kind[kind].append(section_id)
            by_body[_render_section_body(section)].append((kind, section_id))

    matched = [by_heading[title].popleft() if by_heading[title] else None for title, _ in blocks]
    reserved = {identity[1] for identity in matched if identity is not None}
    unmatched: dict[str, list[int]] = defaultdict(list)
    for i, match in enumerate(matched):
        if match is None:
            unmatched["\n".join(blocks[i][1])].append(i)
    for body, indexes in unmatched.items():
        candidates = [identity for identity in by_body.get(body, []) if identity[1] not in reserved]
        if len(indexes) == 1 and len(candidates) == 1:
            matched[indexes[0]] = candidates[0]
            reserved.add(candidates[0][1])
    occupied = {section_id for ids in by_kind.values() for section_id in ids}
    counters: dict[str, int] = defaultdict(int)
    identities = []
    for i, ((title, _), match) in enumerate(zip(blocks, matched, strict=True)):
        kind, section_id = match or (_infer_section_kind(title, i), None)
        counters[kind] += 1
        if section_id is None:
            while by_kind[kind] and by_kind[kind][0] in reserved:
                by_kind[kind].popleft()
            if by_kind[kind]:
                section_id = by_kind[kind].popleft()
            else:
                section_id = f"{kind}-{counters[kind]}"
                while section_id in occupied:
                    counters[kind] += 1
                    section_id = f"{kind}-{counters[kind]}"
                occupied.add(section_id)
        identities.append((kind, section_id))
    return identities


def _infer_section_kind(title: str, position: int) -> str:
    normalized_title = str(title or "").strip().lower()
    if normalized_title in _CUE_SECTION_TITLES:
        return "cue"
    if normalized_title in _SUMMARY_SECTION_TITLES:
        return "summary"
    if position == 0 and "question" in normalized_title:
        return "cue"
    if "summary" in normalized_title:
        return "summary"
    return "notes"


def _normalize_section_kind(kind: Any, title: str, position: int) -> str:
    normalized_kind = str(kind or "").strip().lower()
    if normalized_kind in {"cue", "notes", "summary"}:
        return normalized_kind
    return _infer_section_kind(title, position)


def _parse_bullet_items(lines: list[str]) -> list[str]:
    items: list[str] = []
    current_item: str | None = None
    for line, is_code in _markdown_lines(_trim_blank_lines(lines)):
        if is_code:
            current_item = line if current_item is None else f"{current_item}\n{line}"
            continue
        stripped = line.strip()
        if stripped.startswith(("- ", "* ", "+ ")):
            if current_item is not None:
                items.append(current_item.rstrip("\n"))
            current_item = line.lstrip()[2:]
            continue
        if current_item is not None:
            current_item = f"{current_item}\n{line}"
            continue
        if stripped:
            items.append(stripped)
    if current_item is not None:
        items.append(current_item.rstrip("\n"))
    return items
