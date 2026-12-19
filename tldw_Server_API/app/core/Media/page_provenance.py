"""Exact PDF locations in the final normalized, stored document text."""

import hashlib
import re
from collections.abc import Mapping, Sequence
from typing import Any


def page_map_for_content(metadata: Any, content: str) -> list[dict[str, Any]]:
    """Accept locations only for the exact text from which they were extracted."""
    if not isinstance(metadata, Mapping) or not isinstance(content, str):
        return []
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    if metadata.get("page_map_content_hash") != digest:
        return []
    return validate_page_map(metadata.get("page_map"), len(content))


def validate_page_map(page_map: Any, content_length: int) -> list[dict[str, Any]]:
    """Validate range structure; persisted maps must use page_map_for_content."""
    if not isinstance(page_map, list) or not page_map:
        return []
    validated = []
    previous_end = 0
    for number, entry in enumerate(page_map, 1):
        if not isinstance(entry, dict):
            return []
        page, start, end = (entry.get(key) for key in ("page_number", "start_char", "end_char"))
        if (
            type(page) is not int or type(start) is not int or type(end) is not int
            or page != number
            or (number == 1 and start != 0)
            or not previous_end <= start <= end <= content_length
        ):
            return []
        clean: dict[str, Any] = {"page_number": page, "start_char": start, "end_char": end}
        label = entry.get("printed_page_label")
        if isinstance(label, str) and label.strip():
            clean["printed_page_label"] = label.strip()
        validated.append(clean)
        previous_end = end
    return validated if previous_end == content_length else []


def page_spans_for_range(page_map: Any, start_char: int | None, end_char: int | None) -> list[dict[str, Any]]:
    """Clip known physical page spans to a stored-text excerpt's half-open range."""
    if type(start_char) is not int or type(end_char) is not int or not 0 <= start_char < end_char:
        return []
    if not isinstance(page_map, list):
        return []
    spans = []
    for entry in page_map:
        if not isinstance(entry, dict):
            continue
        start, end, number = (entry.get(key) for key in ("start_char", "end_char", "page_number"))
        if type(start) is not int or type(end) is not int or type(number) is not int or number < 1:
            continue
        if start < end_char and end > start_char and start < end:
            span: dict[str, Any] = {"page_number": number, "start_char": max(start, start_char), "end_char": min(end, end_char)}
            if isinstance(entry.get("printed_page_label"), str):
                span["printed_page_label"] = entry["printed_page_label"]
            spans.append(span)
    return spans


def resolve_navigation_span(
    node: Mapping[str, Any],
    nodes: Sequence[Mapping[str, Any]],
    page_map: Any,
    content_length: int,
    *,
    content: str | None = None,
) -> tuple[int, int] | None:
    """Resolve exact node bounds, keeping child headings inside their parent."""
    page_map = validate_page_map(page_map, content_length)

    def start_of(item: Mapping[str, Any]) -> int | None:
        target = item.get("target_start")
        if isinstance(target, float) and target.is_integer():
            target = int(target)
        if item.get("target_type") == "char_range":
            return target if type(target) is int and 0 <= target < content_length else None
        if item.get("target_type") != "page" or type(target) is not int or target < 1:
            return None
        if item.get("source") == "pdf_outline":
            matches = [entry for entry in page_map if entry["page_number"] == target]
        elif item.get("source") == "generated_toc":
            matches = [entry for entry in page_map if entry.get("printed_page_label") == str(target)]
        else:
            return None
        if len(matches) != 1:
            return None
        page = matches[0]
        parent = next((candidate for candidate in nodes if candidate.get("id") == item.get("parent_id")), None)
        numbered_title = r"^(?:chapter\s+)?\d+[.)]?\s+"
        is_contribution = (
            item.get("source") == "generated_toc"
            and parent is not None
            and re.match(numbered_title, str(parent.get("title", "")), re.I)
            and not re.match(numbered_title, str(item.get("title", "")), re.I)
        )
        if not is_contribution:
            return int(page["start_char"])
        if content is None or len(content) != content_length:
            return None

        def heading_text(value: str) -> str:
            value = re.sub(r"^#{1,6}\s+", "", value.strip())
            return " ".join(value.strip("*_`").split())

        title = heading_text(str(item.get("title", "")))
        # Some PDF renderers put a byline on the same line as a punctuated
        # title. Require explicit heading markup and a middle initial so a
        # title prefix in ordinary prose or a longer subtitle cannot match.
        with_byline = re.compile(
            rf"^#{{1,6}}\s+\*\*{re.escape(title)}\s+[A-Z][a-z]+ [A-Z]\. [A-Z][a-z]+\*\*$"
        ) if title.endswith(("!", "?")) else None
        offsets = []
        offset = page["start_char"]
        for line in content[page["start_char"] : page["end_char"]].splitlines(keepends=True):
            if title and (heading_text(line) == title or (with_byline and with_byline.fullmatch(line.strip()))):
                offsets.append(offset)
            offset += len(line)
        # A page location is not an author boundary. Never guess when the exact
        # child heading is missing or ambiguous, including for a sibling's end.
        return offsets[0] if len(offsets) == 1 else None

    start = start_of(node)
    if start is None:
        return None
    level = node.get("level", 1)
    position = next((index for index, candidate in enumerate(nodes) if candidate.get("id") == node.get("id")), None)
    if position is None:
        return None
    following = next((candidate for candidate in nodes[position + 1 :] if candidate.get("level", 1) <= level), None)
    next_start = start_of(following) if following is not None else content_length
    if next_start is None or next_start <= start:
        return None
    if node.get("target_type") == "page":
        end = next_start
    else:
        target_end = node.get("target_end")
        if isinstance(target_end, float) and target_end.is_integer():
            target_end = int(target_end)
        if type(target_end) is not int or not start < target_end <= content_length:
            return None
        end = target_end
        # A heading's original leaf span may end at its first child heading.
        children = [
            candidate
            for candidate in nodes
            if candidate.get("level", 1) > level
            and (candidate_start := start_of(candidate)) is not None
            and start < candidate_start < next_start
        ]
        if children:
            end = next_start
    return (start, end) if start < end <= content_length else None
