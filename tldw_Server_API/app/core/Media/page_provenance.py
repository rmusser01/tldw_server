"""Exact PDF locations in the final normalized, stored document text."""

import hashlib
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from typing import Any

_MAX_LABEL_CHARS = 64


def page_map_for_content(metadata: Any, content: str) -> list[dict[str, Any]]:
    """Accept locations only for the exact text from which they were extracted."""
    if not isinstance(metadata, Mapping) or not isinstance(content, str):
        return []
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    if metadata.get("page_map_content_hash") != digest:
        return []
    return validate_page_map(metadata.get("page_map"), len(content))


def without_page_map(metadata: Any) -> Any:
    """Leave the page locations out of lists: without the text they have no use, and a book has thousands."""
    if not isinstance(metadata, dict):
        return metadata
    return {key: value for key, value in metadata.items() if not key.startswith("page_map")}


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
        # Drop a long label: cut to size, it could name another page.
        if isinstance(label, str) and 0 < len(label.strip()) <= _MAX_LABEL_CHARS:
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


def navigation_span_resolver(
    nodes: Sequence[Mapping[str, Any]],
    page_map: Any,
    content_length: int,
    *,
    content: str | None = None,
) -> Callable[[Mapping[str, Any]], tuple[int, int] | None]:
    """Index one navigation snapshot. Use the result to resolve many of its nodes."""
    pages = validate_page_map(page_map, content_length)
    pages_by_label: dict[str, list[dict[str, Any]]] = {}
    for page in pages:
        pages_by_label.setdefault(page.get("printed_page_label", ""), []).append(page)
    positions: dict[Any, int] = {}
    shares_page: set[int] = set()
    seen_targets: Counter[tuple[Any, Any]] = Counter()
    enclosing: list[tuple[int, tuple[Any, Any]]] = []
    for index, item in enumerate(nodes):
        positions.setdefault(item.get("id"), index)
        while enclosing and enclosing[-1][0] >= item.get("level", 1):
            enclosing.pop()
        target_page = (item.get("source"), item.get("target_start"))
        if item.get("target_type") == "page":
            if seen_targets[target_page] > sum(page == target_page for _, page in enclosing):
                shares_page.add(index)  # An earlier section that does not hold this one is on the page too.
            seen_targets[target_page] += 1
            enclosing.append((item.get("level", 1), target_page))
        else:
            enclosing.append((item.get("level", 1), (None, None)))

    def start_of(item: Mapping[str, Any], position: int | None) -> int | None:
        target = item.get("target_start")
        if isinstance(target, float) and target.is_integer():
            target = int(target)
        if item.get("target_type") == "char_range":
            return target if type(target) is int and 0 <= target < content_length else None
        if item.get("target_type") != "page" or type(target) is not int or target < 1:
            return None
        if item.get("source") == "pdf_outline":
            matches = pages[target - 1 : target]
        elif item.get("source") == "generated_toc":
            matches = pages_by_label.get(str(target), [])
        else:
            return None
        if len(matches) != 1:
            return None
        page = matches[0]
        parent_position = positions.get(item.get("parent_id"))
        parent = nodes[parent_position] if parent_position is not None else None
        numbered_title = r"^(?:chapter\s+)?\d+[.)]?\s+"
        is_contribution = (
            item.get("source") == "generated_toc"
            and parent is not None
            and re.match(numbered_title, str(parent.get("title", "")), re.I)
            and not re.match(numbered_title, str(item.get("title", "")), re.I)
        )
        if not is_contribution and position not in shares_page:
            return int(page["start_char"])
        if content is None or len(content) != content_length:
            return None

        def heading_text(value: str) -> str:
            # Emphasis can cover a part of a heading, and older texts hold it around the "#" too.
            value = re.sub(r"[*_`]+", "", value).strip()
            return " ".join(re.sub(r"^#{1,6}\s+", "", value).split())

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

    def holds_heading(item: Mapping[str, Any], start: int, end: int) -> bool:
        """Tell whether the range opens with the heading line of a section, not inside a line or in running text."""
        if content is None or len(content) != content_length:
            return False
        line = re.compile(r"\s*([^\n]*)").match(content, start, end)
        if line is None or content[content.rfind("\n", 0, line.start(1)) + 1 : line.start(1)].strip():
            return False
        return bool(re.match(r"#{1,6}\s", line[1])) or (
            re.findall(r"\w+", line[1]) == re.findall(r"\w+", str(item.get("title", "")))
        )

    @cache
    def start_at(position: int) -> int | None:
        return start_of(nodes[position], position)

    @cache
    def ordered_starts() -> tuple[list[int], list[int]]:
        ordered = sorted(
            (start, item.get("level", 1)) for index, item in enumerate(nodes) if (start := start_at(index)) is not None
        )
        return [start for start, _ in ordered], [level for _, level in ordered]

    def resolve(node: Mapping[str, Any]) -> tuple[int, int] | None:
        position = positions.get(node.get("id"))
        start = start_of(node, position)
        if start is None or position is None:
            return None
        level = node.get("level", 1)
        following = next((i for i in range(position + 1, len(nodes)) if nodes[i].get("level", 1) <= level), None)
        next_start = start_at(following) if following is not None else content_length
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
            starts, levels = ordered_starts()
            has_child = max(levels[bisect_right(starts, start) : bisect_left(starts, next_start)], default=level) > level
            # A heading's original leaf span may end at its first child heading. Older structure rows can run past
            # the next heading, to a later section with the same title. Any other overlap stays, so that readers of
            # the outline see that it is ambiguous.
            if has_child or (following is not None and holds_heading(nodes[following], next_start, end)):
                end = next_start
        return (start, end) if start < end <= content_length else None

    return resolve


def resolve_navigation_span(
    node: Mapping[str, Any],
    nodes: Sequence[Mapping[str, Any]],
    page_map: Any,
    content_length: int,
    *,
    content: str | None = None,
) -> tuple[int, int] | None:
    """Resolve exact node bounds, keeping child headings inside their parent."""
    return navigation_span_resolver(nodes, page_map, content_length, content=content)(node)
