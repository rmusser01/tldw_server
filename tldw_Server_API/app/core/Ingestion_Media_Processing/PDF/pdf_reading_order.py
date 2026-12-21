"""Repair adjacent inverted prose columns while parser positions still refer to raw Markdown."""

import math
import re
from typing import Any


def _prose_box(box: Any, size: int) -> tuple[int, int, float, float, float, float] | None:
    """Accept only explicit text spans with a finite, upright bounding rectangle."""
    if not isinstance(box, dict) or box.get("class") != "text":
        return None
    pos, bounds = box.get("pos"), box.get("bbox")
    if not isinstance(pos, (list, tuple)) or len(pos) != 2 or any(type(i) is not int for i in pos):
        return None
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
        return None
    if any(type(i) not in (int, float) or not 0 <= i < math.inf for i in bounds):
        return None
    start, end = pos
    x0, y0, x1, y1 = bounds
    if not 0 <= start < end <= size or x1 - x0 < 60 or y1 - y0 < 24:
        return None
    return start, end, x0, y0, x1, y1


def restore_column_order(page: dict[str, Any]) -> str:
    """Swap only consecutive, aligned columns joined by an interrupted left-to-right sentence."""
    text: str = page["text"]
    boxes = page.get("page_boxes")
    if not isinstance(boxes, list):
        return text
    result: list[str] = []
    cursor = 0
    for first, second in zip(boxes, boxes[1:]):
        right = _prose_box(first, len(text))
        left = _prose_box(second, len(text))
        if not right or not left:
            continue
        start, mid, rx, ry, right_edge, bottom = right
        at, end, lx, ly, edge, base = left
        if (start < cursor or mid != at or edge >= rx or abs(ry - ly) > 10
                or min(base, bottom) - max(ry, ly) < 0.7 * min(base - ly, bottom - ry)
                or not 0.65 <= (edge - lx) / (right_edge - rx) <= 1.55):
            continue
        # Whole boxes only. A clean paragraph break travels with its own text.
        a, b = text[mid:end], text[start:mid]
        if (min(len(a), len(b)) < 80 or not a.endswith("\n\n") or not b.endswith("\n\n")
                or not re.search(r"[a-z,]\s*\Z", a) or not re.match(r"[a-z]", b)
                or not b.rstrip().endswith((".", "!", "?"))
                or re.search(r"(?m)^\s*(?:#|[-*•]\s|\d+[.)]\s)|\||<!--|[\u0590-\u08ff]", a + b)):
            continue
        result.extend((text[cursor:start], a, b))
        cursor = end
    if not cursor:
        return text
    result.append(text[cursor:])
    return "".join(result)
