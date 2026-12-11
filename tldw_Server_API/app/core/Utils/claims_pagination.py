"""Bounds shared by claims pages and their database reads."""


def claim_page_bounds(limit: int, offset: int, *, include_lookahead: bool = False) -> tuple[int, int]:
    """Reserve one extra database row only after bounding the requested page size."""
    try:
        limit = int(limit)
        offset = int(offset)
    except (TypeError, ValueError):
        limit, offset = 100, 0
    page_size = max(1, min(1000, limit))
    return page_size + int(include_lookahead), max(0, offset)
