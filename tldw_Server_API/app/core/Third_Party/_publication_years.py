"""Inclusive publication-year bounds for paper search adapters."""


def publication_year_bounds(
    from_year: int | None, to_year: int | None, *, sort_reversed: bool = True,
) -> tuple[int | None, int | None]:
    """Keep omitted endpoints open and optionally order an explicit pair."""
    start = int(from_year) if from_year is not None else None
    end = int(to_year) if to_year is not None else None
    if sort_reversed and start is not None and end is not None and start > end:
        return end, start
    return start, end
