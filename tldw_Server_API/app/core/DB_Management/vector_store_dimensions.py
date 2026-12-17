"""Read stored vector widths without relying on client defaults or lossy conversions."""

from collections.abc import Awaitable, Callable


class InvalidVectorDimension(ValueError):
    """A stored dimension was present but could not represent a positive integer."""


def parse_vector_dimension(value: object) -> int | None:
    """Accept exact legacy integer representations, reserving None for missing widths."""
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, float) and value.is_integer() and value > 0:
        return int(value)
    if isinstance(value, str) and value.strip().isdecimal():
        try:
            width = int(value)
        except ValueError as exc:
            raise InvalidVectorDimension from exc
        if width > 0:
            return width
    raise InvalidVectorDimension


async def pgvector_dimension(query: Callable[[str, tuple[str]], Awaitable[list[tuple]]], table: str) -> int | None:
    """Return None only for a legacy vector column without a width constraint."""
    rows = await query(
        "SELECT atttypmod FROM pg_catalog.pg_attribute "
        "WHERE attrelid = pg_catalog.to_regclass(%s) AND attname = 'embedding' AND NOT attisdropped",
        (table,),
    )
    if not rows:
        raise LookupError("Vector column is missing")
    width = int(rows[0][0])
    return width if width > 0 else None
