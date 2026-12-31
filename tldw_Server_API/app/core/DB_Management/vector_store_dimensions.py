"""Read the width declared by a pgvector column without relying on client defaults."""

from collections.abc import Awaitable, Callable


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
