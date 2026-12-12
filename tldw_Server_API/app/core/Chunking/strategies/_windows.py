"""Shared source-unit traversal for fixed-width chunking strategies."""

from collections.abc import Iterator


def window_starts(total: int, size: int, overlap: int) -> Iterator[int]:
    """Yield starts through the first window that covers the final unit."""
    for start in range(0, total, max(1, size - overlap)):
        yield start
        if start + size >= total:
            break
