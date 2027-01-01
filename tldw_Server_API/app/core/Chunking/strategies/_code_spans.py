"""Partition source once for text, generator and metadata code chunks."""

from __future__ import annotations

import re
from abc import abstractmethod
from bisect import bisect_right
from collections.abc import Generator, Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise

from ..base import BaseChunkingStrategy, ChunkMetadata, ChunkResult


@dataclass(frozen=True, slots=True)
class CodeBlock:
    """A named declaration, header or module range in zero-based, half-open lines."""

    start: int
    end: int
    kind: str
    name: str | None = None


def _line_offsets(text: str) -> list[int]:
    """Index physical source lines (including CRLF), followed by an EOF sentinel."""
    return [0, *(m.end() for m in re.finditer(r"\r\n?|\n", text) if m.end() < len(text)), len(text)]


def _cover_module(blocks: Iterator[CodeBlock], line_count: int) -> Iterator[CodeBlock]:
    cursor = 0
    for block in blocks:
        if cursor < block.start:
            yield CodeBlock(cursor, block.start, "module")
        if block.end > cursor:
            yield block
            cursor = block.end
    if cursor < line_count:
        yield CodeBlock(cursor, line_count, "module")


@dataclass(frozen=True, slots=True)
class _Window:
    start: int
    end: int
    blocks: Sequence[CodeBlock]
    partial: bool = False


class SourceCodeStrategy(BaseChunkingStrategy):
    """Greedily pack contiguous source blocks; prefix overlap comes from the preceding core."""

    ast_mode = False

    @abstractmethod
    def _symbol_blocks(self, text: str, lines: list[str], language: str) -> Iterator[CodeBlock]:
        """Yield disjoint headers/declarations in source order. Gaps are added centrally."""

    def _part_ends(self, text: str, start: int, stop: int, size: int, options: dict) -> Iterator[int]:
        if text.isascii():
            yield from range(start + size, stop, size)
        else:
            # Keep supported graphemes whole when they fit, packing each exactly once.
            # A cluster longer than the budget must itself be split to keep the bound.
            cursor = start
            while cursor < stop:
                end = min(stop, self._expand_end_to_grapheme_boundary(text, cursor + 1, options=options))
                if end - start > size:
                    if cursor > start:
                        yield cursor
                        start = cursor
                    while end - start > size:
                        start += size
                        yield start
                cursor = end
        yield stop

    def _pack(
        self, text: str, offsets: list[int], blocks: Iterator[CodeBlock], size: int, options: dict
    ) -> Iterator[_Window]:
        pending: list[CodeBlock] = []
        for block in blocks:
            start, end = offsets[block.start], offsets[block.end]
            if pending and end - offsets[pending[0].start] > size:
                yield _Window(offsets[pending[0].start], offsets[pending[-1].end], pending)
                pending = []
            if end - start <= size:
                pending.append(block)
            else:
                for part_end in self._part_ends(text, start, end, size, options):
                    yield _Window(start, part_end, (block,), partial=True)
                    start = part_end
        if pending:
            yield _Window(offsets[pending[0].start], offsets[pending[-1].end], pending)

    def _windows(
        self, text: str, size: int, overlap: int, options: dict
    ) -> Iterator[tuple[_Window, int, int, list[int], str]]:
        """Yield each core window with its two overlap lengths and the shared source index."""
        if not self.validate_parameters(text, size, overlap):
            return
        overlap = min(overlap, size - 1)
        language = "python" if self.ast_mode else str(options.get("language") or self.language or "text")
        offsets = _line_offsets(text)
        lines = [text[start:end] for start, end in pairwise(offsets)]
        blocks = _cover_module(self._symbol_blocks(text, lines, language), len(lines))
        grapheme_options = (
            {} if text.isascii() else {"strict_grapheme_end_expansion": self._strict_grapheme_mode(options)}
        )
        previous = 0
        for window in self._pack(text, offsets, blocks, size, grapheme_options):
            following = min(overlap, window.end - window.start) if window.end < len(text) else 0
            yield window, previous, following, offsets, language
            previous = following

    def chunk_generator(self, text: str, max_size: int, overlap: int = 0, **options) -> Generator[str, None, None]:
        """Yield each original source slice as soon as its core window has been packed."""
        for window, previous, _, _, _ in self._windows(text, max_size, overlap, options):
            yield text[window.start - previous : window.end]

    def chunk(self, text: str, max_size: int, overlap: int = 0, **options) -> list[str]:
        """Collect the same slices exposed by the generator."""
        return list(self.chunk_generator(text, max_size, overlap, **options))

    def chunk_with_metadata(self, text: str, max_size: int, overlap: int = 0, **options) -> list[ChunkResult]:
        """Return source slices with their exact character, physical line and declaration ranges."""
        results: list[ChunkResult] = []
        for window, previous, following, offsets, language in self._windows(text, max_size, overlap, options):
            start = window.start - previous
            piece = text[start : window.end]
            start_line, end_line = bisect_right(offsets, start), bisect_right(offsets, window.end - 1)
            details = {
                "start_line": start_line,
                "end_line": end_line,
                "lines_in_chunk": end_line - start_line + 1,
                "blocks": [
                    {"type": b.kind, "name": b.name, "start_line": b.start + 1, "end_line": b.end}
                    for b in window.blocks
                ],
            }
            if self.ast_mode:
                details["mode"] = "ast"
            if window.partial:
                details["partial_block"] = True
            metadata = ChunkMetadata(
                index=len(results),
                start_char=start,
                end_char=window.end,
                word_count=len(piece.split()),
                language=language,
                method="code",
                options=details,
                overlap_with_previous=previous,
                overlap_with_next=following,
            )
            results.append(ChunkResult(text=piece, metadata=metadata))
        return results
