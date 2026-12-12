"""Source order, protected Markdown and work bounds for structure-aware chunking."""

import re
from collections.abc import Iterator

import pytest

from tldw_Server_API.app.core.Chunking.strategies.structure_aware import StructureAwareChunkingStrategy


def test_overlapping_context_and_protected_source_ranges() -> None:
    """A heading exactly at the start belongs to the body, not its breadcrumb."""
    source = """# Guide
Intro
## One
- top
  1. child
```md
# Hidden
- hidden
```
| Key | Val |
| --- | --- |
| # X | - y |
### Leaf
Tail
## Two
Body"""
    strategy = StructureAwareChunkingStrategy()
    elements = strategy._parse_document_structure(source)
    assert [(e.type.value, e.metadata["start"], e.metadata["end"]) for e in elements] == [
        ("header", 0, 7),
        ("paragraph", 8, 13),
        ("header", 14, 20),
        ("list", 21, 26),
        ("list", 27, 37),
        ("code_block", 37, 65),
        ("table", 66, 108),
        ("header", 108, 116),
        ("paragraph", 117, 121),
        ("header", 122, 128),
        ("paragraph", 129, 133),
    ]
    options = {"contextual_header_mode": "simple", "doc_title": "Book", "max_breadcrumb_levels": 2}
    rows = strategy.chunk_with_metadata(source, 3, 1, **options)
    table = "| Key | Val |\n|---|---|\n| # X | - y |"
    assert [(r.metadata.start_char, r.metadata.end_char, r.text) for r in rows] == [
        (0, 20, "Book\n\n# Guide\n\nIntro\n\n## One"),
        (14, 37, "Book > Guide\n\n## One\n\n- top\n  1. child"),
        (27, 108, f"Book > Guide > One\n\n  1. child\n```md\n# Hidden\n- hidden\n```\n\n{table}"),
        (66, 121, f"Book > Guide > One\n\n{table}\n\n### Leaf\n\nTail"),
        (117, 133, "Book > One > Leaf\n\nTail\n\n## Two\n\nBody"),
    ]
    assert strategy.chunk(source, 3, 1, **options) == [r.text for r in rows]


@pytest.mark.parametrize("count", [256, 2048])
@pytest.mark.parametrize("metadata", [False, True])
def test_source_offset_comparisons_stay_bounded(count: int, metadata: bool) -> None:
    """Count ordering operations on real matches, independent of wall-clock speed."""
    comparisons = 0

    class Offset(int):
        def compare(self, other: int, operation) -> bool:
            nonlocal comparisons
            comparisons += 1
            if comparisons > 180 * count:
                pytest.fail("Exceeded the source comparison budget")
            return operation(int(self), other)

        def __le__(self, other: int) -> bool:
            return self.compare(other, int.__le__)

        def __lt__(self, other: int) -> bool:
            return self.compare(other, int.__lt__)

        def __ge__(self, other: int) -> bool:
            return self.compare(other, int.__ge__)

        def __gt__(self, other: int) -> bool:
            return self.compare(other, int.__gt__)

    class Match:
        def __init__(self, match: re.Match[str]) -> None:
            self.group = match.group
            self._match = match

        def start(self) -> Offset:
            return Offset(self._match.start())

        def end(self) -> Offset:
            return Offset(self._match.end())

    class Pattern:
        def __init__(self, pattern: re.Pattern[str]) -> None:
            self._pattern = pattern

        def finditer(self, text: str) -> Iterator[Match]:
            return map(Match, self._pattern.finditer(text))

    strategy = StructureAwareChunkingStrategy()
    strategy.patterns = {key: Pattern(value) for key, value in strategy.patterns.items()}
    source = "".join(f"## Part {i}\n- root\n  1. child\n```\n# Hidden\n| code |\n```\n" for i in range(count))
    chunk = strategy.chunk_with_metadata if metadata else strategy.chunk
    rows = chunk(source, 3, 1, contextual_header_mode="contextual")
    assert len(rows) == 2 * count
    last = rows[-1].text if metadata else rows[-1]
    assert last.startswith(f"Part {count - 1}\n\n")
    assert 0 < comparisons <= 180 * count
