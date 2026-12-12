"""Bounded span collection, importable by spawned workers without loading the chunker."""

import re
from queue import Queue
from time import monotonic


def collect_spans(pattern: str, text: str, flags: int, limit: int, deadline: float, output: Queue) -> None:
    """Publish one bounded result. The caller already owns the matched text."""
    spans: list[tuple[int, int]] = []
    try:
        for match in re.compile(pattern, flags).finditer(text):
            if len(spans) >= limit:
                output.put(("overflow", None))
                return
            if monotonic() >= deadline:
                output.put(("timeout", None))
                return
            spans.append(match.span())
    except (re.error, OverflowError, ValueError, RecursionError, TypeError) as exc:
        output.put(("error", str(exc)))
        return
    output.put(("ok", spans))
