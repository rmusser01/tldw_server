"""Chapter marker production, delivery and cleanup contracts."""

import multiprocessing
import re
from queue import Empty, Queue
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Chunking.strategies import ebook_chapters as ebook


@pytest.mark.parametrize("method", multiprocessing.get_all_start_methods())
def test_permitted_book_drains_before_process_exit(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The result is larger than a typical pipe buffer even with offsets alone."""
    strategy = ebook.EbookChapterChunkingStrategy()
    ctx = multiprocessing.get_context(method)
    monkeypatch.setattr(ebook, "mp", SimpleNamespace(get_context=lambda *args: ctx))
    count = strategy.MAX_CHAPTER_MARKERS
    source = "".join(f"Page {n}\nbody\n" for n in range(count))
    markers = strategy._run_finditer_process(r"^Page \d+", source, re.MULTILINE, 12)
    assert len(markers) == count
    start, end = markers[-1][:2]
    assert source[start:end] == f"Page {count - 1}"


@pytest.mark.parametrize("metadata", [False, True])
@pytest.mark.parametrize("pattern", [r"Page \d+", r"Page\s+\d+"])
def test_overflow_stops_at_first_excess_match_and_falls_back(
    metadata: bool, pattern: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    strategy = ebook.EbookChapterChunkingStrategy()
    strategy._disable_mp = True
    strategy.MAX_CHAPTER_MARKERS = 3
    source = "\n".join(f"Page {i} text" for i in range(40))
    seen = []

    def counted(text):
        for match in re.finditer(pattern, text):
            seen.append(match.start())
            yield match

    def compile_pattern(value, flags=0):
        if value == pattern:
            return SimpleNamespace(finditer=counted)
        return re.compile(value, flags)

    proxy = SimpleNamespace(**vars(re))
    proxy.compile = compile_pattern
    proxy.finditer = lambda value, text, flags=0: compile_pattern(value, flags).finditer(text)
    monkeypatch.setattr(ebook, "re", proxy)
    monkeypatch.setattr(ebook.regex_spans, "re", proxy)
    chunk = strategy.chunk_with_metadata if metadata else strategy.chunk
    rows = chunk(source, max_size=200, custom_chapter_pattern=pattern)
    assert len(seen) == strategy.MAX_CHAPTER_MARKERS + 1
    assert [r.text if metadata else r for r in rows] == [source if metadata else " ".join(source.split())]
    if metadata:
        assert rows[0].metadata.options == {"fallback": "size_split"}


class WorkerContext:
    """Simulate a process whose feeder cannot finish until a parent receives its result."""

    def __init__(self, outcome: str) -> None:
        self.outcome = outcome
        self.events = []
        self.items = Queue(maxsize=1)
        self.alive = False
        self.exitcode = None
        self.pid = None

    def Queue(self, maxsize=0):
        return SimpleNamespace(
            put=self.items.put_nowait,
            get=self.receive,
            close=lambda: self.events.append("queue closed"),
            join_thread=lambda: self.events.append("feeder joined"),
        )

    def Process(self, *, target, args, **kwargs):
        self.run = lambda: target(*args)
        return self

    def start(self):
        self.events.append("start")
        if self.outcome == "unavailable":
            raise OSError("worker unavailable")
        self.pid = 123
        self.alive = True
        if self.outcome == "crash":
            self.alive = False
            self.exitcode = 1
        elif self.outcome != "timeout":
            self.run()

    def receive(self, timeout):
        self.timeout = timeout
        self.events.append("get")
        if self.outcome == "timeout":
            raise Empty
        return self.items.get_nowait()

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        self.events.append("join")
        if self.alive and self.items.empty() and self.outcome != "timeout":
            self.alive = False
            self.exitcode = 0

    def terminate(self):
        self.events.append("terminate")
        self.alive = False
        self.exitcode = -1

    def close(self):
        self.events.append("process closed")


@pytest.mark.parametrize("outcome", ["success", "timeout", "unavailable", "invalid", "overflow", "crash"])
def test_process_result_and_cleanup(outcome: str, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy = ebook.EbookChapterChunkingStrategy()
    strategy._disable_mp = False
    ctx = WorkerContext(outcome)
    monkeypatch.setattr(ebook, "mp", SimpleNamespace(get_context=lambda *args: ctx))
    pattern = "(" if outcome == "invalid" else "Page"
    strategy.MAX_CHAPTER_MARKERS = 1 if outcome == "overflow" else 2
    if outcome == "success":
        assert len(strategy._safe_finditer(pattern, "Page Page", 0, 2)) == 2
        assert ctx.events.index("get") < ctx.events.index("join")
    else:
        message = {
            "timeout": "timed out",
            "unavailable": "unavailable",
            "invalid": "failed",
            "overflow": "Too many",
            "crash": "without a result",
        }
        with pytest.raises(ebook.ProcessingError, match=message[outcome]):
            strategy._safe_finditer(pattern, "Page Page", 0, 2)
    assert ctx.events.count("start") == 1
    if outcome != "unavailable":
        assert 0 < ctx.timeout <= 2
    assert ("terminate" in ctx.events) == (outcome == "timeout")
    assert not ctx.alive
    assert {"process closed", "queue closed", "feeder joined"}.issubset(ctx.events)
