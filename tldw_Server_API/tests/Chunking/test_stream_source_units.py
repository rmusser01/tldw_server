"""Public source-preserving stream contracts at arbitrary text read boundaries."""

import asyncio
import sys
from contextlib import aclosing, asynccontextmanager
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Chunking import Chunker
from tldw_Server_API.app.core.Chunking.async_chunker import AsyncChunker, stream_chunks_from_file
from tldw_Server_API.app.core.Chunking.base import ChunkerConfig
from tldw_Server_API.app.core.Chunking.exceptions import InvalidInputError


async def _pieces(*parts):
    for part in parts:
        yield part


async def _collect(chunks):
    return [chunk async for chunk in chunks]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "source", "language"),
    [
        ("fixed_size", " \tAé\r\n猫🙂  !\n", "en"),
        ("words", "alpha  beta!\n猫犬\talpha final", "en"),
        ("paragraphs", " first\nline\n\nsecond\n\n\nthird\n\nfourth ", "en"),
        ("sentences", "One two.  Again!\nAgain? Final", "en"),
        ("words", "กาลเวลาผันแปรเสมอ", "th"),
    ],
)
@pytest.mark.parametrize("overlap", [0, 1])
async def test_arbitrary_cuts_match_whole_input(tmp_path, method, source, language, overlap):
    options = {"method": method, "max_size": 3, "overlap": overlap, "language": language}
    expected = Chunker().chunk_text(source, **options)
    async with AsyncChunker() as chunker:
        for cut in range(len(source) + 1):
            chunks = chunker.chunk_stream(_pieces(source[:cut], "", source[cut:]), buffer_size=1, **options)
            assert await _collect(chunks) == expected, cut
    path = tmp_path / "units.txt"
    path.write_bytes(source.encode())
    assert list(Chunker().chunk_file_stream(path, buffer_size=1, **options)) == expected
    assert await _collect(stream_chunks_from_file(path, chunk_size=1, buffer_size=1, **options)) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "size", "overlap", "expected"),
    [
        (" \t\r\n ", 2, 0, [" \t", "\r\n", " "]),
        ("a猫bcd", 3, 1, ["a猫b", "bcd"]),
        ("a猫bcde", 3, 1, ["a猫b", "bcd", "de"]),
        ("", 2, 0, []),
    ],
)
async def test_fixed_size_keeps_each_source_character(tmp_path, source, size, overlap, expected):
    path = tmp_path / "source.txt"
    path.write_bytes(source.encode())
    options = {"method": "fixed_size", "max_size": size, "overlap": overlap}
    async with AsyncChunker() as chunker:
        assert await _collect(chunker.chunk_stream(_pieces(*source), buffer_size=1, **options)) == expected
    assert list(Chunker().chunk_file_stream(path, buffer_size=1, **options)) == expected
    assert await _collect(stream_chunks_from_file(path, chunk_size=1, buffer_size=1, **options)) == expected


@pytest.mark.asyncio
async def test_fixed_windows_retain_input_audit_events(monkeypatch):
    from tldw_Server_API.app.core.Chunking.security_logger import SecurityLogger

    events = []
    monkeypatch.setattr(
        SecurityLogger, "log_suspicious_content", lambda self, kind, details, source: events.append(kind)
    )
    async with AsyncChunker() as chunker:
        result = await _collect(chunker.chunk_stream(_pieces("a\x00b"), "fixed_size", 2, 0))
    assert "".join(result) == "a\x00b"
    assert "null_bytes" in events


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "piece", "first"),
    [("fixed_size", "ab", "ab"), ("words", "a b ", "a b"), ("paragraphs", "a\n\nb\n\n", "a\n\nb")],
)
async def test_stream_yields_before_next_read_and_closes_its_source(method, piece, first):
    closed = asyncio.Event()

    async def source():
        try:
            yield piece
            pytest.fail("stream read past a complete output window")
        finally:
            closed.set()

    async with AsyncChunker() as chunker:
        async with aclosing(chunker.chunk_stream(source(), method, 2, 0, buffer_size=1)) as chunks:
            assert await chunks.__anext__() == first
        assert closed.is_set()


@pytest.mark.asyncio
async def test_cancelled_context_read_closes_input_before_returning():
    waiting = asyncio.Event()
    closed = asyncio.Event()

    async def source():
        try:
            yield "An unfinished"
            waiting.set()
            await asyncio.Event().wait()
        finally:
            closed.set()

    async with AsyncChunker() as chunker:
        task = asyncio.create_task(_collect(chunker.chunk_stream(source(), "sentences", 2, 0, buffer_size=1)))
        await asyncio.wait_for(waiting.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()


@pytest.mark.asyncio
async def test_late_native_context_reaches_sentence_tokenizer_unchanged(monkeypatch):
    def segment(text):
        if text.endswith("All set."):
            return ["Dr. Lee left. ", "Again. ", "All set."]
        return [text]

    monkeypatch.setitem(
        sys.modules, "pysbd", SimpleNamespace(Segmenter=lambda **kwargs: SimpleNamespace(segment=segment))
    )
    source = "Dr. Lee left. Again. All set."
    options = {"method": "sentences", "max_size": 1, "overlap": 0, "language": "en"}
    expected = Chunker().chunk_text(source, **options)
    assert expected == ["Dr. Lee left.", "Again.", "All set."]
    async with AsyncChunker() as chunker:
        assert await _collect(chunker.chunk_stream(_pieces(*source), buffer_size=1, **options)) == expected


@pytest.mark.asyncio
async def test_context_limit_counts_utf8_bytes_across_reads(tmp_path):
    config = ChunkerConfig(max_text_size=8)
    options = {"method": "sentences", "max_size": 2, "overlap": 0}
    async with AsyncChunker(config) as chunker:
        at_limit = _pieces("éé", "éé")
        assert await _collect(chunker.chunk_stream(at_limit, buffer_size=1, **options)) == ["éééé"]
        with pytest.raises(InvalidInputError):
            await _collect(chunker.chunk_stream(_pieces("éé", "éé", "x"), buffer_size=1, **options))
    path = tmp_path / "large.txt"
    path.write_text("ééééx", encoding="utf-8")
    with pytest.raises(InvalidInputError):
        list(Chunker(config).chunk_file_stream(path, buffer_size=1, **options))


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["words", "paragraphs"])
async def test_unit_normalization_is_independent_of_input_cuts(method):
    source = "q\u0315\u0300 first\n\nnext"
    options = {"method": method, "max_size": 2, "overlap": 0}
    expected = Chunker().chunk_text(source, **options)
    async with AsyncChunker() as chunker:
        assert await _collect(chunker.chunk_stream(_pieces(*source), buffer_size=1, **options)) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "separator"), [("words", " "), ("paragraphs", "\n\n")])
@pytest.mark.parametrize("accent_first", [False, True])
async def test_whole_input_unicode_policy_applies_after_emitted_windows(method, separator, accent_first):
    undecided = ["e\u0301", "\u2126"] if accent_first else ["\u2126", "e\u0301"]
    source = separator.join(["early", "window", "ready", *undecided, "end"])
    expected = Chunker().chunk_text(source, method, 2, 1)
    assert any("\u2126" in chunk for chunk in expected)
    async with AsyncChunker() as chunker:
        assert await _collect(chunker.chunk_stream(_pieces(*source), method, 2, 1, buffer_size=1)) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "piece", "chunk"),
    [
        ("fixed_size", "ab", "abab"),
        ("words", "a b ", "a b a b"),
        ("paragraphs", "a\n\nb\n\n", "a\n\nb\n\na\n\nb"),
    ],
)
async def test_incremental_stream_exceeds_whole_document_limit(method, piece, chunk):
    count = 0

    async def input_blocks():
        for _ in range(300):
            yield piece

    async with AsyncChunker(ChunkerConfig(max_text_size=32)) as chunker:
        async for value in chunker.chunk_stream(input_blocks(), method, 4, 0, buffer_size=1):
            assert value == chunk
            count += 1
    assert count == 150


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [{"min_chunk_size": 3}, {"preserve_sentences": True}])
async def test_word_options_keep_whole_strategy_output(options):
    source = "There. And here. Then there. A final sentence."
    args = {"method": "words", "max_size": 4, "overlap": 1, **options}
    async with AsyncChunker() as chunker:
        assert await _collect(chunker.chunk_stream(_pieces(*source), buffer_size=1, **args)) == Chunker().chunk_text(
            source, **args
        )


@pytest.mark.asyncio
async def test_overlong_source_unit_fails_before_reading_the_next_piece():
    async def source():
        yield "word"
        yield "withmore"
        pytest.fail("read beyond the configured byte limit")

    async with AsyncChunker(ChunkerConfig(max_text_size=7)) as chunker:
        with pytest.raises(InvalidInputError):
            await _collect(chunker.chunk_stream(source(), "words", 2, 0, buffer_size=1))


@pytest.mark.asyncio
async def test_early_file_stream_close_releases_the_open_file(tmp_path, monkeypatch):
    import aiofiles

    path = tmp_path / "close.txt"
    path.write_bytes(b"abcdefgh")
    opened = []
    real_open = aiofiles.open

    @asynccontextmanager
    async def observe_open(*args, **kwargs):
        async with real_open(*args, **kwargs) as handle:
            opened.append(handle)
            yield handle

    monkeypatch.setattr(aiofiles, "open", observe_open)
    async with aclosing(stream_chunks_from_file(path, "fixed_size", 2, 0, chunk_size=1, buffer_size=1)) as chunks:
        assert await chunks.__anext__() == "ab"
    assert len(opened) == 1 and opened[0].closed


@pytest.mark.asyncio
@settings(max_examples=40, deadline=None)
@given(
    parts=st.lists(st.text("ab.!?猫🙂 \n\t\r", max_size=12), max_size=12),
    size=st.integers(1, 6),
    requested_overlap=st.integers(0, 6),
)
async def test_incremental_reconstruction_across_generated_read_boundaries(parts, size, requested_overlap):
    source = "".join(parts)
    overlap = min(requested_overlap, size - 1)
    async with AsyncChunker() as chunker:
        fixed = await _collect(chunker.chunk_stream(_pieces(*parts), "fixed_size", size, overlap, buffer_size=3))
        reconstructed = "".join([*fixed[:1], *(chunk[overlap:] for chunk in fixed[1:])])
        assert reconstructed == source
        for method in ("words", "paragraphs"):
            actual = await _collect(chunker.chunk_stream(_pieces(*parts), method, size, overlap, buffer_size=3))
            assert actual == Chunker().chunk_text(source, method, size, overlap)
