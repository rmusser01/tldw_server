"""Bound raw input before expensive parsing while streaming large files incrementally."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette import formparsers

from tldw_Server_API.app.api.v1.endpoints import chunking
from tldw_Server_API.app.core.Chunking import Chunker, ChunkerConfig, InvalidInputError
from tldw_Server_API.app.core.Chunking import chunker as facade
from tldw_Server_API.app.core.Chunking.process_text import pipeline
from tldw_Server_API.app.core.Chunking.process_text.preparation import prepare_frontmatter
from tldw_Server_API.app.core.Chunking.streaming import SourceChunkStream


@pytest.mark.integration
@pytest.mark.parametrize(
    ("payload", "known_size", "expected"),
    [
        ("é雪".encode(), False, 200),
        ("雪雪".encode(), False, 200),
        ("雪雪a".encode(), False, 413),
        (b" " * 1000, False, 413),
        (b" " * 1000, True, 413),
        (b"ok\xe2\x82", False, 400),
    ],
)
def test_chunk_upload_limits_reads_and_decodes_split_utf8(
    monkeypatch: pytest.MonkeyPatch, payload: bytes, known_size: bool, expected: int
) -> None:
    limit = 6
    original_init = ChunkerConfig.__init__

    def small_config(self, *args, **kwargs) -> None:
        original_init(self, *args, **kwargs)
        self.max_text_size = limit

    read_bytes = 0
    reads = []

    class ShortReadUpload(formparsers.UploadFile):
        async def write(self, data: bytes) -> None:
            await super().write(data)
            if not known_size:
                self.size = None  # Require actual byte counting without a known length.

        async def read(self, size: int) -> bytes:
            nonlocal read_bytes
            reads.append(size)
            assert 0 < size <= limit + 1 - read_bytes
            block = await super().read(min(size, 2))
            read_bytes += len(block)
            return block

    monkeypatch.setattr(ChunkerConfig, "__init__", small_config)
    monkeypatch.setattr(formparsers, "UploadFile", ShortReadUpload)
    app = FastAPI()
    app.include_router(chunking.chunking_router)
    app.dependency_overrides[chunking.get_request_user] = object
    with TestClient(app) as client:
        response = client.post(
            "/chunk_file",
            files={"file": ("input.txt", payload, "text/plain")},
            data={"method": "words", "language": "en", "max_size": "10", "overlap": "0"},
        )
    assert response.status_code == expected
    if known_size and len(payload) > limit:
        assert not reads  # Starlette supplied the size before reading.
    else:
        assert reads and read_bytes == min(len(payload), limit + 1)
    if expected == 200:
        assert [row["text"] for row in response.json()["chunks"]] == [payload.decode()]


@pytest.mark.unit
@pytest.mark.parametrize("method", ["chunk_text", "chunk_text_with_metadata", "chunk_text_generator"])
@pytest.mark.parametrize("source", [" " * 7, "雪雪a"])
def test_original_input_rejected_before_sanitization(monkeypatch: pytest.MonkeyPatch, method: str, source: str) -> None:
    chunker = Chunker(ChunkerConfig(max_text_size=6))

    def unexpected_call(*args, **kwargs) -> None:
        pytest.fail("oversize input reached sanitizer")

    monkeypatch.setattr(chunker, "_sanitize_input", unexpected_call)
    with pytest.raises(InvalidInputError, match="exceeds maximum"):
        list(getattr(chunker, method)(source))


@pytest.mark.unit
def test_frontmatter_is_part_of_raw_byte_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    chunker = Chunker(ChunkerConfig(max_text_size=32))

    def unexpected_call(*args, **kwargs) -> None:
        pytest.fail("oversize input reached parser")

    monkeypatch.setattr(pipeline, "_parse_frontmatter", unexpected_call)
    with pytest.raises(InvalidInputError, match="exceeds maximum"):
        chunker.process_text('{"__tldw_frontmatter__": true}\n雪')


@pytest.mark.unit
@pytest.mark.parametrize("extra", [0, 1])
def test_frontmatter_decoder_sees_only_candidate_prefix(monkeypatch: pytest.MonkeyPatch, extra: int) -> None:
    raw_decode = json.JSONDecoder.raw_decode
    sizes = []

    def record_decode(self: json.JSONDecoder, text: str):
        sizes.append(len(text))
        return raw_decode(self, text)

    monkeypatch.setattr(json.JSONDecoder, "raw_decode", record_decode)
    template = '{"__tldw_frontmatter__":true,"title":""}'
    header = template[:-2] + "雪" * (1_000_000 + extra - len(template)) + '"}'
    source = "  " + header + "\r\nBody"
    prepared = prepare_frontmatter(source, None, tokenizer_name_or_path=None)
    assert sizes == [1_000_000]
    assert prepared.processed_text == (source if extra else "Body")
    assert prepared.prefix_offset == (0 if extra else len(source) - 4)


@pytest.mark.unit
def test_control_diagnostic_counts_every_occurrence_and_samples_ten(monkeypatch: pytest.MonkeyPatch) -> None:
    chunker = Chunker()
    warnings = []
    events = []

    def record_event(self, kind, message, *, source):
        events.append((kind, message, source))

    monkeypatch.setattr(facade.logger, "warning", warnings.append)
    monkeypatch.setattr(type(chunker._security_logger), "log_suspicious_content", record_event)
    text = "\x01\x02" * 10_000
    chunker._sanitize_input(text)
    assert warnings == [f"Suspicious control characters found: {[repr(char) for char in text[:10]]}"]
    assert events == [("control_characters", "Found 20000 suspicious control characters", "sanitize_input")]


@pytest.mark.unit
def test_large_file_drains_windows_before_next_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "words.txt"
    word_count = 16_384
    with path.open("w", encoding="utf-8") as output:
        for i in range(word_count):
            output.write(f"{i:0127d} ")

    # Count source characters read but not emitted, including delimiters.
    received = emitted = peak = 0
    feed = SourceChunkStream.feed

    def observe(stream: SourceChunkStream, piece: str) -> Iterator[str]:
        nonlocal received, peak
        received += len(piece)
        peak = max(peak, received - emitted)
        yield from feed(stream, piece)
        assert received - emitted < 4 * 128  # Only an incomplete window can remain.

    monkeypatch.setattr(SourceChunkStream, "feed", observe)
    chunker = Chunker(ChunkerConfig(max_text_size=1024))
    chunks = chunker.chunk_file_stream(path, method="words", max_size=4, overlap=0, buffer_size=65_536)
    for first, chunk in zip(range(0, word_count, 4), chunks, strict=True):
        assert chunk == " ".join(f"{i:0127d}" for i in range(first, first + 4))
        emitted += len(chunk) + 1
    assert received == emitted == 2 * 1024 * 1024
    assert peak <= 65_536 + 4 * 128


@pytest.mark.unit
@pytest.mark.parametrize("size", [0, -1])
def test_file_stream_requires_positive_read_size(tmp_path: Path, size: int) -> None:
    path = tmp_path / "text.txt"
    path.write_text("abc", encoding="utf-8")
    with pytest.raises(InvalidInputError, match="buffer_size"):
        list(Chunker().chunk_file_stream(path, buffer_size=size))


@pytest.mark.unit
def test_file_stream_rejects_oversized_unfinished_unit(tmp_path: Path) -> None:
    path = tmp_path / "text.txt"
    path.write_text("雪雪雪", encoding="utf-8")
    chunker = Chunker(ChunkerConfig(max_text_size=8))
    with pytest.raises(InvalidInputError, match="8 UTF-8 bytes"):
        list(chunker.chunk_file_stream(path, method="words", max_size=2, overlap=0, buffer_size=1))
