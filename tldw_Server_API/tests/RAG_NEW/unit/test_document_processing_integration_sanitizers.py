from types import SimpleNamespace

import pytest
from loguru import logger

from tldw_Server_API.app.core.RAG.rag_service import document_processing_integration as dpi
from tldw_Server_API.app.core.RAG.rag_service.document_processing_integration import (
    DocumentProcessor,
    ProcessingConfig,
)

pytestmark = pytest.mark.unit


class _LoggerStub:
    def __init__(self) -> None:
        self.errors: list[str] = []

    def error(self, message: str) -> None:
        self.errors.append(str(message))


def _processor() -> DocumentProcessor:
    return DocumentProcessor(
        ProcessingConfig(
            clean_artifacts=False,
            fix_encoding=False,
            detect_structure=False,
            enrich_metadata=False,
            optimize_boundaries=False,
            merge_small_chunks=False,
        )
    )


@pytest.mark.asyncio
async def test_chunking_error_fallback_log_omits_raw_exception_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()
    monkeypatch.setattr(dpi, "logger", logger_stub)
    monkeypatch.setattr(dpi, "CHUNK_LIB_AVAILABLE", True)

    def fail_chunking(*_args, **_kwargs):
        raise dpi.ChunkingError(
            "chunk failed for /private/rag/documents/source.txt?token=secret-token"
        )

    monkeypatch.setattr(dpi, "improved_chunking_process", fail_chunking)

    chunks = await _processor().process_document(
        "sensitive source content",
        source="/private/rag/documents/source.txt?token=secret-token",
    )

    assert chunks == []
    assert logger_stub.errors == ["Chunking error during document processing: ChunkingError"]
    joined = "\n".join(logger_stub.errors)
    assert "/private/" not in joined
    assert "secret-token" not in joined
    assert "chunk failed" not in joined


@pytest.mark.asyncio
async def test_unexpected_processing_fallback_log_omits_raw_exception_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()
    monkeypatch.setattr(dpi, "logger", logger_stub)
    monkeypatch.setattr(dpi, "CHUNK_LIB_AVAILABLE", True)

    def fail_processing(*_args, **_kwargs):
        raise RuntimeError(
            "unexpected failure for /private/rag/documents/source.txt?token=secret-token"
        )

    monkeypatch.setattr(dpi, "improved_chunking_process", fail_processing)

    chunks = await _processor().process_document(
        "sensitive source content",
        source="/private/rag/documents/source.txt?token=secret-token",
    )

    assert chunks == []
    assert logger_stub.errors == [
        "Unexpected error during document processing: RuntimeError"
    ]
    joined = "\n".join(logger_stub.errors)
    assert "/private/" not in joined
    assert "secret-token" not in joined
    assert "unexpected failure" not in joined


async def preprocess(text: str, **config):
    context = SimpleNamespace(raw_content=text, config={"document_processing": config}, metadata={})
    return (await dpi.preprocess_for_rag(context)).documents


@pytest.mark.asyncio
async def test_default_preprocessing_preserves_unicode_markdown_and_source_extent():
    text = (
        "    # Résumé 中文 👩🏽‍💻\r\n\r\n"
        "- Cafe\u0301\tمی\u200cروم\n- עברית\u200f\n\n---\n2025\n\n"
        "```python\n    print('日本語')  \n```\n"
    )

    [document] = await preprocess(text)

    assert document.content == text
    assert (document.metadata["start_char"], document.metadata["end_char"]) == (0, len(text))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, "Café ’ – | Ã space | A B\n\n  中"),
        ({"fix_encoding": False}, "CafÃ© â€™ â€“ | Ã space | A B\n\n  中"),
        ({"clean_artifacts": False}, "Café ’ – | Ã space | A\x00B\n\n  中"),
        ({"preserve_formatting": False}, "Café ’ – | Ã space | A B 中"),
        ({"fix_encoding": False, "clean_artifacts": False}, "CafÃ© â€™ â€“ | Ã space | A\x00B\n\n  中"),
    ],
)
async def test_entrypoint_repairs_only_requested_artifacts(options, expected):
    text = "CafÃ© â€™ â€“ | Ã space | A\x00B\n\n  中"

    [document] = await preprocess(text, **options)

    assert document.content == expected
    assert document.metadata["end_char"] == len(text)


@pytest.mark.asyncio
async def test_overlapping_multilingual_chunks_keep_contiguous_original_source_spans():
    sentences = [f"Entry {i} contains CafÃ© and a marker 中文." for i in range(18)]
    text = "    " + "\n\n    ".join(sentences) + "\n"

    documents = await preprocess(text, target_chunk_size=3, min_chunk_size=240, max_chunk_size=330)

    assert len(documents) > 1
    covered = 0
    for doc in documents:
        start, end = doc.metadata["start_char"], doc.metadata["end_char"]
        assert start <= covered < end
        assert doc.metadata["start_index"] == start
        assert doc.metadata["end_index"] == end
        assert doc.content == text[start:end].replace("Ã©", "é")
        covered = end
    assert covered == len(text)


@pytest.mark.asyncio
async def test_real_encoding_repair_logs_omit_raw_content():
    marker = "private-query-19f6"
    messages = []
    sink = logger.add(messages.append, level="DEBUG")
    try:
        [document] = await preprocess(f"{marker} CafÃ© 👩‍🔬")
    finally:
        logger.remove(sink)

    assert document.content == f"{marker} Café 👩‍🔬"
    assert all(marker not in message for message in messages)


@pytest.mark.asyncio
async def test_large_default_semantic_chunks_cover_source_and_keep_indentation():
    pytest.importorskip("sklearn.feature_extraction.text")
    text = "# 図書館\n\n" + "".join(
        f"    Record {i} describes the café, 👩🏽‍💻, and 資料 on the shelf.\n\n"
        for i in range(150)
    )
    assert len(text) > 5000

    documents = await preprocess(text)

    assert len(documents) > 1
    covered = 0
    for doc in documents:
        start, end = doc.metadata["start_char"], doc.metadata["end_char"]
        assert doc.metadata["chunk_method"] == "semantic"
        assert start <= covered < end
        assert doc.content == text[start:end]
        covered = end
    assert covered == len(text)


@pytest.mark.asyncio
async def test_control_only_source_produces_no_searchable_document():
    assert await preprocess("\x00\x01") == []
