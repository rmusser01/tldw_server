"""Document-level RAG table text, offsets and assembly costs."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.RAG.rag_service.table_serialization import TableProcessor


@pytest.mark.parametrize("method", ["entities", "sentences", "hybrid"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("rows", [["Tokyo"], ["Oslo", "Tokyo"]])
def test_eof_and_terminated_tables_enrich_every_row(method, newline, rows):
    processor = TableProcessor(method)
    prefix = "Cities" + newline
    raw = newline.join(["| City |", "|---|", *(f"| {city} |" for city in rows)])
    searches = []
    for table in (raw, raw + newline):
        enriched, metadata = processor.process_document_tables(prefix + table)
        (info,) = metadata
        assert info["table_info"]["num_rows"] == len(rows)
        assert info["original_length"] == len(table)
        assert info["start_pos"] == len(prefix)
        assert info["end_pos"] == len(enriched)
        block = enriched[info["start_pos"]:info["end_pos"]]
        assert block.startswith(table)
        assert len(block) == info["serialized_length"]
        search = block[len(table):]
        assert all(city in search for city in rows)
        searches.append(search)
    assert searches[0] == searches[1]


@given(st.lists(
    st.tuples(st.sampled_from(["\n", "\r\n"]), st.sampled_from(["茶", "🍵", "Zürich"])),
    min_size=1,
    max_size=6,
))
def test_offsets_restore_original_text_with_mixed_line_endings(tables):
    fragments = [newline.join(["| Item |", "|---|", f"| {value} |"]) for newline, value in tables]
    source = "\n\nText between tables.\n".join(fragments)
    enriched, metadata = TableProcessor().process_document_tables(source)
    pieces = []
    cursor = 0
    assert len(metadata) == len(tables)
    for info, (_, value) in zip(metadata, tables, strict=True):
        start, end = info["start_pos"], info["end_pos"]
        original_end = start + info["original_length"]
        pieces.append(enriched[cursor:original_end])
        assert value in enriched[original_end:end]
        cursor = end
    pieces.append(enriched[cursor:])
    assert "".join(pieces) == source


@pytest.mark.parametrize("method", ["entities", "sentences", "hybrid"])
def test_multiple_tables_preserve_unmatched_and_failed_spans(method):
    processor = TableProcessor(method)
    first = "| Item |\n|----|\n| Tea |\n"
    second = "| Item |\n|----|\n| Mint |\n"
    between = "\nProse with | a pipe | in the middle.\n| Invalid |\n\n"
    prefix, tail = "Before.\n", "After.\n"
    enriched, metadata = processor.process_document_tables(prefix + first + between + second + tail)
    start = len(prefix)
    blocks = []
    for raw, gap, info in zip((first, second), (between, tail), metadata, strict=True):
        single, (reference,) = processor.process_document_tables(raw)
        assert info == dict(reference, start_pos=start, end_pos=start + len(single))
        assert enriched[start:info["end_pos"]] == single
        blocks.append(single + gap)
        start = info["end_pos"] + len(gap)
    assert enriched == prefix + "".join(blocks)


@pytest.mark.asyncio
async def test_unified_search_returns_the_final_row_in_derived_content(monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    original = "| City |\n|---|\n| Tokyo |"
    article = Document(id="cities", content=original, metadata={}, source=DataSource.MEDIA_DB, score=0.9)
    retriever = SimpleNamespace(retrieve=AsyncMock(return_value=[article]))
    monkeypatch.setattr(unified_pipeline, "MultiDatabaseRetriever", lambda *args, **kwargs: retriever)
    result = await unified_pipeline.unified_rag_pipeline(
        query="cities", enable_table_processing=True, table_method="entities",
        enable_generation=False, enable_cache=False, enable_reranking=False,
    )
    (document,) = result.documents
    (table,) = document["metadata"]["table_metadata"]
    assert table["table_info"]["num_rows"] == 1
    assert "City: Tokyo" in document["content"][len(original):table["end_pos"]]


def test_assembly_copies_a_linear_number_of_characters():
    """Count source slicing and concatenation plus one copy for the final output."""
    copied = 0

    class MeasuredText(str):
        def __getitem__(self, index):
            nonlocal copied
            result = super().__getitem__(index)
            if isinstance(index, slice):
                copied += len(result)
            return MeasuredText(result)

        def __add__(self, other):
            nonlocal copied
            result = super().__add__(other)
            copied += len(result)
            return MeasuredText(result)

    processor = TableProcessor("entities")
    for count in (10, 100):
        copied = 0
        section = "Plain text. " * 12 + "\n| City |\n|---|\n| Tokyo |\n\n"
        source = MeasuredText(section * count)
        output, metadata = processor.process_document_tables(source)
        assert len(metadata) == count
        assert copied + len(output) <= len(source) + 2 * len(output)
