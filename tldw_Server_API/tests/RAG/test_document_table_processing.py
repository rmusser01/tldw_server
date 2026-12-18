"""Document-level RAG table text, offsets and assembly costs."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.RAG.rag_service.table_serialization import (
    Table,
    TableFormat,
    TableParser,
    TableProcessor,
    TableSerializer,
)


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


@pytest.mark.parametrize("method", ["entities", "sentences", "hybrid"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("terminated", [False, True])
def test_preserves_padded_and_empty_markdown_rows(method, newline, terminated):
    raw = newline.join(["  | City |  ", " | :---: |\t", "| Tokyo |  ", "||"])
    if terminated:
        raw += newline
    result, (info,) = TableProcessor(method).process_document_tables(raw)
    assert info["table_info"]["num_rows"] == 2
    assert info["original_length"] == len(raw)
    assert result[:info["original_length"]] == raw
    assert info["end_pos"] == info["serialized_length"] == len(result)
    assert "Tokyo" in result[len(raw):]


@pytest.mark.parametrize("method", ["entities", "sentences", "hybrid"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("terminated", [False, True])
def test_requires_a_markdown_delimiter_and_preserves_neighboring_malformed_spans(method, newline, terminated):
    before = newline.join(["| Price was quoted |", "| Delivery may change |", "| : |", ""])
    table = newline.join(["| 文 |", "| :-- |", "| 茶 |", ""])
    after = newline.join(["| Malformed |", "| -- : -- |"]) + (newline if terminated else "")
    prefix = before + newline
    suffix = newline + after
    enriched, (info,) = TableProcessor(method).process_document_tables(prefix + table + suffix)
    start, end = info["start_pos"], info["end_pos"]
    assert enriched[:start] == prefix
    assert enriched[start:start + info["original_length"]] == table
    assert enriched[end:] == suffix
    assert info["table_info"]["num_rows"] == 1
    assert "茶" in enriched[start + len(table):end]


@pytest.mark.parametrize("method", ["entities", "sentences", "hybrid"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("indent", ["", "  ", "\t"], ids=["plain", "spaces", "tab"])
def test_adjacent_prose_keeps_the_source_line_ending_and_offsets(method, newline, indent):
    table = newline.join(["| City |", "| --- |", "| Tokyo |", ""])
    prose = indent + "Next paragraph." + newline
    last = "| Dessert |\n|---|\n| 京菓子 |"
    processor = TableProcessor(method)
    expanded, _ = processor.process_document_tables(table)
    final, _ = processor.process_document_tables(last)
    enriched, (first, second) = processor.process_document_tables(table + prose + last)
    assert enriched == expanded + newline + prose + final
    assert enriched[:first["original_length"]] == table
    assert enriched[first["end_pos"]:second["start_pos"]] == prose
    assert enriched[second["start_pos"]:second["start_pos"] + second["original_length"]] == last
    assert enriched[second["start_pos"]:second["end_pos"]] == final


def test_mismatched_delimiter_does_not_hide_the_next_header_or_split_escaped_pipes():
    malformed = "| Not | a table |\n|---|\n"
    table = "| Item \\| Name |\n| :--- |\n| Mint |"
    enriched, (info,) = TableProcessor().process_document_tables(malformed + table)
    assert info["start_pos"] == len(malformed)
    assert info["original_length"] == len(table)
    assert enriched[:info["start_pos"] + info["original_length"]] == malformed + table
    assert info["table_info"]["headers"] == ["Item | Name"]
    assert "Item | Name: Mint" in enriched[len(malformed + table):]


@pytest.mark.parametrize("method", ["entities", "sentences", "hybrid"])
def test_generated_search_text_preserves_header_and_value_boundaries(method):
    raw = "| Label \\| name | Qty |\r\n| --- | --- |\r\n| Tea \\| leaf | 12 |\r\n"
    text, (info,) = TableProcessor(method).process_document_tables(raw + "Next.")
    assert info["table_info"]["headers"] == ["Label | name", "Qty"]
    assert info["table_info"]["num_columns"] == 2
    assert text[:info["original_length"]] == raw
    assert text[info["end_pos"]:] == "Next."
    generated = text[info["original_length"]:info["end_pos"]]
    if method in ("entities", "hybrid"):
        assert "Label | name: Tea | leaf; Qty: 12" in generated
    if method in ("sentences", "hybrid"):
        assert "Label | name is Tea | leaf, Qty is 12" in generated


@pytest.mark.parametrize(("row", "expected"), [
    (r"|left\|right|tail|", ["left|right", "tail"]),
    (r"|left\\|right|tail|", ["left\\", "right", "tail"]),
    (r"|left\\\|right|tail|", [r"left\|right", "tail"]),
    (r"|C:\temp\notes|\\server\share|", [r"C:\temp\notes", r"\\server\share"]),
    ("||right|", ["", "right"]),
    ("|left||", ["left", ""]),
])
def test_markdown_values_follow_pipe_escape_parity_without_shifting_other_cells(row, expected):
    header = "|" + "|".join(f"Name{i}" for i in range(len(expected))) + "|"
    delimiter = "|" + "---|" * len(expected)
    parsed = TableParser.parse_markdown_table("\n".join((header, delimiter, row)))
    assert parsed.rows == [expected]


@given(st.lists(st.sampled_from(["A|B", r"A\|B", r"A\\|B", "|", "", r"C:\tmp", r"\\server\share", "茶"]),
                min_size=1, max_size=6))
def test_rendered_markdown_reparses_literal_pipes_and_backslashes(values):
    table = Table(headers=["Item | ID", *[f"Cell {i}" for i in range(1, len(values))]],
                  rows=[values], format=TableFormat.MARKDOWN)
    markdown = TableSerializer.table_to_markdown(table)
    reparsed = TableParser.parse_markdown_table(markdown)
    assert reparsed.headers == table.headers
    assert reparsed.rows == table.rows


def test_indented_code_stays_verbatim():
    code = "    | City |\n    | --- |\n    | Tokyo |"
    assert TableProcessor().process_document_tables(code) == (code, [])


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
    for raw, gap, separator, info in zip((first, second), (between, tail), ("", "\n"), metadata, strict=True):
        single, (reference,) = processor.process_document_tables(raw)
        single += separator
        assert info == dict(reference, start_pos=start, end_pos=start + len(single), serialized_length=len(single))
        assert enriched[start:info["end_pos"]] == single
        blocks.append(single + gap)
        start = info["end_pos"] + len(gap)
    assert enriched == prefix + "".join(blocks)


@pytest.mark.parametrize("method", ["entities", "sentences", "hybrid"])
def test_a_serializer_failure_leaves_the_raw_table_between_two_successes(method, monkeypatch):
    processor = TableProcessor(method)
    serialize = processor.serializer.serialize_for_rag

    def fail_on_middle(table, **kwargs):
        if table.rows == [["Middle"]]:
            raise ValueError("controlled failure")
        return serialize(table, **kwargs)

    monkeypatch.setattr(processor.serializer, "serialize_for_rag", fail_on_middle)
    first, middle, last = (f"| Name |\r\n|---|\r\n| {name} |\r\n" for name in ("First", "Middle", "Last"))
    enriched, (a, b) = processor.process_document_tables(first + "\r\n" + middle + "\r\n" + last)
    assert enriched[a["end_pos"]:b["start_pos"]] == "\r\n" + middle + "\r\n"
    assert enriched[a["start_pos"]:a["start_pos"] + a["original_length"]] == first
    assert enriched[b["start_pos"]:b["start_pos"] + b["original_length"]] == last


@pytest.mark.asyncio
@pytest.mark.parametrize(("original", "rows"), [
    ("| City |\n|---|\n| Tokyo |", 1),
    ("| City |\r\n|---|\r\n| Tokyo | \t\r\n||", 2),
])
async def test_unified_search_returns_the_final_row_in_derived_content(monkeypatch, original, rows):
    from tldw_Server_API.app.api.v1.schemas.rag_schemas_unified import UnifiedRAGRequest
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline
    from tldw_Server_API.app.core.RAG.rag_service.transport import build_unified_pipeline_kwargs
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    article = Document(id="cities", content=original, metadata={}, source=DataSource.MEDIA_DB, score=0.9)
    retriever = SimpleNamespace(retrieve=AsyncMock(return_value=[article]))
    monkeypatch.setattr(unified_pipeline, "MultiDatabaseRetriever", lambda *args, **kwargs: retriever)
    request = UnifiedRAGRequest(
        query="cities", enable_table_processing=True, table_method="hybrid",
        enable_generation=False, enable_cache=False, enable_reranking=False,
    )
    kwargs = build_unified_pipeline_kwargs(request, db_paths={}, media_db=None, chacha_db=None, current_user=None)
    result = await unified_pipeline.unified_rag_pipeline(**kwargs)
    (document,) = result.documents
    (table,) = document["metadata"]["table_metadata"]
    assert table["serialization_method"] == "hybrid"
    assert table["table_info"]["num_rows"] == rows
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
