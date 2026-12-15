"""Source, symbol, and offset contracts for the code chunking entry points."""

import re
import sys

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Chunking import Chunker
from tldw_Server_API.app.core.Chunking.strategies.code import CodeChunkingStrategy

PYTHON_MODULE = (
    "# header\nimport os\nvalue = 2  \n\n@wrap\n@other(value)\nasync def first():\n    return value\n"
    "\nvalue += 1\n# between\n@(\n    make_wrapper(value)\n)\nclass Second:\n    pass\n"
    "\nif __name__ == '__main__':\n    print(value)  \n"
)
JS_MODULE = (
    "import {make} from './factory';\nconst seed = make();  \n\nexport function first() {\n  return seed;\n}\n"
    "\nregister(first);\n\nclass Second {\n  run() {}\n}\nexport {Second};  \n"
)


def public_chunks(source, language, mode, size, overlap):
    chunker = Chunker()
    options = {"method": "code", "code_mode": mode, "language": language, "max_size": size, "overlap": overlap}
    plain = chunker.chunk_text(source, **options)
    streamed = list(chunker.chunk_text_generator(source, **options))
    detailed = chunker.chunk_text_with_metadata(source, **options)
    assert plain == streamed == [item.text for item in detailed]  # nosec B101
    return detailed


def assert_source_ranges(source, chunks, size, overlap):
    # Count complete line terminators before the included character, independently of the index.
    terminators = [m.end() for m in re.finditer(r"\r\n?|\n", source)]
    cursor = 0
    prior_core_size = 0
    for i, item in enumerate(chunks):
        md = item.metadata
        expected_overlap = min(overlap, prior_core_size)
        assert (md.index, md.start_char, md.overlap_with_previous) == (i, cursor - expected_overlap, expected_overlap)  # nosec B101
        assert 0 < md.end_char - cursor <= size  # nosec B101
        assert md.char_count == len(item.text) and item.text == source[md.start_char : md.end_char]  # nosec B101
        assert md.word_count == len(item.text.split())  # nosec B101
        if i:
            assert chunks[i - 1].metadata.overlap_with_next == expected_overlap  # nosec B101
        start_line = 1 + sum(end <= md.start_char for end in terminators)
        end_line = 1 + sum(end < md.end_char for end in terminators)
        assert (md.options["start_line"], md.options["end_line"], md.options["lines_in_chunk"]) == (  # nosec B101
            start_line,
            end_line,
            1 + end_line - start_line,
        )
        prior_core_size = md.end_char - cursor
        cursor = md.end_char
    assert cursor == len(source) and chunks[-1].metadata.overlap_with_next == 0  # nosec B101


@pytest.mark.parametrize(
    "language,mode,source,expected",
    [
        ("python", "auto", PYTHON_MODULE, {("function", "first", 5, 8), ("class", "Second", 12, 16)}),
        ("en", "ast", PYTHON_MODULE, {("function", "first", 5, 8), ("class", "Second", 12, 16)}),
        ("javascript", "auto", JS_MODULE, {("function", "first", 4, 6), ("class", "Second", 10, 12)}),
    ],
)
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_complete_module_source_and_decorated_symbol_ranges(language, mode, source, expected, newline):
    source = source.replace("\n", newline)
    rows = public_chunks(source, language, mode, 38, 0)
    assert_source_ranges(source, rows, 38, 0)
    blocks = [block for row in rows for block in row.metadata.options["blocks"]]
    named = {(b["type"], b["name"], b["start_line"], b["end_line"]) for b in blocks if b["name"]}
    assert named == expected  # nosec B101
    assert {b["type"] for b in blocks} >= {"module", "imports"}  # nosec B101
    if mode == "ast" or language == "python":
        assert all(row.metadata.options["mode"] == "ast" and row.metadata.language == "python" for row in rows)  # nosec B101


@pytest.mark.parametrize("language,mode", [("python", "auto"), ("javascript", "heuristic")])
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("overlap", [0, 5])
def test_first_and_subsequent_oversized_symbols_share_bounded_windows(language, mode, prefix, overlap):
    header = ("import os\r\n" if language == "python" else "import 'x';\r\n") if prefix else ""
    source = header + ("def huge():\r\n    return '" if language == "python" else "function huge() {\r\n  return '")
    source += "e\u0301🐈雪" * 25 + ("'\r\n" if language == "python" else "';\r\n}\r\n")
    rows = public_chunks(source, language, mode, 23, overlap)
    assert_source_ranges(source, rows, 23, overlap)
    partial = [r for r in rows if r.metadata.options.get("partial_block")]
    assert len(partial) > 1 and all(r.metadata.options["blocks"][0]["name"] == "huge" for r in partial)  # nosec B101
    assert all(r.metadata.end_char == len(source) or source[r.metadata.end_char] != "\u0301" for r in rows)  # nosec B101


@pytest.mark.parametrize(
    "source",
    [
        "import os\nvalue = 41\nprint(value)\n",
        "from math import (\n    sqrt,\n)\nvalue = sqrt(4)\n",
        "def broken(:\r\n  text = 'x'\r\nend  ",
        "# only a comment\n\n",
    ],
)
def test_module_only_and_python_syntax_fallback_keep_all_source(source):
    rows = public_chunks(source, "python", "auto", 12, 0)
    assert_source_ranges(source, rows, 12, 0)
    assert "".join(r.text for r in rows) == source  # nosec B101


@pytest.mark.parametrize(
    "language,source",
    [
        ("go", "package hi\r\rvar x = 1\rfunc Next() {\r}\rx++\r"),
        ("typescript", "import { x } from './x'\nstart();\nexport interface Shape {\n  x: number;\n}\nexport { x };"),
        ("rust", "const A: u8 = 1;\nfn run() {\n}\nconst B: u8 = 2;\n"),
        ("ruby", "puts 1\nclass Example\n  def work\n  end\nend\nputs 2\n"),
    ],
)
def test_heuristic_languages_preserve_source_offsets(language, source):
    rows = public_chunks(source, language, "heuristic", 13, 3)
    assert_source_ranges(source, rows, 13, 3)


@given(
    rows=st.lists(
        st.sampled_from(["x = 7  ", "# a note", "", "x = 'λ'", "def sample(): return 2"]), min_size=1, max_size=9
    ),
    budget=st.integers(1, 32),
    overlap=st.integers(0, 8),
    newline=st.sampled_from(["\n", "\r\n"]),
)
@settings(max_examples=35, deadline=None, derandomize=True)
def test_generated_python_reconstructs_every_original_character(rows, budget, overlap, newline):
    source = newline.join(["import os", *rows]) + newline
    overlap = min(overlap, budget - 1)
    result = public_chunks(source, "python", "ast", budget, overlap)
    assert_source_ranges(source, result, budget, overlap)


def test_metadata_lookup_work_scales_with_indexed_source():
    def work(line_count):
        text = "function count() {\n" + "  value++;\n" * line_count + "}\n"
        events = 0

        def observe(frame, event, arg):
            nonlocal events
            if not frame.f_globals.get("__name__", "").startswith("tldw_Server_API.app.core.Chunking.strategies."):
                return None
            if event == "line":
                events += 1
            return observe

        previous = sys.gettrace()
        try:
            sys.settrace(observe)
            items = CodeChunkingStrategy("javascript").chunk_with_metadata(text, 23, 3)
        finally:
            sys.settrace(previous)
        assert items[-1].metadata.end_char == len(text)  # nosec B101
        return events

    small, large = work(100), work(400)
    assert small > 0 and large <= 7 * small  # nosec B101 -- four times the lines and output must not entail sixteen times the work.


@pytest.mark.parametrize("language,mode", [("python", "ast"), ("javascript", "heuristic")])
def test_large_windows_bound_source_copies_and_index_reads(language, mode, monkeypatch):
    from tldw_Server_API.app.core.Chunking.strategies import _code_spans
    from tldw_Server_API.app.core.Chunking.strategies.code_ast import PythonASTCodeChunkingStrategy

    make_offsets = _code_spans._line_offsets
    builds = reads = copied = 0

    class Offsets(list):
        def __getitem__(self, index):
            nonlocal reads
            reads += 1
            return super().__getitem__(index)

        def __iter__(self):
            for i in range(len(self)):
                yield self[i]

    class Source(str):
        def __getitem__(self, key):
            nonlocal copied
            part = super().__getitem__(key)
            if isinstance(key, slice):
                copied += len(part)
                return Source(part)
            return part

    def measured_offsets(text):
        nonlocal builds
        builds += 1
        return Offsets(make_offsets(text))

    monkeypatch.setattr(_code_spans, "_line_offsets", measured_offsets)
    strategy = PythonASTCodeChunkingStrategy() if mode == "ast" else CodeChunkingStrategy(language)
    for n in (80, 320, 1280):
        prefix, line, suffix = (
            ("def run():\n", "    x = 1\n", "") if mode == "ast" else ("function run() {\n", "  x++;\n", "}\n")
        )
        source = Source(prefix + line * n + suffix)
        builds = reads = copied = 0
        chunks = strategy.chunk_with_metadata(source, 31, 4)
        out_size = sum(len(c.text) for c in chunks)
        lines = n + 3
        assert builds == 1 and 0 < copied <= len(source) + out_size  # nosec B101
        assert 0 < reads <= 2 * lines + len(chunks) * (2 * lines.bit_length() + 4)  # nosec B101


def test_python_symbols_follow_physical_lines_even_when_strings_contain_unicode_separators():
    source = 'banner = "a\u2028b"\n\f@decorate\ndef run():\n    return banner\n'
    rows = public_chunks(source, "python", "ast", 15, 0)
    assert_source_ranges(source, rows, 15, 0)
    named = [b for row in rows for b in row.metadata.options["blocks"] if b["name"] == "run"]
    assert named and all((b["start_line"], b["end_line"]) == (2, 4) for b in named)  # nosec B101


def test_single_grapheme_longer_than_budget_still_makes_bounded_progress():
    source = 'value = "x' + "\u0301" * 72 + '"\n'
    rows = public_chunks(source, "python", "ast", 4, 3)
    assert_source_ranges(source, rows, 4, 3)


def test_plain_and_generator_keep_the_physical_crlf_between_declarations():
    source = "function f() {}\r\nfunction g() {}\r\n"
    rows = public_chunks(source, "javascript", "heuristic", 18, 0)
    assert [(c.text, c.metadata.start_char, c.metadata.end_char) for c in rows] == [  # nosec B101
        ("function f() {}\r\n", 0, 17),
        ("function g() {}\r\n", 17, 34),
    ]
    assert public_chunks(" \r\n\t", "javascript", "auto", 18, 0) == []  # nosec B101


def test_chunk_text_http_route_preserves_module_source():
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints import chunking

    app = FastAPI()
    app.include_router(chunking.chunking_router, prefix="/api/v1/chunking")
    app.dependency_overrides[chunking.get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[chunking.try_get_media_db_for_user] = lambda: None
    opts = {"method": "code", "language": "javascript", "max_size": 38, "overlap": 0}
    with TestClient(app) as client:
        response = client.post("/api/v1/chunking/chunk_text", json={"text_content": JS_MODULE, "options": opts})
    assert response.status_code == 200  # nosec B101
    chunks = response.json()["chunks"]
    assert "".join(chunk["text"] for chunk in chunks) == JS_MODULE  # nosec B101


def test_bodyless_typescript_declaration_leaves_next_symbol_and_module_code_separate():
    source = "export type ID = string;\nconst initial = 1;\nfunction run() {\n  return initial;\n}\nexport {run};\n"
    rows = public_chunks(source, "typescript", "heuristic", 30, 0)
    assert_source_ranges(source, rows, 30, 0)
    blocks = {
        (b["type"], b["name"], b["start_line"], b["end_line"]) for row in rows for b in row.metadata.options["blocks"]
    }
    assert {("type", "ID", 1, 1), ("module", None, 2, 2), ("function", "run", 3, 5), ("module", None, 6, 6)} == blocks  # nosec B101


def test_python_parser_depth_fallback_preserves_bounded_original_source(monkeypatch):
    from tldw_Server_API.app.core.Chunking.strategies import code_ast

    source = "balance = (one + two) * (three + four)\n"
    original = code_ast.ast.parse

    def parser(text, *args, **kwargs):
        if text == source:
            raise RecursionError("Python parser recursion limit")
        return original(text, *args, **kwargs)

    monkeypatch.setattr(code_ast.ast, "parse", parser)
    rows = public_chunks(source, "python", "ast", 11, 2)
    assert_source_ranges(source, rows, 11, 2)
    assert all(row.metadata.options["blocks"][0]["type"] == "module" for row in rows)  # nosec B101
