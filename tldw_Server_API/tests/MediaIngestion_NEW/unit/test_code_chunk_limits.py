"""Window validation, source preservation and preflight limits for code chunking."""

import sys
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.media_request_models import ProcessCodeForm
from tldw_Server_API.app.core.Ingestion_Media_Processing import code_utils

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("size, overlap", [(0, 0), (-2, 0), (2, -1), (3, 3), (2, 10)])
def test_invalid_windows_rejected_even_for_empty_input(size, overlap):
    with pytest.raises(ValidationError):
        ProcessCodeForm(chunk_size=size, chunk_overlap=overlap)
    with pytest.raises(ValueError):
        code_utils.chunk_code_lines("", size, overlap, "text")


def test_default_overlap_preserves_small_windows_without_allowing_explicit_overflow():
    assert ProcessCodeForm().chunk_overlap == 200
    assert ProcessCodeForm(chunk_size=3).chunk_overlap == 2
    assert ProcessCodeForm(chunk_size=1).chunk_overlap == 0
    assert ProcessCodeForm(chunk_method="LINES").chunk_method == "lines"
    with pytest.raises(ValidationError):
        ProcessCodeForm(chunk_method="unrecognized")
    with pytest.raises(ValueError):
        code_utils.chunk_code("source", "unrecognized", 3, 1, "text")
    with pytest.raises(ValidationError):
        ProcessCodeForm(chunk_size=3, chunk_overlap=200)


@given(
    text=st.text(alphabet="ab 7é🧪\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029", max_size=180),
    size=st.integers(min_value=1, max_value=20),
    fraction=st.integers(min_value=0, max_value=20),
)
def test_ordinary_windows_match_splitlines_reference(text, size, fraction):
    overlap = fraction % size
    lines = text.splitlines()
    expected = []
    for first in range(0, len(lines), size - overlap):
        last = min(first + size, len(lines))
        expected.append(
            {
                "text": "\n".join(lines[first:last]),
                "metadata": {
                    "start_line": first + 1,
                    "end_line": last,
                    "total_lines": len(lines),
                    "chunk_method": "lines",
                    "language": "python",
                },
            }
        )
        if last == len(lines):
            break
    assert code_utils.chunk_code_lines(text, size, overlap, "python") == expected


@pytest.mark.parametrize("limit, value", [("MAX_CODE_CHUNKS", 64), ("MAX_CODE_CHUNK_BYTES", 4096)])
def test_projection_rejects_before_materializing_overlapping_windows(monkeypatch, limit, value):
    monkeypatch.setattr(code_utils, limit, value)
    materialized = []
    monkeypatch.setattr(code_utils, "_materialize_line_chunks", lambda *args: materialized.append(args))
    with pytest.raises(ValueError, match="Code chunk output exceeds"):
        code_utils.chunk_code_lines("test\n" * 128, 64, 63, "python")
    assert not materialized


def test_text_budget_includes_multibyte_overlap_and_separators(monkeypatch):
    # "a\\né" and "é\\nb" use eight bytes including the duplicated é.
    monkeypatch.setattr(code_utils, "MAX_CODE_CHUNK_BYTES", 8)
    source = "a\r\né\nb\n"
    chunks = code_utils.chunk_code_lines(source, 2, 1, "text")
    assert [item["text"] for item in chunks] == ["a\né", "é\nb"]
    monkeypatch.setattr(code_utils, "MAX_CODE_CHUNK_BYTES", 7)
    with pytest.raises(ValueError, match="Code chunk output exceeds"):
        code_utils.chunk_code_lines(source, 2, 1, "text")


@pytest.mark.parametrize("encoding", ["utf-8", "latin-1"])
def test_reader_opened_once_even_when_decoding_falls_back(tmp_path, monkeypatch, encoding):
    path = tmp_path / "source.py"
    path.write_bytes("# déjà\r\nx\ry\n".encode(encoding))
    original = Path.open
    opens = []

    def opened(self, *args, **kwargs):
        if self == path:
            opens.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    assert code_utils.read_text_safe(path) == "# déjà\nx\ny\n"
    assert opens == [path]


def test_domain_structure_failure_is_a_bounded_line_fallback(monkeypatch):
    from tldw_Server_API.app.core.Chunking import Chunker, ChunkingError

    def unavailable(*args, **kwargs):
        raise ChunkingError("unsupported dialect")

    monkeypatch.setattr(Chunker, "chunk_text_with_metadata", unavailable)
    text = "first\nsecond\nthird"
    chunks, warning = code_utils.chunk_code(text, "code", 2, 1, "example")
    assert chunks == code_utils.chunk_code_lines(text, 2, 1, "example")
    assert "fell back to line chunking" in warning


@pytest.mark.parametrize("limit", ["MAX_CODE_CHUNKS", "MAX_CODE_CHUNK_BYTES"])
def test_whitespace_only_structural_input_has_no_output_to_charge(monkeypatch, limit):
    from tldw_Server_API.app.core.Chunking import Chunker

    text = "  \n\t" * 10
    expected = Chunker().chunk_text_with_metadata(text, method="code", max_size=4, overlap=1)
    assert expected == []
    monkeypatch.setattr(code_utils, limit, 1)
    assert code_utils.chunk_code(text, "code", 4, 1, "python") == (expected, None)


def test_unavailable_structural_package_uses_bounded_line_fallback(monkeypatch):
    source = "one\ntwo\nthree"
    expected = code_utils.chunk_code_lines(source, 2, 1, "python")
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "tldw_Server_API.app.core.Chunking", None)
        chunks, warning = code_utils.chunk_code(source, "code", 2, 1, "python")
        assert chunks == expected
        assert "fell back to line chunking" in warning
        patch.setattr(code_utils, "MAX_CODE_CHUNKS", 1)
        with pytest.raises(code_utils.CodeChunkLimitError):
            code_utils.chunk_code(source, "code", 2, 1, "python")
