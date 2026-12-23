"""Custom benchmark entry points retain CSV fields, limits and chunk boundaries."""

import csv
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Evaluations import benchmark_loaders
from tldw_Server_API.app.core.Evaluations.benchmark_loaders import DatasetLoader, load_benchmark_dataset

pytestmark = pytest.mark.unit


@pytest.fixture(params=[{}, {"delimiter": ";"}], ids=["default-comma", "semicolon"])
def csv_source(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[str, dict[str, str]]:
    """Write a CSV with a delimiter inside a quoted multiline field."""
    options = request.param
    delimiter = options.get("delimiter", ",")
    path = tmp_path / "custom.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter=delimiter)
        writer.writerows([["question", "answer"], ["first, next; part\ncontinued", "yes"], ["next", "no"]])
    return str(path), options


def test_generic_csv_preserves_multiline_field_and_limit(csv_source: tuple[str, dict[str, str]]) -> None:
    path, options = csv_source
    rows = load_benchmark_dataset("custom-csv", source=path, limit=1, **options)
    assert rows == [{"question": "first, next; part\ncontinued", "answer": "yes"}]  # nosec B101


def test_csv_stream_chunks_by_record(csv_source: tuple[str, dict[str, str]]) -> None:
    path, options = csv_source
    chunks = list(DatasetLoader.stream_large_file(path, "csv", 1, **options))
    assert chunks == [  # nosec B101
        [{"question": "first, next; part\ncontinued", "answer": "yes"}],
        [{"question": "next", "answer": "no"}],
    ]


@pytest.fixture(params=["direct", "generic", "chunks"])
def read_csv(request):
    if request.param == "direct":
        return DatasetLoader.load_csv
    if request.param == "generic":
        return lambda source, **options: load_benchmark_dataset("custom-csv", source=source, **options)
    return lambda source, **options: [
        row for chunk in DatasetLoader.stream_large_file(source, "csv", 1, **options) for row in chunk
    ]


@pytest.fixture
def csv_inputs(tmp_path, monkeypatch):
    """Give both transports the same UTF-8 input and retain the handles the loader owns."""
    path = tmp_path / "custom.csv"
    handles = []

    def open_file(*args, **kwargs):
        stream = open(*args, **kwargs)
        handles.append(stream)
        return stream

    monkeypatch.setattr(benchmark_loaders, "open", open_file, raising=False)

    def prepare(text):
        path.write_bytes(text.encode("utf-8"))
        response = Mock(is_redirect=False, headers={})
        # Force CRLF and quoted fields to cross transport chunk boundaries.
        response.iter_bytes.return_value = (bytes([value]) for value in text.encode("utf-8"))
        monkeypatch.setattr(benchmark_loaders, "stream_response", lambda **kwargs: closing(response))
        return str(path), "https://example.test/custom.csv", handles, response

    return prepare


@pytest.mark.parametrize("ending", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("options", [{}, {"delimiter": ";"}], ids=["default-comma", "semicolon"])
def test_local_and_http_csv_preserve_exact_fields(read_csv, csv_inputs, ending, options):
    sep = options.get("delimiter", ",")
    text = f'question{sep}answer{ending}"line 1{sep}{ending}line 2"{sep}yes{ending}last{sep}with spaces  '
    path, url, files, response = csv_inputs(text)
    expected = [
        {"question": f"line 1{sep}{ending}line 2", "answer": "yes"},
        {"question": "last", "answer": "with spaces  "},
    ]
    assert read_csv(path, **options) == expected
    assert len(files) == 1 and files[0].closed
    assert read_csv(url, **options) == expected
    response.close.assert_called_once_with()


def test_csv_inputs_close_when_the_parser_raises(read_csv, csv_inputs):
    path, url, files, response = csv_inputs("id,answer\n1,ok\n2,too many characters")
    previous = csv.field_size_limit(8)
    try:
        for source in (path, url):
            with pytest.raises(csv.Error, match="field larger than field limit"):
                read_csv(source)
    finally:
        csv.field_size_limit(previous)
    assert len(files) == 1 and files[0].closed
    response.close.assert_called_once_with()
